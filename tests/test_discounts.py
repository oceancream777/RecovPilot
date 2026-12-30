"""Discount calculator: private uploads, honest evidence and priced offers."""

from __future__ import annotations

import logging
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.discounts import api
from app.discounts.engine import CONVINCED_AT, DiscountEngine
from app.discounts.goals import SETUPS
from app.discounts.history import (
    HistoryError,
    parse_history,
    prepare_history,
    template_csv,
)
from app.discounts.sample import sample_frame
from app.discounts.workspace import MAX_WORKSPACES, Workspace, WorkspaceStore
from app.main import app

BASE = "/api/v1/discounts"
FASHION = SETUPS["prepaid-fashion"]
FOOD = SETUPS["retention-food"]
UPLOAD = f"{BASE}/workspaces?goal=prepaid&business=fashion"


def csv_bytes(setup=FASHION, rows=3000, **columns):
    frame = sample_frame(setup, rows=rows)
    for name, value in columns.items():
        frame[name] = value
    return frame.to_csv(index=False).encode()


@pytest.fixture(scope="module")
def engines():
    return {
        setup.id: DiscountEngine(setup).fit(prepare_history(sample_frame(setup), setup))
        for setup in (FASHION, FOOD)
    }


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def upload(client):
    response = client.post(UPLOAD, content=csv_bytes())
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture
def headers(upload):
    return {"X-Workspace-Token": upload["token"]}


# ---- history ----


@pytest.mark.parametrize("setup", SETUPS.values(), ids=lambda item: item.id)
def test_every_setup_trains_from_its_own_template_columns(setup):
    header = template_csv(setup).splitlines()[0].split(",")
    frame = sample_frame(setup, rows=1500)
    assert set(frame.columns) == set(header)
    history = prepare_history(frame, setup)
    assert history.ladder == setup.ladder
    assert not history.notes


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"", "could not be read"),
        (b"\xff\xfe\x00bad", "could not be read"),
        (b"order_value,delivered_and_kept\n1,1\n", "discount_pct, paid_online"),
        (b"order_value,Order Value\n1,1\n", "same name"),
        (b"order_value,discount_pct,paid_online,delivered_and_kept\n500,0,1,1\n", "Only 1 usable rows"),
    ],
)
def test_bad_files_explain_the_fix(raw, message):
    with pytest.raises(HistoryError, match=message):
        parse_history(raw, FASHION)


def test_history_without_undiscounted_orders_is_refused():
    frame = sample_frame(FASHION, rows=2000)
    with pytest.raises(HistoryError, match="no discount"):
        prepare_history(frame[frame["discount_pct"].astype(float) > 0], FASHION)


def test_personal_columns_never_reach_training():
    history = parse_history(csv_bytes(phone="9876543210", customer_ref="cust-1"), FASHION)
    assert set(history.rows.columns) == {
        *FASHION.feature_names, "offer", "discount_pct", "convinced", "completed", "spent",
    }


def test_customers_who_farm_offers_are_left_out():
    frame = sample_frame(FASHION, rows=2000).reset_index(drop=True)
    frame["customer_ref"] = [f"c{index}" for index in range(len(frame))]
    frame["reversed"] = 0
    farmed = frame.index[frame["discount_pct"].astype(float) > 0][:3]
    frame.loc[farmed, ["customer_ref", "reversed"]] = ["farmer", 1]
    history = prepare_history(frame, FASHION)
    assert history.quarantined == 3
    assert len(history.rows) == 1997


def test_ladder_follows_the_discounts_a_business_really_used():
    frame = sample_frame(FOOD, rows=3000)
    frame["discount_pct"] = frame["discount_pct"].replace({"10": "12", "20": "25"})
    history = prepare_history(frame, FOOD)
    assert [offer.pct for offer in history.ladder] == [0, 12, 25, 30, 40]
    scattered = frame.assign(discount_pct=[str(i % 45) for i in range(len(frame))])
    assert prepare_history(scattered, FOOD).ladder == FOOD.ladder


def test_later_returns_do_not_count_as_kept():
    frame = sample_frame(FASHION, rows=2000)
    frame["customer_ref"] = ""
    frame["reversed"] = "1"
    rows = prepare_history(frame, FASHION).rows
    assert rows["completed"].sum() == 0 and rows["convinced"].sum() > 0


# ---- engine ----


def test_quote_profit_follows_the_stated_formula(engines):
    engine = engines[FOOD.id]
    quote = engine.quote({feature.name: feature.default for feature in FOOD.features})
    none = quote["ladder"][0]
    expected = none["completion"] * engine.margin * quote["order_value"]
    expected -= (1 - none["completion"]) * engine.failure_cost
    assert none["profit"] == pytest.approx(expected, abs=0.02)
    chances = [rung["completion"] for rung in quote["ladder"]]
    assert chances == sorted(chances)


def test_offers_go_to_shoppers_they_change(engines):
    base = {feature.name: feature.default for feature in FASHION.features}
    quote = engines[FASHION.id].quote
    assert quote({**base, "past_orders": 0})["suggested"] != "none"
    assert quote({**base, "past_orders": 8})["suggested"] == "none"
    assert quote(base)["held_back"] is False
    refuser = quote({**base, "refused_orders": 3})
    assert refuser["suggested"] == "none" and refuser["held_back"] is True


def test_winning_a_customer_back_depends_on_a_real_price_gap(engines):
    base = {feature.name: feature.default for feature in FOOD.features}
    quote = engines[FOOD.id].quote
    assert quote({**base, "price_gap_pct": 20})["suggested"] != "none"
    assert quote({**base, "price_gap_pct": 0})["suggested"] == "none"
    assert "last order" in quote({**base, "bad_last_order": 1})["reason"]


def test_minimum_is_the_smallest_discount_that_convinces(engines):
    engine = engines[FASHION.id]
    base = {feature.name: feature.default for feature in FASHION.features}
    quote = engine.quote(base)
    assert [item["mode"] for item in quote["minimums"]] == ["part", "full"]
    for item in quote["minimums"]:
        tried = {rung["pct"]: rung["convinced"] for rung in quote["ladder"] if rung["mode"] == item["mode"]}
        assert item["chance"] >= CONVINCED_AT - 1e-9
        assert all(chance < CONVINCED_AT for pct, chance in tried.items() if pct < item["pct"])


@pytest.mark.parametrize(
    ("chances", "pct", "tested"),
    [
        ([0.1, 0.4, 0.6, 0.9], 7.5, False),  # halfway between 5% and 10%
        ([0.1, 0.6, 0.7, 0.9], 5, True),  # nothing below 5% was tested
        ([0.7, 0.7, 0.7, 0.9], 0, True),
        ([0.1, 0.2, 0.3, 0.4], None, None),
    ],
)
def test_minimum_reads_between_tested_levels(engines, chances, pct, tested):
    engine = engines[FASHION.id]
    curve = [chances[0] if offer.mode == "none" else chances[int(offer.pct // 5)] for offer in engine.offers]
    least = engine._minimums(1000, *(np.array(curve) for _ in range(3)))[-1]
    assert least["pct"] == pct
    assert least.get("tested") == tested


def test_costlier_discounts_are_never_suggested_when_margin_is_thin():
    history = prepare_history(sample_frame(FASHION, rows=3000), FASHION)
    engine = DiscountEngine(FASHION, margin_pct=1, failure_cost=0).fit(history)
    case = {feature.name: feature.default for feature in FASHION.features}
    assert engine.quote(case)["suggested"] == "none"


# ---- workspaces ----


def test_store_expires_and_caps(engines):
    def workspace(seconds):
        return Workspace(engines[FASHION.id], "sample", [], 0, time.monotonic() + seconds)

    store = WorkspaceStore()
    assert store.get(store.add(workspace(-1))) is None
    first = store.add(workspace(60))
    for _ in range(MAX_WORKSPACES):
        store.add(workspace(60))
    assert store.get(first) is None


def test_upload_is_private_and_uncached(client, upload, caplog):
    assert upload["source"] == "upload"
    assert upload["orders"] == 3000
    response = client.post(
        f"{BASE}/quote", json={"case": {}}, headers={"X-Workspace-Token": upload["token"]}
    )
    assert response.headers["cache-control"] == "no-store"
    assert client.post(f"{BASE}/quote", json={"case": {}}).status_code == 422
    assert client.post(
        f"{BASE}/quote", json={"case": {}}, headers={"X-Workspace-Token": "guess"}
    ).status_code == 410


def test_upload_never_touches_disk_or_logs(client, monkeypatch, caplog):
    def refuse(*args, **kwargs):
        raise AssertionError("upload tried to use a temporary file")

    monkeypatch.setattr("tempfile.SpooledTemporaryFile", refuse)
    monkeypatch.setattr("tempfile.NamedTemporaryFile", refuse)
    caplog.set_level(logging.DEBUG)
    raw = csv_bytes(customer_ref="secret-customer")
    assert client.post(UPLOAD, content=raw).status_code == 201
    assert "secret-customer" not in caplog.text


def test_observational_history_is_labelled(client):
    raw = csv_bytes(offer_was_random=0)
    body = client.post(UPLOAD, content=raw).json()
    assert body["evidence"]["randomised"] is False


def test_upload_limits(client, monkeypatch):
    assert client.post(f"{BASE}/workspaces?goal=prepaid&business=hotels", content=b"x").status_code == 404
    response = client.post(UPLOAD, content=b"a,b\n1,2\n")
    assert response.status_code == 422 and "Add these columns" in response.json()["detail"]
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    assert client.post(
        UPLOAD, content=b"x" * 11
    ).status_code == 413


def test_quote_rejects_bad_orders(client, headers):
    for case in ({"nonsense": 1}, {"order_value": 0}, {"order_value": 10_000_000}):
        assert client.post(f"{BASE}/quote", json={"case": case}, headers=headers).status_code == 422


def test_rivals_can_be_replaced(client, headers):
    offer = {"rival": "Shop", "label": "20% off", "pct": 20, "min_order": 500}
    response = client.put(f"{BASE}/rivals", json={"rivals": [offer]}, headers=headers)
    assert response.json()["rivals"][0]["rival"] == "Shop"
    quote = client.post(f"{BASE}/quote", json={"case": {"order_value": 1000}}, headers=headers).json()
    assert quote["rivals"][0]["amount"] == pytest.approx(200)
    unsafe = {**offer, "source": "javascript:alert(1)"}
    assert client.put(f"{BASE}/rivals", json={"rivals": [unsafe]}, headers=headers).status_code == 422
    both = {**offer, "flat": 50}
    assert client.put(f"{BASE}/rivals", json={"rivals": [both]}, headers=headers).status_code == 422


def test_deleted_workspace_is_gone(client, engines):
    token = api.store.add(
        Workspace(engines[FASHION.id], "upload", [], 0, time.monotonic() + 60)
    )
    headers = {"X-Workspace-Token": token}
    assert client.delete(f"{BASE}/workspace", headers=headers).status_code == 204
    assert client.post(f"{BASE}/quote", json={"case": {}}, headers=headers).status_code == 410


# ---- site ----


def test_site_and_public_routes(client):
    assert "discount calculator" in client.get("/").text
    listed = client.get(f"{BASE}/setups").json()
    assert [item["id"] for item in listed] == list(SETUPS)
    assert client.get("/demo/index.json").json() == listed
    assert "RecovPilot" in client.get("/plugin.js").text and client.get("/shop.html").status_code == 200
    for setup in listed:
        assert client.get(f"/demo/{setup['id']}.json").json()["workspace"]["setup"] == setup["id"]
    assert client.get(f"{BASE}/template?goal=retention").headers["content-type"].startswith("text/csv")
    sample = client.post(f"{BASE}/workspaces/sample?goal=retention&business=food")
    assert sample.status_code == 201 and sample.json()["source"] == "sample"
