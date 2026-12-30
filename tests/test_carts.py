"""Abandoned carts: connecting test keys, signed prices, approval and payment links."""

from __future__ import annotations

import logging
import time

import pytest
import razorpay
import requests
from fastapi.testclient import TestClient

from app.discounts import shops
from app.discounts.api import store
from app.discounts.engine import DiscountEngine
from app.discounts.goals import SETUPS
from app.discounts.history import prepare_history
from app.discounts.sample import sample_frame
from app.discounts.shops import RazorpayAccount, Shop, ShopError, indian_phone
from app.discounts.workspace import MAX_WORKSPACES, Workspace, WorkspaceStore
from app.main import app

BASE = "/api/v1/discounts"
KEYS = {"name": "Threadline", "key_id": "rzp_test_abc12345", "key_secret": "very-secret-value"}


class FakeRazorpay:
    """Records what would be sent to Razorpay."""

    def __init__(self):
        self.created, self.status, self.error = [], "created", None

    def all(self, data, **options):
        if self.error:
            raise self.error
        return {"payment_links": []}

    def create(self, data, **options):
        if self.error:
            raise self.error
        self.created.append(data)
        number = len(self.created)
        return {"id": f"plink_{number}", "short_url": f"https://rzp.io/i/{number}"}

    def fetch(self, link_id, **options):
        return {"id": link_id, "status": self.status}


@pytest.fixture(scope="module")
def engine():
    setup = SETUPS["prepaid-fashion"]
    return DiscountEngine(setup).fit(prepare_history(sample_frame(setup), setup))


@pytest.fixture
def gateway(monkeypatch):
    fake = FakeRazorpay()
    monkeypatch.setattr(shops.razorpay, "Client", lambda auth: type("C", (), {"payment_link": fake})())
    return fake


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def merchant(client, engine, gateway):
    token = store.add(Workspace(engine, "sample", [], 0, time.monotonic() + 60))
    headers = {"X-Workspace-Token": token}
    shop = client.post(f"{BASE}/shop", json=KEYS, headers=headers)
    assert shop.status_code == 201, shop.text
    yield headers, shop.json()["id"]
    store.delete(token)


def configure(client, headers, **changes):
    body = {"wait_minutes": 0, "show_at_checkout": False, "max_pct": 20, **changes}
    response = client.put(f"{BASE}/shop", json=body, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def leave_cart(client, shop_id, phone="9876543210", **changes):
    cart = client.post(f"{BASE}/shops/{shop_id}/sample-order", json={"name": "Asha", "phone": phone}).json()
    cart.update(changes)
    response = client.post(f"{BASE}/shops/{shop_id}/carts", json=cart)
    assert response.status_code == 202, response.text
    return cart["id"], response.json()["offer"]


def test_only_working_test_keys_connect(client, engine, gateway):
    headers = {"X-Workspace-Token": store.add(Workspace(engine, "sample", [], 0, time.monotonic() + 60))}
    live = client.post(f"{BASE}/shop", json={**KEYS, "key_id": "rzp_live_abc12345"}, headers=headers)
    assert live.status_code == 422 and "rzp_test_" in live.json()["detail"]
    gateway.error = razorpay.errors.BadRequestError("Authentication failed")
    wrong = client.post(f"{BASE}/shop", json=KEYS, headers=headers)
    assert wrong.status_code == 422 and "Authentication failed" in wrong.json()["detail"]
    gateway.error = requests.ConnectionError("down")
    assert "could not be reached" in client.post(f"{BASE}/shop", json=KEYS, headers=headers).json()["detail"]
    assert client.get(f"{BASE}/shop", headers=headers).status_code == 409


def test_secret_never_comes_back(client, merchant, caplog):
    caplog.set_level(logging.DEBUG)
    headers, shop_id = merchant
    seen = client.get(f"{BASE}/shop", headers=headers).text + client.get(f"{BASE}/shops/{shop_id}").text
    assert KEYS["key_secret"] not in seen + caplog.text
    assert KEYS["key_id"] not in seen
    assert "signing" not in client.get(f"{BASE}/shops/{shop_id}").text


def test_cart_waits_then_merchant_approves(client, merchant, gateway):
    headers, shop_id = merchant
    cart_id, offer = leave_cart(client, shop_id)
    assert offer is None  # not shown at checkout until the merchant allows it
    assert client.get(f"{BASE}/shop", headers=headers).json()["carts"][0]["status"] == "shopping"
    cart = configure(client, headers)["carts"][0]
    assert cart["status"] == "open" and cart["verified"] and cart["suggested"] != "none"

    url = f"{BASE}/shop/carts/{cart_id}/send"
    sent = client.post(url, json={"offer": "part_10", "sms": True}, headers=headers).json()["carts"][0]
    payload = gateway.created[0]
    assert payload["amount"] == 1500 * 0.9 * 0.2 * 100
    assert payload["customer"]["contact"] == "+919876543210" and payload["notify"]["sms"] is True
    assert len(payload["reference_id"]) <= 40
    assert sent["status"] == "sent" and sent["link"]["on_delivery"] == 1080
    assert sent["whatsapp"].startswith("https://wa.me/919876543210?text=Hi%20Asha")
    client.post(url, json={"offer": "none"}, headers=headers)
    assert len(gateway.created) == 1  # approving twice never makes a second link

    gateway.status = "paid"
    assert client.get(f"{BASE}/shop", headers=headers).json()["carts"][0]["status"] == "paid"


def test_one_discount_per_phone_number(client, merchant):
    headers, shop_id = merchant
    configure(client, headers)
    waiting, _ = leave_cart(client, shop_id)
    first, _ = leave_cart(client, shop_id)
    client.post(f"{BASE}/shop/carts/{first}/send", json={"offer": "full_5"}, headers=headers)
    refused = client.post(f"{BASE}/shop/carts/{waiting}/send", json={"offer": "full_5"}, headers=headers)
    assert refused.status_code == 422 and "already had a discount" in refused.json()["detail"]
    leave_cart(client, shop_id, phone="98765 43210")
    cart = client.get(f"{BASE}/shop", headers=headers).json()["carts"][0]
    assert cart["repeat"] and [offer["id"] for offer in cart["offers"]] == ["none"]


def test_checkout_offer_needs_permission_and_a_signed_price(client, merchant, gateway):
    headers, shop_id = merchant
    configure(client, headers, show_at_checkout=True)
    cart_id, offer = leave_cart(client, shop_id)
    assert offer["can_pay"] and offer["saving"] > 0
    pay = f"{BASE}/shops/{shop_id}/carts/{{}}/pay"
    assert client.post(pay.format(cart_id)).json()["url"].startswith("https://")
    assert client.post(pay.format(cart_id)).status_code == 200 and len(gateway.created) == 1

    changed, offer = leave_cart(client, shop_id, phone="9876543211", order_value=10)
    assert offer["can_pay"] is False
    assert client.post(pay.format(changed)).status_code == 409
    configure(client, headers, show_at_checkout=False)
    blocked, _ = leave_cart(client, shop_id, phone="9876543212")
    assert client.post(pay.format(blocked)).status_code == 409
    assert len(gateway.created) == 1


def test_unsigned_update_cannot_change_a_signed_cart(client, merchant):
    headers, shop_id = merchant
    cart_id, _ = leave_cart(client, shop_id)
    client.post(f"{BASE}/shops/{shop_id}/carts", json={"id": cart_id, "order_value": 1})
    assert client.get(f"{BASE}/shop", headers=headers).json()["carts"][0]["order_value"] == 1500


def test_discount_limit_applies_to_waiting_carts(client, merchant):
    headers, shop_id = merchant
    leave_cart(client, shop_id)
    assert configure(client, headers, max_pct=0)["carts"][0]["suggested"] == "none"


def test_bought_and_dismissed_carts_get_no_link(client, merchant, gateway):
    headers, shop_id = merchant
    configure(client, headers)
    bought, _ = leave_cart(client, shop_id)
    assert client.post(f"{BASE}/shops/{shop_id}/carts/{bought}/done").status_code == 204
    dropped, _ = leave_cart(client, shop_id)
    client.post(f"{BASE}/shop/carts/{dropped}/dismiss", headers=headers)
    for cart_id in (bought, dropped, "missing"):
        body = {"offer": "none"}
        assert client.post(f"{BASE}/shop/carts/{cart_id}/send", json=body, headers=headers).status_code == 422
    assert not gateway.created


def test_razorpay_failure_leaves_the_cart_open(client, merchant, gateway):
    headers, shop_id = merchant
    configure(client, headers)
    cart_id, _ = leave_cart(client, shop_id)
    gateway.error = razorpay.errors.BadRequestError("test mode limit of 30 reached for payment_link")
    failed = client.post(f"{BASE}/shop/carts/{cart_id}/send", json={"offer": "full_5"}, headers=headers)
    assert failed.status_code == 422 and "limit of 30" in failed.json()["detail"]
    gateway.error = None
    assert client.get(f"{BASE}/shop", headers=headers).json()["carts"][0]["status"] == "open"


def test_disconnecting_forgets_the_shop(client, merchant):
    headers, shop_id = merchant
    assert client.delete(f"{BASE}/shop", headers=headers).status_code == 204
    assert client.get(f"{BASE}/shops/{shop_id}").status_code == 404
    assert client.get(f"{BASE}/shop", headers={"X-Workspace-Token": "guess"}).status_code == 410


def test_demo_visitors_do_not_push_out_a_connected_shop(engine, gateway):
    crowd = WorkspaceStore()
    connected = Workspace(engine, "sample", [], 0, time.monotonic() + 60)
    connected.shop = Shop("Threadline", RazorpayAccount("rzp_test_abc12345", "secret"))
    token = crowd.add(connected)
    for _ in range(MAX_WORKSPACES + 1):
        crowd.add(Workspace(engine, "sample", [], 0, time.monotonic() + 60))
    assert crowd.get(token) is connected


@pytest.mark.parametrize("raw", ["9876543210", "+91 98765-43210", "09876543210", "919876543210"])
def test_phone_formats(raw):
    assert indian_phone(raw) == "+919876543210"


def test_bad_phone_is_refused():
    assert indian_phone("") == ""
    with pytest.raises(ShopError):
        indian_phone("12345")
