"""HTTP surface for the discount calculator."""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from app.discounts.engine import CONVINCED_AT, DiscountEngine
from app.discounts.goals import SETUPS, RivalOffer, Setup
from app.discounts.prior import load_prior
from app.discounts.history import (
    History,
    HistoryError,
    parse_history,
    prepare_history,
    template_csv,
)
from app.discounts.sample import sample_frame
from app.discounts.workspace import LIFETIME_SECONDS, Workspace, store

MAX_UPLOAD_BYTES = 8 * 1024 * 1024


def never_cache(response: Response) -> None:
    """Keep merchant figures out of browser and proxy caches."""
    response.headers["Cache-Control"] = "no-store"


router = APIRouter(
    prefix="/api/v1/discounts", tags=["Discounts"], dependencies=[Depends(never_cache)]
)


class Economics(BaseModel):
    margin_pct: float | None = Field(default=None, gt=0, le=95)
    failure_cost: float | None = Field(default=None, ge=0, le=5_000)
    funded_share: float | None = Field(default=None, ge=0, le=1)


class QuoteRequest(BaseModel):
    case: dict[str, float]


class RivalInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    rival: str = Field(min_length=1, max_length=40)
    label: str = Field(min_length=1, max_length=80)
    pct: float = Field(default=0, ge=0, le=90)
    flat: float = Field(default=0, ge=0, le=10_000)
    cap: float | None = Field(default=None, gt=0, le=10_000)
    min_order: float = Field(default=0, ge=0, le=100_000)
    condition: str = Field(default="Entered by you", max_length=120)
    source: str = Field(default="", max_length=300, pattern=r"^(https://.*)?$")
    seen_on: str = Field(default="", max_length=10)


class RivalsRequest(BaseModel):
    rivals: list[RivalInput] = Field(max_length=20)


def _setup(goal: str, business: str = "other") -> Setup:
    """The goal and business type come from the query string."""
    setup = SETUPS.get(f"{goal}-{business}")
    if setup is None:
        raise HTTPException(404, f"Choose one of: {', '.join(SETUPS)}.")
    return setup


ChosenSetup = Annotated[Setup, Depends(_setup)]


def _workspace(x_workspace_token: Annotated[str, Header()]) -> Workspace:
    workspace = store.get(x_workspace_token)
    if workspace is None:
        raise HTTPException(410, "This workspace has expired or was deleted. Load your data again.")
    return workspace


ActiveWorkspace = Annotated[Workspace, Depends(_workspace)]


def describe_setup(setup: Setup) -> dict[str, Any]:
    goal, business = setup.goal, setup.business
    return {
        "id": setup.id,
        "goal": {
            "id": goal.id, "label": goal.label, "question": goal.question, "outcome": goal.outcome,
            "convinced": goal.convinced, "unit": goal.unit, "failure_label": goal.failure_label,
        },
        "business": {"id": business.id, "label": business.label, "demo_brand": business.demo_brand},
        "features": [asdict(feature) for feature in setup.features],
        "convinced_at": CONVINCED_AT,
    }


def _open(setup: Setup, history: History, source: str, economics: Economics) -> dict[str, Any]:
    engine = DiscountEngine(setup, **economics.model_dump(), prior=load_prior()).fit(history)
    workspace = Workspace(
        engine=engine, source=source, notes=history.notes,
        quarantined=history.quarantined, expires_at=time.monotonic() + LIFETIME_SECONDS,
    )
    return {"token": store.add(workspace), **describe_workspace(workspace)}


def describe_workspace(workspace: Workspace) -> dict[str, Any]:
    engine = workspace.engine
    return {
        "setup": engine.setup.id,
        "source": workspace.source,
        "orders": len(engine.rows),
        "economics": {
            "margin_pct": engine.margin * 100,
            "failure_cost": engine.failure_cost,
            "funded_share": engine.funded_share,
        },
        "evidence": engine.evidence,
        "segments": engine.segments(),
        "notes": workspace.notes,
        "quarantined": workspace.quarantined,
        "rivals": [asdict(rival) for rival in engine.rivals],
        "expires_in_minutes": LIFETIME_SECONDS // 60,
    }


@router.get("/setups")
def setups() -> list[dict[str, Any]]:
    return [describe_setup(setup) for setup in SETUPS.values()]


@router.get("/template")
def template(setup: ChosenSetup) -> Response:
    return Response(
        template_csv(setup), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{setup.goal.id}_history.csv"'},
    )


@router.post("/workspaces/sample", status_code=201)
def open_sample(setup: ChosenSetup, economics: Annotated[Economics, Query()]) -> dict[str, Any]:
    return _open(setup, prepare_history(sample_frame(setup), setup), "sample", economics)


@router.post("/workspaces", status_code=201)
async def open_upload(
    request: Request, setup: ChosenSetup, economics: Annotated[Economics, Query()]
) -> dict[str, Any]:
    """Train on a CSV sent as the raw body.

    Form uploads spill to a temporary file, so the body is read into memory
    instead. It is released once training ends and is never logged.
    """
    raw = bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "This file is over 8 MB. Upload your most recent orders.")
    try:
        history = await run_in_threadpool(parse_history, bytes(raw), setup)
    except HistoryError as exc:
        raise HTTPException(422, str(exc)) from exc
    return await run_in_threadpool(_open, setup, history, "upload", economics)


@router.delete("/workspace", status_code=204)
def delete_workspace(x_workspace_token: Annotated[str, Header()]) -> Response:
    store.delete(x_workspace_token)
    return Response(status_code=204)


@router.put("/rivals")
def set_rivals(body: RivalsRequest, workspace: ActiveWorkspace) -> dict[str, Any]:
    """Replace rival offers with public ones the merchant has seen."""
    if any((offer.pct > 0) == (offer.flat > 0) for offer in body.rivals):
        raise HTTPException(422, "Give each rival offer either a percentage or a rupee amount.")
    workspace.engine.rivals = tuple(
        RivalOffer(**offer.model_dump()) for offer in body.rivals
    )
    return describe_workspace(workspace)


@router.post("/quote")
def quote(body: QuoteRequest, workspace: ActiveWorkspace) -> dict[str, Any]:
    case = {feature.name: feature.default for feature in workspace.engine.setup.features}
    unknown = set(body.case) - set(case)
    if unknown:
        raise HTTPException(422, f"Unknown fields: {', '.join(sorted(unknown))}.")
    case.update(body.case)
    if not 1 <= case["order_value"] <= 1_000_000:
        raise HTTPException(422, "Enter an order value between ₹1 and ₹10,00,000.")
    return workspace.engine.quote(case)
