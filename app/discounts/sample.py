"""Synthetic histories for made-up brands. Not real merchant data.

``truth`` holds the assumed customer behaviour, so a check can compare what the
engine learned with what was put in. Two public or stated ideas shape it:

* Paying online: Meesho completed 77.7% of cash-on-delivery orders and 97.2%
  of prepaid orders in FY25.
* Coming back: the product hypothesis that price wins only when the customer
  knows what they want and the prices really differ.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.discounts.goals import PRICE_PARITY_PCT, Setup

NO_OFFER_SHARE = 0.2
KEEPS_AFTER_PART = 0.925
KEEPS_AFTER_FULL = 0.972


def _sigmoid(value: np.ndarray | pd.Series) -> np.ndarray:
    return np.asarray(1 / (1 + np.exp(-value)))


def truth(setup: Setup, cases: pd.DataFrame, plan: np.ndarray, pct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chance of being convinced, and chance of success when not convinced."""
    if setup.goal.id == "prepaid":
        loyal = np.minimum(cases["past_orders"], 5)
        refused = cases["refused_orders"]
        relative = np.log(cases["order_value"] / setup.business.typical_order)
        keeps = _sigmoid(1.35 + 0.33 * loyal - 0.75 * refused - 0.28 * (cases["city_tier"] - 1) - 0.2 * relative)
        start = np.select([plan == "part", plan == "full"], [-0.75, -1.45], -2.3)
        pays = _sigmoid(start + 0.16 * pct + 0.12 * loyal - 0.3 * refused - 0.25 * relative)
        return pays, keeps
    dearer = np.maximum(cases["price_gap_pct"] - PRICE_PARITY_PCT, 0)
    score = np.where(
        cases["knows_item"] == 1,
        0.75 - 0.085 * np.maximum(dearer - pct, 0),
        -0.45,
    ) + 0.008 * pct
    again = _sigmoid(
        score - 0.95 * cases["bad_last_order"] + 0.07 * np.minimum(cases["recent_orders"], 8)
        - 0.011 * np.minimum(cases["days_since_last"], 120)
    )
    return again, np.zeros(len(cases))


def _cases(setup: Setup, rows: int, rng: np.random.Generator) -> pd.DataFrame:
    typical = setup.business.typical_order
    cases = pd.DataFrame({
        "order_value": np.clip(rng.lognormal(np.log(typical), 0.55, rows), typical / 4, typical * 4).round()
    })
    if setup.goal.id == "prepaid":
        cases["past_orders"] = rng.choice([0, 1, 2, 4, 8], rows, p=[0.45, 0.2, 0.15, 0.12, 0.08])
        cases["refused_orders"] = rng.choice([0, 1, 2, 3], rows, p=[0.78, 0.13, 0.05, 0.04])
        cases["city_tier"] = rng.choice([1, 2, 3], rows, p=[0.3, 0.38, 0.32])
    else:
        cases["knows_item"] = rng.choice([1, 0], rows, p=[0.62, 0.38])
        cases["price_gap_pct"] = np.clip(rng.normal(6, 11, rows), -25, 40).round()
        cases["bad_last_order"] = (rng.random(rows) < 0.16).astype(int)
        cases["recent_orders"] = rng.poisson(2.4, rows)
        cases["days_since_last"] = np.clip(rng.exponential(35, rows), 1, 180).round()
    return cases


def sample_frame(setup: Setup, rows: int = 12_000, seed: int = 7) -> pd.DataFrame:
    """Orders where the brand picked each offer at random."""
    rng = np.random.default_rng(seed)
    offers = setup.ladder
    share = (1 - NO_OFFER_SHARE) / (len(offers) - 1)
    pick = rng.choice(len(offers), size=rows, p=[NO_OFFER_SHARE, *[share] * (len(offers) - 1)])
    plan = np.array([offer.mode for offer in offers])[pick]
    pct = np.array([offer.pct for offer in offers])[pick]
    cases = _cases(setup, rows, rng)
    convince, otherwise = truth(setup, cases, plan, pct)
    convinced = rng.random(rows) < convince

    frame = pd.DataFrame({"customer_ref": [f"demo-{i}" for i in range(rows)]}).join(cases)
    frame["discount_pct"] = pct
    if setup.goal.id == "prepaid":
        frame["payment_plan"] = plan
        kept = np.where(convinced, np.where(plan == "part", KEEPS_AFTER_PART, KEEPS_AFTER_FULL), otherwise)
        frame["paid_online"] = convinced.astype(int)
        frame["delivered_and_kept"] = (rng.random(rows) < kept).astype(int)
    else:
        frame["offer_used"] = (convinced & (pct > 0)).astype(int)
        frame["ordered_again"] = convinced.astype(int)
    frame["reversed"] = 0
    frame["offer_was_random"] = 1
    return frame.astype("string")
