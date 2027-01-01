"""Backtest the discount engine against a known truth.

Synthetic shops are drawn from app/discounts/sample.py, whose `truth` function
holds each customer's real response to every offer. That lets us score any
policy by its TRUE expected profit, not by a model's own estimate:

    profit(d | x) = P(complete | x, d) * margin * value
                    - P(uses offer | x, d) * d * funded share * value
                    - (1 - P(complete | x, d)) * failure cost

Policies compared on 20,000 fresh customers per shop:
    no offer, flat 10%, today's random mix, the seller-only T-learner,
    the T-learner shrunk to a cross-shop prior, and the oracle (true best offer).

The prior used for a shop is trained only on OTHER industries
(leave-one-industry-out), on shops drawn with different seeds, so the test
measures transfer to an industry the prior has never seen. K for the shrinkage
is chosen on tuning seeds and reported on separate seeds.

Run:  python scripts/backtest_discounts.py  (writes data/backtest_discounts.json)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.discounts.engine import CONVINCED_AT, DiscountEngine  # noqa: E402
from app.discounts.goals import SETUPS  # noqa: E402
from app.discounts.history import prepare_history  # noqa: E402
from app.discounts.prior import DiscountPrior  # noqa: E402
from app.discounts.sample import (  # noqa: E402
    KEEPS_AFTER_FULL, KEEPS_AFTER_PART, NO_OFFER_SHARE, _cases, sample_frame, truth,
)

SIZES = (400, 1000, 3000, 8000)
TUNE_SEEDS = (11,)
TEST_SEEDS = (21, 22, 23)
K_GRID = (100.0, 300.0, 1000.0)
EVAL_CUSTOMERS = 10_000
PRIOR_ROWS = 6000


def true_curves(setup, cases, offers):
    """True chance of completing, using the offer, and being convinced, per offer."""
    n, m = len(cases), len(offers)
    completed, spent, convinced = (np.zeros((n, m)) for _ in range(3))
    for j, offer in enumerate(offers):
        plan = np.full(n, offer.mode)
        pct = np.full(n, float(offer.pct))
        pays, keeps = truth(setup, cases, plan, pct)
        pays = np.asarray(pays, dtype=float)
        if setup.goal.id == "prepaid":
            after = KEEPS_AFTER_PART if offer.mode == "part" else KEEPS_AFTER_FULL
            completed[:, j] = pays * after + (1 - pays) * np.asarray(keeps, dtype=float)
            spent[:, j] = pays * after * (offer.pct > 0)
        else:
            completed[:, j] = pays
            spent[:, j] = pays * (offer.pct > 0)
        convinced[:, j] = pays
    return completed, spent, convinced


def true_profit(setup, cases, offers, completed, spent):
    b = setup.business
    value = cases["order_value"].to_numpy(dtype=float)[:, None]
    share = np.array([o.pct for o in offers])[None, :] / 100
    return (completed * b.margin_pct / 100 * value - spent * share * b.funded_share * value
            - (1 - completed) * b.failure_cost)


def fit_engine(setup, rows, offers, prior=None, k=300.0):
    engine = DiscountEngine(setup, prior=prior, shrink_k=k)
    present = set(rows["offer"])
    engine.offers = [o for o in offers if o.id in present]
    engine.counts = rows["offer"].value_counts().to_dict()
    engine._fit_models(rows)
    engine.rows = rows
    return engine


class _Cached:
    """Prior predictions for the fixed evaluation customers, computed once per shop."""

    def __init__(self, prior):
        self.prior, self.memo = prior, {}

    def covers(self, setup):
        return self.prior.covers(setup)

    def chances(self, setup, rows, offers):
        key = (id(rows), len(rows), tuple(o.id for o in offers))
        if key not in self.memo:
            self.memo[key] = self.prior.chances(setup, rows, offers)
        return self.memo[key]


def score(setup, offers, profits_true, choice):
    return float(profits_true[np.arange(len(choice)), choice].mean())


def run():
    t0 = time.time()
    goals = {}
    for key, setup in SETUPS.items():
        goals.setdefault(setup.goal.id, []).append(key)

    # Leave-one-industry-out priors, from shops drawn with their own seeds.
    pooled = {key: prepare_history(sample_frame(SETUPS[key], rows=PRIOR_ROWS, seed=500 + i), SETUPS[key]).rows
              for i, key in enumerate(SETUPS)}
    priors = {}
    for key, setup in SETUPS.items():
        others = [(SETUPS[o], pooled[o]) for o in goals[setup.goal.id] if o != key]
        priors[key] = DiscountPrior.train(others)
    print(f"priors trained in {time.time() - t0:.0f}s", flush=True)

    records = []
    for key, setup in SETUPS.items():
        offers = list(setup.ladder)
        rng = np.random.default_rng(999)
        cases = _cases(setup, EVAL_CUSTOMERS, rng)
        tc, ts, tv = true_curves(setup, cases, offers)
        tp = true_profit(setup, cases, offers, tc, ts)
        oracle = tp.argmax(axis=1)
        v_none, v_oracle = tp[:, 0].mean(), tp.max(axis=1).mean()
        flat = int(np.argmin([abs(o.pct - 10) + (5 if o.mode == "part" else 0) if o.pct else 99 for o in offers]))
        share = [NO_OFFER_SHARE] + [(1 - NO_OFFER_SHARE) / (len(offers) - 1)] * (len(offers) - 1)
        v_random = float((tp * np.array(share)[None, :]).mean(axis=0).sum())
        cached = _Cached(priors[key])
        true_min = np.where((tv >= CONVINCED_AT).any(axis=1), (tv >= CONVINCED_AT).argmax(axis=1), -1)
        for n in SIZES:
            for seed in (*TUNE_SEEDS, *TEST_SEEDS):
                rows = prepare_history(sample_frame(setup, rows=n, seed=seed), setup).rows
                rec = {"setup": key, "goal": setup.goal.id, "rows": n, "seed": seed,
                       "tune": seed in TUNE_SEEDS, "none": v_none, "oracle": v_oracle,
                       "flat10": float(tp[:, flat].mean()), "random_today": v_random}
                variants = [("seller_only", None, 0.0)] + [(f"prior_k{int(k)}", cached, k) for k in K_GRID]
                variants.append(("prior_only", cached, 1e12))
                engine = fit_engine(setup, rows, offers)   # the seller's own T-learner, fitted once
                for name, prior, k in variants:
                    engine.prior, engine.shrink_k = prior, k
                    idx = [offers.index(o) for o in engine.offers]
                    profits, _, _, conv = engine._profits(cases)
                    choice = np.array(idx)[engine._choose(cases, profits)]
                    rec[name] = score(setup, offers, tp, choice)
                    # Minimum level that convinces: does the engine name the true level?
                    pred = np.full((len(cases), len(offers)), -1.0)
                    pred[:, idx] = conv
                    pmin = np.where((pred >= CONVINCED_AT).any(axis=1), (pred >= CONVINCED_AT).argmax(axis=1), -1)
                    rec[name + "_min_match"] = float((pmin == true_min).mean())
                records.append(rec)
            print(f"{key} n={n} done ({time.time() - t0:.0f}s)", flush=True)

    frame = pd.DataFrame(records)
    policies = ["seller_only", *[f"prior_k{int(k)}" for k in K_GRID], "prior_only"]
    for p in [*policies, "flat10", "random_today"]:
        frame[p + "_capture"] = (frame[p] - frame["none"]) / (frame["oracle"] - frame["none"]) * 100
    tune = frame[frame.tune]
    best_k = max(K_GRID, key=lambda k: tune[f"prior_k{int(k)}_capture"].mean())
    test = frame[~frame.tune]
    chosen = f"prior_k{int(best_k)}"
    summary = {
        "chosen_k": best_k,
        "by_rows": test.groupby("rows")[[f"{p}_capture" for p in ["seller_only", chosen, "prior_only", "flat10", "random_today"]]
                                       + ["seller_only_min_match", f"{chosen}_min_match"]].mean().round(1).to_dict("index"),
        "by_setup_3000": test[test.rows == 3000].groupby("setup")[[f"{p}_capture" for p in ["seller_only", chosen, "flat10", "random_today"]]].mean().round(1).to_dict("index"),
        "profit_per_100_at_1000": test[test.rows == 1000].groupby("setup")[["none", "flat10", "random_today", "seller_only", chosen, "oracle"]].mean().mul(100).round(0).to_dict("index"),
        "seconds": round(time.time() - t0),
    }
    out = ROOT / "data" / "backtest_discounts.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "records": records}, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    run()
