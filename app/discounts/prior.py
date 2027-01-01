"""A starting model trained across many shops, so a new seller is never guessed from nothing.

The per-seller T-learner (engine.py) learns one model per discount level from that
seller's file alone. That is right once a seller has enough orders, but noisy at
the start. This module adds a prior: one classifier per goal and outcome, trained
on pooled histories from many shops in different industries.

Shape of the prior
    P(outcome | customer x, discount d, way of paying m, shop s)
is a gradient-boosted classifier with a monotonic constraint on the discount:
more discount can never lower the predicted chance. The shop enters through two
numbers that every seller already enters (typical order value and margin), so the
prior transfers to an industry it has not seen.

How it meets a seller's own model
For each discount level the engine blends, per customer,
    p = w * p_own + (1 - w) * p_prior,    w = n / (n + K)
where n is the number of the seller's past orders at that level. This is the
usual empirical-Bayes shrinkage: with few orders the prior carries the estimate,
and as orders arrive the seller's own evidence takes over. K is chosen by the
backtest in scripts/backtest_discounts.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from app.discounts.goals import Offer, Setup

PRIOR_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "discount_prior.joblib"
SHRINK_K = 1000.0  # orders at a level before the seller's own model gets half the weight
OUTCOMES = ("completed", "spent", "convinced")


def _design(setup: Setup, features: pd.DataFrame, mode: np.ndarray, pct: np.ndarray) -> np.ndarray:
    """Customer features, the offer as two monotone discount columns, and the shop."""
    base = features[list(setup.feature_names)].to_numpy(dtype=float)
    pct = np.asarray(pct, dtype=float)
    part = np.where(mode == "part", pct, 0.0)
    full = np.where(mode == "full", pct, 0.0)
    asked = np.where(mode == "part", 1.0, np.where(mode == "full", 2.0, 0.0))
    shop = np.tile(
        [np.log(setup.business.typical_order), setup.business.margin_pct], (len(features), 1)
    )
    return np.column_stack([base, part, full, asked, shop])


def _monotone(setup: Setup) -> list[int]:
    # +1 on both discount columns; the payment-plan code and the rest are free.
    return [0] * len(setup.feature_names) + [1, 1, 0, 0, 0]


@dataclass
class GoalPrior:
    goal: str
    models: dict[str, HistGradientBoostingClassifier] = field(default_factory=dict)
    shops: list[str] = field(default_factory=list)
    rows: int = 0


@dataclass
class DiscountPrior:
    goals: dict[str, GoalPrior] = field(default_factory=dict)

    # ---- training -------------------------------------------------------

    @classmethod
    def train(cls, histories: list[tuple[Setup, pd.DataFrame]], random_state: int = 7) -> DiscountPrior:
        """Train from (setup, clean history rows) pairs, as prepare_history returns them."""
        prior = cls()
        for goal in sorted({setup.goal.id for setup, _ in histories}):
            parts = [(s, rows) for s, rows in histories if s.goal.id == goal]
            design, targets = [], {name: [] for name in OUTCOMES}
            for setup, rows in parts:
                ladder = {offer.id: offer for offer in setup.ladder}
                mode = rows["offer"].map(lambda i: ladder[i].mode if i in ladder else "full").to_numpy()
                design.append(_design(setup, rows, mode, rows["discount_pct"].to_numpy()))
                for name in OUTCOMES:
                    targets[name].append(rows[name].to_numpy(dtype=int))
            x = np.vstack(design)
            entry = GoalPrior(goal=goal, shops=[s.id for s, _ in parts], rows=len(x))
            for name in OUTCOMES:
                y = np.concatenate(targets[name])
                model = HistGradientBoostingClassifier(
                    max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                    monotonic_cst=_monotone(parts[0][0]), random_state=random_state,
                )
                entry.models[name] = model.fit(x, y)
            prior.goals[goal] = entry
        return prior

    # ---- use --------------------------------------------------------------

    def covers(self, setup: Setup) -> bool:
        return setup.goal.id in self.goals

    def chances(self, setup: Setup, rows: pd.DataFrame, offers: list[Offer]) -> dict[str, np.ndarray]:
        """Prior chance of each outcome for every row at every offer level (rows x levels)."""
        entry = self.goals[setup.goal.id]
        out = {name: np.zeros((len(rows), len(offers))) for name in OUTCOMES}
        for j, offer in enumerate(offers):
            mode = np.full(len(rows), offer.mode)
            x = _design(setup, rows, mode, np.full(len(rows), offer.pct))
            for name in OUTCOMES:
                out[name][:, j] = entry.models[name].predict_proba(x)[:, 1]
        return out

    def describe(self) -> dict[str, Any]:
        return {goal: {"shops": g.shops, "rows": g.rows} for goal, g in self.goals.items()}

    # ---- storage ----------------------------------------------------------

    def save(self, path: Path = PRIOR_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path


def blend_weights(counts: dict[str, int], offers: list[Offer], k: float = SHRINK_K) -> np.ndarray:
    """w = n / (n + K) for each level: how far to trust the seller's own model."""
    n = np.array([counts.get(offer.id, 0) for offer in offers], dtype=float)
    return n / (n + k) if k > 0 else np.ones_like(n)


_loaded: DiscountPrior | None = None


def load_prior(path: Path = PRIOR_PATH) -> DiscountPrior | None:
    """The shipped prior, or None when it has not been trained yet."""
    global _loaded
    if _loaded is None and path.exists():
        candidate = joblib.load(path)
        if isinstance(candidate, DiscountPrior):
            _loaded = candidate
    return _loaded
