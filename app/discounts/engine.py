"""Causal T-learner that prices every rung of an offer ladder.

It extends the recovery engine's T-learner in two ways. Each discount level is
its own treatment arm, so response to 5% and 15% is learned and not assumed.
And a discount is charged only on orders that would actually use it, including
customers who would have paid anyway.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from econml.metalearners import TLearner
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.discounts.goals import PRICE_PARITY_PCT, RivalOffer, Setup
from app.discounts.history import History
from app.discounts.prior import SHRINK_K, DiscountPrior, blend_weights
from app.learner import _PaymentProbabilityModel

MIN_GAIN_INR = 2.0
REFUSAL_GUARD = 3
CONVINCED_AT = 0.5  # more likely than not
BOOTSTRAPS = 500
FOLDS = 3


def _rising(values: np.ndarray) -> np.ndarray:
    """Pool neighbours so a larger discount never predicts fewer orders."""
    blocks: list[list[float]] = []
    for value in values:
        blocks.append([float(value), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            value_b, size_b = blocks.pop()
            value_a, size_a = blocks.pop()
            size = size_a + size_b
            blocks.append([(value_a * size_a + value_b * size_b) / size, size])
    return np.concatenate([np.full(int(size), value) for value, size in blocks])


class DiscountEngine:
    def __init__(
        self,
        setup: Setup,
        *,
        margin_pct: float | None = None,
        failure_cost: float | None = None,
        funded_share: float | None = None,
        random_state: int = 42,
        prior: DiscountPrior | None = None,
        shrink_k: float = SHRINK_K,
    ) -> None:
        self.setup = setup
        # A starting model trained across many shops; see prior.py. None keeps the
        # original behaviour: this seller's file alone.
        self.prior = prior if prior is not None and prior.covers(setup) else None
        self.shrink_k = shrink_k
        self.prepaid = setup.goal.part_payment
        self.margin = (setup.business.margin_pct if margin_pct is None else margin_pct) / 100.0
        self.failure_cost = setup.business.failure_cost if failure_cost is None else failure_cost
        self.funded_share = setup.business.funded_share if funded_share is None else funded_share
        self.random_state = random_state
        self.rivals: tuple[RivalOffer, ...] = setup.business.rivals
        self.evidence: dict[str, Any] = {}

    # ---- learning -----------------------------------------------------

    def fit(self, history: History) -> DiscountEngine:
        rows = history.rows
        self.offers = [offer for offer in history.ladder if (rows["offer"] == offer.id).any()]
        self.counts = rows["offer"].value_counts().to_dict()
        self.evidence = self._prove(rows, history.randomised)
        self._fit_models(rows)
        self.rows = rows
        return self

    def _fit_models(self, rows: pd.DataFrame) -> None:
        features = rows[list(self.setup.feature_names)].to_numpy(dtype=float)
        ids = [offer.id for offer in self.offers]
        treatment = rows["offer"].map(ids.index).to_numpy(dtype=int)

        def learner(outcome: str) -> TLearner:
            model = TLearner(
                models=_PaymentProbabilityModel(max_depth=2, random_state=self.random_state),
                categories=list(range(len(ids))),
            )
            model.fit(rows[outcome].to_numpy(dtype=int), treatment, X=features)
            return model

        self._completed = learner("completed")
        # When winning the order is the goal, being convinced is the outcome.
        self._convinced = learner("convinced") if self.prepaid else self._completed
        self._spent = learner("spent")
        self._fit_counts = rows["offer"].value_counts().to_dict()

    def _predict(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Chance of success, of using the discount, and of being convinced, per rung."""
        features = rows[list(self.setup.feature_names)].to_numpy(dtype=float)

        def chances(learner: TLearner) -> np.ndarray:
            return np.column_stack([model.predict(features) for model in learner.models])

        completed, spent = chances(self._completed), chances(self._spent)
        convinced = chances(self._convinced) if self.prepaid else completed
        if self.prior is not None:
            # Empirical-Bayes shrinkage towards the cross-shop prior, level by level.
            w = blend_weights(self._fit_counts, self.offers, self.shrink_k)[None, :]
            base = self.prior.chances(self.setup, rows, self.offers)
            completed = w * completed + (1 - w) * base["completed"]
            spent = w * spent + (1 - w) * base["spent"]
            convinced = (w * convinced + (1 - w) * base["convinced"]) if self.prepaid else completed
        spent[:, 0] = 0.0
        for mode in ("part", "full"):
            index = [i for i, offer in enumerate(self.offers) if offer.mode == mode]
            for curve in (completed, spent, convinced) if index else ():
                for row in range(len(rows)):
                    # The no-offer arm anchors the curve and is never moved by it.
                    curve[row, index] = np.maximum(_rising(curve[row, index]), curve[row, 0])
        return completed, np.minimum(spent, np.minimum(completed, convinced)), convinced

    # ---- money --------------------------------------------------------

    def _profit(self, value: Any, completed: Any, spent: Any, discount_share: Any) -> Any:
        return (
            completed * self.margin * value
            - spent * discount_share * self.funded_share * value
            - (1 - completed) * self.failure_cost
        )

    def _profits(self, rows: pd.DataFrame) -> tuple[np.ndarray, ...]:
        completed, spent, convinced = self._predict(rows)
        value = rows["order_value"].to_numpy(dtype=float)[:, None]
        share = np.array([offer.pct for offer in self.offers])[None, :] / 100.0
        return self._profit(value, completed, spent, share), completed, spent, convinced

    def _choose(self, rows: pd.DataFrame, profits: np.ndarray) -> np.ndarray:
        """Best rung per row; an offer must beat doing nothing by a real margin."""
        choice = profits.argmax(axis=1)
        gain = profits[np.arange(len(rows)), choice] - profits[:, 0]
        choice[gain < MIN_GAIN_INR] = 0
        if "refused_orders" in rows:
            choice[rows["refused_orders"].to_numpy() >= REFUSAL_GUARD] = 0
        return choice

    # ---- proof --------------------------------------------------------

    def _prove(self, rows: pd.DataFrame, randomised: bool) -> dict[str, Any]:
        """Score the policy on orders each model never saw.

        Every fold is priced by models trained on the other folds, then corrected
        with what really happened (a doubly robust estimate).
        """
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=self.random_state)
        parts = [
            self._score_fold(rows.iloc[train], rows.iloc[test], randomised)
            for train, test in folds.split(rows, rows["offer"])
        ]
        policy, nothing, observed, offered, suggested = (
            np.concatenate(column) for column in zip(*parts, strict=True)
        )
        overlap_auc = 0.5
        if not randomised:
            overlap_auc = float(roc_auc_score(
                (rows["offer"] != "none").to_numpy(dtype=int),
                cross_val_predict(
                    self._assignment_model(), rows[list(self.setup.feature_names)],
                    (rows["offer"] != "none").to_numpy(dtype=int), cv=FOLDS, method="predict_proba",
                )[:, 1],
            ))

        rng = np.random.default_rng(self.random_state)

        def compare(against: np.ndarray) -> dict[str, float]:
            difference = policy - against
            means = [
                difference[rng.integers(0, len(difference), len(difference))].mean()
                for _ in range(BOOTSTRAPS)
            ]
            low, high = np.percentile(means, [2.5, 97.5])
            return {"gain": float(difference.mean() * 100), "low": float(low * 100), "high": float(high * 100)}

        versus_today = compare(observed)
        return {
            "tested_on": len(rows),
            "randomised": randomised,
            "overlap_auc": overlap_auc,
            "per_100_vs_today": versus_today,
            "per_100_vs_no_offer": compare(nothing),
            "offers_given_today_pct": float(offered.mean() * 100),
            "offers_suggested_pct": float(suggested.mean() * 100),
            "proven": bool(versus_today["low"] > 0 and randomised),
        }

    @staticmethod
    def _assignment_model() -> Any:
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))

    def _score_fold(
        self, train: pd.DataFrame, test: pd.DataFrame, randomised: bool
    ) -> tuple[np.ndarray, ...]:
        self._fit_models(train)
        ids = [offer.id for offer in self.offers]
        names = list(self.setup.feature_names)
        treatment = test["offer"].map(ids.index).to_numpy(dtype=int)
        if randomised:
            shares = train["offer"].value_counts(normalize=True).reindex(ids).to_numpy()
            propensity = np.tile(shares, (len(test), 1))
        else:
            labels = train["offer"].map(ids.index).to_numpy(dtype=int)
            propensity = self._assignment_model().fit(train[names], labels).predict_proba(test[names])
        propensity = np.clip(propensity, 0.02, 1.0)

        profits, *_ = self._profits(test)
        observed = self._profit(
            test["order_value"].to_numpy(dtype=float),
            test["completed"].to_numpy(dtype=float),
            test["spent"].to_numpy(dtype=float),
            np.array([self.offers[i].pct for i in treatment]) / 100.0,
        )
        index = np.arange(len(test))

        def value(choice: np.ndarray) -> np.ndarray:
            hit = (choice == treatment) / propensity[index, treatment]
            return profits[index, choice] + hit * (observed - profits[index, treatment])

        choice = self._choose(test, profits)
        nothing = np.zeros(len(test), dtype=int)
        return value(choice), value(nothing), observed, treatment != 0, choice != 0

    # ---- one customer -------------------------------------------------

    def _similar(self, case: Mapping[str, float]) -> pd.DataFrame:
        """Past orders like this one, widening the net until there are enough."""
        rows = self.rows
        near = rows["order_value"].between(case["order_value"] * 0.6, case["order_value"] * 1.6)
        if self.prepaid:
            same = rows["past_orders"].eq(0) == (case["past_orders"] == 0)
        else:
            same = rows["knows_item"].eq(case["knows_item"]) & (
                rows["price_gap_pct"].gt(PRICE_PARITY_PCT) == (case["price_gap_pct"] > PRICE_PARITY_PCT)
            )
        for mask in (near & same, near):
            if mask.sum() >= 50:
                return rows[mask]
        return rows

    def _history(self, case: Mapping[str, float], profits: np.ndarray) -> dict[str, Any]:
        similar = self._similar(case)
        mix = similar["offer"].value_counts(normalize=True)
        weights = np.array([mix.get(offer.id, 0.0) for offer in self.offers])
        top = self.offers[int(weights.argmax())]
        return {
            "orders": len(similar),
            "average_pct": float(similar["discount_pct"].mean()),
            "average_inr": float(similar["discount_pct"].mean() * case["order_value"] / 100),
            "most_common": top.label,
            "most_common_share": float(weights.max() * 100),
            "profit": float(weights @ profits),
        }

    def _rivals(self, value: float, completed: np.ndarray, spent: np.ndarray) -> list[dict[str, Any]]:
        """Each rival's best offer on this order, and what matching it would earn."""
        full = [i for i, offer in enumerate(self.offers) if offer.mode in {"none", "full"}]
        rungs = [self.offers[i].pct for i in full]
        best: dict[str, tuple[float, RivalOffer]] = {}
        for offer in self.rivals:
            amount = offer.amount_for(value)
            if amount > best.get(offer.rival, (0.0, offer))[0]:
                best[offer.rival] = (amount, offer)
        found = []
        for rival, (amount, offer) in best.items():
            pct = amount / value * 100
            chance = float(np.interp(pct, rungs, completed[full]))
            used = float(np.interp(pct, rungs, spent[full]))
            found.append({
                "rival": rival, "label": offer.label, "amount": amount, "pct": pct,
                "profit": float(self._profit(value, chance, used, pct / 100)),
                "beyond_tested": pct > max(rungs),
            })
        return sorted(found, key=lambda item: -item["amount"])

    def _reason(self, case: Mapping[str, float], choice: int, succeeds_anyway: float) -> str:
        if self.prepaid:
            if case["refused_orders"] >= REFUSAL_GUARD:
                return ("This shopper has refused three or more parcels. Ask for payment before "
                        "dispatch, with no discount.")
            if choice == 0 and succeeds_anyway >= 0.85:
                return "This shopper is likely to keep the parcel anyway. An offer would cost more than it saves."
            if choice == 0:
                return "No tested offer saves enough refused parcels here to cover its cost."
            if self.offers[choice].mode == "part":
                return ("A small payment now makes a refused parcel less likely. Here it earns more "
                        "than asking for full payment.")
            return "Paying in full makes a refused parcel less likely. This offer earns the most after its cost."
        if case["bad_last_order"]:
            tail = (" A discount alone will not win this customer back." if choice == 0
                    else " Then this offer pays for itself.")
            return f"Put the last order right first.{tail}"
        dearer = case["price_gap_pct"] > PRICE_PARITY_PCT
        if choice and case["knows_item"] and dearer:
            return "You cost more than the rival for the same item. This is the offer that earns the most."
        if choice:
            return "This offer brings back enough extra customers to earn more than it costs."
        if not case["knows_item"]:
            return "This customer has not decided what to buy. Better suggestions will help more than a discount."
        if not dearer:
            return "Your price already matches the rival. Delivery and support decide this one, so keep the discount."
        return "No tested discount brings back enough extra customers here to cover its cost."

    def _minimums(
        self, value: float, completed: np.ndarray, spent: np.ndarray, convinced: np.ndarray
    ) -> list[dict[str, Any]]:
        """Smallest discount that is more likely than not to work, per way of paying.

        Between two tested levels the answer is read off the line joining them
        and rounded up to half a percent. Below the smallest tested level there
        is nothing to join, so the smallest tested level is the answer.
        """
        nothing = self._profit(value, completed[0], 0.0, 0.0)
        found = []
        for mode in ("part", "full"):
            rungs = [i for i, offer in enumerate(self.offers) if offer.mode == mode]
            if not rungs:
                continue
            levels = [self.offers[i].pct for i in rungs]
            chances = convinced[rungs]
            result: dict[str, Any] = {
                "mode": mode, "pct": None, "best_chance": float(chances.max()), "largest_pct": levels[-1],
            }
            if convinced[0] >= CONVINCED_AT:
                result.update(pct=0.0, amount=0.0, chance=float(convinced[0]), gain=0.0, tested=True)
            elif chances.max() >= CONVINCED_AT:
                at = int((chances >= CONVINCED_AT).argmax())
                pct = float(levels[at])
                if at:
                    exact = np.interp(CONVINCED_AT, chances[at - 1:at + 1], levels[at - 1:at + 1])
                    pct = min(pct, float(np.ceil(exact * 2) / 2))
                done, used, chance = (
                    float(np.interp(pct, levels, curve[rungs])) for curve in (completed, spent, convinced)
                )
                result.update(
                    pct=pct, amount=value * pct / 100, chance=chance, tested=pct in levels,
                    gain=float(self._profit(value, done, used, pct / 100) - nothing),
                )
            found.append(result)
        return found

    def quote(self, case: Mapping[str, float]) -> dict[str, Any]:
        row = pd.DataFrame([{name: float(case[name]) for name in self.setup.feature_names}])
        profits, completed, spent, convinced = self._profits(row)
        choice = int(self._choose(row, profits)[0])
        profits, completed, spent, convinced = profits[0], completed[0], spent[0], convinced[0]
        value = float(case["order_value"])
        ladder = [
            {
                "id": offer.id, "label": offer.label, "mode": offer.mode, "pct": offer.pct,
                "completion": float(completed[i]),
                "convinced": float(convinced[i]),
                "discount_inr": value * offer.pct / 100,
                "profit": float(profits[i]), "gain": float(profits[i] - profits[0]),
                "past_orders": int(self.counts.get(offer.id, 0)),
            }
            for i, offer in enumerate(self.offers)
        ]
        return {
            "order_value": value,
            "suggested": self.offers[choice].id,
            "held_back": self.prepaid and case["refused_orders"] >= REFUSAL_GUARD,
            "minimums": self._minimums(value, completed, spent, convinced),
            "reason": self._reason(case, choice, float(completed[0])),
            "ladder": ladder,
            "history": self._history(case, profits),
            "rivals": self._rivals(value, completed, spent),
        }

    def segments(self) -> list[dict[str, Any]]:
        """Observed success with and without an offer, straight from the rows."""
        rows = self.rows
        if self.prepaid:
            risky = rows["refused_orders"].gt(0)
            groups = {
                "First order": rows["past_orders"].eq(0) & ~risky,
                "Has ordered before": rows["past_orders"].gt(0) & ~risky,
                "Has refused a parcel": risky,
            }
        else:
            knows = rows["knows_item"].eq(1)
            dearer = rows["price_gap_pct"].gt(PRICE_PARITY_PCT)
            bad = rows["bad_last_order"].eq(1)
            groups = {
                "Knows the item, you cost more": knows & dearer & ~bad,
                "Knows the item, same price or cheaper": knows & ~dearer & ~bad,
                "Still deciding what to buy": ~knows & ~bad,
                "Last order went wrong": bad,
            }
        result = []
        for label, mask in groups.items():
            group = rows[mask]
            without = group.loc[group["offer"].eq("none"), "completed"]
            offered = group.loc[group["offer"].ne("none"), "completed"]
            if len(without) >= 20 and len(offered) >= 20:
                result.append({
                    "label": label, "orders": len(group),
                    "without": float(without.mean() * 100), "with": float(offered.mean() * 100),
                })
        return result
