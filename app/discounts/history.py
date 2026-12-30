"""Turn a merchant's past-offer CSV into clean, anonymous training rows."""

from __future__ import annotations

import hashlib
import io
import secrets
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.discounts.goals import Goal, Offer, Setup, make_offer

MAX_ROWS = 50_000
MIN_ROWS = 300
MIN_ROWS_PER_OFFER = 40
ABUSE_REVERSALS = 3
MAX_LEVELS = 6
OPTIONAL_FLAGS = ("offer_was_random", "reversed")


class HistoryError(ValueError):
    """A problem the merchant can fix in their file."""


@dataclass
class History:
    rows: pd.DataFrame
    ladder: tuple[Offer, ...]
    randomised: bool
    notes: list[str] = field(default_factory=list)
    quarantined: int = 0


def _required(goal: Goal) -> tuple[str, ...]:
    # Without the payment column nobody can say what convinced a cash customer.
    paid = (goal.convinced_column,) if goal.part_payment else ()
    return ("order_value", "discount_pct", *paid, goal.outcome_column)


def template_csv(setup: Setup) -> str:
    """A header plus two example rows showing every column the engine reads."""
    goal = setup.goal
    columns = ["customer_ref", *setup.feature_names, "discount_pct"]
    if goal.part_payment:
        columns.append("payment_plan")
    columns += [goal.convinced_column, goal.outcome_column, *reversed(OPTIONAL_FLAGS)]
    base = {feature.name: f"{feature.default:g}" for feature in setup.features}
    first = {**base, "customer_ref": "cust-001", "discount_pct": "0", "payment_plan": "none",
             goal.convinced_column: "0", goal.outcome_column: "1", "reversed": "0", "offer_was_random": "1"}
    second = {**first, "customer_ref": "cust-002", "discount_pct": "10", "payment_plan": "full",
              goal.convinced_column: "1"}
    lines = [columns, *([row[column] for column in columns] for row in (first, second))]
    return "\n".join(",".join(line) for line in lines) + "\n"


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    text = frame[column].astype("string").str.strip().str.lower()
    text = text.replace({"true": "1", "yes": "1", "false": "0", "no": "0"})
    return pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _ladder(setup: Setup, mode: pd.Series, pct: pd.Series) -> tuple[Offer, ...]:
    """Use the levels this business really tested, or the preset ones if they are scattered."""
    preset = setup.ladder
    offers = [preset[0]]
    for kind in ("part", "full"):
        given = pct[mode == kind]
        counts = given.value_counts()
        tested = counts[counts >= MIN_ROWS_PER_OFFER].nlargest(MAX_LEVELS)
        if len(given) and tested.sum() >= 0.9 * len(given):
            offers += [make_offer(setup.goal, kind, float(level)) for level in sorted(tested.index)]
        elif len(given):
            offers += [offer for offer in preset if offer.mode == kind]
    return tuple(offers)


def _snap(ladder: tuple[Offer, ...], mode: pd.Series, pct: pd.Series) -> pd.Series:
    """Match every row to the closest rung of its payment plan."""
    result = pd.Series("none", index=pct.index)
    for kind in ("part", "full"):
        rungs = [offer for offer in ladder if offer.mode == kind]
        rows = mode == kind
        if rungs and rows.any():
            distance = np.abs(pct[rows].to_numpy()[:, None] - np.array([offer.pct for offer in rungs]))
            result[rows] = np.array([offer.id for offer in rungs])[distance.argmin(axis=1)]
    return result


def parse_history(raw: bytes, setup: Setup) -> History:
    """Validate and anonymise a CSV held in memory. Nothing is written to disk."""
    try:
        frame = pd.read_csv(io.BytesIO(raw), dtype="string", nrows=MAX_ROWS + 1)
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise HistoryError("This file could not be read. Save it as a UTF-8 CSV and try again.") from exc
    frame.columns = [str(column).strip().lower().replace(" ", "_") for column in frame.columns]
    if frame.columns.duplicated().any():
        raise HistoryError("Two columns have the same name. Rename one and try again.")
    if len(frame) > MAX_ROWS:
        raise HistoryError(f"Upload at most {MAX_ROWS:,} rows. Your most recent orders work best.")
    missing = [column for column in _required(setup.goal) if column not in frame.columns]
    if missing:
        raise HistoryError(f"Add these columns: {', '.join(missing)}.")
    return prepare_history(frame, setup)


def prepare_history(frame: pd.DataFrame, setup: Setup) -> History:
    goal = setup.goal
    notes: list[str] = []
    known = {*_required(goal), *OPTIONAL_FLAGS, *setup.feature_names, goal.convinced_column,
             "customer_ref", "payment_plan"}
    ignored = [column for column in frame.columns if column not in known]
    if ignored:
        notes.append(f"Columns the engine does not use were discarded: {len(ignored)}.")

    clean = pd.DataFrame(index=frame.index)
    clean["order_value"] = _numeric(frame, "order_value")
    clean["discount_pct"] = _numeric(frame, "discount_pct").round(1)
    clean["completed"] = _numeric(frame, goal.outcome_column)
    for feature in setup.features:
        if feature.name in clean:
            continue
        if feature.name in frame:
            given = _numeric(frame, feature.name)
            clean[feature.name] = given.fillna(given.median()).fillna(feature.default)
        else:
            clean[feature.name] = feature.default
            notes.append(f"No “{feature.name}” column, so suggestions cannot vary by it.")
    for column in OPTIONAL_FLAGS:
        if column in frame:
            clean[column] = _numeric(frame, column)
    clean["reversed"] = clean.get("reversed", pd.Series(0.0, index=clean.index)).fillna(0)
    if goal.convinced_column in frame:
        clean["convinced"] = _numeric(frame, goal.convinced_column)
    else:
        clean["convinced"] = clean["completed"]
        notes.append(f"No “{goal.convinced_column}” column, so every success with an offer counts as using it.")

    valid = (
        clean["order_value"].gt(0)
        & clean["discount_pct"].between(0, 90)
        & clean["completed"].isin([0, 1])
        & (clean["convinced"].isin([0, 1]) if goal.part_payment else True)
    )
    if (~valid).any():
        notes.append(f"{int((~valid).sum()):,} rows had a missing or impossible value and were skipped.")

    mode = pd.Series("full", index=frame.index)
    if goal.part_payment and "payment_plan" in frame:
        mode[frame["payment_plan"].str.strip().str.lower().eq("part").fillna(False)] = "part"
    mode[~valid | clean["discount_pct"].le(0)] = "none"
    ladder = _ladder(setup, mode, clean["discount_pct"])
    clean["offer"] = _snap(ladder, mode, clean["discount_pct"])
    # An order that was later returned or charged back did not succeed.
    clean["completed"] = clean["completed"].where(clean["reversed"].ne(1), 0)
    clean["spent"] = (
        clean["convinced"].fillna(clean["completed"]).eq(1)
        & clean["completed"].eq(1) & clean["offer"].ne("none")
    ).astype(int)
    if not goal.part_payment:
        # Here the customer is convinced when they order again, coupon or not.
        clean["convinced"] = clean["completed"]

    quarantined = pd.Series(False, index=clean.index)
    if "customer_ref" in frame:
        salt = secrets.token_bytes(16)
        customers = frame["customer_ref"].fillna("").map(
            lambda value: hashlib.sha256(salt + str(value).encode()).hexdigest() if value else ""
        )
        farmed = clean["reversed"].eq(1) & clean["offer"].ne("none") & customers.ne("")
        reversals = farmed.groupby(customers).transform("sum")
        quarantined = reversals.ge(ABUSE_REVERSALS) & customers.ne("")
        if quarantined.any():
            notes.append(
                f"{int(quarantined.sum()):,} rows from customers who repeatedly took an offer and "
                "reversed the order were kept out of training."
            )

    keep = valid & ~quarantined
    randomised = bool(
        "offer_was_random" in clean and clean.loc[keep, "offer_was_random"].eq(1).all()
    )
    columns = [*setup.feature_names, "offer", "discount_pct", "convinced", "completed", "spent"]
    rows = clean.loc[keep, columns].reset_index(drop=True)
    rows = rows.astype({"convinced": int, "completed": int})
    if len(rows) < MIN_ROWS:
        raise HistoryError(f"Only {len(rows):,} usable rows. The engine needs at least {MIN_ROWS}.")

    counts = rows["offer"].value_counts()
    if counts.get("none", 0) < MIN_ROWS_PER_OFFER:
        raise HistoryError(
            f"The file needs at least {MIN_ROWS_PER_OFFER} rows with no discount. Without them, "
            "nobody can tell who would have said yes anyway."
        )
    thin = [name for name, count in counts.items() if count < MIN_ROWS_PER_OFFER]
    if thin:
        rows = rows[~rows["offer"].isin(thin)].reset_index(drop=True)
        labels = ", ".join(offer.label for offer in ladder if offer.id in thin)
        ladder = tuple(offer for offer in ladder if offer.id not in thin)
        notes.append(f"Too few past orders to judge: {labels}.")
    if rows["offer"].nunique() < 2:
        raise HistoryError(f"No discount level has {MIN_ROWS_PER_OFFER} past orders yet.")
    return History(rows=rows, ladder=ladder, randomised=randomised, notes=notes, quarantined=int(quarantined.sum()))
