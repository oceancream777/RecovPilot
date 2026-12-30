"""Two reusable goals, and the kinds of business that can use each one.

A goal decides what is learned: the ladder, the customer details and what
counts as success. A business type only supplies starting money figures, typical
order values and public rival offers, so a new kind of company needs data here
and no new code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

PART_UPFRONT_SHARE = 0.20
PRICE_PARITY_PCT = 2.0
Choices = tuple[tuple[float, str], ...]


@dataclass(frozen=True)
class Offer:
    """One rung of the ladder. ``mode`` is how the customer pays to earn it."""

    id: str
    label: str
    mode: str  # none | part | full
    pct: float


@dataclass(frozen=True)
class RivalOffer:
    """A public offer. ``pct`` or ``flat`` is set; both may be capped or gated."""

    rival: str
    label: str
    pct: float = 0.0
    flat: float = 0.0
    cap: float | None = None
    min_order: float = 0.0
    condition: str = ""
    source: str = ""
    seen_on: str = ""

    def amount_for(self, order_value: float) -> float:
        """Rupees off this order, or zero when the order does not qualify."""
        if order_value < self.min_order:
            return 0.0
        amount = self.flat or order_value * self.pct / 100.0
        if self.cap is not None:
            amount = min(amount, self.cap)
        return min(amount, order_value)


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    default: float
    choices: Choices


@dataclass(frozen=True)
class Goal:
    id: str
    label: str
    question: str
    outcome: str
    outcome_column: str
    convinced: str
    convinced_column: str
    unit: str
    failure_label: str
    features: tuple[Feature, ...]
    part_payment: bool


@dataclass(frozen=True)
class Business:
    id: str
    label: str
    demo_brand: str
    typical_order: float
    order_values: tuple[float, ...]
    margin_pct: float
    failure_cost: float
    percents: tuple[float, ...]
    rivals: tuple[RivalOffer, ...] = ()
    funded_share: float = 1.0


def make_offer(goal: Goal, mode: str, pct: float) -> Offer:
    if mode == "none" or pct <= 0:
        return Offer("none", "No offer", "none", 0)
    how = {"part": f", pay {PART_UPFRONT_SHARE:.0%} now", "full": ", pay in full"}
    return Offer(f"{mode}_{pct:g}", f"{pct:g}% off{how[mode] if goal.part_payment else ''}", mode, pct)


@dataclass(frozen=True)
class Setup:
    """One goal applied to one kind of business."""

    goal: Goal
    business: Business

    @property
    def id(self) -> str:
        return f"{self.goal.id}-{self.business.id}"

    @property
    def ladder(self) -> tuple[Offer, ...]:
        part = self.business.percents[:-1] if self.goal.part_payment else ()
        return (
            make_offer(self.goal, "none", 0),
            *(make_offer(self.goal, "part", pct) for pct in part),
            *(make_offer(self.goal, "full", pct) for pct in self.business.percents),
        )

    @property
    def features(self) -> tuple[Feature, ...]:
        business = self.business
        first, *rest = self.goal.features
        choices = tuple((value, f"₹{value:,.0f}") for value in business.order_values)
        return (replace(first, default=business.typical_order, choices=choices), *rest)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(feature.name for feature in self.goal.features)


RETENTION = Goal(
    id="retention",
    label="Keep customers coming back",
    question="This customer could go to a rival. What brings them back to you?",
    outcome="Ordered again",
    outcome_column="ordered_again",
    convinced="order again",
    convinced_column="offer_used",
    unit="customers",
    failure_label="Cost of losing a customer, ₹",
    features=(
        Feature("order_value", "Usual order value", 0, ()),
        Feature("knows_item", "What the customer wants", 1,
                ((1, "Knows the item"), (0, "Still deciding"))),
        Feature("price_gap_pct", "Your price against the closest rival", 20,
                ((-10, "10% cheaper"), (0, "About the same"), (10, "10% dearer"), (20, "20% dearer"))),
        Feature("bad_last_order", "Their last order", 0,
                ((0, "Went well"), (1, "Late, wrong or complained"))),
        Feature("recent_orders", "Orders in the last 90 days", 2,
                ((0, "None"), (2, "Two"), (6, "Six"))),
        Feature("days_since_last", "Days since last order", 30,
                ((7, "7"), (30, "30"), (90, "90"))),
    ),
    part_payment=False,
)

PREPAID = Goal(
    id="prepaid",
    label="Get paid online",
    question="A shopper chose cash on delivery. What gets them to pay online?",
    outcome="Delivered and kept",
    outcome_column="delivered_and_kept",
    convinced="pay online",
    convinced_column="paid_online",
    unit="cash orders",
    failure_label="Cost of a refused parcel, ₹",
    features=(
        Feature("order_value", "Order value", 0, ()),
        Feature("past_orders", "Past orders", 0,
                ((0, "First order"), (2, "2 orders"), (8, "8 or more"))),
        Feature("refused_orders", "Parcels refused before", 0,
                ((0, "None"), (1, "One"), (3, "Three or more"))),
        Feature("city_tier", "City", 2,
                ((1, "Metro"), (2, "Tier 2"), (3, "Tier 3 or smaller"))),
    ),
    part_payment=True,
)

_SEEN = "2026-12-30"
_SNITCH = "https://zoutons.com/snitch-coupons"
_BEWAKOOF = "https://zoutons.com/bewakoof-coupons"
_SWIGGY = "https://www.grabon.in/swiggy-coupons/"
_ZOMATO = "https://couponswala.com/store/zomato-offers"
_NYKAA = "https://www.grabon.in/nykaa-coupons/"
_PURPLLE = "https://couponpe.com/in/purplle-coupons"
_MCAFFEINE = "https://grabon.in/mcaffeine-coupons"
_BOAT = "https://zoutons.com/boat-coupons"
_FIREBOLTT = "https://grabon.in/fire-boltt-coupons"
_BEWAKOOF_BANK = RivalOffer(
    "Bewakoof", "10% off with HDFC cards", pct=10, cap=250, min_order=999,
    condition="HDFC cards", source=_BEWAKOOF, seen_on="2026-12-29",
)

RETENTION_BUSINESSES = (
    Business(
        id="food", label="Food delivery", demo_brand="Tiffinwala",
        typical_order=300, order_values=(180, 300, 450, 800),
        margin_pct=24, failure_cost=30, funded_share=0.5, percents=(10, 20, 30, 40),
        rivals=(
            RivalOffer("Swiggy", "50% off up to ₹100", pct=50, cap=100, min_order=159,
                       condition="Select restaurants, code SWIGGYIT", source=_SWIGGY, seen_on=_SEEN),
            RivalOffer("Swiggy", "30% off up to ₹75", pct=30, cap=75, min_order=179,
                       condition="Select restaurants, code TRYNEW", source=_SWIGGY, seen_on=_SEEN),
            RivalOffer("Swiggy", "₹175 off", flat=175, min_order=399,
                       condition="Select restaurants, code FLAT175", source=_SWIGGY, seen_on=_SEEN),
            RivalOffer("Zomato", "₹100 off with UPI", flat=100, min_order=249,
                       condition="UPI payment", source=_ZOMATO, seen_on=_SEEN),
            RivalOffer("Zomato", "30% off up to ₹75", pct=30, cap=75,
                       condition="Select users and restaurants", source=_ZOMATO, seen_on=_SEEN),
        ),
    ),
    Business(
        id="beauty", label="Beauty", demo_brand="Mogra & Co",
        typical_order=900, order_values=(400, 900, 1300, 2500),
        margin_pct=45, failure_cost=120, percents=(5, 10, 15, 20),
        rivals=(
            RivalOffer("Nykaa", "5% off a second order", pct=5, min_order=800,
                       condition="Second order only, code NYK2ND", source=_NYKAA, seen_on=_SEEN),
            RivalOffer("Nykaa", "₹120 off makeup", flat=120, min_order=1200,
                       condition="Makeup, code WINTERGLAM", source=_NYKAA, seen_on=_SEEN),
            RivalOffer("Purplle", "Extra 5% off", pct=5, min_order=899,
                       condition="During the current sale", source=_PURPLLE, seen_on=_SEEN),
        ),
    ),
    Business(
        id="fashion", label="Fashion", demo_brand="Threadline",
        typical_order=1500, order_values=(600, 1500, 2500, 4000),
        margin_pct=38, failure_cost=150, percents=(5, 10, 15, 20),
        rivals=(
            RivalOffer("Snitch", "₹150 off in the app", flat=150, min_order=1099,
                       condition="Select products, app only", source=_SNITCH, seen_on="2026-12-29"),
            RivalOffer("Snitch", "10% off", pct=10, min_order=1999,
                       condition="Select products, code FLAT10", source=_SNITCH, seen_on="2026-12-29"),
            _BEWAKOOF_BANK,
        ),
    ),
    Business(
        id="other", label="Any other", demo_brand="Sample Shop",
        typical_order=1000, order_values=(300, 1000, 2000, 5000),
        margin_pct=30, failure_cost=100, percents=(5, 10, 15, 20),
    ),
)

PREPAID_BUSINESSES = (
    Business(
        id="fashion", label="Fashion", demo_brand="Threadline",
        typical_order=1500, order_values=(600, 1000, 1500, 2500, 4000),
        margin_pct=35, failure_cost=200, percents=(5, 10, 15),
        rivals=(
            RivalOffer("Bewakoof", "10% off prepaid orders", pct=10,
                       condition="Select products, code PREP10", source=_BEWAKOOF, seen_on="2026-12-29"),
            _BEWAKOOF_BANK,
            RivalOffer("Snitch", "No ₹100 cash-on-delivery charge", flat=100,
                       condition="Any prepaid order", source=_SNITCH, seen_on="2026-12-29"),
        ),
    ),
    Business(
        id="beauty", label="Beauty", demo_brand="Mogra & Co",
        typical_order=700, order_values=(300, 500, 700, 1200, 2500),
        margin_pct=45, failure_cost=150, percents=(5, 10, 15),
        rivals=(
            RivalOffer("mCaffeine", "Extra 5% off prepaid orders", pct=5,
                       condition="Any prepaid order", source=_MCAFFEINE, seen_on=_SEEN),
            RivalOffer("Nykaa", "Extra 15% off prepaid, up to ₹300", pct=15, cap=300,
                       condition="First order only, code NEW15", source=_NYKAA, seen_on=_SEEN),
        ),
    ),
    Business(
        id="electronics", label="Gadgets", demo_brand="Voltkart",
        typical_order=1800, order_values=(800, 1300, 1800, 3000, 6000),
        margin_pct=25, failure_cost=250, percents=(5, 10, 15),
        rivals=(
            RivalOffer("boAt", "Extra 5% off prepaid orders", pct=5,
                       condition="Any prepaid order, code BOATHEAD", source=_BOAT, seen_on=_SEEN),
            RivalOffer("Fire-Boltt", "Extra 5% off prepaid orders", pct=5,
                       condition="Any prepaid order", source=_FIREBOLTT, seen_on=_SEEN),
        ),
    ),
    Business(
        id="other", label="Any other", demo_brand="Sample Shop",
        typical_order=1000, order_values=(300, 600, 1000, 2000, 5000),
        margin_pct=30, failure_cost=180, percents=(5, 10, 15),
    ),
)

SETUPS: dict[str, Setup] = {
    setup.id: setup
    for goal, businesses in ((RETENTION, RETENTION_BUSINESSES), (PREPAID, PREPAID_BUSINESSES))
    for setup in (Setup(goal, business) for business in businesses)
}
