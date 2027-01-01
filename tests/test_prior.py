"""The cross-shop starting model and how it meets a seller's own model."""

import numpy as np

from app.discounts.engine import DiscountEngine
from app.discounts.goals import SETUPS
from app.discounts.history import prepare_history
from app.discounts.prior import DiscountPrior, blend_weights
from app.discounts.sample import sample_frame


def _prior(keys, rows=1500):
    return DiscountPrior.train([(SETUPS[k], prepare_history(sample_frame(SETUPS[k], rows=rows, seed=3), SETUPS[k]).rows) for k in keys])


def test_weights_move_from_prior_to_seller_as_orders_arrive():
    offers = list(SETUPS["retention-food"].ladder)
    w = blend_weights({offers[0].id: 0, offers[1].id: 300, offers[2].id: 30000}, offers[:3], k=300)
    assert w[0] == 0 and abs(w[1] - 0.5) < 1e-9 and w[2] > 0.98


def test_more_discount_never_lowers_the_prior_chance():
    setup = SETUPS["prepaid-fashion"]
    prior = _prior(["prepaid-beauty", "prepaid-other"])
    rows = prepare_history(sample_frame(setup, rows=400, seed=9), setup).rows
    full = [o for o in setup.ladder if o.mode in ("none", "full")]
    chances = prior.chances(setup, rows, full)["convinced"]
    assert (np.diff(chances, axis=1) >= -1e-9).all()


def test_engine_uses_the_prior_only_for_its_own_goal():
    prior = _prior(["retention-beauty"])
    assert DiscountEngine(SETUPS["retention-food"], prior=prior).prior is prior
    assert DiscountEngine(SETUPS["prepaid-fashion"], prior=prior).prior is None
