# Changes on 31 Dec 2026

## A starting model across shops (app/discounts/prior.py)
- A gradient-boosted classifier per goal and outcome, trained on past orders from many shops, with a monotonic constraint so more discount never predicts fewer orders. The shop enters through its typical order value and margin.
- The engine blends it with the seller's own EconML T-learner, one discount level at a time: p = w * p_seller + (1 - w) * p_prior, where w = n / (n + 1000) and n is the seller's orders at that level.
- Trained from data/training/*.csv with `python scripts/train_prior.py` and saved to app/artifacts/discount_prior.joblib. Uploads and the sample use it automatically. Delete the file to go back to the seller-only model.

## Backtest (scripts/backtest_discounts.py)
- Synthetic shops with known true behaviour, 10,000 fresh customers each, scored by true expected profit against no offer, flat 10%, today's random mix, the seller-only model and the oracle.
- The starting model for each shop is trained only on other industries. K is chosen on tuning seeds and reported on separate seeds. Results go to data/backtest_discounts.json.

## Results tables on the page (site/)
- Your past, your present (pick what you give now), each competitor, and our suggestion, with the chance it works, expected profit and the gain over no offer.
- By customer type: the discount needed to pay 20% now and to pay in full, or the smallest discount that keeps a customer, plus the offer that is best for profit.

## Tests
- tests/test_prior.py adds three tests. All discount, cart and prior tests pass (55).
