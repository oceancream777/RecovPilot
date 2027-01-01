"""Train the cross-shop starting model from past-order CSVs and save it.

Each file is named train-<goal>-<business>.csv, such as train-retention-food.csv,
and has the same columns as an upload. Files go through the same checks and
anonymising as an upload. Run:  python scripts/train_prior.py [folder]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.discounts.goals import SETUPS  # noqa: E402
from app.discounts.history import parse_history  # noqa: E402
from app.discounts.prior import DiscountPrior  # noqa: E402

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "training"
histories = []
for path in sorted(folder.glob("train-*.csv")):
    key = path.stem.removeprefix("train-")
    if key not in SETUPS:
        print(f"skipped {path.name}: no setup called {key}")
        continue
    history = parse_history(path.read_bytes(), SETUPS[key])
    histories.append((SETUPS[key], history.rows))
    print(f"{path.name}: {len(history.rows):,} rows")
prior = DiscountPrior.train(histories)
print("saved", prior.save(), prior.describe())
