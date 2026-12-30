"""Price every choice in the calculator so the site can run without a server.

Writes one file per goal and business type to site/demo, plus an index.

Usage: python scripts/export_demo.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.discounts.api import describe_setup, describe_workspace
from app.discounts.engine import DiscountEngine
from app.discounts.goals import SETUPS, Setup
from app.discounts.history import prepare_history
from app.discounts.sample import sample_frame
from app.discounts.workspace import Workspace


def _short(value: object) -> object:
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, dict):
        return {key: _short(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_short(item) for item in value]
    return value


def export(setup: Setup) -> dict[str, object]:
    history = prepare_history(sample_frame(setup), setup)
    engine = DiscountEngine(setup).fit(history)
    quotes = {
        "|".join(f"{value:g}" for value in values): engine.quote(
            dict(zip(setup.feature_names, values, strict=True))
        )
        for values in product(*([value for value, _ in feature.choices] for feature in setup.features))
    }
    workspace = Workspace(engine, "sample", history.notes, history.quarantined, 0.0)
    return {"workspace": describe_workspace(workspace), "quotes": quotes}


def write(name: str, data: object) -> str:
    target = PROJECT_ROOT / "site" / "demo" / f"{name}.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(_short(data), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return f"Wrote {target.relative_to(PROJECT_ROOT)} ({target.stat().st_size // 1024} KB)"


def write_setup(setup_id: str) -> str:
    return write(setup_id, export(SETUPS[setup_id]))


def main() -> None:
    print(write("index", [describe_setup(setup) for setup in SETUPS.values()]))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for line in pool.map(write_setup, SETUPS):
            print(line)


if __name__ == "__main__":
    main()
