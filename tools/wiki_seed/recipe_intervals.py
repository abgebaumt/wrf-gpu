"""The history intervals every fitted event-recipe row writes, per grid, and their 3.0.14 pin.

``python -m tools.wiki_seed.recipe_intervals --recipes DIR --write PIN`` records them (the pin
tests/data/recipe_history_intervals_3014.json was written from gpuwm 3.0.14's recipes, ae1e73b498);
``--check PIN`` compares a recipe folder with a pin and lists every row that differs.

WHAT BREAKAGE THIS PREVENTS: an opt-in product moving the default recipes. 3.0.15's new maps, priced into
`all`, made 13 of the 84 event recipes write their histories at a coarser interval than 3.0.14 (3bc82e590c);
with the new maps opt-in (the `experimental` products keyword) every row takes 3.0.14's intervals.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "gpuwm/gui/seed/recipes"
PIN = ROOT / "tests/data/recipe_history_intervals_3014.json"


def recipe_intervals(folder: Path = RECIPES) -> dict[str, list[int]]:
    """``{"<file>#<recipe>@<card GB>": [outer s, nests s]}`` for every fitted row of every recipe in ``folder``."""
    rows = {}
    for path in sorted(Path(folder).glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        for number, recipe in enumerate(document["recipes"]):
            for card in recipe["cards"]:
                if card.get("fits"):
                    output = card["output"]
                    rows[f"{path.name}#{number}@{card['card_gb']}"] = [
                        int(output["history_interval_s"]), int(output["nest_history_interval_s"])]
    return rows


def differences(rows: dict, pin: dict) -> list[str]:
    return [f"{key}: {pin.get(key)} pinned, {rows.get(key)} now"
            for key in sorted(set(rows) | set(pin)) if rows.get(key) != pin.get(key)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes", type=Path, default=RECIPES)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", type=Path)
    group.add_argument("--check", type=Path)
    args = parser.parse_args()
    rows = recipe_intervals(args.recipes)
    if args.write:
        args.write.write_text(json.dumps({"source": "gpuwm 3.0.14 (ae1e73b498) gpuwm/gui/seed/recipes",
                                          "rows": rows}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {len(rows)} rows")
        return
    pin = json.loads(args.check.read_text(encoding="utf-8"))["rows"]
    moved = differences(rows, pin)
    print(f"{len(rows) - len([m for m in moved if m.split(':')[0] in rows])} of {len(pin)} rows equal the pin")
    for line in moved:
        print(line)
    raise SystemExit(1 if moved else 0)


if __name__ == "__main__":
    main()
