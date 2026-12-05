"""CLI for the entity corpus -- the 42,000-sentence extension.

    python3 main_entities.py --preview            # free: show what would be built
    python3 main_entities.py --limit 40           # small paid pilot
    python3 main_entities.py                      # the full 42,000

--preview costs nothing and makes no network call. Run it first: it prints the
exact work items, so a bad scenario or a malformed entity is caught before any
money is spent.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from entities.compose import build, summarise  # noqa: E402
from entities.run import run  # noqa: E402


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(config: dict) -> None:
    logs_dir = config["paths"]["logs_dir"]
    os.makedirs(logs_dir, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, config["logging"]["level"], logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(logs_dir, config["logging"]["file"]),
                                encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def build_items(config: dict, limit: int | None):
    cfg = config["entities"]
    items = build(
        per_category=cfg["per_category"],
        multi_fraction=cfg["multi_fraction"],
        min_entities=cfg["min_entities_per_multi"],
        max_entities=cfg["max_entities_per_multi"],
        seed=cfg["seed"],
    )
    if limit:
        # Interleave the categories so a small pilot exercises all eight and
        # both shapes, instead of 40 consecutive phone numbers.
        by_cat = collections.defaultdict(list)
        for item in items:
            by_cat[item.category].append(item)
        picked, i = [], 0
        while len(picked) < limit and any(by_cat.values()):
            for cat in list(by_cat):
                pool = by_cat[cat]
                if not pool:
                    continue
                # Alternate between the single and multi ends of each category.
                picked.append(pool.pop(0) if i % 3 else pool.pop())
                if len(picked) >= limit:
                    break
            i += 1
        items = picked[:limit]
    return items


def preview(items) -> None:
    s = summarise(items)
    print(json.dumps(s, indent=2))
    multi = [i for i in items if i.is_multi]
    print("\n--- sample single-entity items ---")
    for item in [i for i in items if not i.is_multi][:6]:
        print(f"  {item.item_id}  [{item.variant}]  {item.primary.text!r}")
        print(f"      in {item.scenario}")
    print("\n--- sample multi-entity items ---")
    for item in multi[:4]:
        print(f"\n  {item.item_id}  {len(item.entities)} entities -- {item.scenario}")
        for e in item.entities:
            print(f"      {e.category:<15}{e.variant:<18}{e.policy:<8}{e.text}")
    print("\nNothing was sent to Vertex. Re-run without --preview to generate.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config/entities.yaml")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N items, spread across all "
                             "eight categories. Use for a pilot.")
    parser.add_argument("--repair", action="store_true",
                        help="Reopen items stuck in needs_review and re-point them at "
                             "their CURRENT scenario and entities. Use after changing "
                             "the composer -- re-asking the same impossible pairing "
                             "would only buy the same rejection again.")
    parser.add_argument("--preview", action="store_true",
                        help="Print what would be built and exit. No API calls, no cost.")
    args = parser.parse_args()

    config = load_config(args.config)
    items = build_items(config, args.limit)

    if args.preview:
        preview(items)
        return

    setup_logging(config)
    run(
        config=config,
        items=items,
        prompts_dir=config["paths"]["prompts_dir"],
        state_path=config["paths"]["state_file"],
        out_dir=config["paths"]["out_dir"],
        repair=args.repair,
    )


if __name__ == "__main__":
    main()
