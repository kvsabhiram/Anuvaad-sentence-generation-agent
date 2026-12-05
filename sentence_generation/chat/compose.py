"""Turn the two seed CSVs into the WorkItems the chat generator writes around.

Each seed row IS the style anchor given to the model -- unlike the word
pipeline's input, neither CSV has a category/domain taxonomy to generate from.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkItem:
    seed_id: str          # "gc_7" / "off_42" -- dataset-prefixed, never collide
    dataset: str           # "general" | "offensive"
    seed_source: str
    seed_transliteration: str
    seed_target: str


_PREFIX = {"general": "gc", "offensive": "off"}


def _read_csv(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build(general_chat_csv: str, offensive_vocab_csv: str) -> list[WorkItem]:
    items: list[WorkItem] = []
    for dataset, path in (("general", general_chat_csv), ("offensive", offensive_vocab_csv)):
        prefix = _PREFIX[dataset]
        for i, row in enumerate(_read_csv(path), start=1):
            items.append(WorkItem(
                seed_id=f"{prefix}_{i}",
                dataset=dataset,
                seed_source=(row.get("source") or "").strip(),
                seed_transliteration=(row.get("transliteration") or "").strip(),
                seed_target=(row.get("target") or "").strip(),
            ))
    return items


def summarise(items: list[WorkItem]) -> dict:
    counts = {"general": 0, "offensive": 0}
    for item in items:
        counts[item.dataset] += 1
    return {"total_seeds": len(items), "by_dataset": counts}
