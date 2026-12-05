"""Persistent run state so the chat extension can be interrupted and resumed
without re-processing already-satisfied seeds or losing accepted sentences.

Mirrors pipeline/state.py's PipelineState almost field-for-field -- the same
"N accepted per unit, backfill rounds until the quota is hit or rounds run
out" model, just keyed by seed_id/dataset instead of row_id/word.
"""

from __future__ import annotations

import json
import os
from typing import Any

from chat.compose import WorkItem


class ChatState:
    def __init__(self, path: str):
        self.path = path
        self._data: dict[str, Any] = {"seeds": {}}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self._data = json.load(f)

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp_path = self.path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.path)

    def ensure_seed(self, item: WorkItem) -> dict:
        key = item.seed_id
        if key not in self._data["seeds"]:
            self._data["seeds"][key] = {
                "seed_id": item.seed_id,
                "dataset": item.dataset,
                "seed_source": item.seed_source,
                "seed_transliteration": item.seed_transliteration,
                "seed_target": item.seed_target,
                "status": "pending",
                "rounds_attempted": 0,
                "accepted": [],
            }
        return self._data["seeds"][key]

    def get_seed(self, seed_id: str) -> dict | None:
        return self._data["seeds"].get(seed_id)

    def seeds_needing_round(self, all_items: list[WorkItem], target_per_seed: int) -> list[WorkItem]:
        """Items that still need more generation rounds: not yet at their
        target quota and haven't given up on this seed yet."""
        pending = []
        for item in all_items:
            entry = self.ensure_seed(item)
            if entry["status"] == "pending" and len(entry["accepted"]) < target_per_seed:
                pending.append(item)
        return pending

    def record_round_attempt(self, seed_id: str) -> None:
        self._data["seeds"][seed_id]["rounds_attempted"] += 1

    def add_accepted(self, seed_id: str, records: list[dict]) -> None:
        self._data["seeds"][seed_id]["accepted"].extend(records)

    def accepted_sentences(self, seed_id: str) -> list[dict]:
        entry = self.get_seed(seed_id)
        return entry["accepted"] if entry else []

    def next_item_suffix(self, seed_id: str) -> int:
        """1-based suffix for the next item_id to mint for this seed: one past
        the highest suffix it has accepted (never len(accepted) + 1 -- see
        pipeline/state.py::next_sentence_suffix for why that undercounts once
        the judge has rejected anything mid-sequence)."""
        entry = self.get_seed(seed_id)
        if not entry or not entry["accepted"]:
            return 1
        return max(int(a["item_id"].rsplit("_", 1)[1]) for a in entry["accepted"]) + 1

    def finalize_status(self, seed_id: str, target_per_seed: int, max_rounds: int) -> None:
        entry = self._data["seeds"][seed_id]
        if len(entry["accepted"]) >= target_per_seed:
            entry["status"] = "complete"
        elif entry["rounds_attempted"] >= max_rounds:
            entry["status"] = "exhausted"
        # else stays "pending" for another round

    def all_entries(self) -> list[dict]:
        return list(self._data["seeds"].values())

    def reset_seed_for_retry(self, seed_id: str) -> None:
        entry = self._data["seeds"][seed_id]
        entry["status"] = "pending"
        entry["rounds_attempted"] = 0

    def summary(self) -> dict:
        statuses: dict[str, int] = {}
        total_accepted = 0
        for entry in self._data["seeds"].values():
            statuses[entry["status"]] = statuses.get(entry["status"], 0) + 1
            total_accepted += len(entry["accepted"])
        return {"status_counts": statuses, "total_accepted": total_accepted}
