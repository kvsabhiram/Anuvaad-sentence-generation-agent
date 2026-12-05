"""Persistent run state so a 15k+ word pipeline can be safely interrupted and
resumed without re-processing already-completed words or losing accepted
sentences.

`rounds_attempted` counts only rounds that produced a real answer about the
word -- see record_round_attempt. It drives `exhausted`, so counting failed API
calls here would give up on usable words for reasons unrelated to the words.

Embeddings are deliberately NOT persisted here (they would make this file
huge at this scale). On resume, orchestrator.py re-embeds only the already
-accepted sentences of words that still need more rounds, which is cheap
compared to a full LLM regeneration pass.
"""

from __future__ import annotations

import json
import os
from typing import Any


class PipelineState:
    def __init__(self, path: str):
        self.path = path
        self._data: dict[str, Any] = {"words": {}}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self._data = json.load(f)

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp_path = self.path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.path)

    def ensure_word(self, record: dict) -> dict:
        key = str(record["row_id"])
        if key not in self._data["words"]:
            self._data["words"][key] = {
                "row_id": record["row_id"],
                "domain": record["domain"],
                "category": record["category"],
                "word": record["word"],
                "status": "pending",
                "rounds_attempted": 0,
                "accepted": [],
            }
        return self._data["words"][key]

    def get_word(self, row_id: int) -> dict | None:
        return self._data["words"].get(str(row_id))

    def words_needing_round(self, all_records: list[dict], min_passing: int) -> list[dict]:
        """Records that still need more generation rounds: not yet at their
        passing-sentence quota and haven't given up on this word yet."""
        pending = []
        for record in all_records:
            entry = self.ensure_word(record)
            if entry["status"] == "pending" and len(entry["accepted"]) < min_passing:
                pending.append(record)
        return pending

    def record_round_attempt(self, row_id: int) -> None:
        """Call only once the generator has answered for this word and whatever
        survived validation has been judged -- never for a round whose API calls
        failed."""
        self._data["words"][str(row_id)]["rounds_attempted"] += 1

    def add_accepted(self, row_id: int, sentence_records: list[dict]) -> None:
        self._data["words"][str(row_id)]["accepted"].extend(sentence_records)

    def accepted_sentences(self, row_id: int) -> list[dict]:
        entry = self.get_word(row_id)
        return entry["accepted"] if entry else []

    def next_sentence_suffix(self, row_id: int) -> int:
        """1-based suffix for the next sentence_id to mint for this word: one past
        the highest suffix it has accepted.

        NOT len(accepted) + 1. Accepted ids have gaps wherever the judge rejected a
        candidate mid-sequence, and counting from the length re-mints an id that is
        already taken -- which is how the existing corpus ended up with 70
        sentence_ids that each name two different sentences (e.g. word 147
        accepted "147_3" in round 1, then round 2 numbered from 2 and accepted its
        own "147_3").
        """
        entry = self.get_word(row_id)
        if not entry or not entry["accepted"]:
            return 1
        return max(int(a["sentence_id"].rsplit("_", 1)[1]) for a in entry["accepted"]) + 1

    def finalize_status(self, row_id: int, min_passing: int, max_rounds: int) -> None:
        entry = self._data["words"][str(row_id)]
        if len(entry["accepted"]) >= min_passing:
            entry["status"] = "complete"
        elif entry["rounds_attempted"] >= max_rounds:
            entry["status"] = "exhausted"
        # else stays "pending" for another round

    def all_entries(self) -> list[dict]:
        return list(self._data["words"].values())

    def reset_word_for_retry(self, row_id: int) -> None:
        """Gives an "exhausted" word a fresh set of attempts (e.g. after
        switching to a different/newly-funded generation provider). Keeps
        whatever sentences it already accepted -- only status and the round
        counter reset, so it's re-eligible for words_needing_round() without
        losing prior progress."""
        entry = self._data["words"][str(row_id)]
        entry["status"] = "pending"
        entry["rounds_attempted"] = 0

    def summary(self) -> dict:
        statuses: dict[str, int] = {}
        total_accepted = 0
        for entry in self._data["words"].values():
            statuses[entry["status"]] = statuses.get(entry["status"], 0) + 1
            total_accepted += len(entry["accepted"])
        return {"status_counts": statuses, "total_accepted_sentences": total_accepted}
