"""Persistent run state so a 158k-sentence pipeline can be interrupted and
resumed without re-translating or re-judging work that already succeeded.

Keyed by sentence_id (e.g. "4_1"). Embeddings are deliberately NOT persisted --
they would balloon this file at 158k rows; the orchestrator recomputes the few
it needs per batch, which is cheap on a local GPU.

Statuses:
  pending      -- not yet translated
  translated   -- has a Telugu candidate, NOT yet rule-checked or judged
                  (_apply_rule_checks selects on this status precisely because
                  these rows are still unchecked)
  complete     -- judged, passed every threshold, accepted
  needs_review -- exhausted its attempts (Tier 1 then Tier 2) without passing

needs_review is terminal: a re-run skips those sentences rather than paying to
fail on them again. requeue_needs_review() is the deliberate exception, for when
the rule that rejected them is what changed.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

try:
    import fcntl
except ImportError:          # non-POSIX; this pipeline runs on Linux
    fcntl = None


class StateLockedError(RuntimeError):
    """Another live process already holds this language's state file."""


class PipelineState:
    def __init__(self, path: str, lock: bool = True):
        self.path = path
        self._lock_fd = None
        if lock:
            self._acquire_lock()
        self._data: dict[str, Any] = {"sentences": {}}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self._data = json.load(f)
        self._data.setdefault("sentences", {})

    # --- one process per state file -----------------------------------------
    #
    # Two runs of the same language do NOT interleave their progress. Each holds
    # the whole state in memory and save() rewrites the entire file, so the
    # second saver silently discards everything the first one did -- and both
    # paid for it. They also double the request rate against account-wide API
    # limits, which is how a 429 storm starts.
    #
    # This has now happened four times: 2x mai-IN, 4x mni-IN (a `[1]+ Done`
    # line read as a failed launch) and 2x ks-IN on 2026-11-03, where one
    # command was pasted with --judge and one without and both ran for sixteen
    # minutes against one file. Every time it looked completely normal in the
    # log, because nothing was wrong with either run individually.
    #
    # flock rather than a pid file on purpose: the kernel releases it when the
    # process dies, however it dies, so a killed or crashed run leaves nothing
    # stale behind to clean up or override. The lock file's contents are only
    # there to name the holder in the error message.
    def _acquire_lock(self) -> None:
        if fcntl is None:
            return
        lock_path = self.path + ".lock"
        os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
        fd = open(lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fd.seek(0)
            holder = fd.read().strip() or "an unknown process"
            fd.close()
            raise StateLockedError(
                f"{self.path} is already in use by {holder}.\n"
                f"Two processes on one state file overwrite each other's "
                f"progress -- whichever saves last wins and the other's "
                f"finished, paid-for work is lost. Stop that process first, or "
                f"run a different --language.\n"
                f"If you believe it is gone: ps -p <pid>"
            ) from None
        fd.seek(0)
        fd.truncate()
        fd.write(f"pid {os.getpid()}, started "
                 f"{time.strftime('%Y-%m-%d %H:%M:%S')}, "
                 f"cmd: {' '.join(sys.argv)}\n")
        fd.flush()
        self._lock_fd = fd

    def release_lock(self) -> None:
        """Drop the lock. The OS does this on exit too; this is for tests and
        for a long-lived process that is finished with one language.

        The lock FILE is deliberately left behind: unlinking it races with
        another process that has already opened it and would hand the lock to
        two owners at once."""
        if self._lock_fd is None:
            return
        try:
            if fcntl is not None:
                fcntl.flock(self._lock_fd.fileno(), fcntl.LOCK_UN)
        finally:
            self._lock_fd.close()
            self._lock_fd = None

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp_path = self.path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False)
        os.replace(tmp_path, self.path)

    def ensure_sentence(self, record: dict) -> dict:
        key = str(record["sentence_id"])
        if key not in self._data["sentences"]:
            self._data["sentences"][key] = {
                "sentence_id": record["sentence_id"],
                "row_id": record["row_id"],
                "domain": record["domain"],
                "category": record["category"],
                "word": record["word"],
                "english_sentence": record["english_sentence"],
                "status": "pending",
                "attempts": 0,
                "tier": None,
                "telugu_sentence": None,
                "telugu_romanized": None,
                # Recorded when the translation/judgement actually happens, not
                # read from config at export time -- otherwise changing a model
                # in config retroactively relabels sentences produced by the
                # old one, and the corpus claims a provenance that is false.
                "translation_provider": None,
                "translation_model": None,
                "judge_model": None,
                "scores": None,
                "semantic_similarity": None,
                "overall_score": None,
                "reason": "",
            }
        return self._data["sentences"][key]

    def get(self, sentence_id: str) -> dict | None:
        return self._data["sentences"].get(str(sentence_id))

    def sentences_needing_work(self, all_records: list[dict]) -> list[dict]:
        """Records not yet accepted and not yet given up on."""
        out = []
        for record in all_records:
            entry = self.ensure_sentence(record)
            if entry["status"] in ("pending", "translated"):
                out.append(record)
        return out

    def record_attempt(self, sentence_id: str, tier: int) -> None:
        entry = self._data["sentences"][str(sentence_id)]
        entry["attempts"] += 1
        entry["tier"] = tier

    def set_translation(
        self,
        sentence_id: str,
        telugu_sentence: str,
        tier: int,
        provider: str | None = None,
        model: str | None = None,
    ) -> None:
        entry = self._data["sentences"][str(sentence_id)]
        entry["telugu_sentence"] = telugu_sentence
        entry["tier"] = tier
        entry["translation_provider"] = provider
        entry["translation_model"] = model
        entry["status"] = "translated"

    def accept(
        self,
        sentence_id: str,
        scores: dict,
        # None when judging is disabled: there are no dimension scores to
        # average, and recording a number nothing measured would be worse than
        # recording nothing. See orchestrator._accept_unjudged.
        overall_score: float | None,
        semantic_similarity: float,
        telugu_romanized: str | None = None,
        judge_model: str | None = None,
        judge_provider: str | None = None,
    ) -> None:
        entry = self._data["sentences"][str(sentence_id)]
        entry["scores"] = scores
        entry["overall_score"] = overall_score
        entry["semantic_similarity"] = semantic_similarity
        entry["judge_model"] = judge_model
        entry["judge_provider"] = judge_provider
        # Romanization rides along with the judge response. It is a deliverable,
        # not a quality signal: a missing one is logged by the caller but never
        # blocks acceptance of an otherwise-good translation.
        entry["telugu_romanized"] = telugu_romanized
        entry["status"] = "complete"
        entry["reason"] = ""

    def record_judgement(
        self,
        sentence_id: str,
        scores: dict | None,
        overall_score: float | None,
        semantic_similarity: float | None,
        telugu_romanized: str | None,
        judge_model: str | None,
        judge_provider: str | None,
    ) -> None:
        """Keep what the judge produced for a sentence it did NOT pass.

        Two different things arrive in a judge response and only one of them is a
        verdict. The scores and the similarity are the audit trail for why this
        sentence was rejected -- without them the reason string is all that
        survives and nobody can re-examine the decision. The romanization is not
        a judgement at all; it is a deliverable that happens to ride along on the
        same call, and throwing it away because the translation scored 0.88
        means paying for it again later to ship the sentence.
        """
        entry = self._data["sentences"][str(sentence_id)]
        if scores is not None:
            entry["scores"] = scores
        if overall_score is not None:
            entry["overall_score"] = overall_score
        if semantic_similarity is not None:
            entry["semantic_similarity"] = semantic_similarity
        if telugu_romanized:
            entry["telugu_romanized"] = telugu_romanized
        if judge_model:
            entry["judge_model"] = judge_model
        if judge_provider:
            entry["judge_provider"] = judge_provider

    def mark_failed_attempt(self, sentence_id: str, reason: str, max_attempts: int) -> None:
        """Record why this attempt failed. The sentence goes back to pending for
        a Tier-2 escalation, or to needs_review once attempts are exhausted."""
        entry = self._data["sentences"][str(sentence_id)]
        entry["reason"] = reason
        if entry["attempts"] >= max_attempts:
            entry["status"] = "needs_review"
        else:
            entry["status"] = "pending"

    def requeue_needs_review(
        self,
        max_attempts: int,
        mode: str = "auto",
        judge_model: str | None = None,
    ) -> dict[str, int]:
        """Bring needs_review sentences back into the run after a rule changed.

        needs_review is deliberately terminal, so an ordinary re-run ignores
        these sentences forever. That is the right default -- without it a
        pipeline that cannot translate a sentence would pay to fail on it every
        time. But when the RULE that rejected them is what changed, they deserve
        another pass, and this is the only way to grant one.

        Two routes back, because the two failure kinds cost very different
        amounts to retry:

          judge      The stored translation is fine and was never judged -- it
                     was dropped at the near-duplicate stage, which runs first.
                     Re-entering as "translated" skips translation entirely and
                     spends only a judge call.
          translate  The translation itself was rejected (broke a local rule, or
                     failed the judge on merit). It needs a new one, so the
                     sentence re-enters as "pending" with attempts set one below
                     the cap, which routes it to Tier 2.

        `auto` picks per sentence from the recorded reason. Either route leaves
        attempts at the cap once the retry resolves, so a sentence that fails
        again returns to needs_review rather than looping.

        `judge_model` closes the one hole in the cheap route: a translation
        produced by the judge's own model must not be sent back to that judge,
        or the retry re-creates exactly the self-grading the config forbids.
        Those sentences are re-translated instead, whatever the reason says.
        Pass it whenever you know it; omitting it skips the check.
        """
        if mode not in ("auto", "judge", "translate"):
            raise ValueError(f"unknown requeue mode {mode!r}; expected auto, judge or translate")

        counts = {"judge": 0, "translate": 0,
                  "rerouted_no_translation": 0, "rerouted_self_judged": 0}
        for entry in self._data["sentences"].values():
            if entry["status"] != "needs_review":
                continue
            route = mode
            if route == "auto":
                route = "judge" if entry["reason"] == "near-duplicate translation" else "translate"
            if route == "judge":
                # Nothing to re-judge without a stored candidate; send it back
                # for a translation instead of silently dropping it.
                if not entry["telugu_sentence"]:
                    counts["rerouted_no_translation"] += 1
                    route = "translate"
                elif judge_model and entry["translation_model"] == judge_model:
                    # Re-judging this would put the judge in front of its own
                    # translation. Cheaper is not worth that.
                    counts["rerouted_self_judged"] += 1
                    route = "translate"
                else:
                    entry["status"] = "translated"
                    entry["reason"] = ""
                    counts["judge"] += 1
                    continue
            entry["status"] = "pending"
            entry["attempts"] = max(0, max_attempts - 1)
            entry["reason"] = ""
            counts["translate"] += 1
        return counts

    def accepted_translations_for_rows(self, row_ids: set[int]) -> dict[int, list[str]]:
        """Every accepted Telugu translation for each of `row_ids`, in one pass,
        for near-duplicate checking among a word's sibling sentences."""
        out: dict[int, list[str]] = {row_id: [] for row_id in row_ids}
        for e in self._data["sentences"].values():
            if e["row_id"] in out and e["status"] == "complete" and e["telugu_sentence"]:
                out[e["row_id"]].append(e["telugu_sentence"])
        return out

    def all_entries(self) -> list[dict]:
        return list(self._data["sentences"].values())

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in self._data["sentences"].values():
            counts[e["status"]] = counts.get(e["status"], 0) + 1
        return counts
