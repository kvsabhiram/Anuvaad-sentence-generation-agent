"""Orchestrator for the entity corpus: generate, verify, dedup, judge, export.

Separate from pipeline/orchestrator.py on purpose. That one is built around "a
word needs at least three passing sentences"; here every item is one entity (or
one combination) that needs exactly one sentence, the duplicate check works on
masked templates rather than per-word siblings, and the decisive validation is
deterministic rather than judged. Contorting the word pipeline to cover both
would have made the invariants harder to see in either.

What IS reused, unchanged: the Vertex client, the retry classifier, and the
failure taxonomy they encode.

Stage order is chosen so nothing costs money until it has earned the right to:

    generate (paid)
      -> verbatim check      free, and kills ~everything that is broken
      -> template dedup      free
      -> judge (paid)
      -> local QC decision   free
"""

from __future__ import annotations

import collections
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from entities import agent, validate
from entities.compose import WorkItem

logger = logging.getLogger("entities.run")

DIMENSION_KEYS = [
    "entity_integration",
    "grammar",
    "naturalness",
    "scenario_fit",
    "translatability",
    "training_usefulness",
]

# Raised by a worker thread means the code is wrong, not the API. Retrying would
# burn every pass on every chunk hiding the traceback that explains it.
_CODE_BUG_ERRORS = (KeyError, TypeError, AttributeError, NameError, IndexError)


# --------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------

class EntityState:
    """Resumable, keyed by item_id.

    Statuses: pending -> generated -> complete, or needs_review once an item has
    spent its attempts. needs_review is terminal so a re-run does not pay to
    fail on the same item forever.
    """

    def __init__(self, path: str):
        self.path = path
        self._data = {"items": {}}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self._data = json.load(f)
        self._data.setdefault("items", {})

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False)
        os.replace(tmp, self.path)

    def ensure(self, item: WorkItem) -> dict:
        entry = self._data["items"].get(item.item_id)
        if entry is None:
            entry = {
                "item_id": item.item_id, "category": item.category,
                "variant": item.variant, "scenario": item.scenario,
                "is_multi": item.is_multi,
                "entities": [{"category": e.category, "variant": e.variant,
                              "text": e.text, "policy": e.policy} for e in item.entities],
                "status": "pending", "attempts": 0,
                "english_sentence": None, "masked": None,
                "scores": None, "overall_score": None,
                "generator_model": None, "judge_model": None, "reason": "",
            }
            self._data["items"][item.item_id] = entry
        return entry

    def get(self, item_id: str) -> dict | None:
        return self._data["items"].get(item_id)

    def needing_work(self, items: list[WorkItem]) -> list[WorkItem]:
        return [i for i in items if self.ensure(i)["status"] in ("pending", "generated")]

    def record_attempt(self, item_id: str) -> None:
        self._data["items"][item_id]["attempts"] += 1

    def set_sentence(self, item_id: str, sentence: str, masked: str, model: str) -> None:
        entry = self._data["items"][item_id]
        entry["english_sentence"] = sentence
        entry["masked"] = masked
        entry["generator_model"] = model
        entry["status"] = "generated"

    def accept(self, item_id: str, scores: dict, overall: float, judge_model: str) -> None:
        entry = self._data["items"][item_id]
        entry["scores"] = scores
        entry["overall_score"] = overall
        entry["judge_model"] = judge_model
        entry["status"] = "complete"
        entry["reason"] = ""

    def fail(self, item_id: str, reason: str, max_attempts: int,
             scores: dict | None = None, overall: float | None = None,
             judge_model: str | None = None) -> None:
        entry = self._data["items"][item_id]
        entry["reason"] = reason
        # Keep the scores even on rejection: they are the only record of WHY,
        # and without them the reason string is all anyone can audit later.
        if scores is not None:
            entry["scores"] = scores
        if overall is not None:
            entry["overall_score"] = overall
        if judge_model:
            entry["judge_model"] = judge_model
        entry["status"] = "needs_review" if entry["attempts"] >= max_attempts else "pending"

    def repair(self, items: list[WorkItem]) -> dict[str, int]:
        """Re-open needs_review items and re-point them at their CURRENT pairing.

        needs_review is terminal so an ordinary re-run never pays to fail on the
        same item twice. This is the deliberate exception, and it exists for one
        specific situation: the composer changed, so the item itself is
        different now.

        That is why this rewrites `scenario` and `entities` rather than just
        clearing the status. The first run rejected 2,675 items that were mostly
        impossible as posed -- a pincode asked for inside a recipe, an order ID
        asked for inside an employee attendance record. Re-asking the same model
        the same impossible question would spend money to get the same answer.
        Accepted items are never touched.
        """
        by_id = {i.item_id: i for i in items}
        counts = {"reopened": 0, "repaired_scenario": 0, "repaired_entities": 0,
                  "unknown_item": 0}
        for entry in self._data["items"].values():
            if entry["status"] != "needs_review":
                continue
            item = by_id.get(entry["item_id"])
            if item is None:
                # The work list no longer contains this id (per_category or seed
                # changed). Leave it alone rather than guessing.
                counts["unknown_item"] += 1
                continue
            if entry["scenario"] != item.scenario:
                entry["scenario"] = item.scenario
                counts["repaired_scenario"] += 1
            fresh = [{"category": e.category, "variant": e.variant,
                      "text": e.text, "policy": e.policy} for e in item.entities]
            if entry["entities"] != fresh:
                entry["entities"] = fresh
                counts["repaired_entities"] += 1
            entry.update(status="pending", attempts=0, reason="",
                         english_sentence=None, masked=None,
                         scores=None, overall_score=None)
            counts["reopened"] += 1
        return counts

    def accepted_masked(self) -> collections.Counter:
        """How many accepted sentences share each masked template, per category."""
        counter = collections.Counter()
        for e in self._data["items"].values():
            if e["status"] == "complete" and e["masked"]:
                counter[(e["category"], e["masked"])] += 1
        return counter

    def all_entries(self) -> list[dict]:
        return list(self._data["items"].values())

    def status_counts(self) -> dict[str, int]:
        return dict(collections.Counter(e["status"] for e in self._data["items"].values()))


# --------------------------------------------------------------------------
# local QC
# --------------------------------------------------------------------------

def _as_score(value):
    """A usable score, or None. Same contract as the translation pipeline:
    NaN would pass every `< threshold` test, and a 0-100 scale would satisfy
    every threshold trivially, so both are refused rather than trusted."""
    import math
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def decide(evaluation: dict, thresholds: dict) -> tuple[str, float, str]:
    """PASS/FAIL recomputed locally. The judge's own `decision` is never read."""
    missing = [k for k in DIMENSION_KEYS if k not in evaluation]
    if missing:
        return "FAIL", 0.0, f"judge response missing dimension(s): {missing}"
    values = {k: _as_score(evaluation[k]) for k in DIMENSION_KEYS}
    unusable = [k for k, v in values.items() if v is None]
    if unusable:
        got = ", ".join(f"{k}={evaluation[k]!r}" for k in unusable)
        return "FAIL", 0.0, f"judge score(s) not a number in 0.0-1.0: {got}"
    overall = sum(values.values()) / len(values)
    failures = [f"{d} {values[d]:.2f} < {thresholds[d]:.2f}"
                for d in DIMENSION_KEYS if values[d] < thresholds[d]]
    return ("FAIL" if failures else "PASS"), overall, "; ".join(failures)


# --------------------------------------------------------------------------
# concurrency
# --------------------------------------------------------------------------

def _map_chunks(chunks, call, config, stage):
    """Run `call` over chunks on a thread pool, yielding (chunk, result) on the
    CALLING thread so all state mutation stays single-threaded.

    A chunk whose call never succeeds yields (chunk, None): its items keep their
    attempts, because an outage is not the item's fault.
    """
    exec_cfg = config["execution"]
    passes = exec_cfg["chunk_retry_passes"]
    pause = exec_cfg["retry_pass_pause_seconds"]
    pending = list(chunks)

    for attempt in range(1, passes + 1):
        if not pending:
            return
        failed = []
        with ThreadPoolExecutor(max_workers=exec_cfg["max_workers"]) as pool:
            futures = {pool.submit(call, chunk): chunk for chunk in pending}
            try:
                for future in as_completed(futures):
                    chunk = futures[future]
                    try:
                        yield chunk, future.result()
                    except _CODE_BUG_ERRORS as exc:
                        raise RuntimeError(
                            f"{stage}: bug in this code, not the API -- "
                            f"{type(exc).__name__}: {exc}"
                        ) from exc
                    except Exception as exc:  # noqa: BLE001
                        from pipeline.retry import is_permanent
                        if is_permanent(exc):
                            raise RuntimeError(
                                f"{stage}: permanent failure, stopping the run: {exc}"
                            ) from exc
                        failed.append(chunk)
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
        pending = failed
        if pending and attempt < passes:
            logger.warning("%s: %d chunk(s) failed, retry pass %d/%d in %ss",
                           stage, len(pending), attempt + 1, passes, pause)
            time.sleep(pause)

    for chunk in pending:
        logger.warning("%s: chunk of %d left unfinished; items keep their attempts",
                       stage, len(chunk))
        yield chunk, None


def _batches(seq, size):
    return [seq[i:i + size] for i in range(0, len(seq), size)]


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------

def _generate(items, config, state, prompts_dir, max_attempts):
    if not items:
        return
    cfg = config["entities"]
    model = cfg["generator"]["model"]
    chunks = _batches(items, cfg["generator"]["chunk_size"])
    logger.info("generation: %d item(s) in %d chunk(s) on %s", len(items), len(chunks), model)

    done = 0
    for chunk, sentences in _map_chunks(
            chunks, lambda c: agent.generate_chunk(c, config, prompts_dir), config, "generation"):
        if sentences is None:
            continue
        for item in chunk:
            state.record_attempt(item.item_id)
            sentence = sentences.get(item.item_id)
            if not sentence:
                state.fail(item.item_id, "generator produced no sentence", max_attempts)
                continue
            # The verbatim check is free and runs before anything is judged.
            verdict = validate.check_english(sentence, item.entities)
            if not verdict.ok:
                state.fail(item.item_id, f"verbatim: {verdict.reason}", max_attempts)
                continue
            state.set_sentence(item.item_id, sentence,
                               validate.mask(sentence, item.entities), model)
        done += 1
        if done % config["execution"]["save_every_chunks"] == 0:
            state.save()
            logger.info("generation: %d/%d chunk(s) done -- %s", done, len(chunks),
                        state.status_counts())
    state.save()


def _dedup(items, config, state, max_attempts):
    """Drop items whose masked template is already over its cap.

    Masked, because unmasked every sentence looks unique: "Please call me at
    +91 98765 43210" and "...at +91 77123 45678" differ in every embedding and
    every hash, so a corpus could contain 5,250 copies of one template wearing
    different numbers and teach the model that template and nothing else.

    A cap rather than a ban: a handful of items sharing a phrasing is normal
    English, and forbidding it outright would reject good sentences for being
    ordinary.
    """
    cap = config["entities"]["max_per_template"]
    counts = state.accepted_masked()
    kept, dropped = [], 0
    for item in items:
        entry = state.get(item.item_id)
        if entry["status"] != "generated" or not entry["masked"]:
            continue
        key = (item.category, entry["masked"])
        if counts[key] >= cap:
            state.fail(item.item_id,
                       f"template already used {counts[key]} time(s) in {item.category}",
                       max_attempts)
            dropped += 1
            continue
        counts[key] += 1
        kept.append(item)
    if dropped:
        logger.info("template dedup: dropped %d item(s) over the cap of %d", dropped, cap)
    return kept


def _judge(items, config, state, prompts_dir, max_attempts):
    if not items:
        return
    cfg = config["entities"]
    model = cfg["judge"]["model"]
    thresholds = config["entity_judge_thresholds"]
    chunks = _batches(items, cfg["judge"]["chunk_size"])
    logger.info("judging: %d item(s) in %d chunk(s) on %s", len(items), len(chunks), model)

    done = 0
    for chunk, evaluations in _map_chunks(
            chunks,
            lambda c: agent.judge_chunk(
                c, {i.item_id: state.get(i.item_id)["english_sentence"] for i in c},
                config, prompts_dir),
            config, "judging"):
        if evaluations is None:
            continue
        for item in chunk:
            evaluation = evaluations.get(item.item_id)
            if evaluation is None:
                state.fail(item.item_id, "judge returned no evaluation", max_attempts)
                continue
            decision, overall, reason = decide(evaluation, thresholds)
            if decision == "PASS":
                state.accept(item.item_id, evaluation, overall, model)
            else:
                state.fail(item.item_id, reason, max_attempts,
                           scores=evaluation, overall=overall, judge_model=model)
        done += 1
        if done % config["execution"]["save_every_chunks"] == 0:
            state.save()
            logger.info("judging: %d/%d chunk(s) done -- %s", done, len(chunks),
                        state.status_counts())
    state.save()


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------

def export(state: EntityState, out_dir: str) -> tuple[int, int]:
    """Write accepted sentences in the shape the translation pipeline reads.

    `entities` rides along on every row so the translation side can run the
    preservation check -- that is the whole reason these sentences exist.
    """
    os.makedirs(out_dir, exist_ok=True)
    accepted, unresolved = [], []
    for entry in state.all_entries():
        row = {
            "sentence_id": entry["item_id"],
            "row_id": entry["item_id"],
            "domain": "entities",
            "category": entry["category"],
            "word": entry["entities"][0]["text"] if entry["entities"] else "",
            "english_sentence": entry["english_sentence"],
            "entity_category": entry["category"],
            "entity_variant": entry["variant"],
            "scenario": entry["scenario"],
            "is_multi_entity": entry["is_multi"],
            "entities": entry["entities"],
            "generator_model": entry["generator_model"],
            "judge_model": entry["judge_model"],
            **{k: (entry.get("scores") or {}).get(k) for k in DIMENSION_KEYS},
            "overall_score": entry["overall_score"],
        }
        if entry["status"] == "complete":
            accepted.append(row)
        elif entry["english_sentence"]:
            unresolved.append({**row, "status": entry["status"], "reason": entry["reason"]})

    def write(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write(os.path.join(out_dir, "entity_sentences.jsonl"), accepted)
    write(os.path.join(out_dir, "entity_sentences.unresolved.jsonl"), unresolved)
    return len(accepted), len(unresolved)


# --------------------------------------------------------------------------
# entrypoint
# --------------------------------------------------------------------------

def run(config: dict, items: list[WorkItem], prompts_dir: str, state_path: str,
        out_dir: str, repair: bool = False) -> None:
    agent.check_config(config, prompts_dir)
    cfg = config["entities"]
    max_attempts = cfg["max_attempts_per_item"]
    max_rounds = max_attempts + config["execution"]["extra_rounds"]

    state = EntityState(state_path)
    if repair:
        counts = state.repair(items)
        state.save()
        logger.info(
            "repair: reopened %d needs_review item(s) -- %d got a new scenario, "
            "%d new entities%s",
            counts["reopened"], counts["repaired_scenario"], counts["repaired_entities"],
            f", {counts['unknown_item']} no longer in the work list"
            if counts["unknown_item"] else "",
        )
        if not counts["reopened"]:
            logger.info("nothing was in needs_review; continuing with the normal run")
    logger.info("Vertex AI project=%s location=%s",
                config["vertex"]["project"], config["vertex"]["location"])
    logger.info("generator=%s judge=%s", cfg["generator"]["model"], cfg["judge"]["model"])

    try:
        for round_no in range(1, max_rounds + 1):
            todo = state.needing_work(items)
            if not todo:
                break
            logger.info("round %d/%d: %d item(s) to process", round_no, max_rounds, len(todo))
            before = tuple((state.get(i.item_id)["status"], state.get(i.item_id)["attempts"])
                           for i in todo)

            for batch_no, batch in enumerate(_batches(todo, cfg["batch_size"]), start=1):
                pending = [i for i in batch if state.get(i.item_id)["status"] == "pending"]
                _generate(pending, config, state, prompts_dir, max_attempts)
                ready = _dedup(batch, config, state, max_attempts)
                state.save()
                _judge(ready, config, state, prompts_dir, max_attempts)
                logger.info("round %d: batch %d done -- %s", round_no, batch_no,
                            state.status_counts())

            after = tuple((state.get(i.item_id)["status"], state.get(i.item_id)["attempts"])
                          for i in todo)
            if after == before:
                logger.warning("round %d changed nothing; stopping instead of repeating it",
                               round_no)
                break
    finally:
        # Also runs when a permanent failure stops everything, so finished,
        # paid-for work is not discarded.
        state.save()

    accepted, unresolved = export(state, out_dir)
    logger.info("entity corpus complete: %s", state.status_counts())
    logger.info("exported %d accepted, %d unresolved to %s", accepted, unresolved, out_dir)
