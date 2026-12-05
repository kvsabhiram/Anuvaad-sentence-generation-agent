"""Drives the chat extension: read two seed CSVs -> generate -> structurally
validate -> dedup -> judge -> accumulate -> backfill -> export.

Mirrors pipeline/orchestrator.py's round/backfill design (a seed needs
`target_per_seed` accepted sentences, re-rounded up to `max_rounds` if short)
rather than entities/run.py's one-shot-per-item model, because "N per seed" is
exactly that quota semantics. What IS reused straight from entities/agent.py's
own precedent: agents/vertex_client.py and pipeline/retry.py, unchanged.

Two independent passes per round -- "general" and "offensive" -- each with
its own model/prompt pair (see config/chat.yaml), because mixing them into one
batch would mean a safety refusal on one dataset blocking the other's chunk.
"""

from __future__ import annotations

import glob
import logging
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

import chat.agent as agent
import chat.languages as languages
import chat.validate as validate
import embedding.model as embedding_model_mod
import embedding.similarity as similarity
import pipeline.retry as retry
import storage.jsonl as jsonl_storage
from chat.compose import WorkItem
from chat.state import ChatState

logger = logging.getLogger("chat.run")

_CODE_BUG_ERRORS = (KeyError, TypeError, AttributeError, NameError, IndexError)

GENERAL_DIMENSION_KEYS = [
    "source_naturalness", "meaning_accuracy", "transliteration_accuracy",
    "style_fit", "training_usefulness",
]
OFFENSIVE_DIMENSION_KEYS = [
    "source_naturalness", "meaning_accuracy", "transliteration_accuracy",
    "target_word_usage", "training_usefulness",
]
DIMENSION_KEYS = {"general": GENERAL_DIMENSION_KEYS, "offensive": OFFENSIVE_DIMENSION_KEYS}


# --------------------------------------------------------------------------
# local QC -- the judge's own `decision` is never trusted, same rule as
# pipeline/validation.py::compute_decision and entities/run.py::decide
# --------------------------------------------------------------------------

def _as_score(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def compute_decision(dataset: str, scores: dict, thresholds: dict) -> tuple[str, float, str]:
    keys = DIMENSION_KEYS[dataset]
    missing = [k for k in keys if k not in scores]
    if missing:
        return "FAIL", 0.0, f"judge response missing dimension(s): {missing}"
    values = {k: _as_score(scores[k]) for k in keys}
    unusable = [k for k, v in values.items() if v is None]
    if unusable:
        return "FAIL", 0.0, f"judge returned non-numeric score(s): {unusable}"
    overall_score = sum(values.values()) / len(values)
    failed = [f"{d} {values[d]:.2f} < {thresholds[d]:.2f}" for d in keys
              if d in thresholds and values[d] < thresholds[d]]
    if failed:
        return "FAIL", overall_score, "; ".join(failed)
    return "PASS", overall_score, ""


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _batches(seq: list, size: int) -> list[list]:
    return [seq[i:i + size] for i in range(0, len(seq), size)]


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(config: dict) -> None:
    log_cfg = config.get("logging", {})
    logs_dir = config["paths"]["logs_dir"]
    os.makedirs(logs_dir, exist_ok=True)
    level = getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(logs_dir, log_cfg.get("file", "chat.log")), encoding="utf-8"),
        ],
        force=True,
    )


def _paths(config: dict) -> dict:
    p = config["paths"]
    return {
        "raw": os.path.join(p["data_raw"], "generated.jsonl"),
        "processed": os.path.join(p["data_processed"], "judged.jsonl"),
        "rejected": os.path.join(p["data_rejected"], "rejected.jsonl"),
        "data_final": p["data_final"],
        "logs_dir": p["logs_dir"],
    }


def _map_chunks(chunks: list, call, config: dict, stage: str):
    """Same contract as pipeline/orchestrator.py's _map_chunks: a chunk whose
    call still fails after retrying is yielded as (chunk, None) rather than
    recorded as a failure, because an outage says nothing about the seeds in
    it. A permanent failure or a bug in this code stops the run at once."""
    exec_cfg = config["execution"]
    max_workers = exec_cfg["max_workers"]
    passes = exec_cfg["chunk_retry_passes"]
    pause = exec_cfg["retry_pass_pause_seconds"]

    pending = list(chunks)
    for pass_no in range(1, passes + 1):
        failed: list = []
        pool = ThreadPoolExecutor(max_workers=max_workers)
        try:
            futures = {pool.submit(call, chunk): chunk for chunk in pending}
            for future in as_completed(futures):
                chunk = futures[future]
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001 - classified below
                    if retry.is_permanent(exc):
                        raise RuntimeError(f"{stage}: permanent failure, stopping the run: {exc}") from exc
                    if isinstance(exc, _CODE_BUG_ERRORS):
                        raise RuntimeError(
                            f"{stage}: {type(exc).__name__} in pipeline code, stopping the run: {exc}"
                        ) from exc
                    failed.append(chunk)
                    logger.warning("%s: chunk of %d failed (pass %d/%d): %s",
                                   stage, len(chunk), pass_no, passes, exc)
                    continue
                yield chunk, result
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

        if not failed:
            return
        pending = failed
        if pass_no < passes:
            logger.warning("%s: retrying %d failed chunk(s) in %ds", stage, len(pending), pause)
            time.sleep(pause)

    logger.error("%s: %d chunk(s) still failing after %d pass(es); left untouched",
                 stage, len(pending), passes)
    for chunk in pending:
        yield chunk, None


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------

def _process_generation_results(dataset: str, batch: list[WorkItem], gen_results: dict,
                                 state: ChatState, paths: dict, config: dict) -> list[dict]:
    """Structural validation + near-dup filtering for one dataset-batch's
    already-fetched results. Returns judge-ready per-seed payloads."""
    jsonl_storage.append_jsonl(paths["raw"], [
        {"dataset": dataset, "seed_id": sid, "sentences": sentences}
        for sid, sentences in gen_results.items()
    ])

    embedding_model = config["chat"]["embedding"]["model"]
    threshold = config["chat"]["near_duplicate_similarity_threshold"]
    validator = validate.VALIDATORS[dataset]

    by_seed_id = {item.seed_id: item for item in batch}
    missing_ids = set(by_seed_id) - set(gen_results)
    if missing_ids:
        jsonl_storage.append_jsonl(paths["rejected"], [{
            "seed_id": sid, "dataset": dataset, "stage": "generation",
            "reason": "no usable response for this seed",
        } for sid in missing_ids])

    per_seed_candidates: dict[str, list[dict]] = {}
    for seed_id, sentences in gen_results.items():
        item = by_seed_id.get(seed_id)
        if item is None:
            continue
        suffix = state.next_item_suffix(seed_id)
        kept = []
        for cand in sentences:
            ok, reason = validator(cand, item.seed_source, item.seed_target)
            if not ok:
                jsonl_storage.append_jsonl(paths["rejected"], [{
                    "seed_id": seed_id, "dataset": dataset, "stage": "structural_validation",
                    "candidate": cand, "reason": reason,
                }])
                continue
            kept.append({**cand, "item_id": f"{seed_id}_{suffix + len(kept)}"})
        if kept:
            per_seed_candidates[seed_id] = kept

    # Batch-embed each seed's already-accepted history (on its `target` text,
    # English, so the English-only MiniLM model used elsewhere in this
    # pipeline works unchanged).
    history_texts: list[str] = []
    history_spans: dict[str, tuple[int, int]] = {}
    for seed_id in per_seed_candidates:
        existing = [a["target"] for a in state.accepted_sentences(seed_id)]
        if existing:
            start = len(history_texts)
            history_texts.extend(existing)
            history_spans[seed_id] = (start, start + len(existing))
    history_embeddings = (
        embedding_model_mod.embed_texts(history_texts, model=embedding_model) if history_texts else []
    )

    chunk: list[dict] = []
    for seed_id, candidates in per_seed_candidates.items():
        item = by_seed_id[seed_id]
        span = history_spans.get(seed_id)
        existing_embeddings = history_embeddings[span[0]:span[1]] if span else []
        kept, rejected = similarity.filter_near_duplicates(
            candidates, existing_embeddings, threshold, embedding_model, text_key="target")
        if rejected:
            jsonl_storage.append_jsonl(paths["rejected"], [{
                "seed_id": seed_id, "dataset": dataset, "stage": "near_duplicate",
                "candidate": r, "reason": r["reason"],
            } for r in rejected])
        if kept:
            chunk.append({
                "seed_id": seed_id,
                "dataset": dataset,
                "seed_source": item.seed_source,
                "seed_target": item.seed_target,
                "candidates": [{k: v for k, v in c.items() if k != "_embedding"} for c in kept],
            })
    return chunk


def _apply_judge_results(dataset: str, chunk: list[dict], judge_results: dict,
                         state: ChatState, paths: dict, config: dict,
                         language: languages.Language) -> None:
    """Records the judge's verdicts for one chunk, recomputing each PASS/FAIL
    locally from the per-dimension scores."""
    thresholds = config["chat_judge_thresholds"][dataset]
    gemini_model = config["chat"][dataset]["generator"]["model"]
    # Provenance says what actually ran, not just what config names -- same
    # principle the main corpus's export already follows (MANIFEST.md: "the
    # per-row translation_model/judge_model fields record what actually ran").
    # The Sarvam path's final source text is Sarvam's, not Gemini's; Gemini
    # only wrote the English paraphrase Sarvam translated.
    generator_model = (f"{gemini_model} (english paraphrase) + sarvam-translate:v1 (translate)"
                      if language.provider == "sarvam" else gemini_model)
    judge_model = config["chat"][dataset]["judge"]["model"]
    jsonl_storage.append_jsonl(paths["processed"], [
        {"seed_id": sid, "dataset": dataset, **evaluation} for sid, evaluation in judge_results.items()
    ])

    payload_by_seed = {item["seed_id"]: item for item in chunk}
    for seed_id, evaluation in judge_results.items():
        payload = payload_by_seed.get(seed_id)
        if payload is None:
            continue
        candidates_by_id = {c["item_id"]: c for c in payload["candidates"]}
        accepted_this_round = []
        results = evaluation.get("results")
        for res in results if isinstance(results, list) else []:
            if not isinstance(res, dict):
                continue
            item_id = res.get("item_id")
            cand = candidates_by_id.get(item_id)
            if cand is None:
                continue
            decision, overall_score, reason = compute_decision(dataset, res, thresholds)
            if decision == "PASS":
                # None means the generation path left no transliteration (the
                # Sarvam path -- see chat/agent.py) and the judge was asked to
                # supply one in the same response. Romanization is a
                # deliverable, never a gate: a judge that forgot it still gets
                # the sentence accepted, just logged.
                # .get(), not ["..."]: a candidate missing the key entirely
                # (not even null) must read the same as explicit None, which
                # is what validate.py already treats it as -- a strict index
                # here crashed sd-IN's whole process (KeyError) rather than
                # falling through to the judge-supplied transliteration below.
                transliteration = cand.get("transliteration")
                if transliteration is None:
                    transliteration = res.get("transliteration")
                    if not transliteration:
                        logger.warning("%s/%s: no transliteration from generation or judge",
                                       seed_id, item_id)
                        transliteration = ""
                accepted_this_round.append({
                    "seed_id": seed_id,
                    "item_id": item_id,
                    "dataset": dataset,
                    "source": cand["source"],
                    "transliteration": transliteration,
                    "target": cand["target"],
                    "overall_score": round(overall_score, 4),
                    "generator_model": generator_model,
                    "judge_model": judge_model,
                })
            else:
                jsonl_storage.append_jsonl(paths["rejected"], [{
                    "seed_id": seed_id, "item_id": item_id, "dataset": dataset,
                    "candidate": cand, "stage": "judge", "reason": reason,
                }])
        if accepted_this_round:
            state.add_accepted(seed_id, accepted_this_round)


def _accept_unjudged(dataset: str, chunk: list[dict], state: ChatState,
                     paths: dict, config: dict) -> None:
    """No judge call for this language -- judging is off on the Sarvam path
    (ks-IN, brx-IN; see chat/agent.py's module docstring and
    config/chat.yaml). Every candidate that survived generation + structural
    validation + dedup is accepted on that alone.

    Matches the main corpus's own precedent for these two languages exactly:
    `judge_model` reads 'NONE (judging disabled)' so these rows can never be
    mistaken for judged ones, `overall_score` is None, and -- since
    transliteration rode along in the judge's response, which no longer runs
    -- it is empty rather than invented. Romanization is a deliverable, not a
    gate, so its absence here is logged as a known gap, same as everywhere
    else in this project, never a rejection.
    """
    gemini_model = config["chat"][dataset]["generator"]["model"]
    generator_model = f"{gemini_model} (english paraphrase) + sarvam-translate:v1 (translate)"
    for payload in chunk:
        accepted = [{
            "seed_id": payload["seed_id"],
            "item_id": c["item_id"],
            "dataset": dataset,
            "source": c["source"],
            "transliteration": c.get("transliteration") or "",
            "target": c["target"],
            "overall_score": None,
            "generator_model": generator_model,
            "judge_model": "NONE (judging disabled)",
        } for c in payload["candidates"]]
        if accepted:
            state.add_accepted(payload["seed_id"], accepted)


def _run_round(pending: list[WorkItem], config: dict, prompts_dir: str,
               state: ChatState, paths: dict, language: languages.Language) -> set[str]:
    """Generate and judge one round for `pending` seeds, across both
    datasets. Returns the seed_ids that got a real answer this round."""
    target_per_seed = config["chat"]["target_per_seed"]
    max_rounds = config["chat"]["max_rounds"]
    save_every = config["execution"]["save_every_chunks"]

    answered: set[str] = set()

    def spend(seed_id: str) -> None:
        state.record_round_attempt(seed_id)
        state.finalize_status(seed_id, target_per_seed, max_rounds)
        answered.add(seed_id)

    for dataset in ("general", "offensive"):
        ds_pending = [i for i in pending if i.dataset == dataset]
        if not ds_pending:
            continue

        gen_chunk_size = config["chat"][dataset]["generator"]["chunk_size"]
        batches = _batches(ds_pending, gen_chunk_size)
        logger.info("%s generation: %d seed(s) in %d chunk(s) on %s",
                    dataset, len(ds_pending), len(batches), config["chat"][dataset]["generator"]["model"])

        def generate(batch, dataset=dataset):
            return agent.generate_chunk(batch, config, prompts_dir, dataset, language)

        judge_payloads: list[dict] = []
        done = 0
        for batch, gen_results in _map_chunks(batches, generate, config, f"{dataset} generation"):
            if gen_results is None:
                continue
            chunk = _process_generation_results(dataset, batch, gen_results, state, paths, config)
            to_judge = {c["seed_id"] for c in chunk}
            for item in batch:
                if item.seed_id not in to_judge:
                    spend(item.seed_id)
            judge_payloads.extend(chunk)
            done += 1
            if done % save_every == 0:
                state.save()
        state.save()

        if language.provider == "sarvam":
            # No judge call for this language -- every candidate that
            # survived generation + structural validation + dedup is
            # accepted on that alone. See _accept_unjudged's docstring.
            _accept_unjudged(dataset, judge_payloads, state, paths, config)
            for payload in judge_payloads:
                spend(payload["seed_id"])
            state.save()
            continue

        judge_chunk_size = config["chat"][dataset]["judge"]["chunk_size"]
        judge_batches = _batches(judge_payloads, judge_chunk_size)
        logger.info("%s judging: %d chunk(s) on %s", dataset, len(judge_batches),
                    config["chat"][dataset]["judge"]["model"])

        def do_judge(batch, dataset=dataset):
            return agent.judge_chunk(batch, config, prompts_dir, dataset, language)

        done = 0
        for batch, judge_results in _map_chunks(judge_batches, do_judge, config, f"{dataset} judging"):
            if judge_results is None:
                continue
            _apply_judge_results(dataset, batch, judge_results, state, paths, config, language)
            for payload in batch:
                spend(payload["seed_id"])
            done += 1
            if done % save_every == 0:
                state.save()
        state.save()

    return answered


def export(all_items: list[WorkItem], state: ChatState, paths: dict) -> None:
    names = {"general": "general_chat_sentences.jsonl", "offensive": "offensive_vocab_sentences.jsonl"}
    by_dataset: dict[str, list[dict]] = {"general": [], "offensive": []}
    unresolved: list[dict] = []

    for item in all_items:
        entry = state.get_seed(item.seed_id)
        if entry is None:
            continue
        by_dataset[item.dataset].extend(entry["accepted"])
        if entry["status"] in ("pending", "exhausted"):
            unresolved.append({
                "seed_id": entry["seed_id"], "dataset": entry["dataset"],
                "seed_source": entry["seed_source"], "seed_target": entry["seed_target"],
                "status": entry["status"], "accepted_count": len(entry["accepted"]),
            })

    os.makedirs(paths["data_final"], exist_ok=True)
    for dataset, records in by_dataset.items():
        out_path = os.path.join(paths["data_final"], names[dataset])
        jsonl_storage.write_jsonl(out_path, records)
        logger.info("exported %d accepted %s sentence(s) to %s", len(records), dataset, out_path)
    if unresolved:
        jsonl_storage.write_jsonl(os.path.join(paths["data_final"], "unresolved.jsonl"), unresolved)


def upload_to_gcs(paths: dict, language: languages.Language, bucket: str | None) -> None:
    """Best-effort upload of this language's exported .jsonl files to GCS
    after a completed run, via `gsutil` (already installed and authenticated
    for Vertex AI on this machine -- no new credential path). Never raises:
    the expensive, already-paid-for work is the local export, which is
    already complete and safe on disk regardless of whether this upload
    succeeds, so a bucket hiccup must not look like the run failed."""
    if not bucket:
        return
    files = sorted(glob.glob(os.path.join(paths["data_final"], "*.jsonl")))
    if not files:
        logger.warning("gcs upload skipped: no .jsonl files in %s", paths["data_final"])
        return
    dest = f"{bucket.rstrip('/')}/{language.code}/"
    try:
        subprocess.run(["gsutil", "-m", "cp", *files, dest],
                       check=True, capture_output=True, text=True, timeout=900)
        logger.info("uploaded %d file(s) from %s to %s", len(files), paths["data_final"], dest)
    except Exception as exc:  # noqa: BLE001 - upload failure must not look like the run failed
        detail = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else exc
        logger.warning("gcs upload to %s failed (local export at %s is unaffected): %s",
                       dest, paths["data_final"], detail)


# --------------------------------------------------------------------------
# entrypoint
# --------------------------------------------------------------------------

def check_config_invariants(config: dict) -> None:
    """Fail on the main thread, before any spend, for config that silently
    breaks a design rule the rest of the code assumes."""
    for dataset in ("general", "offensive"):
        keys = set(DIMENSION_KEYS[dataset])
        thresholds = set(config["chat_judge_thresholds"][dataset])
        missing = sorted(keys - thresholds)
        unknown = sorted(thresholds - keys)
        if missing or unknown:
            raise ValueError(
                f"chat_judge_thresholds.{dataset} must name exactly the judged "
                f"dimensions; missing={missing} unknown={unknown}"
            )
    # Per-dataset generator != judge model is checked in agent.check_config,
    # which also exercises the prompt/response-config path -- not duplicated here.


def _progress_snapshot(state: ChatState, items: list[WorkItem]) -> tuple:
    return tuple(
        (e["status"], e["rounds_attempted"], len(e["accepted"]))
        for e in (state.get_seed(i.seed_id) for i in items)
    )


def run(config_path: str, items: list[WorkItem], state_path: str, prompts_dir: str,
        language: languages.Language, repair: bool = False) -> None:
    config = load_config(config_path)
    # {lang} resolved once, here, so every downstream path/log-file read
    # already has the right language baked in -- same contract as
    # sentence_translation/pipeline/language.py::resolve_paths.
    config["paths"] = languages.resolve_paths(config["paths"], language.code)
    config["logging"]["file"] = languages.resolve_path(config["logging"].get("file", "chat.{lang}.log"),
                                                       language.code)
    setup_logging(config)
    check_config_invariants(config)
    agent.check_config(config, prompts_dir, language)

    paths = _paths(config)
    state = ChatState(state_path)
    for item in items:
        state.ensure_seed(item)
    if repair:
        reopened = 0
        for item in items:
            entry = state.get_seed(item.seed_id)
            if entry and entry["status"] == "exhausted":
                state.reset_seed_for_retry(item.seed_id)
                reopened += 1
        logger.info("repair: reopened %d exhausted seed(s)", reopened)
    state.save()

    logger.info("Vertex AI project=%s location=%s language=%s (%s, provider=%s)",
                config["vertex"]["project"], config["vertex"]["location"],
                language.code, language.name, language.provider)
    for dataset in ("general", "offensive"):
        logger.info("%s: generator=%s judge=%s", dataset,
                    config["chat"][dataset]["generator"]["model"],
                    config["chat"][dataset]["judge"]["model"])

    target_per_seed = config["chat"]["target_per_seed"]
    max_rounds = config["chat"]["max_rounds"]
    # A round lost to an outage spends no seed's budget, so those seeds are
    # still owed rounds -- the loop runs past max_rounds while it keeps making
    # progress, up to a hard cap. Each seed's own budget is still max_rounds.
    max_loops = max_rounds + config["execution"]["extra_rounds"]

    try:
        for round_num in range(1, max_loops + 1):
            pending = state.seeds_needing_round(items, target_per_seed)
            if not pending:
                logger.info("all seeds satisfied after round %d", round_num - 1)
                break
            logger.info("round %d/%d: %d seed(s) need (more) sentences", round_num, max_loops, len(pending))
            before = _progress_snapshot(state, pending)
            answered = _run_round(pending, config, prompts_dir, state, paths, language)
            unanswered = len(pending) - len(answered)
            if unanswered:
                logger.warning(
                    "round %d: %d seed(s) got no answer because their API calls kept failing; "
                    "they keep their remaining rounds", round_num, unanswered,
                )
            state.save()
            if _progress_snapshot(state, pending) == before:
                logger.warning("round %d changed nothing; stopping instead of repeating it", round_num)
                break
    finally:
        # Also runs when a permanent failure stops everything, so finished,
        # paid-for work is kept.
        state.save()

    export(items, state, paths)
    logger.info("chat generation complete: %s", state.summary())
    upload_to_gcs(paths, language, config["paths"].get("gcs_bucket"))
