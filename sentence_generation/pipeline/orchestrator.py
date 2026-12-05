"""Drives the end-to-end pipeline: read input words -> generate -> validate ->
dedup -> judge -> accumulate accepted sentences -> backfill rounds -> export.

Designed to be safely interruptible and resumable at 15k+ word scale: state is
checkpointed to disk (pipeline/state.py), and only words still short of their
passing-sentence quota are re-processed on a re-run.

Every model call goes to Gemini on Vertex AI -- see config/config.yaml for which
model fills which role. Vertex batch prediction accepts only GCS or BigQuery
input, not inline requests, so calls are synchronous and throughput comes from
a thread pool instead.

A ROUND is spent on a word only once the pipeline gets a real answer about it:
the generator responded for it, and whatever survived validation was judged. A
failed API call (quota, network) does not spend a round. Under concurrency
those failures are routine, and counting them would mark perfectly usable words
`exhausted` for reasons that have nothing to do with the words.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml
from dotenv import load_dotenv

import agents.generator as generator
import agents.judge as judge
import embedding.model as embedding_model_mod
import embedding.similarity as similarity
import pipeline.batching as batching
import pipeline.retry as retry
import pipeline.validation as validation
import storage.excel as excel_storage
import storage.jsonl as jsonl_storage
from pipeline.state import PipelineState

logger = logging.getLogger("pipeline.orchestrator")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_CODE_BUG_ERRORS = (KeyError, TypeError, AttributeError, NameError, IndexError)


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(config: dict) -> None:
    log_cfg = config.get("logging", {})
    logs_dir = config["paths"]["logs_dir"]
    os.makedirs(logs_dir, exist_ok=True)
    level = getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO)
    handlers = [
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(logs_dir, log_cfg.get("file", "pipeline.log")), encoding="utf-8"),
    ]
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def _paths(config: dict) -> dict:
    return {
        "raw": os.path.join(config["paths"]["data_raw"], "generated.jsonl"),
        "processed": os.path.join(config["paths"]["data_processed"], "judged.jsonl"),
        "rejected": os.path.join(config["paths"]["data_rejected"], "rejected.jsonl"),
        "data_final": config["paths"]["data_final"],
        "logs_dir": config["paths"]["logs_dir"],
    }


def _renumber_sentence_ids(row_id: int, sentences: list[dict], state: PipelineState) -> None:
    base = state.next_sentence_suffix(row_id)
    for i, s in enumerate(sentences):
        s["sentence_id"] = f"{row_id}_{base + i}"


def _process_generation_results(
    batch: list[dict],
    gen_results: list[dict],
    state: PipelineState,
    paths: dict,
    embedding_model: str,
    similarity_threshold: float,
) -> list[dict]:
    """Structural validation + near-dup filtering for one generator-batch's
    already-fetched results. Returns a "chunk": the judge-ready record list
    for whichever of this batch's words still have surviving candidates
    (possibly empty)."""
    jsonl_storage.append_jsonl(paths["raw"], gen_results)

    success = [g for g in gen_results if isinstance(g, dict) and g.get("sentences")]
    failed = [g for g in gen_results if not (isinstance(g, dict) and g.get("sentences"))]
    if failed:
        jsonl_storage.append_jsonl(paths["rejected"], [{**f, "stage": "generation"} for f in failed])
    if len(gen_results) < len(batch):
        missing_ids = {r["row_id"] for r in batch} - {g.get("row_id") for g in gen_results}
        jsonl_storage.append_jsonl(paths["rejected"], [
            {"row_id": rid, "status": "FAILED", "stage": "generation", "reason": "no batch response for this word"}
            for rid in missing_ids
        ])

    per_word_candidates: dict[int, dict] = {}
    for g in success:
        row_id = g["row_id"]
        word = g.get("word", "")
        sentences = g.get("sentences", [])
        _renumber_sentence_ids(row_id, sentences, state)

        kept_sentences = []
        for s in sentences:
            ok, reason = validation.validate_generated_sentence(s, word)
            if ok:
                kept_sentences.append(s)
            else:
                jsonl_storage.append_jsonl(paths["rejected"], [{
                    "row_id": row_id,
                    "sentence_id": s.get("sentence_id"),
                    "sentence": s.get("sentence"),
                    "stage": "structural_validation",
                    "reason": reason,
                }])
        if kept_sentences:
            per_word_candidates[row_id] = {
                "domain": g.get("domain"),
                "category": g.get("category"),
                "word": word,
                "sentences": kept_sentences,
            }

    # Batch-embed each word's already-accepted history in one call (empty on round 1).
    history_texts: list[str] = []
    history_spans: dict[int, tuple[int, int]] = {}
    for row_id in per_word_candidates:
        existing = [a["sentence"] for a in state.accepted_sentences(row_id)]
        if existing:
            start = len(history_texts)
            history_texts.extend(existing)
            history_spans[row_id] = (start, start + len(existing))
    history_embeddings = (
        embedding_model_mod.embed_texts(history_texts, model=embedding_model) if history_texts else []
    )

    chunk = []
    for row_id, payload in per_word_candidates.items():
        span = history_spans.get(row_id)
        existing_embeddings = history_embeddings[span[0]: span[1]] if span else []
        kept, rejected = similarity.filter_near_duplicates(
            payload["sentences"], existing_embeddings, similarity_threshold, embedding_model
        )
        if rejected:
            jsonl_storage.append_jsonl(paths["rejected"], [{
                "row_id": row_id,
                "sentence_id": r.get("sentence_id"),
                "sentence": r.get("sentence"),
                "stage": "near_duplicate",
                "reason": r["reason"],
            } for r in rejected])
        if kept:
            chunk.append({
                "row_id": row_id,
                "domain": payload["domain"],
                "category": payload["category"],
                "word": payload["word"],
                "sentences": [{k: v for k, v in s.items() if k != "_embedding"} for s in kept],
            })

    return chunk


def _apply_judge_results(
    chunk: list[dict],
    judge_results: list[dict],
    state: PipelineState,
    paths: dict,
    config: dict,
) -> None:
    """Records the judge's verdicts for one chunk, recomputing each PASS/FAIL
    locally from the per-dimension scores."""
    thresholds = config["judge_thresholds"]
    generator_model = config["llm"]["generator"]["model"]
    judge_model = config["llm"]["judge"]["model"]
    jsonl_storage.append_jsonl(paths["processed"], judge_results)

    payload_by_row_id = {item["row_id"]: item for item in chunk}
    for jr in judge_results:
        row_id = jr.get("row_id")
        payload = payload_by_row_id.get(row_id)
        if payload is None:
            continue
        sentences_by_id = {s["sentence_id"]: s for s in payload["sentences"]}
        accepted_this_round = []
        results = jr.get("results")
        for res in results if isinstance(results, list) else []:
            if not isinstance(res, dict):
                continue
            sid = res.get("sentence_id")
            cand = sentences_by_id.get(sid)
            if cand is None:
                continue
            decision, overall_score, reason = validation.compute_decision(res, thresholds)
            if decision == "PASS":
                accepted_this_round.append({
                    "row_id": row_id,
                    "sentence_id": sid,
                    "domain": payload["domain"],
                    "category": payload["category"],
                    "word": payload["word"],
                    "sentence": cand["sentence"],
                    "context": cand.get("context", ""),
                    "overall_score": round(overall_score, 4),
                    # Stamped per sentence because the corpus mixes models: earlier
                    # sentences came from other providers and carry no stamp at all.
                    "generator_model": generator_model,
                    "judge_model": judge_model,
                })
            else:
                jsonl_storage.append_jsonl(paths["rejected"], [{
                    "row_id": row_id,
                    "sentence_id": sid,
                    "sentence": cand["sentence"],
                    "stage": "judge",
                    "reason": reason,
                }])
        if accepted_this_round:
            state.add_accepted(row_id, accepted_this_round)


def _map_chunks(chunks: list, call, config: dict, stage: str):
    """Run `call(chunk)` over every chunk on a thread pool, yielding
    (chunk, result) back on the calling thread as each one finishes -- so every
    state mutation and every embedding call stays single-threaded and needs no
    lock.

    A chunk whose call still raises after call_with_backoff's own retries is held
    back and re-run in a later pass rather than recorded as a failure: a quota
    429 or a dropped connection says nothing about the words. A chunk still
    failing after the last pass is yielded as (chunk, None), and its words are
    left untouched for the next round or run.

    A permanent error -- bad credentials, missing permission, unknown model -- or
    a bug in pipeline code stops the run at once, because every remaining chunk
    would fail identically.
    """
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
                        # A bug in our own code is deterministic. Treating it as a
                        # transient outage would quietly burn every retry pass on
                        # every chunk and end the run looking like a network problem.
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

    logger.error(
        "%s: %d chunk(s) / %d word(s) still failing after %d pass(es); left untouched",
        stage, len(pending), sum(len(c) for c in pending), passes,
    )
    for chunk in pending:
        yield chunk, None


def _judge_chunks(
    judge_chunks: list[list[dict]],
    config: dict,
    prompts_dir: str,
    state: PipelineState,
    paths: dict,
    stage: str,
    on_judged,
) -> None:
    """Judge chunks concurrently, applying each result as it arrives and calling
    `on_judged(chunk)` for every chunk that got a real verdict."""
    save_every = config["execution"]["save_every_chunks"]

    def call(chunk: list[dict]) -> list[dict]:
        return judge.judge_chunk(chunk, config, prompts_dir)

    done = 0
    for chunk, judge_results in _map_chunks(judge_chunks, call, config, stage):
        if judge_results is None:
            continue
        _apply_judge_results(chunk, judge_results, state, paths, config)
        on_judged(chunk)
        done += 1
        if done % save_every == 0:
            state.save()
            logger.info("%s: %d/%d chunk(s) done -- %s", stage, done, len(judge_chunks), state.summary())
    state.save()


def _run_round(
    pending: list[dict],
    config: dict,
    prompts_dir: str,
    state: PipelineState,
    paths: dict,
) -> set[int]:
    """Generate and judge one round for `pending` words. Returns the row_ids that
    got a real answer this round and so used up a round (see module docstring)."""
    embedding_model = config["llm"]["embedding"]["model"]
    similarity_threshold = config["pipeline"]["near_duplicate_similarity_threshold"]
    min_passing = config["pipeline"]["min_passing_sentences_per_word"]
    max_rounds = config["pipeline"]["max_generation_rounds"]
    save_every = config["execution"]["save_every_chunks"]

    answered: set[int] = set()

    def spend_round(row_id: int) -> None:
        state.record_round_attempt(row_id)
        state.finalize_status(row_id, min_passing, max_rounds)
        answered.add(row_id)

    word_batches = list(batching.make_batches(pending, config["pipeline"]["batch_size"]))
    logger.info("generation: %d word(s) in %d chunk(s) on %s",
                len(pending), len(word_batches), config["llm"]["generator"]["model"])

    def generate(batch: list[dict]) -> list[dict]:
        return generator.generate_chunk(batch, config, prompts_dir)

    judge_chunks: list[list[dict]] = []
    done = 0
    for batch, gen_results in _map_chunks(word_batches, generate, config, "generation"):
        if gen_results is None:
            continue
        chunk = _process_generation_results(batch, gen_results, state, paths, embedding_model, similarity_threshold)
        to_judge = {item["row_id"] for item in chunk}
        # The generator answered, and nothing it produced for these words survived
        # validation or dedup: the round's outcome is already known.
        for record in batch:
            if record["row_id"] not in to_judge:
                spend_round(record["row_id"])
        if chunk:
            judge_chunks.append(chunk)
        done += 1
        if done % save_every == 0:
            state.save()
            logger.info("generation: %d/%d chunk(s) done", done, len(word_batches))
    state.save()

    logger.info("judging: %d chunk(s) on %s", len(judge_chunks), config["llm"]["judge"]["model"])
    _judge_chunks(judge_chunks, config, prompts_dir, state, paths, "judging",
                  on_judged=lambda chunk: [spend_round(item["row_id"]) for item in chunk])
    return answered


def export_final(all_records: list[dict], state: PipelineState, paths: dict) -> None:
    final_records = []
    for r in all_records:
        entry = state.get_word(r["row_id"])
        if entry:
            final_records.extend(entry["accepted"])

    os.makedirs(paths["data_final"], exist_ok=True)
    jsonl_storage.write_jsonl(os.path.join(paths["data_final"], "final_sentences.jsonl"), final_records)
    excel_storage.write_final_excel(os.path.join(paths["data_final"], "final_sentences.xlsx"), final_records)
    logger.info("exported %d accepted sentences to %s", len(final_records), paths["data_final"])


def _load_run(config_path: str, input_file: str | None = None):
    load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))
    config = load_config(config_path)
    if input_file:
        # Overrides paths.input_file for this run only, so a pilot on a handful
        # of words needs no config edit (and no edit to remember to revert).
        config["paths"]["input_file"] = input_file
        # ...and runs in its own directory. State is keyed by row_id, so a
        # sample file's row 1 would otherwise collide with the real corpus's
        # row 1 in data/state.json and quietly generate for the wrong word.
        sandbox = os.path.join("data", "pilots", os.path.splitext(os.path.basename(input_file))[0])
        for key in ("data_raw", "data_processed", "data_rejected", "data_final", "state_file"):
            value = config["paths"][key]
            if value.startswith("data/"):
                config["paths"][key] = os.path.join(sandbox, value[len("data/"):])
    setup_logging(config)
    logger.info("loading input words from %s", config["paths"]["input_file"])
    all_records = excel_storage.read_words(config["paths"]["input_file"])
    logger.info("loaded %d words", len(all_records))
    state = PipelineState(config["paths"]["state_file"])
    for r in all_records:
        state.ensure_word(r)
    state.save()
    logger.info("Vertex AI project=%s location=%s generator=%s judge=%s",
                config["vertex"]["project"], config["vertex"]["location"],
                config["llm"]["generator"]["model"], config["llm"]["judge"]["model"])
    return config, all_records, state


def replay_from_raw(config_path: str = "config/config.yaml", input_file: str | None = None) -> None:
    """Reprocesses whatever generator output already exists in data/raw's raw
    log -- merging every word's candidate sentences across ALL prior generation
    attempts into one combined pool -- and judges them, WITHOUT generating
    anything new. Words still short of their quota afterwards stay pending for a
    normal run. Replay spends no rounds: nothing was generated.
    """
    config, all_records, state = _load_run(config_path, input_file)
    paths = _paths(config)
    prompts_dir = config["paths"]["prompts_dir"]
    check_config_invariants(config)
    judge.check_config(config, prompts_dir)
    embedding_model = config["llm"]["embedding"]["model"]
    similarity_threshold = config["pipeline"]["near_duplicate_similarity_threshold"]
    min_passing = config["pipeline"]["min_passing_sentences_per_word"]
    max_rounds = config["pipeline"]["max_generation_rounds"]
    batch_size = config["pipeline"]["batch_size"]

    merged_by_row_id: dict[int, dict] = {}
    for rec in jsonl_storage.iter_jsonl(paths["raw"]):
        if not isinstance(rec, dict) or "sentences" not in rec:
            continue
        row_id = rec["row_id"]
        entry = merged_by_row_id.setdefault(row_id, {
            "row_id": row_id,
            "domain": rec.get("domain"),
            "category": rec.get("category"),
            "word": rec.get("word"),
            "sentences": [],
        })
        entry["sentences"].extend(rec.get("sentences", []))
    logger.info("merged raw generation output for %d word(s) across all prior attempts", len(merged_by_row_id))

    pending_words = state.words_needing_round(all_records, min_passing)
    pending_row_ids = {r["row_id"] for r in pending_words}
    merged_records = [rec for row_id, rec in merged_by_row_id.items() if row_id in pending_row_ids]
    logger.info("%d of those still need (more) sentences; reprocessing them now", len(merged_records))

    try:
        if merged_records:
            judge_chunks: list[list[dict]] = []
            for batch in batching.make_batches(merged_records, batch_size):
                chunk = _process_generation_results(batch, batch, state, paths, embedding_model, similarity_threshold)
                if chunk:
                    judge_chunks.append(chunk)
            state.save()
            _judge_chunks(judge_chunks, config, prompts_dir, state, paths, "replay judging",
                          on_judged=lambda chunk: [state.finalize_status(item["row_id"], min_passing, max_rounds)
                                                   for item in chunk])
            for r in pending_words:
                state.finalize_status(r["row_id"], min_passing, max_rounds)
        else:
            logger.info("nothing to replay -- all words already satisfied")
    finally:
        state.save()

    export_final(all_records, state, paths)
    still_short = state.words_needing_round(all_records, min_passing)
    logger.info("replay complete: %s -- %d word(s) still need fresh generation in a normal run",
                state.summary(), len(still_short))


def check_config_invariants(config: dict) -> None:
    """Fail on the main thread, before any spend, for config that silently
    breaks a design rule the rest of the code assumes."""
    generator_model = config["llm"]["generator"]["model"]
    judge_model = config["llm"]["judge"]["model"]

    # No model may both write a sentence and judge it. A model grading its own
    # output is not an independent gate, and the judge is the only thing
    # standing between a weak sentence and the corpus. Refused rather than
    # warned: a warning scrolls past in a multi-hour run, and by the time anyone
    # reads it the corpus already holds sentences nothing independently checked.
    if generator_model == judge_model:
        raise ValueError(
            f"llm.generator.model and llm.judge.model are both {generator_model!r}; "
            "a model must never judge its own sentences"
        )

    # `dim in thresholds` skips any dimension with no threshold, so a typo'd or
    # deleted key removes that dimension from the gate without a word.
    missing = sorted(set(validation.DIMENSION_KEYS) - set(config["judge_thresholds"]))
    unknown = sorted(set(config["judge_thresholds"]) - set(validation.DIMENSION_KEYS))
    if missing or unknown:
        raise ValueError(
            f"judge_thresholds must name exactly the judged dimensions; "
            f"missing={missing} unknown={unknown}"
        )


def run(config_path: str = "config/config.yaml", input_file: str | None = None) -> None:
    config, all_records, state = _load_run(config_path, input_file)
    paths = _paths(config)
    prompts_dir = config["paths"]["prompts_dir"]
    check_config_invariants(config)
    generator.check_config(config, prompts_dir)
    judge.check_config(config, prompts_dir)
    min_passing = config["pipeline"]["min_passing_sentences_per_word"]
    word_rounds = config["pipeline"]["max_generation_rounds"]
    # A round lost to an outage spends no word's budget, so those words are still
    # owed rounds. The loop therefore runs past max_generation_rounds while it
    # keeps making progress, up to a hard cap; a round that changes nothing ends
    # the run. Each word's own budget is still max_generation_rounds.
    max_loops = word_rounds + config["execution"]["extra_rounds"]

    try:
        for round_num in range(1, max_loops + 1):
            pending = state.words_needing_round(all_records, min_passing)
            if not pending:
                logger.info("all words satisfied after round %d", round_num - 1)
                break
            logger.info("round %d/%d: %d word(s) need (more) sentences", round_num, max_loops, len(pending))
            before = _progress_snapshot(state, pending)
            answered = _run_round(pending, config, prompts_dir, state, paths)
            unanswered = len(pending) - len(answered)
            if unanswered:
                logger.warning(
                    "round %d: %d word(s) got no answer because their API calls kept failing; "
                    "they keep their remaining rounds", round_num, unanswered,
                )
            state.save()
            if _progress_snapshot(state, pending) == before:
                logger.warning("round %d changed nothing; stopping instead of repeating it", round_num)
                break
    finally:
        # Also runs when a permanent failure (e.g. an expired login mid-run)
        # stops everything, so finished, paid-for work is kept.
        state.save()

    export_final(all_records, state, paths)
    logger.info("pipeline complete: %s", state.summary())
    _report_unfinished(state, all_records, min_passing)


def _progress_snapshot(state: PipelineState, records: list[dict]) -> tuple:
    return tuple(
        (e["status"], e["rounds_attempted"], len(e["accepted"]))
        for e in (state.get_word(r["row_id"]) for r in records)
    )


def _report_unfinished(state: PipelineState, all_records: list[dict], min_passing: int) -> None:
    """Say why words are unfinished, because the two causes need different
    responses: an API that kept failing, versus rounds the run had no loops left
    to spend."""
    pending = [state.get_word(r["row_id"]) for r in state.words_needing_round(all_records, min_passing)]
    no_answer = sum(1 for e in pending if e["rounds_attempted"] == 0)
    owed = len(pending) - no_answer
    if no_answer:
        logger.warning(
            "%d word(s) never got a model answer because their API calls kept failing. "
            "Check the log for the underlying error, then re-run the same command.", no_answer,
        )
    if owed:
        logger.warning(
            "%d word(s) are still owed generation rounds: the run hit its loop cap "
            "(execution.extra_rounds). Re-run the same command to finish them.", owed,
        )
