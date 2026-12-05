"""Drives the end-to-end pipeline: read English sentences -> translate (Tier 1)
-> deterministic rule checks -> judge (Gemini) -> cross-lingual semantic check
-> final QC -> export.

Two design points carried over from the sentence-generation pipeline that
preceded this one, both of which exist because they were learned the hard way:

  1. Nothing an LLM says about its own output is trusted. The judge's
     `decision` is recorded but the accept/reject gate is recomputed locally in
     pipeline/validation.py, and it additionally requires a cross-lingual
     embedding similarity floor that the judge has no influence over.

  2. State is checkpointed after every phase so a multi-hour run survives being
     interrupted. Only sentences that are still pending/translated get
     reprocessed on a re-run.

Two pipelines, selected by --config: config/config_gemini.yaml (Gemini does
translation, transliteration and judging -- three distinct models, used for
every language Gemini reaches) and config/config_sarvam.yaml (Sarvam
translates, Gemini judges -- used only for the languages Gemini cannot reach
at all). See either file for which model fills which role.

Failure handling is tiered rather than looped, and the tiers must not share a
model (check_config_invariants enforces that). A sentence that fails QC is a
hard case for the Tier-1 model, so it escalates to a DIFFERENT, stronger model
(Tier 2) rather than being rerolled on the model that just failed it. Both tiers
see the same prompt and the same domain/category/word context; the model is what
changes.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml
from dotenv import load_dotenv

import agents.judge_translation_gemini as judge_agent
import agents.translator_gemini as gemini_translator
import agents.translator_sarvam as sarvam_translator
import embedding.similarity as similarity
import pipeline.batching as batching
import pipeline.language as language_registry
import pipeline.retry as retry
import pipeline.validation as validation
import storage.excel as excel_storage
import storage.jsonl as jsonl_storage
from pipeline.state import PipelineState

logger = logging.getLogger("pipeline.orchestrator")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
            logging.FileHandler(os.path.join(logs_dir, log_cfg.get("file", "pipeline.log")), encoding="utf-8"),
        ],
        force=True,
    )


def load_input_sentences(path: str) -> list[dict]:
    """Reads the English sentence corpus produced by the generation pipeline and
    normalizes it into this pipeline's record shape."""
    records = []
    for index, row in enumerate(jsonl_storage.iter_jsonl(path), start=1):
        # The vocabulary corpus calls it "sentence"; the entity corpus writes
        # "english_sentence". Accept both so one input file can hold either.
        sentence = (row.get("sentence") or row.get("english_sentence") or "").strip()
        if not sentence:
            continue
        # row_id groups a word's sibling sentences for the near-duplicate check.
        # Entity ids are strings ("urls_00042") and have no siblings, so they
        # get a synthetic unique id rather than being forced through int().
        raw_row_id = row.get("row_id")
        try:
            row_id = int(raw_row_id)
        except (TypeError, ValueError):
            row_id = -index
        record = {
            "sentence_id": str(row["sentence_id"]),
            "row_id": row_id,
            "domain": row.get("domain", ""),
            "category": row.get("category", ""),
            "word": row.get("word", ""),
            "english_sentence": sentence,
        }
        # Entity-corpus rows only. Carried through so _apply_rule_checks can
        # verify the planted strings survived translation.
        if row.get("entities"):
            record["entities"] = row["entities"]
        records.append(record)
    return records


def _require_unique_ids(records: list[dict]) -> None:
    """State is keyed by sentence_id. A repeated id merges two different English
    sentences into one entry: translations get paired with the wrong source,
    attempts are counted twice, and the correct pair is thrown away as a
    "near-duplicate" of itself. Refuse to process such a set rather than corrupt
    the corpus quietly.

    Checked on the records a run will actually process, so a --limit pilot over
    clean rows still runs even if duplicates exist further into the file."""
    seen: dict[str, int] = {}
    for record in records:
        seen[record["sentence_id"]] = seen.get(record["sentence_id"], 0) + 1
    repeated = sorted(sid for sid, n in seen.items() if n > 1)
    if repeated:
        raise ValueError(
            f"{len(repeated)} sentence_id(s) are used for more than one sentence, "
            f"e.g. {repeated[:8]}. Repair the ids in the input before translating them."
        )


# --- stage 1+2: translate, then rule-check locally ---------------------------

_CODE_BUG_ERRORS = (KeyError, TypeError, AttributeError, NameError, IndexError)


def _map_chunks(chunks: list[list[dict]], call, config: dict, stage: str):
    """Run `call(chunk)` over every chunk on a thread pool, yielding
    (chunk, result) back on the calling thread as each one finishes -- so every
    state mutation stays single-threaded and needs no lock.

    A chunk whose call still raises after call_with_backoff's own retries is held
    back and re-run in a later pass rather than recorded as a failure. Under
    concurrency a quota 429 or a dropped connection is routine, and it says
    nothing about translation quality: counting it against the sentence would
    push a perfectly good sentence to Tier 2, or out of the corpus entirely. A
    chunk still failing after the last pass is yielded as (chunk, None), and its
    sentences are left untouched for the next run to pick up.

    A permanent error -- bad credentials, missing permission, unknown model --
    stops the run at once, because every remaining chunk would fail identically.
    """
    exec_cfg = config["execution"]
    max_workers = exec_cfg["max_workers"]
    passes = exec_cfg["chunk_retry_passes"]
    pause = exec_cfg["retry_pass_pause_seconds"]

    pending = list(chunks)
    for pass_no in range(1, passes + 1):
        failed: list[list[dict]] = []
        pool = ThreadPoolExecutor(max_workers=max_workers)
        try:
            futures = {pool.submit(call, chunk): chunk for chunk in pending}
            for future in as_completed(futures):
                chunk = futures[future]
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001 - classified below
                    if retry.is_permanent(exc):
                        # Wake every worker parked in a throttle or backoff
                        # sleep first. shutdown(wait=True) cannot cancel a
                        # started future, so without this the abort waits out
                        # the longest queued sleep -- six minutes, measured.
                        retry.abort.set()
                        raise RuntimeError(f"{stage}: permanent failure, stopping the run: {exc}") from exc
                    if isinstance(exc, _CODE_BUG_ERRORS):
                        retry.abort.set()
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
        "%s: %d chunk(s) / %d sentence(s) still failing after %d pass(es); "
        "left untouched for the next run",
        stage, len(pending), sum(len(c) for c in pending), passes,
    )
    for chunk in pending:
        yield chunk, None


def check_config_invariants(config: dict) -> None:
    """Fail on the main thread, before any spend, for config that silently
    breaks a design rule the rest of the code assumes.

    Each of these is stated as a requirement in config.yaml or the README but was
    enforced nowhere, so a one-word edit could disable a quality gate while the
    corpus kept claiming a provenance that was no longer true.
    """
    # With judging disabled there is no judge model to collide with, but the
    # key stays in config so re-enabling it is a one-word edit rather than a
    # reconstruction.
    judge = config["judge"]["model"] if config["judge"].get("enabled", True) else None
    # Every configured tier, rather than exactly tier1 and tier2. Kashmiri and
    # the other Sarvam languages run single-tier on purpose: sarvam-translate:v1
    # is the only model that reaches them, so there is nothing to escalate TO,
    # and a config naming one tier must fail on its own merits rather than
    # KeyError on a tier2 that was deliberately left out.
    tiers = {key: cfg["model"] for key, cfg in sorted(config["translation"].items())
             if key.startswith("tier")}
    if not tiers:
        raise ValueError("config['translation'] names no tier")

    # Escalation means a DIFFERENT model gets the sentence: re-rolling the model
    # that just failed is not a second opinion. Checked pairwise so it still
    # holds if a third tier is ever added.
    seen: dict[str, str] = {}
    for role, model in tiers.items():
        if model in seen:
            raise ValueError(
                f"translation.{seen[model]}.model and translation.{role}.model are "
                f"both {model!r}; a later tier exists to escalate to a different "
                "model, and re-rolling the one that just failed produces the same "
                "bytes at temperature 0"
            )
        seen[model] = role

    # No model may both write a sentence and judge it, in ANY tier. A model
    # grading its own output is not an independent gate, and the judge is the
    # only thing standing between a weak translation and the corpus. This is a
    # refusal rather than a warning on purpose: a warning scrolls past in a
    # multi-hour run, and by the time anyone reads it the corpus already
    # contains sentences that were never independently checked.
    for role, model in tiers.items():
        if model == judge:
            raise ValueError(
                f"judge.model and translation.{role}.model are both {model!r}; "
                "a model must never judge its own translations -- give "
                f"translation.{role} its own model"
            )

    # The tier a sentence gets is decided by attempts>0 and hardcoded to 2 in
    # run(). Raising the cap without adding a tier would send a sentence to
    # Tier 2 twice -- the same model that just failed it.
    max_attempts = config["pipeline"]["max_attempts_per_sentence"]
    if max_attempts != len(tiers):
        raise ValueError(
            f"pipeline.max_attempts_per_sentence is {max_attempts} but "
            f"{len(tiers)} tier(s) are configured ({', '.join(tiers)}); each "
            f"attempt must map to its own tier"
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


# Which module serves a tier, keyed by its `provider`. Both expose the same
# translate_chunk/check_config surface, so a tier switches provider with a
# config edit and no code change.
_TRANSLATORS = {
    "gemini-vertex": gemini_translator,
    "sarvam": sarvam_translator,
}


def _translator_for(tier_cfg: dict):
    provider = tier_cfg.get("provider")
    if provider not in _TRANSLATORS:
        raise ValueError(
            f"unknown translation provider {provider!r}. "
            f"Known: {', '.join(sorted(_TRANSLATORS))}"
        )
    return _TRANSLATORS[provider]


def _translate(records: list[dict], config: dict, state: PipelineState, prompts_dir: str, tier: int) -> None:
    """Translate `records` with the model configured for `tier`, concurrently.

    One implementation for both tiers: they differ only in model and chunk size,
    both of which come from config.
    """
    if not records:
        return

    tier_key = f"tier{tier}"
    tier_cfg = config["translation"][tier_key]
    max_attempts = config["pipeline"]["max_attempts_per_sentence"]
    save_every = config["execution"]["save_every_chunks"]
    # Progress logging is deliberately NOT tied to save_every. Saving rewrites
    # the whole state file -- 106 MB on ks-IN -- so it is rightly infrequent;
    # logging a line costs nothing, and it is the only sign of life a run gives.
    # Tied together at save_every_chunks: 50 and a 25-sentence chunk, the first
    # progress line on ks-IN was 1,250 sentences in, which at Sarvam's 20
    # requests a minute is FIFTY-THREE MINUTES of a log showing nothing but
    # batch warnings. A healthy run was indistinguishable from a dead one.
    log_every = max(1, min(10, save_every))
    chunks = list(batching.make_batches(records, tier_cfg["chunk_size"]))
    stage = f"tier-{tier} translation"
    logger.info("%s: %d sentence(s) in %d chunk(s) on %s",
                stage, len(records), len(chunks), tier_cfg["model"])
    started = time.monotonic()

    translator = _translator_for(tier_cfg)

    def call(chunk: list[dict]) -> dict[str, str]:
        return translator.translate_chunk(chunk, config, prompts_dir, tier_key)

    done = 0
    for chunk, translations in _map_chunks(chunks, call, config, stage):
        if translations is None:
            continue
        for record in chunk:
            sid = record["sentence_id"]
            state.record_attempt(sid, tier=tier)
            telugu = translations.get(sid)
            if telugu:
                state.set_translation(sid, telugu, tier=tier,
                                      provider=tier_cfg["provider"], model=tier_cfg["model"])
            else:
                # The model answered but dropped or refused this sentence: a real
                # failed attempt, unlike an API failure, which never reaches here.
                state.mark_failed_attempt(sid, f"tier-{tier} translation unavailable", max_attempts)
        done += 1
        if done % save_every == 0:
            state.save()
        if done % log_every == 0:
            # Sentences and a rate, not just chunks: "200/800 chunks" says
            # nothing about whether the run will finish this week, and the rate
            # is the number that decides that.
            elapsed = max(1e-9, time.monotonic() - started)
            sentences = sum(len(c) for c in chunks[:done])
            per_min = sentences / elapsed * 60
            left = (len(records) - sentences) / per_min if per_min > 0 else 0
            logger.info("%s: %d/%d chunk(s), %d/%d sentence(s), %.1f/min, "
                        "%.1fh left at this rate%s",
                        stage, done, len(chunks), sentences, len(records),
                        per_min, left / 60,
                        "" if done % save_every == 0 else " (not yet saved)")
    state.save()


def _apply_rule_checks(
    records: list[dict],
    config: dict,
    state: PipelineState,
    paths: dict,
) -> list[dict]:
    """Local, free gate applied before anything costs a judge call. Returns the
    records whose translations passed and are ready to be judged."""
    rules = config["rules"]
    max_attempts = config["pipeline"]["max_attempts_per_sentence"]
    ready: list[dict] = []
    rejected: list[dict] = []

    for record in records:
        entry = state.get(record["sentence_id"])
        if not entry or entry["status"] != "translated" or not entry["telugu_sentence"]:
            continue
        # `entities` rides on the input record for entity-corpus rows only; the
        # 158k vocabulary sentences carry none and skip the check.
        passed, reason = validation.check_translation_rules(
            entry["english_sentence"], entry["telugu_sentence"], rules,
            config["_language"], entities=record.get("entities"),
        )
        if passed:
            ready.append({**record, "telugu_sentence": entry["telugu_sentence"]})
        else:
            rejected.append({
                "sentence_id": record["sentence_id"],
                "english_sentence": entry["english_sentence"],
                "telugu_sentence": entry["telugu_sentence"],
                "tier": entry["tier"],
                "attempts": entry["attempts"],
                "stage": "rules",
                "reason": reason,
            })
            state.mark_failed_attempt(record["sentence_id"], f"rule check: {reason}", max_attempts)

    if rejected:
        jsonl_storage.append_jsonl(os.path.join(paths["data_rejected"], "rejected.jsonl"), rejected)
        logger.info("rule checks rejected %d/%d translation(s)", len(rejected), len(records))
    return ready


# --- stage 3: near-duplicate check among a word's own translations -----------

def _filter_near_duplicates(
    records: list[dict],
    config: dict,
    state: PipelineState,
    paths: dict,
) -> list[dict]:
    """Rejects a translation that is near-identical to one already accepted for
    another sentence of the SAME word. The judge is never asked about
    duplicates; this is decided locally from two signals that must agree --
    embedding cosine AND Telugu word overlap. See the long note in config.yaml
    for why the cosine cannot carry this alone."""
    if not records:
        return []

    emb_cfg = config["embedding"]
    threshold = config["_language"].near_duplicate_similarity_threshold
    overlap_threshold = config["_language"].near_duplicate_token_overlap_threshold
    max_attempts = config["pipeline"]["max_attempts_per_sentence"]

    candidate_vecs = similarity.embed_translations(
        [r["telugu_sentence"] for r in records],
        model=emb_cfg["model"],
        passage_prefix=emb_cfg.get("passage_prefix", ""),
    )

    # Existing accepted translations for these words: one pass over state and one
    # embedding call for the whole work unit. Per-word lookups meant a full state
    # scan and a separate encode call for every word -- thousands of each, with
    # the API worker pool sitting idle the whole time.
    row_ids = {r["row_id"] for r in records}
    texts_by_row = state.accepted_translations_for_rows(row_ids)
    flat = [(row_id, text) for row_id, texts in texts_by_row.items() for text in texts]
    vectors = (
        similarity.embed_translations(
            [text for _, text in flat], model=emb_cfg["model"], passage_prefix=emb_cfg.get("passage_prefix", "")
        )
        if flat
        else []
    )
    # Vector AND text, because confirming a duplicate needs both signals.
    existing_by_row: dict[int, list[tuple[list[float], str]]] = {row_id: [] for row_id in row_ids}
    for (row_id, text), vector in zip(flat, vectors):
        existing_by_row[row_id].append((vector, text))

    kept: list[dict] = []
    rejected: list[dict] = []
    for record, vec in zip(records, candidate_vecs):
        pool = existing_by_row[record["row_id"]]
        telugu = record["telugu_sentence"]
        # Cosine first (cheap, and it prunes the pool to a handful), then word
        # overlap on each survivor. A pair is a duplicate only if BOTH agree --
        # on this corpus the cosine alone rejected 4,439 sentences of which only
        # 78 were really duplicated, because every sibling sentence is about the
        # same vocabulary word and so scores high whatever it says.
        duplicate_of = next(
            (
                pool[idx][1]
                for idx in similarity.near_duplicate_indices(vec, [v for v, _ in pool], threshold)
                if validation.target_token_overlap(
                    telugu, pool[idx][1], config["_language"]) >= overlap_threshold
            ),
            None,
        )
        if duplicate_of is not None:
            entry = state.get(record["sentence_id"])
            rejected.append({
                "sentence_id": record["sentence_id"],
                "english_sentence": record["english_sentence"],
                "telugu_sentence": telugu,
                "duplicate_of_translation": duplicate_of,
                "tier": entry["tier"],
                "attempts": entry["attempts"],
                "stage": "near_duplicate",
                "reason": f"near-duplicate of another accepted translation for word {record['word']!r}",
            })
            state.mark_failed_attempt(record["sentence_id"], "near-duplicate translation", max_attempts)
            continue
        pool.append((vec, telugu))
        kept.append(record)

    if rejected:
        jsonl_storage.append_jsonl(os.path.join(paths["data_rejected"], "rejected.jsonl"), rejected)
        logger.info("near-duplicate check rejected %d translation(s)", len(rejected))
    return kept


# --- stage 4+5+6: judge, semantic similarity, final QC -----------------------

def _apply_judge_results(
    records: list[dict],
    evaluations: dict[str, dict],
    config: dict,
    state: PipelineState,
    paths: dict,
) -> tuple[int, int]:
    """Recomputes the accept/reject decision locally from the judge's
    per-dimension scores plus the cross-lingual similarity, then records it."""
    if not records:
        return 0, 0

    emb_cfg = config["embedding"]
    thresholds = config["judge_thresholds"]
    semantic_threshold = config["_language"].semantic_similarity_threshold
    max_attempts = config["pipeline"]["max_attempts_per_sentence"]

    judged = [r for r in records if r["sentence_id"] in evaluations]
    unjudged = [r for r in records if r["sentence_id"] not in evaluations]
    for record in unjudged:
        state.mark_failed_attempt(record["sentence_id"], "judge returned no evaluation", max_attempts)

    if not judged:
        return 0, len(unjudged)

    sims = similarity.semantic_similarity_scores(
        [(r["english_sentence"], r["telugu_sentence"]) for r in judged],
        model=emb_cfg["model"],
        query_prefix=emb_cfg.get("query_prefix", ""),
        passage_prefix=emb_cfg.get("passage_prefix", ""),
    )

    rejected: list[dict] = []
    accepted_count = 0
    missing_romanization = 0
    for record, semantic_similarity in zip(judged, sims):
        sid = record["sentence_id"]
        evaluation = evaluations[sid]
        decision, overall_score, reason = validation.compute_translation_decision(
            evaluation, thresholds, semantic_similarity, semantic_threshold
        )
        if decision == "PASS":
            # The judge returns the Roman-script rendering alongside its scores,
            # so romanization costs no extra API call. It is a deliverable, not
            # a quality signal -- a missing one is logged, never a rejection.
            romanized = evaluation.get("romanized") or evaluation.get("telugu_romanized")
            romanized = (romanized.strip() or None) if isinstance(romanized, str) else None
            if romanized is None:
                missing_romanization += 1
            state.accept(
                sid, evaluation, overall_score, semantic_similarity,
                telugu_romanized=romanized,
                judge_model=config["judge"]["model"],
                judge_provider=config["judge"]["provider"],
            )
            accepted_count += 1
        else:
            entry = state.get(sid)
            rejected.append({
                "sentence_id": sid,
                "english_sentence": record["english_sentence"],
                "telugu_sentence": record["telugu_sentence"],
                "tier": entry["tier"],
                "attempts": entry["attempts"],
                "stage": "judge",
                "semantic_similarity": semantic_similarity,
                "judge_decision": evaluation.get("decision"),
                "reason": reason,
            })
            # Keep the scores and the romanization even though this failed: the
            # scores are the only record of WHY, and the romanization is a
            # deliverable that was already paid for on this call.
            rejected_romanized = (evaluation.get("romanized")
                                  or evaluation.get("telugu_romanized"))
            state.record_judgement(
                sid,
                scores=evaluation,
                overall_score=overall_score,
                semantic_similarity=semantic_similarity,
                telugu_romanized=(rejected_romanized.strip() or None)
                if isinstance(rejected_romanized, str) else None,
                judge_model=config["judge"]["model"],
                judge_provider=config["judge"]["provider"],
            )
            state.mark_failed_attempt(sid, reason, max_attempts)

    if rejected:
        jsonl_storage.append_jsonl(os.path.join(paths["data_rejected"], "rejected.jsonl"), rejected)
    logger.debug("judged %d translation(s): %d accepted, %d rejected", len(judged), accepted_count, len(rejected))
    if missing_romanization:
        logger.warning(
            "%d accepted translation(s) came back without a romanization", missing_romanization
        )
    return accepted_count, len(rejected) + len(unjudged)


def _accept_unjudged(records: list[dict], config: dict, state: PipelineState,
                     paths: dict) -> None:
    """Accept translations on the deterministic rules alone, with no judge.

    Reached only when `judge.enabled: false`. Everything here has already
    passed check_translation_rules (script, Latin-run, digits, entity
    preservation) and the near-duplicate filter, so these are STRUCTURALLY
    sound translations whose MEANING nothing has checked.

    That is a real downgrade and the corpus must not hide it:

      * judge_model is recorded as "NONE (judging disabled)" rather than left
        empty, so a row cannot be mistaken for one a judge passed. Every
        exported row carries translation_provider and judge_model as
        provenance, and a blank reads as missing data rather than as a
        deliberate choice.
      * scores are {} and overall_score is None, so nothing downstream can
        average a quality figure that was never measured.
      * semantic_similarity is still recorded -- it costs nothing, it is the
        only semantic number left, and later analysis deserves to see it even
        where it is known to be weak.

    Enabled for mni-IN because gemini-3.5-flash-lite generates Meetei Mayek
    unreliably: 8,063 MAX_TOKENS truncations from repetition, and the judge was
    rejecting 47%. Turning the judge off does not make those translations
    better, only cheaper -- the judge is ~76% of per-sentence cost.
    """
    if not records:
        return
    emb_cfg = config["embedding"]
    sims = similarity.semantic_similarity_scores(
        [(r["english_sentence"], r["telugu_sentence"]) for r in records],
        model=emb_cfg["model"],
        query_prefix=emb_cfg.get("query_prefix", ""),
        passage_prefix=emb_cfg.get("passage_prefix", ""),
    )
    for record, semantic_similarity in zip(records, sims):
        state.accept(
            record["sentence_id"],
            {},                       # no dimension scores exist
            None,                     # and therefore no overall score
            semantic_similarity,
            telugu_romanized=None,    # romanization rode along with the judge
            judge_model="NONE (judging disabled)",
            judge_provider="none",
        )
    logger.warning(
        "accepted %d translation(s) WITHOUT judging -- rule checks only "
        "(script, entities, leakage). No semantic gate was applied.",
        len(records),
    )


def _judge_records(records: list[dict], config: dict, state: PipelineState, paths: dict, prompts_dir: str) -> None:
    """Judge translated records concurrently. A chunk whose call fails outright
    leaves its sentences in `translated`, so the next round re-judges them
    without re-translating."""
    if not records:
        return

    judge_cfg = config["judge"]
    save_every = config["execution"]["save_every_chunks"]
    chunks = list(batching.make_batches(records, judge_cfg["chunk_size"]))
    stage = "judging"
    logger.info("%s: %d translation(s) in %d chunk(s) on %s",
                stage, len(records), len(chunks), judge_cfg["model"])

    def call(chunk: list[dict]) -> dict[str, dict]:
        return judge_agent.judge_chunk(chunk, config, prompts_dir)

    done = accepted = rejected = 0
    for chunk, evaluations in _map_chunks(chunks, call, config, stage):
        if evaluations is None:
            continue
        a, r = _apply_judge_results(chunk, evaluations, config, state, paths)
        accepted += a
        rejected += r
        done += 1
        if done % save_every == 0:
            state.save()
            logger.info("%s: %d/%d chunk(s) done -- %d accepted, %d rejected",
                        stage, done, len(chunks), accepted, rejected)
    state.save()
    logger.info("%s: finished -- %d accepted, %d rejected", stage, accepted, rejected)


# --- export ------------------------------------------------------------------

def export_final(state: PipelineState, config: dict, paths: dict) -> None:
    tier1_cfg = config["translation"]["tier1"]
    judge_cfg = config["judge"]

    records = []
    # Sentences that have a translation but never passed. Written to their own
    # file, never mixed into final_translations.jsonl: that file means "accepted"
    # and anything reading it is entitled to keep assuming so. Exported at all
    # because a corpus consumer may knowingly want full coverage, and the
    # decision to include a below-threshold pair belongs to them -- but only if
    # they can see which pairs those are.
    unresolved = []
    for entry in state.all_entries():
        if entry["status"] != "complete":
            if entry["telugu_sentence"]:
                unresolved.append({
                    "sentence_id": entry["sentence_id"],
                    "row_id": entry["row_id"],
                    "domain": entry["domain"],
                    "category": entry["category"],
                    "word": entry["word"],
                    "source_language": tier1_cfg["source_language_code"],
                    "target_language": config["_language"].code,
                    "english_sentence": entry["english_sentence"],
                    "telugu_sentence": entry["telugu_sentence"],
                    "telugu_romanized": entry.get("telugu_romanized"),
                    "translation_provider": entry.get("translation_provider"),
                    "translation_model": entry.get("translation_model"),
                    "judge_provider": entry.get("judge_provider"),
                    "judge_model": entry.get("judge_model"),
                    **{k: (entry.get("scores") or {}).get(k) for k in validation.DIMENSION_KEYS},
                    "overall_score": entry.get("overall_score"),
                    "semantic_similarity": entry.get("semantic_similarity"),
                    "status": entry["status"],
                    "reason": entry.get("reason", ""),
                })
            continue
        scores = entry.get("scores") or {}
        records.append({
            "sentence_id": entry["sentence_id"],
            "row_id": entry["row_id"],
            "domain": entry["domain"],
            "category": entry["category"],
            "word": entry["word"],
            "source_language": tier1_cfg["source_language_code"],
            "target_language": config["_language"].code,
            "english_sentence": entry["english_sentence"],
            "telugu_sentence": entry["telugu_sentence"],
            "telugu_romanized": entry.get("telugu_romanized"),
            # Recorded at translation/judging time. Deriving these from the
            # current config instead would relabel every sentence whenever a
            # model changes, making the corpus claim a provenance that is false.
            "translation_provider": entry.get("translation_provider"),
            "translation_model": entry.get("translation_model"),
            # Falls back to config only for rows judged before this field was
            # stamped at accept time; new rows carry their own.
            "judge_provider": entry.get("judge_provider") or judge_cfg["provider"],
            "judge_model": entry.get("judge_model"),
            **{k: scores.get(k) for k in validation.DIMENSION_KEYS},
            "overall_score": entry["overall_score"],
            "semantic_similarity": entry["semantic_similarity"],
            "status": "accepted",
        })

    os.makedirs(paths["data_final"], exist_ok=True)
    jsonl_storage.write_jsonl(os.path.join(paths["data_final"], "final_translations.jsonl"), records)
    excel_storage.write_final_excel(os.path.join(paths["data_final"], "final_translations.xlsx"), records)
    logger.info("exported %d accepted translation(s) to %s", len(records), paths["data_final"])

    unresolved_path = os.path.join(paths["data_final"], "unresolved_translations.jsonl")
    jsonl_storage.write_jsonl(unresolved_path, unresolved)
    if unresolved:
        missing_romanization = sum(1 for r in unresolved if not r["telugu_romanized"])
        logger.info(
            "exported %d unresolved translation(s) to %s%s",
            len(unresolved), unresolved_path,
            f" ({missing_romanization} still without a romanization)" if missing_romanization else "",
        )


# --- entrypoint ---------------------------------------------------------------

def _progress_snapshot(state: PipelineState, records: list[dict]) -> tuple:
    return tuple(
        (e["status"], e["attempts"])
        for e in (state.get(r["sentence_id"]) for r in records)
    )


def _report_unfinished(state: PipelineState, all_records: list[dict]) -> None:
    """Say why sentences are unfinished, because the two causes need different
    responses: an API that kept failing, versus work the run simply had no
    rounds left to finish."""
    entries = [state.get(r["sentence_id"]) for r in all_records]
    no_answer = sum(1 for e in entries if e["status"] == "translated"
                    or (e["status"] == "pending" and e["attempts"] == 0))
    owed = sum(1 for e in entries if e["status"] == "pending" and e["attempts"] > 0)
    if no_answer:
        logger.warning(
            "%d sentence(s) never got a model answer because their API calls kept failing. "
            "Check the log for the underlying error, then re-run the same command.", no_answer,
        )
    if owed:
        logger.warning(
            "%d sentence(s) are still owed a Tier-2 attempt: the run hit its round cap "
            "(execution.extra_rounds). Re-run the same command to finish them.", owed,
        )

def run(
    config_path: str = "config/config_gemini.yaml",
    limit: int | None = None,
    retry_needs_review: str | None = None,
    input_file: str | None = None,
    language: str | None = None,
    judge: bool | None = None,
) -> None:
    # Fresh run, fresh abort flag -- a stale one would make every sleep
    # return instantly and look like a throttle that is not working.
    retry.abort.clear()
    load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))
    config = load_config(config_path)

    # Resolve the target language before anything else: it decides the script
    # rules, the thresholds, the prompts AND the output paths. Picked up from
    # --language, else config's `language:` key.
    code = language or config.get("language")
    if not code:
        raise ValueError(
            "no target language. Pass --language <code> or set `language:` in the "
            f"config. Available: {', '.join(language_registry.enabled_codes())}"
        )
    profile = language_registry.get(code)
    config["_language"] = profile

    # Every per-language path carries the code, so a second language cannot
    # overwrite the first one's state, exports or logs. The substitution rule
    # itself lives in pipeline/language.py, shared with the monitor, the
    # calibrator and the dataset builder.
    paths = language_registry.resolve_paths(config["paths"], profile.code)
    config["paths"] = paths
    # The log filename carries {lang} too. Substituting only paths left every
    # language writing to one literal "pipeline.{lang}.log", interleaving a
    # dozen runs in a single file and making per-language diagnosis impossible.
    log_cfg = config.get("logging") or {}
    if isinstance(log_cfg.get("file"), str):
        log_cfg["file"] = language_registry.resolve_path(
            log_cfg["file"], profile.code)
        config["logging"] = log_cfg
    setup_logging(config)
    prompts_dir = paths["prompts_dir"]

    for key in ("data_raw", "data_processed", "data_rejected", "data_final"):
        os.makedirs(paths[key], exist_ok=True)

    # A CLI override beats config, so a pilot never needs the config edited and
    # then remembered back. Logged either way, because reading the wrong corpus
    # looks exactly like a successful run that had nothing to do.
    source = input_file or paths["input_file"]
    if input_file:
        logger.info("input overridden on the command line: %s", input_file)
    logger.info("loading English sentences from %s", source)
    all_records = load_input_sentences(source)
    if limit:
        all_records = all_records[:limit]
        logger.info("limit=%d -- running against the first %d sentence(s) only", limit, len(all_records))
    logger.info("loaded %d sentence(s)", len(all_records))
    _require_unique_ids(all_records)

    # Judging on or off is the difference between a language with two semantic
    # gates and one with none, and it is per LANGUAGE far more than per config:
    # ks-IN and brx-IN share config_sarvam.yaml because they share a provider,
    # yet Kashmiri's judge was measured doing the whole job (of 1,161 rejected
    # rows, 1,145 were the judge's and 16 the embedding floor's) while Bodo's
    # judge has never been run at all. An override here is what keeps that from
    # becoming a second 400-line copy of the config, where the two would drift.
    #
    # Applied BEFORE check_config_invariants on purpose: whether a model may
    # translate depends on whether it is also judging, so the invariant has to
    # see the final value. Setting --judge on a config whose tier 2 is the judge
    # model is refused here, which is the point.
    if judge is not None:
        was = config["judge"].get("enabled", True)
        config["judge"]["enabled"] = judge
        logger.info("judging %s on the command line (config said %s)",
                    "ENABLED" if judge else "DISABLED",
                    "enabled" if was else "disabled")

    check_config_invariants(config)
    # Check every provider a tier actually names, not just Gemini: a Sarvam tier
    # with no SARVAM_API_KEY exported must fail here, on the main thread, and
    # not forty thousand sentences into a run.
    for tier_key in ("tier1", "tier2"):
        tier_cfg = config["translation"].get(tier_key)
        if tier_cfg:
            _translator_for(tier_cfg).check_config(config, prompts_dir)
    if config["judge"].get("enabled", True):
        judge_agent.check_config(config, prompts_dir)
    else:
        logger.warning(
            "JUDGING IS DISABLED for %s. Translations will be accepted on the "
            "deterministic rules alone -- script, Latin-run, digits and entity "
            "preservation. Nothing will check whether they mean the right "
            "thing, and the exported rows record judge_model as "
            "'NONE (judging disabled)' so they cannot be mistaken for judged "
            "ones.", config["_language"].code)

    state = PipelineState(paths["state_file"])
    max_attempts = config["pipeline"]["max_attempts_per_sentence"]
    # A round lost to an outage costs no attempt, so the sentences it touched are
    # still owed their remaining tiers. Rounds therefore continue past
    # max_attempts while they keep making progress, up to a hard cap -- and a
    # round that changes nothing ends the run instead of repeating itself.
    max_rounds = max_attempts + config["execution"]["extra_rounds"]
    logger.info("target language: %s (%s, %s script, %s)",
                profile.name, profile.code, profile.script, profile.direction)
    if not profile.calibrated:
        # Informational, not a call to action. The earlier wording urged running
        # the calibrator, and doing exactly that made Hindi WORSE: a pilot
        # recommended raising the semantic floor 0.80 -> 0.85, which rejected
        # 775 correct translations for no measurable quality gain. Tamil ran on
        # these untouched defaults and scored best of the three. The defaults
        # are Telugu's MEASURED values, not arbitrary ones.
        logger.info(
            "%s is using the default thresholds (measured on Telugu, and used "
            "unchanged by Tamil at 98.62%% acceptance). Only calibrate if this "
            "run comes in materially below ~98%%.", profile.name)
    logger.info("Vertex AI project=%s location=%s", config["vertex"]["project"], config["vertex"]["location"])

    if retry_needs_review:
        counts = state.requeue_needs_review(
            max_attempts, mode=retry_needs_review, judge_model=config["judge"]["model"],
        )
        state.save()
        logger.info(
            "requeued needs_review (mode=%s): %d for re-judging, %d for re-translation",
            retry_needs_review, counts["judge"], counts["translate"],
        )
        if counts["rerouted_no_translation"]:
            logger.info("  %d had no stored translation to re-judge",
                        counts["rerouted_no_translation"])
        if counts["rerouted_self_judged"]:
            logger.info(
                "  %d were translated by the judge's own model (%s) and are being "
                "re-translated rather than re-judged",
                counts["rerouted_self_judged"], config["judge"]["model"],
            )
        if not counts["judge"] and not counts["translate"]:
            logger.info("nothing was in needs_review; continuing with the normal run")

    try:
        for attempt_round in range(1, max_rounds + 1):
            todo = state.sentences_needing_work(all_records)
            if not todo:
                break
            logger.info("round %d/%d: %d sentence(s) to process", attempt_round, max_rounds, len(todo))
            before = _progress_snapshot(state, todo)

            for batch_index, batch in enumerate(batching.make_batches(todo, config["pipeline"]["batch_size"]), start=1):
                pending = [r for r in batch if state.get(r["sentence_id"])["status"] == "pending"]
                # Route by each sentence's own history, not by round number. A sentence
                # whose Tier-1 call never landed (quota, network) still has zero
                # attempts and deserves Tier 1, even when it is picked up in round 2.
                #
                # Both lists MUST be built before either stage runs: Tier 1 records an
                # attempt on every sentence it translates, so a Tier-2 list computed
                # afterwards would re-translate the whole batch on the stronger model.
                first_try = [r for r in pending if state.get(r["sentence_id"])["attempts"] == 0]
                escalate = [r for r in pending if state.get(r["sentence_id"])["attempts"] > 0]
                _translate(first_try, config, state, prompts_dir, tier=1)
                _translate(escalate, config, state, prompts_dir, tier=2)

                ready = _apply_rule_checks(batch, config, state, paths)
                ready = _filter_near_duplicates(ready, config, state, paths)
                state.save()

                if config["judge"].get("enabled", True):
                    _judge_records(ready, config, state, paths, prompts_dir)
                else:
                    _accept_unjudged(ready, config, state, paths)
                state.save()
                logger.info(
                    "round %d: batch %d done -- %s", attempt_round, batch_index, state.status_counts()
                )
            if _progress_snapshot(state, todo) == before:
                logger.warning("round %d changed nothing; stopping instead of repeating it", attempt_round)
                break
    finally:
        # Also runs when a permanent failure (e.g. an expired login mid-run)
        # stops everything: without it, up to save_every_chunks chunks of
        # finished, paid-for work would be discarded and redone on the re-run.
        state.save()

    export_final(state, config, paths)
    logger.info("pipeline complete: %s", state.status_counts())
    _report_unfinished(state, all_records)
