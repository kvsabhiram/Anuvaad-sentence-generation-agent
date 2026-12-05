"""Gemini translation judge on Vertex AI: scores each Telugu translation against
its English source, driven by prompts/judge_translation.txt.

The judge's own `decision`/`overall_score` fields are returned for audit but are
NOT the source of truth -- pipeline/validation.py recomputes PASS/FAIL from the
per-dimension scores against config.yaml's judge_thresholds, and additionally
requires the local cross-lingual semantic-similarity floor that the judge has no
say over.

The same response also carries the Roman-script rendering of each translation
(`telugu_romanized`), so transliteration costs no extra call.

Every call is synchronous; see agents/translator_gemini.py for why Vertex batch
prediction is not used.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re

from google.genai import types

from agents.vertex_client import (
    block_reason,
    build_thinking_config,
    get_client,
    truncation_reason,
)
import pipeline.language as language_registry
from pipeline.retry import call_with_backoff

logger = logging.getLogger("agents.judge_translation")


@functools.lru_cache(maxsize=None)
def load_system_prompt(prompts_dir: str) -> str:
    path = os.path.join(prompts_dir, "judge_translation.txt")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _judge_payload(records: list[dict]) -> list[dict]:
    return [
        {
            "sentence_id": r["sentence_id"],
            "domain": r["domain"],
            "category": r["category"],
            "word": r["word"],
            "english_sentence": r["english_sentence"],
            "translation": r["telugu_sentence"],
        }
        for r in records
    ]


def _build_user_message(records: list[dict]) -> str:
    return (
        "Evaluate every record in `records` below according to your instructions.\n"
        'Return a single JSON object of shape {"evaluations": [<one evaluation '
        "object per input record, in the same order as the input records>]}.\n"
        "Do not include anything outside that one JSON object.\n\n"
        f"records = {json.dumps(_judge_payload(records), ensure_ascii=False)}"
    )


def _generation_config(config: dict, system_prompt: str) -> types.GenerateContentConfig:
    judge_cfg = config["judge"]
    kwargs = dict(
        system_instruction=system_prompt,
        temperature=judge_cfg.get("temperature", 0.0),
        max_output_tokens=judge_cfg.get("max_output_tokens", 32768),
        response_mime_type="application/json",
    )
    # Gemini 3.x replaced the integer thinking_budget with a LOW/MEDIUM/HIGH
    # enum, and defaults to MEDIUM. Measured on 384 sentences: LOW emits zero
    # thinking tokens, leaves output length unchanged (176 vs 277 tokens per
    # judgement), and still agrees with MEDIUM on 96.1% of verdicts --
    # disagreeing in the strict direction. Thinking tokens bill at the output
    # rate, so this is ~40% of the judge bill for no measured gain.
    thinking = build_thinking_config(judge_cfg, "judge")
    if thinking is not None:
        kwargs["thinking_config"] = thinking
    return types.GenerateContentConfig(**kwargs)


def loads_tolerant(raw_text: str):
    """json.loads, with one narrow repair attempt for a fault these models make.

    gemini-3.5-flash-lite intermittently emits JavaScript object syntax instead
    of JSON -- unquoted keys:

        {"translations": [{ sentence_id: "6516_5", translation: "..." }]}

    response_mime_type="application/json" does not prevent it. On the Hindi run
    this cost 144 chunk failures and abandoned 2 chunks outright, and the rate
    grew as the run went on.

    The repair only quotes bare identifier keys, and is accepted ONLY if the
    result parses. That self-check is what makes a regex safe here: if it
    mangles a string containing a colon, the parse fails again and the caller
    falls through to its normal retry path, exactly as before.
    """
    try:
        return json.loads(raw_text), False
    except json.JSONDecodeError:
        pass
    repaired = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*):',
                      r'\1"\2"\3:', raw_text)
    try:
        return json.loads(repaired), True
    except json.JSONDecodeError:
        return None, False


def _parse_evaluations(raw_text: str, records: list[dict]) -> dict[str, dict]:
    """Returns {sentence_id: evaluation dict}. Sentences the judge dropped are
    absent; the caller leaves those unresolved rather than assuming a pass."""
    parsed, repaired = loads_tolerant(raw_text)
    if parsed is None:
        logger.error("judge returned invalid/unexpected JSON: %s", raw_text[:500])
        return {}
    if repaired:
        logger.warning("judge emitted unquoted JSON keys; repaired")
    try:
        evaluations = parsed["evaluations"] if isinstance(parsed, dict) and "evaluations" in parsed else parsed
    except (KeyError, TypeError):
        logger.error("judge returned unexpected JSON: %s", raw_text[:300])
        return {}

    if isinstance(evaluations, dict):
        evaluations = [evaluations]
    if not isinstance(evaluations, list):
        logger.error("judge returned unexpected JSON shape: %s", type(evaluations))
        return {}

    out: dict[str, dict] = {}
    for item in evaluations:
        if isinstance(item, dict) and item.get("sentence_id"):
            out[str(item["sentence_id"])] = item

    missing = [r["sentence_id"] for r in records if r["sentence_id"] not in out]
    if missing:
        logger.warning("judge omitted %d record(s), e.g. %s", len(missing), missing[:5])
    return out


def check_config(config: dict, prompts_dir: str) -> None:
    """Raise now, on the main thread, for a missing prompt file or a generation
    setting the SDK rejects."""
    rendered = language_registry.render_prompt(
        load_system_prompt(prompts_dir), config["_language"])
    if "{{" in rendered:
        raise ValueError(
            f"judge prompt still has an unrendered placeholder: "
            f"{rendered[rendered.index('{{'):][:40]!r}")
    _generation_config(config, rendered)


def judge_chunk(records: list[dict], config: dict, prompts_dir: str) -> dict[str, dict]:
    """Judge one chunk of translated records.

    records: [{sentence_id, domain, category, word, english_sentence,
    telugu_sentence}, ...]. Returns {sentence_id: evaluation}.

    Raises only when the CALL fails after retries -- see
    agents/translator_gemini.translate_chunk for why that distinction matters.
    """
    if not records:
        return {}

    judge_cfg = config["judge"]
    retry_cfg = config.get("retry", {})
    system_prompt = language_registry.render_prompt(
        load_system_prompt(prompts_dir), config["_language"])
    user_message = _build_user_message(records)
    client = get_client(config)

    def _call():
        response = client.models.generate_content(
            model=judge_cfg["model"],
            contents=user_message,
            config=_generation_config(config, system_prompt),
        )
        truncated = truncation_reason(response)
        if truncated:
            # Not a refusal and not an answer: retry it, and if it never
            # recovers let the chunk fail so no sentence is charged for it.
            raise RuntimeError(f"judge {truncated}")
        blocked = block_reason(response)
        if not response.text:
            if blocked is None:
                raise RuntimeError("judge returned an empty response that was not a refusal")
            logger.warning("judge refused %d sentence(s): %s", len(records), blocked)
            return {}

        evaluations = _parse_evaluations(response.text, records)
        if not evaluations:
            # See translator_gemini.translate_chunk for why this is a failed
            # call rather than a verdict: text that names no sentence at all is
            # malformed output, and charging every sentence in the chunk for it
            # writes off good translations that were never actually judged.
            raise RuntimeError(
                f"judge returned text that parsed to no evaluations for any of "
                f"{len(records)} sentence(s)"
            )
        return evaluations

    return call_with_backoff(
        _call,
        max_attempts=retry_cfg.get("max_api_attempts", 4),
        base_backoff_seconds=retry_cfg.get("base_backoff_seconds", 2.0),
        max_backoff_seconds=retry_cfg.get("max_backoff_seconds", 30.0),
    )
