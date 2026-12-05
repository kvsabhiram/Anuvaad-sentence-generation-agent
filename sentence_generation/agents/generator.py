"""Sentence generator on Vertex AI: turns (row_id, domain, category, word)
records into candidate sentences, driven by prompts/generator.txt.

Every call is synchronous. Vertex batch prediction accepts only GCS or BigQuery
input, not inline requests, so the orchestrator gets throughput by running
these calls on a thread pool instead.
"""

from __future__ import annotations

import functools
import json
import logging
import os

from google.genai import types

from agents.vertex_client import block_reason, check_thinking_level, get_client
from pipeline.retry import call_with_backoff

logger = logging.getLogger("agents.generator")


@functools.lru_cache(maxsize=None)
def load_system_prompt(prompts_dir: str) -> str:
    path = os.path.join(prompts_dir, "generator.txt")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _build_user_message(records: list[dict], sentences_per_word: int) -> str:
    return (
        "Process every record in `records` below according to your instructions. "
        f"Generate {sentences_per_word} sentences per record where possible (4-5 is "
        "acceptable per your instructions if fewer/more are not natural). "
        "Return a JSON array with exactly one output object per input record, in the "
        "same order as the input records, using the object shapes described in your "
        "instructions (either the success shape with `sentences`, or the "
        '`{"row_id": ..., "status": "FAILED", "reason": ...}` shape). '
        "Do not wrap the array in any other object, and return nothing but the JSON array.\n\n"
        f"records = {json.dumps(records, ensure_ascii=False)}"
    )


def _parse_generation_response(raw_text: str, records: list[dict]) -> list[dict]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.error("generator returned invalid JSON: %s", raw_text[:500])
        return [
            {"row_id": r["row_id"], "status": "FAILED", "reason": "invalid JSON from generator"}
            for r in records
        ]

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        logger.error("generator returned unexpected JSON shape: %s", type(parsed))
        return [
            {"row_id": r["row_id"], "status": "FAILED", "reason": "unexpected JSON shape from generator"}
            for r in records
        ]

    by_row_id = {item.get("row_id"): item for item in parsed if isinstance(item, dict)}
    results = []
    for record in records:
        item = by_row_id.get(record["row_id"])
        if item is None:
            results.append(
                {"row_id": record["row_id"], "status": "FAILED", "reason": "record omitted by generator"}
            )
        else:
            results.append(item)
    return results


def _generation_config(gen_cfg: dict, system_prompt: str) -> types.GenerateContentConfig:
    kwargs = dict(
        system_instruction=system_prompt,
        max_output_tokens=gen_cfg.get("max_output_tokens", 16384),
        response_mime_type="application/json",
    )
    # Omitted unless set: Gemini 3.x recommends its own default for these.
    if gen_cfg.get("temperature") is not None:
        kwargs["temperature"] = gen_cfg["temperature"]
    if gen_cfg.get("thinking_level"):
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=gen_cfg["thinking_level"])
    return types.GenerateContentConfig(**kwargs)


def check_config(config: dict, prompts_dir: str) -> None:
    """Raise now, on the main thread, for a missing prompt file or a generation
    setting the SDK rejects."""
    check_thinking_level(config["llm"]["generator"].get("thinking_level"), "llm.generator")
    _generation_config(config["llm"]["generator"], load_system_prompt(prompts_dir))


def generate_chunk(records: list[dict], config: dict, prompts_dir: str) -> list[dict]:
    """Generate candidate sentences for one chunk of word records.

    Returns one entry per input record: either the success shape
    ({row_id, domain, category, word, sentences: [...]}) or a failure shape
    ({row_id, status: "FAILED", reason}).

    Raises only when the CALL fails after retries, so the orchestrator can tell
    an infrastructure failure -- which must not use up a word's round -- from a
    model that answered but produced nothing usable for a word. Only a genuine
    refusal (see vertex_client.block_reason) counts as an answer; any other
    empty response is retried like a network failure.
    """
    if not records:
        return []

    gen_cfg = config["llm"]["generator"]
    sentences_per_word = config["pipeline"]["sentences_requested_per_word"]
    retry_cfg = config.get("retry", {})
    system_prompt = load_system_prompt(prompts_dir)
    user_message = _build_user_message(records, sentences_per_word)
    client = get_client(config)

    def _call():
        response = client.models.generate_content(
            model=gen_cfg["model"],
            contents=user_message,
            config=_generation_config(gen_cfg, system_prompt),
        )
        if not response.text and block_reason(response) is None:
            raise RuntimeError("generator returned an empty response that was not a refusal")
        return response

    response = call_with_backoff(
        _call,
        max_attempts=retry_cfg.get("max_api_attempts", 4),
        base_backoff_seconds=retry_cfg.get("base_backoff_seconds", 2.0),
        max_backoff_seconds=retry_cfg.get("max_backoff_seconds", 30.0),
    )
    if not response.text:
        reason = block_reason(response)
        logger.warning("generator refused %d word(s): %s", len(records), reason)
        return [{"row_id": r["row_id"], "status": "FAILED", "reason": reason} for r in records]
    return _parse_generation_response(response.text, records)
