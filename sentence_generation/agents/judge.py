"""Sentence judge on Vertex AI: scores candidate sentences for quality, driven
by prompts/judge.txt.

The judge's own `overall_score`/`decision` fields are returned for audit but
are NOT the source of truth for pass/fail -- pipeline/validation.py recomputes
the decision deterministically from the per-dimension scores against
config.yaml's judge_thresholds.

Every call is synchronous; see agents/generator.py for why Vertex batch
prediction is not used.
"""

from __future__ import annotations

import functools
import json
import logging
import os

from google.genai import types

from agents.vertex_client import block_reason, check_thinking_level, get_client
from pipeline.retry import call_with_backoff

logger = logging.getLogger("agents.judge")


@functools.lru_cache(maxsize=None)
def load_system_prompt(prompts_dir: str) -> str:
    path = os.path.join(prompts_dir, "judge.txt")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _build_user_message(batches: list[dict]) -> str:
    return (
        "Evaluate every record in `records` below according to your instructions. "
        "Return a JSON array with exactly one evaluation object per input record, "
        "in the same order as the input records, each shaped as described in your "
        "instructions (`{row_id, results: [...]}`). "
        "Do not wrap the array in any other object, and return nothing but the JSON array.\n\n"
        f"records = {json.dumps(batches, ensure_ascii=False)}"
    )


def _response_instruction() -> str:
    return (
        "\n\nRespond with a single JSON object of shape "
        '{"evaluations": [<one evaluation object per record>]}.'
    )


def _generation_config(config: dict, system_prompt: str) -> types.GenerateContentConfig:
    judge_cfg = config["llm"]["judge"]
    kwargs = dict(
        system_instruction=system_prompt,
        max_output_tokens=judge_cfg.get("max_output_tokens", 32768),
        response_mime_type="application/json",
    )
    if judge_cfg.get("temperature") is not None:
        kwargs["temperature"] = judge_cfg["temperature"]
    if judge_cfg.get("thinking_level"):
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=judge_cfg["thinking_level"])
    return types.GenerateContentConfig(**kwargs)


def _parse_evaluations(raw_text: str, generated_records: list[dict]) -> list[dict]:
    try:
        parsed = json.loads(raw_text)
        evaluations = parsed["evaluations"] if isinstance(parsed, dict) else parsed
    except (json.JSONDecodeError, KeyError, TypeError):
        logger.error("judge returned invalid/unexpected JSON: %s", raw_text[:500])
        return [
            {"row_id": r["row_id"], "results": [], "_judge_error": "invalid JSON from judge"}
            for r in generated_records
        ]

    by_row_id = {item.get("row_id"): item for item in evaluations if isinstance(item, dict)}
    results = []
    for record in generated_records:
        item = by_row_id.get(record["row_id"])
        if item is None:
            results.append(
                {"row_id": record["row_id"], "results": [], "_judge_error": "record omitted by judge"}
            )
        else:
            results.append(item)
    return results


def check_config(config: dict, prompts_dir: str) -> None:
    """Raise now, on the main thread, for a missing prompt file or a generation
    setting the SDK rejects."""
    check_thinking_level(config["llm"]["judge"].get("thinking_level"), "llm.judge")
    _generation_config(config, load_system_prompt(prompts_dir))


def judge_chunk(generated_records: list[dict], config: dict, prompts_dir: str) -> list[dict]:
    """Judge one chunk of generator output.

    `generated_records` is a list of {row_id, domain, category, word, sentences}
    (the generator's success-shape output). Returns one entry per input record:
    {row_id, results: [{sentence_id, ...scores..., decision, reason}]}.

    Raises only when the CALL fails after retries -- see
    agents/generator.generate_chunk for why that distinction matters.
    """
    if not generated_records:
        return []

    judge_cfg = config["llm"]["judge"]
    retry_cfg = config.get("retry", {})
    system_prompt = load_system_prompt(prompts_dir)
    user_message = _build_user_message(generated_records) + _response_instruction()
    client = get_client(config)

    def _call():
        response = client.models.generate_content(
            model=judge_cfg["model"],
            contents=user_message,
            config=_generation_config(config, system_prompt),
        )
        if not response.text and block_reason(response) is None:
            raise RuntimeError("judge returned an empty response that was not a refusal")
        return response

    response = call_with_backoff(
        _call,
        max_attempts=retry_cfg.get("max_api_attempts", 4),
        base_backoff_seconds=retry_cfg.get("base_backoff_seconds", 2.0),
        max_backoff_seconds=retry_cfg.get("max_backoff_seconds", 30.0),
    )
    if not response.text:
        reason = block_reason(response)
        logger.warning("judge refused %d word(s): %s", len(generated_records), reason)
        return [{"row_id": r["row_id"], "results": [], "_judge_error": reason} for r in generated_records]
    return _parse_evaluations(response.text, generated_records)
