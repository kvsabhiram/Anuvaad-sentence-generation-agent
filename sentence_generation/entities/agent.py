"""Vertex calls for the entity corpus: write a sentence, then score it.

Both calls reuse agents/vertex_client.py and pipeline/retry.py unchanged, so
the failure taxonomy the rest of this project depends on holds here too:

  * an infrastructure failure (429, timeout, truncation, malformed JSON) is a
    failed CALL and costs the item no attempt;
  * a permanent failure (bad credentials, unknown model, 4xx) stops the run;
  * only a real model answer spends an attempt.

The truncation and total-parse-failure guards are the ones added on 2026-09-18
after a gemini-2.5-flash response came back cut off mid-string with an ordinary
finish reason and charged 25 sentences for it.
"""

from __future__ import annotations

import functools
import json
import logging
import os

from google.genai import types

from agents.vertex_client import (
    block_reason,
    build_thinking_config,
    get_client,
    truncation_reason,
)
from pipeline.retry import call_with_backoff

logger = logging.getLogger("entities.agent")


@functools.lru_cache(maxsize=None)
def load_prompt(prompts_dir: str, name: str) -> str:
    with open(os.path.join(prompts_dir, name), "r", encoding="utf-8") as f:
        return f.read()


def _generation_config(cfg: dict, system_prompt: str, where: str) -> types.GenerateContentConfig:
    kwargs = dict(
        system_instruction=system_prompt,
        temperature=cfg.get("temperature", 0.0),
        max_output_tokens=cfg.get("max_output_tokens", 8192),
        response_mime_type="application/json",
    )
    thinking = build_thinking_config(cfg, where)
    if thinking is not None:
        kwargs["thinking_config"] = thinking
    return types.GenerateContentConfig(**kwargs)


def _payload(item) -> dict:
    return {
        "item_id": item.item_id,
        "scenario": item.scenario,
        "entities": [{"category": e.category, "text": e.text} for e in item.entities],
    }


def _call_model(*, model_cfg: dict, system_prompt: str, user_message: str,
                config: dict, where: str, parse, record_count: int):
    """One guarded Vertex call. `parse` turns response text into a dict keyed by
    item_id; an empty result is treated as a failed call, not as an answer."""
    client = get_client(config)
    retry_cfg = config.get("retry", {})

    def _call():
        response = client.models.generate_content(
            model=model_cfg["model"],
            contents=user_message,
            config=_generation_config(model_cfg, system_prompt, where),
        )
        truncated = truncation_reason(response)
        if truncated:
            raise RuntimeError(f"{where} {truncated}")
        blocked = block_reason(response)
        if not response.text:
            if blocked is None:
                raise RuntimeError(f"{where} returned an empty response that was not a refusal")
            logger.warning("%s refused %d item(s): %s", where, record_count, blocked)
            return {}
        parsed = parse(response.text)
        if not parsed:
            raise RuntimeError(
                f"{where} returned text that parsed to nothing for any of "
                f"{record_count} item(s)"
            )
        return parsed

    return call_with_backoff(
        _call,
        max_attempts=retry_cfg.get("max_api_attempts", 6),
        base_backoff_seconds=retry_cfg.get("base_backoff_seconds", 2.0),
        max_backoff_seconds=retry_cfg.get("max_backoff_seconds", 60.0),
    )


def _items_from(raw_text: str, key: str, value_key: str | None, where: str):
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.error("%s returned invalid JSON: %s", where, raw_text[:400])
        return {}
    items = parsed.get(key) if isinstance(parsed, dict) else parsed
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        logger.error("%s returned unexpected JSON shape: %s", where, type(items))
        return {}
    out = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        item_id = item.get("item_id")
        if not item_id:
            continue
        if value_key is None:
            out[str(item_id)] = item
        else:
            value = item.get(value_key)
            if isinstance(value, str) and value.strip():
                out[str(item_id)] = value.strip()
            else:
                logger.info("%s produced nothing for %s: %s", where, item_id,
                            item.get("reason", ""))
    return out


# --------------------------------------------------------------------------

def generate_chunk(items: list, config: dict, prompts_dir: str) -> dict[str, str]:
    """{item_id: english_sentence} for whatever came back usable."""
    if not items:
        return {}
    system_prompt = load_prompt(prompts_dir, "entity_generator.txt")
    user_message = (
        "Write one English sentence for every record in `records` below, "
        "following your instructions exactly.\n"
        'Return a single JSON object of shape {"sentences": [<one object per '
        "input record, in the same order>]}.\n"
        "Do not include anything outside that one JSON object.\n\n"
        f"records = {json.dumps([_payload(i) for i in items], ensure_ascii=False)}"
    )
    return _call_model(
        model_cfg=config["entities"]["generator"], system_prompt=system_prompt,
        user_message=user_message, config=config, where="entity generator",
        parse=lambda t: _items_from(t, "sentences", "english_sentence", "entity generator"),
        record_count=len(items),
    )


def judge_chunk(items: list, sentences: dict, config: dict, prompts_dir: str) -> dict[str, dict]:
    """{item_id: evaluation dict}."""
    if not items:
        return {}
    system_prompt = load_prompt(prompts_dir, "entity_judge.txt")
    records = [{**_payload(i), "english_sentence": sentences[i.item_id]}
               for i in items if i.item_id in sentences]
    if not records:
        return {}
    user_message = (
        "Evaluate every record in `records` below according to your instructions.\n"
        'Return a single JSON object of shape {"evaluations": [<one evaluation '
        "object per input record, in the same order>]}.\n"
        "Do not include anything outside that one JSON object.\n\n"
        f"records = {json.dumps(records, ensure_ascii=False)}"
    )
    return _call_model(
        model_cfg=config["entities"]["judge"], system_prompt=system_prompt,
        user_message=user_message, config=config, where="entity judge",
        parse=lambda t: _items_from(t, "evaluations", None, "entity judge"),
        record_count=len(records),
    )


def check_config(config: dict, prompts_dir: str) -> None:
    """Raise on the main thread, before any spend, for config every chunk would hit."""
    entities_cfg = config["entities"]
    generator = entities_cfg["generator"]["model"]
    judge = entities_cfg["judge"]["model"]
    if generator == judge:
        raise ValueError(
            f"entities.generator.model and entities.judge.model are both {generator!r}; "
            "a model must never judge its own sentences"
        )
    _generation_config(entities_cfg["generator"],
                       load_prompt(prompts_dir, "entity_generator.txt"), "entities.generator")
    _generation_config(entities_cfg["judge"],
                       load_prompt(prompts_dir, "entity_judge.txt"), "entities.judge")
