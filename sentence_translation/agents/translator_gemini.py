"""Gemini translator on Vertex AI, shared by both translation tiers.

Tier 1 translates the whole corpus; Tier 2 re-translates the sentences Tier 1
got wrong. Both use the same prompt and the same parser, so they cannot drift
apart in how they read a translation out of a response -- only the model and
the chunk size differ, and both come from config.

The two tiers deliberately run DIFFERENT models (flash-lite for Tier 1, a
stronger model for Tier 2): a sentence Tier 1 got wrong is a hard case for
that model, and a stronger model is a better bet than rerolling the same one.

Every call is synchronous. Vertex batch prediction does not accept inline
requests -- only GCS or BigQuery sources -- so the orchestrator gets throughput
by running these calls on a thread pool instead.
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

logger = logging.getLogger("agents.translator_gemini")


@functools.lru_cache(maxsize=None)
def load_system_prompt(prompts_dir: str) -> str:
    path = os.path.join(prompts_dir, "translator.txt")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _build_user_message(records: list[dict]) -> str:
    payload = [
        {
            "sentence_id": r["sentence_id"],
            "domain": r["domain"],
            "category": r["category"],
            "word": r["word"],
            "english_sentence": r["english_sentence"],
        }
        for r in records
    ]
    return (
        "Translate every record in `records` below according to your instructions.\n"
        'Return a single JSON object of shape {"translations": [<one object per '
        "input record, in the same order as the input records>]}.\n"
        "Do not include anything outside that one JSON object.\n\n"
        f"records = {json.dumps(payload, ensure_ascii=False)}"
    )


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


def _parse_translations(raw_text: str, records: list[dict]) -> dict[str, str]:
    """Returns {sentence_id: telugu_sentence} for whatever parsed cleanly.
    Records the model dropped or marked FAILED are simply absent -- the caller
    treats a missing sentence_id as an unresolved sentence."""
    parsed, repaired = loads_tolerant(raw_text)
    if parsed is None:
        logger.error("translator returned invalid JSON: %s", raw_text[:500])
        return {}
    if repaired:
        logger.warning("translator emitted unquoted JSON keys; repaired")
    try:
        items = parsed["translations"] if isinstance(parsed, dict) and "translations" in parsed else parsed
    except (KeyError, TypeError):
        logger.error("translator returned unexpected JSON: %s", raw_text[:300])
        return {}

    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        logger.error("translator returned unexpected JSON shape: %s", type(items))
        return {}

    out: dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        sid = item.get("sentence_id")
        # "translation", not "telugu_sentence": the field used to be named for
        # Telugu, and asking a model to translate into Hindi while emitting a
        # key called telugu_sentence made gemini-2.5-flash return the key with
        # an empty value for all 12 escalated sentences in the Hindi pilot.
        # The old name is still accepted so nothing already produced breaks.
        telugu = item.get("translation") or item.get("telugu_sentence")
        if sid and telugu and str(telugu).strip():
            out[str(sid)] = str(telugu).strip()
        elif sid:
            logger.info("translator could not translate %s: %s", sid, item.get("reason", ""))
    return out


def _generation_config(tier_cfg: dict, system_prompt: str, tier: str) -> types.GenerateContentConfig:
    kwargs = dict(
        system_instruction=system_prompt,
        temperature=tier_cfg.get("temperature", 0.0),
        max_output_tokens=tier_cfg.get("max_output_tokens", 8192),
        response_mime_type="application/json",
    )
    thinking = build_thinking_config(tier_cfg, f"translation.{tier}")
    if thinking is not None:
        kwargs["thinking_config"] = thinking
    return types.GenerateContentConfig(**kwargs)


def check_config(config: dict, prompts_dir: str) -> None:
    """Raise now, on the main thread, for anything every chunk would hit: a
    missing prompt file, an unrendered placeholder, or a generation setting the
    SDK rejects."""
    system_prompt = language_registry.render_prompt(
        load_system_prompt(prompts_dir), config["_language"])
    # A surviving placeholder means the prompt would reach the model saying
    # "{{LANGUAGE}}", which produces confident output in the wrong language.
    if "{{" in system_prompt:
        raise ValueError(
            f"translator prompt still has an unrendered placeholder: "
            f"{system_prompt[system_prompt.index('{{'):][:40]!r}")
    for tier in ("tier1", "tier2"):
        _generation_config(config["translation"][tier], system_prompt, tier)


def translate_chunk(records: list[dict], config: dict, prompts_dir: str, tier: str) -> dict[str, str]:
    """Translate one chunk with the model configured for `tier` ("tier1"/"tier2").

    records: [{sentence_id, domain, category, word, english_sentence}, ...].
    Returns {sentence_id: telugu_sentence}.

    Raises only when the CALL fails (after retries), so the orchestrator can
    tell an infrastructure failure -- which must not cost the sentence an
    attempt -- from a model that answered but dropped or refused a sentence.
    Only a genuine refusal (see vertex_client.block_reason) counts as an answer;
    any other empty response is retried like a network failure.
    """
    if not records:
        return {}

    tier_cfg = config["translation"][tier]
    retry_cfg = config.get("retry", {})
    system_prompt = language_registry.render_prompt(
        load_system_prompt(prompts_dir), config["_language"])
    user_message = _build_user_message(records)
    client = get_client(config)

    def _call():
        response = client.models.generate_content(
            model=tier_cfg["model"],
            contents=user_message,
            config=_generation_config(tier_cfg, system_prompt, tier),
        )
        truncated = truncation_reason(response)
        if truncated:
            # Not a refusal and not an answer: retry it, and if it never
            # recovers let the chunk fail so no sentence is charged for it.
            raise RuntimeError(f"{tier} translator {truncated}")
        blocked = block_reason(response)
        if not response.text:
            if blocked is None:
                raise RuntimeError(f"{tier} translator returned an empty response that was not a refusal")
            logger.warning("%s translator refused %d sentence(s): %s", tier, len(records), blocked)
            return {}

        translations = _parse_translations(response.text, records)
        if not translations:
            # Text that yields NOT ONE translation is malformed output, not an
            # answer. A model that really answered names at least one sentence,
            # even when it declines the rest (it reports those per sentence,
            # with a reason, and those still parse).
            #
            # Parsing has to happen in here, inside the retry, because of what
            # the alternative costs. Truncation is the usual cause and
            # truncation_reason catches most of it -- but on 2026-09-18 a
            # gemini-2.5-flash response came back cut off mid-string WITHOUT
            # MAX_TOKENS as its finish reason, so the check above passed it
            # through. Downstream, "no translations" is indistinguishable from
            # "the model dropped every sentence", and all 25 sentences in that
            # chunk were charged an attempt and written off to needs_review for
            # a malformed response that was nobody's fault but the API's.
            raise RuntimeError(
                f"{tier} translator returned text that parsed to no translations "
                f"for any of {len(records)} sentence(s)"
            )
        return translations

    return call_with_backoff(
        _call,
        max_attempts=retry_cfg.get("max_api_attempts", 4),
        base_backoff_seconds=retry_cfg.get("base_backoff_seconds", 2.0),
        max_backoff_seconds=retry_cfg.get("max_backoff_seconds", 30.0),
    )
