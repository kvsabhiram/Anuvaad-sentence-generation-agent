"""Vertex (and, for ks-IN/brx-IN, Sarvam) calls for the chat extension:
generate seed-styled phrases, then score them.

Mirrors entities/agent.py: reuses agents/vertex_client.py and
pipeline/retry.py unchanged, so the same failure taxonomy (transient vs
permanent vs code-bug) holds here too. Two independent model/prompt pairs --
"general" and "offensive" -- selected per call by `dataset`, because mixing
them into one batch would mean a safety refusal on one dataset blocking the
other's chunk.

Two generation PATHS, selected by `language.provider`:

  gemini  (17 languages) Gemini writes the target-language sentence
          directly, per chat/languages.py's Language profile.

  sarvam  (ks-IN, brx-IN) sarvam-translate:v1 cannot creatively generate --
          it only translates existing text. So Gemini writes English
          paraphrases of the seed meaning first (prompts/chat_paraphrase_*),
          and Sarvam translates each one into the target language. NO JUDGE
          CALL on this path (see chat/run.py::_accept_unjudged) -- every
          candidate that survives structural validation + dedup is accepted
          on that alone, same as the main corpus's own precedent for these
          two languages. No batching/adaptive-backoff here either, unlike
          sentence_translation/agents/translator_sarvam.py: at chat's scale
          (hundreds to a few thousand calls per language) one sentence per
          request is the simpler, adequate trade.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import threading
import time

import requests
from google.genai import types

import chat.languages as languages
from agents.vertex_client import (
    block_reason,
    build_thinking_config,
    get_client,
    truncation_reason,
)
from pipeline.retry import call_with_backoff, is_permanent

logger = logging.getLogger("chat.agent")

_GENERATOR_PROMPTS = {"general": "chat_generator.txt", "offensive": "chat_offensive_generator.txt"}
_JUDGE_PROMPTS = {"general": "chat_judge.txt", "offensive": "chat_offensive_judge.txt"}
_PARAPHRASE_PROMPTS = {"general": "chat_paraphrase_general_en.txt",
                       "offensive": "chat_paraphrase_offensive_en.txt"}


@functools.lru_cache(maxsize=None)
def load_prompt(prompts_dir: str, name: str) -> str:
    with open(os.path.join(prompts_dir, name), "r", encoding="utf-8") as f:
        return f.read()


def _generation_config(cfg: dict, system_prompt: str, where: str) -> types.GenerateContentConfig:
    kwargs = dict(
        system_instruction=system_prompt,
        max_output_tokens=cfg.get("max_output_tokens", 8192),
        response_mime_type="application/json",
    )
    if cfg.get("temperature") is not None:
        kwargs["temperature"] = cfg["temperature"]
    thinking = build_thinking_config(cfg, where)
    if thinking is not None:
        kwargs["thinking_config"] = thinking
    return types.GenerateContentConfig(**kwargs)


def _seed_payload(item, language: languages.Language) -> dict:
    """Only the seed's own language (today, only te-IN) sends seed_source/
    seed_transliteration as a style anchor. Sending Telugu wording to a Hindi
    or Tamil run would bias generation toward the wrong language; every other
    run works from the English meaning alone."""
    native = language.code == "te-IN"
    return {
        "seed_id": item.seed_id,
        "seed_source": item.seed_source if native else None,
        "seed_transliteration": item.seed_transliteration if native else None,
        "seed_target": item.seed_target,
    }


def _call_model(*, model_cfg: dict, system_prompt: str, user_message: str,
                config: dict, where: str, parse, record_count: int):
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


def _parse_generation(raw_text: str, where: str) -> dict[str, list[dict]]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.error("%s returned invalid JSON: %s", where, raw_text[:400])
        return {}
    results = parsed.get("results") if isinstance(parsed, dict) else parsed
    if isinstance(results, dict):
        results = [results]
    if not isinstance(results, list):
        logger.error("%s returned unexpected JSON shape: %s", where, type(results))
        return {}
    out: dict[str, list[dict]] = {}
    for entry in results:
        if not isinstance(entry, dict):
            continue
        seed_id = entry.get("seed_id")
        if not seed_id:
            continue
        sentences = entry.get("sentences")
        if isinstance(sentences, list):
            # Each element must be a {"source", "transliteration", "target"}
            # object -- the model occasionally emits a bare string for one
            # entry instead (still valid JSON, so json.loads lets it through).
            # Downstream code calls .get() on every candidate unconditionally;
            # one non-dict entry crashed the entire process rather than just
            # being dropped as one bad candidate (confirmed 2026-12-01: an
            # AttributeError here killed mr-IN and sd-IN outright on every
            # relaunch, since the same malformed shape recurred).
            bad = [s for s in sentences if not isinstance(s, dict)]
            if bad:
                logger.warning("%s: %s returned %d non-object sentence(s), dropped: %s",
                               where, seed_id, len(bad), bad[:3])
            sentences = [s for s in sentences if isinstance(s, dict)]
        if sentences:
            out[str(seed_id)] = sentences
        else:
            logger.info("%s produced nothing for %s: %s", where, seed_id, entry.get("reason", ""))
    return out


# --------------------------------------------------------------------------
# Sarvam: English -> {ks-IN, brx-IN}. Deliberately minimal -- see module
# docstring for why no batching/adaptive-backoff.
# --------------------------------------------------------------------------

_SARVAM_ENDPOINT = "https://api.sarvam.ai/translate"
_SARVAM_MODEL = "sarvam-translate:v1"
_SARVAM_KEY_PLACEHOLDER = {"sk_...", "sk_xxx", "sk_your_key_here", "<your-key>"}

_sarvam_throttle_lock = threading.Lock()
_sarvam_next_at = 0.0


def _sarvam_api_key() -> str:
    """Shape validation, not just presence -- ported from
    sentence_translation/agents/translator_sarvam.py::_api_key(), which found
    (2026-11-03) that a whole `export SARVAM_API_KEY=...` shell snippet can
    get captured as the value: non-empty, so a presence-only check passes it,
    and every retry then fails for 2+ minutes logging what looks like a
    network problem. Checked here instead, once, with a message that says
    what's actually wrong."""
    raw = os.environ.get("SARVAM_API_KEY")
    if raw is None or not raw.strip():
        raise RuntimeError(
            "SARVAM_API_KEY is not set. Export it before running:\n"
            "    export SARVAM_API_KEY='sk_...'    # the real key, not this text\n"
            "It is read from the environment deliberately -- do not put it in "
            "config/chat.yaml, which is tracked by git."
        )
    key = raw.strip()
    if key in _SARVAM_KEY_PLACEHOLDER:
        raise RuntimeError(
            f"SARVAM_API_KEY is still the placeholder from the example ({key!r}), "
            "not a real key. Export the actual value."
        )
    if any(ch.isspace() for ch in key):
        lines = key.splitlines()
        raise RuntimeError(
            f"SARVAM_API_KEY contains whitespace ({len(key)} characters)"
            + (f" and spans {len(lines)} lines, so it looks like a whole shell "
               "command was captured rather than just the key" if len(lines) > 1 else "")
            + " -- re-export it with only the key in quotes."
        )
    if len(key) < 16:
        raise RuntimeError(f"SARVAM_API_KEY is only {len(key)} characters, too short to be real.")
    return key


def _sarvam_throttle(requests_per_minute: int) -> None:
    """Process-wide pacing: Sarvam's limit is per ACCOUNT, not per key, so
    every worker thread shares one bucket."""
    global _sarvam_next_at
    min_interval = 60.0 / max(1, requests_per_minute)
    with _sarvam_throttle_lock:
        now = time.monotonic()
        sleep_for = max(0.0, _sarvam_next_at - now)
        _sarvam_next_at = max(now, _sarvam_next_at) + min_interval
    if sleep_for > 0:
        time.sleep(sleep_for)


def _sarvam_post(text: str, target_code: str, key: str, timeout: float) -> str:
    response = requests.post(
        _SARVAM_ENDPOINT,
        headers={"api-subscription-key": key, "Content-Type": "application/json"},
        json={
            "input": text,
            "source_language_code": "en-IN",
            "target_language_code": target_code,
            "model": _SARVAM_MODEL,
            "mode": "formal",
            # International numerals, matching the main corpus's Sarvam path --
            # chat has no digit-preservation rule to protect but staying
            # consistent avoids a second numeral convention in this project.
            "numerals_format": "international",
        },
        timeout=timeout,
    )
    if response.status_code == 200:
        translated = (response.json() or {}).get("translated_text") or ""
        if not translated.strip():
            raise RuntimeError("sarvam returned an empty translated_text")
        return translated
    body = response.text[:300]
    # Matched by pipeline.retry.is_permanent -- see its _PERMANENT_ERROR_MARKERS.
    if response.status_code == 402:
        raise RuntimeError(f"sarvam insufficient_quota_error (402): credits exhausted -- {body}")
    if response.status_code == 403:
        raise RuntimeError(f"sarvam forbidden (403): api key not valid -- {body}")
    raise RuntimeError(f"sarvam HTTP {response.status_code}: {body}")


def _sarvam_translate_one(text: str, target_code: str, config: dict) -> str:
    key = _sarvam_api_key()
    sarvam_cfg = config.get("sarvam", {})
    retry_cfg = config.get("retry", {})
    timeout = float(sarvam_cfg.get("timeout_seconds", 30))

    def _call():
        _sarvam_throttle(int(sarvam_cfg.get("requests_per_minute", 20)))
        return _sarvam_post(text, target_code, key, timeout)

    return call_with_backoff(
        _call,
        max_attempts=retry_cfg.get("max_api_attempts", 6),
        base_backoff_seconds=retry_cfg.get("base_backoff_seconds", 2.0),
        max_backoff_seconds=retry_cfg.get("max_backoff_seconds", 60.0),
    )


def _generate_chunk_via_sarvam(items: list, config: dict, prompts_dir: str,
                               dataset: str, language: languages.Language) -> dict[str, list[dict]]:
    """English paraphrase (Gemini) -> translate each (Sarvam). Returns the
    same shape generate_chunk always returns; `transliteration` is left None
    -- there is none yet -- for the judge to fill in (see prompts/chat_judge.txt
    and chat/run.py::_apply_judge_results)."""
    where = f"chat {dataset} generator (english paraphrase for sarvam)"
    system_prompt = load_prompt(prompts_dir, _PARAPHRASE_PROMPTS[dataset])
    n = config["chat"]["sentences_requested_per_seed"]
    user_message = (
        f"Write {n} new sentences for every seed record in `records` below, "
        "following your instructions exactly.\n"
        'Return a single JSON object of shape {"results": [<one object per '
        'input record, in the same order, shaped {"seed_id": ..., "sentences": '
        '[{"source": ..., "transliteration": ..., "target": ...}, ...]}>]}.\n'
        "Do not include anything outside that one JSON object.\n\n"
        f"records = {json.dumps([_seed_payload(i, language) for i in items], ensure_ascii=False)}"
    )
    cfg = config["chat"][dataset]["generator"]
    english_results = _call_model(
        model_cfg=cfg, system_prompt=system_prompt, user_message=user_message,
        config=config, where=where,
        parse=lambda t: _parse_generation(t, where),
        record_count=len(items),
    )

    out: dict[str, list[dict]] = {}
    for seed_id, en_candidates in english_results.items():
        kept = []
        for en_cand in en_candidates:
            english_text = en_cand.get("source") or en_cand.get("target")
            if not english_text:
                continue
            try:
                translated = _sarvam_translate_one(english_text, language.code, config)
            except Exception as exc:  # noqa: BLE001 - permanent vs per-candidate drop, below
                if is_permanent(exc):
                    raise
                logger.warning("sarvam translate dropped a candidate for %s: %s", seed_id, exc)
                continue
            kept.append({"source": translated, "transliteration": None,
                        "target": en_cand.get("target", english_text)})
        if kept:
            out[seed_id] = kept
    return out


# --------------------------------------------------------------------------
# generation / judging entrypoints
# --------------------------------------------------------------------------

def generate_chunk(items: list, config: dict, prompts_dir: str, dataset: str,
                   language: languages.Language) -> dict[str, list[dict]]:
    """{seed_id: [{"source", "transliteration", "target"}, ...]} for whatever
    came back usable."""
    if not items:
        return {}
    if language.provider == "sarvam":
        return _generate_chunk_via_sarvam(items, config, prompts_dir, dataset, language)

    cfg = config["chat"][dataset]["generator"]
    where = f"chat {dataset} generator ({language.code})"
    system_prompt = languages.render_prompt(load_prompt(prompts_dir, _GENERATOR_PROMPTS[dataset]), language)
    n = config["chat"]["sentences_requested_per_seed"]
    user_message = (
        f"Write {n} new sentences for every seed record in `records` below, "
        "following your instructions exactly.\n"
        'Return a single JSON object of shape {"results": [<one object per '
        'input record, in the same order, shaped {"seed_id": ..., "sentences": '
        '[{"source": ..., "transliteration": ..., "target": ...}, ...]}>]}.\n'
        "Do not include anything outside that one JSON object.\n\n"
        f"records = {json.dumps([_seed_payload(i, language) for i in items], ensure_ascii=False)}"
    )
    return _call_model(
        model_cfg=cfg, system_prompt=system_prompt, user_message=user_message,
        config=config, where=where,
        parse=lambda t: _parse_generation(t, where),
        record_count=len(items),
    )


def _parse_judge(raw_text: str, where: str) -> dict[str, dict]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.error("%s returned invalid JSON: %s", where, raw_text[:400])
        return {}
    evaluations = parsed.get("evaluations") if isinstance(parsed, dict) else parsed
    if isinstance(evaluations, dict):
        evaluations = [evaluations]
    if not isinstance(evaluations, list):
        logger.error("%s returned unexpected JSON shape: %s", where, type(evaluations))
        return {}
    out: dict[str, dict] = {}
    for entry in evaluations:
        if isinstance(entry, dict) and entry.get("seed_id"):
            out[str(entry["seed_id"])] = entry
    return out


def judge_chunk(chunk: list[dict], config: dict, prompts_dir: str, dataset: str,
                language: languages.Language) -> dict[str, dict]:
    """chunk: [{"seed_id", "seed_source", "seed_target", "candidates": [...]}].
    Returns {seed_id: {"results": [{"item_id", ...scores..., "transliteration"?}, ...]}}.
    The judge always sees the TARGET language's own profile, regardless of
    which generation path produced the candidate -- judging happens on the
    final target-language text either way."""
    if not chunk:
        return {}
    cfg = config["chat"][dataset]["judge"]
    where = f"chat {dataset} judge ({language.code})"
    system_prompt = languages.render_prompt(load_prompt(prompts_dir, _JUDGE_PROMPTS[dataset]), language)
    payload = [{
        "seed_id": c["seed_id"],
        "seed_source": c["seed_source"],
        "seed_target": c["seed_target"],
        # .get(), not ["..."]: a candidate missing `transliteration` entirely
        # (not even null -- the key just absent) is a malformed-but-still-a-
        # dict generator response. Confirmed 2026-12-01: this exact shape
        # crashed sd-IN's whole process with a KeyError rather than being
        # treated as "no transliteration yet", which .get() already handles
        # correctly everywhere else (validate.py, run.py).
        "candidates": [{"item_id": s.get("item_id"), "source": s.get("source"),
                        "transliteration": s.get("transliteration"), "target": s.get("target")}
                       for s in c["candidates"]],
    } for c in chunk]
    user_message = (
        "Evaluate every seed record in `records` below according to your instructions.\n"
        'Return a single JSON object of shape {"evaluations": [<one evaluation '
        'object per input record, in the same order, shaped {"seed_id": ..., '
        '"results": [<one scored object per candidate>]}>]}.\n'
        "Do not include anything outside that one JSON object.\n\n"
        f"records = {json.dumps(payload, ensure_ascii=False)}"
    )
    return _call_model(
        model_cfg=cfg, system_prompt=system_prompt, user_message=user_message,
        config=config, where=where,
        parse=lambda t: _parse_judge(t, where),
        record_count=len(chunk),
    )


def check_config(config: dict, prompts_dir: str, language: languages.Language) -> None:
    """Raise on the main thread, before any spend, for config every chunk would hit."""
    for dataset in ("general", "offensive"):
        cfg = config["chat"][dataset]
        gen_model = cfg["generator"]["model"]

        if language.provider == "sarvam":
            # No judge call on this path (see chat/run.py::_accept_unjudged),
            # so the generator/judge-model-collision invariant and the judge
            # prompt are both moot -- checking either would validate dead code.
            gen_prompt = load_prompt(prompts_dir, _PARAPHRASE_PROMPTS[dataset])
            _generation_config(cfg["generator"], gen_prompt, f"chat.{dataset}.generator")
            continue

        judge_model = cfg["judge"]["model"]
        if gen_model == judge_model:
            raise ValueError(
                f"chat.{dataset}.generator.model and chat.{dataset}.judge.model are "
                f"both {gen_model!r}; a model must never judge its own sentences"
            )
        gen_prompt = languages.render_prompt(load_prompt(prompts_dir, _GENERATOR_PROMPTS[dataset]), language)
        if "{{" in gen_prompt:
            raise ValueError(
                f"chat.{dataset} generator prompt still has an unrendered placeholder: "
                f"{gen_prompt[gen_prompt.index('{{'):][:40]!r}")
        judge_prompt = languages.render_prompt(load_prompt(prompts_dir, _JUDGE_PROMPTS[dataset]), language)
        if "{{" in judge_prompt:
            raise ValueError(
                f"chat.{dataset} judge prompt still has an unrendered placeholder: "
                f"{judge_prompt[judge_prompt.index('{{'):][:40]!r}")
        _generation_config(cfg["generator"], gen_prompt, f"chat.{dataset}.generator")
        _generation_config(cfg["judge"], judge_prompt, f"chat.{dataset}.judge")
    if language.provider == "sarvam":
        _sarvam_api_key()
