"""Sarvam translator, for the languages Gemini cannot reach.

Same surface as agents/translator_gemini.translate_chunk, so the orchestrator
dispatches on provider and nothing else changes.

HOW THIS DIFFERS FROM THE GEMINI PATH, AND WHY IT MATTERS
---------------------------------------------------------
Sarvam's POST /translate takes one string and returns one string. There is no
system prompt. That removes three things the Gemini path relies on:

1. ENTITY RULES CANNOT BE INSTRUCTED (see agents/entity_masking.py). Gemini is *told* to keep URLs, emails and
   IDs byte-identical, which is how 12 of 13 shipped languages hold
   100.000% entity preservation. Here there is nobody to tell. Entities are
   therefore masked to placeholders before the call and restored after, and a
   sentence whose placeholders do not all come back intact is DROPPED from the
   result rather than returned with a mangled entity. Dropping sends it to
   retry/unresolved, which is the safe direction to fail.

2. NO JSON, SO NO JSON BUGS. A plain string cannot be truncated mid-object or
   come back with unquoted keys. The whole failure class behind the 75
   livelocked sentences is structurally absent here.

3. TIER-2 ESCALATION IS A NO-OP AND IS REFUSED. sarvam-translate:v1 is the only
   model covering these languages, supports formal mode only, and is
   deterministic. Re-sending the same sentence to the same model with the same
   settings returns the same bytes -- exactly the livelock already seen in
   as/ne/od, where re-running produced byte-identical failures 18 attempts
   running. So tier2 on this provider raises instead of pretending to escalate.
   Configure tier2 to a DIFFERENT provider where one reaches the language
   (Gemini handles sd-IN), or leave tier 2 off entirely -- ks-IN and brx-IN
   have no second provider at all.

Numerals are pinned to `international`. Sarvam can return native digits, and
validation.digits_preserved() compares digit runs between the English source
and the translation -- native numerals would fail every sentence carrying a
number while looking like a translation problem.

The API key is read from SARVAM_API_KEY and is never written to disk or logged.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time

import requests

from agents.entity_masking import (
    mask_entities_for_translation,
    restore_entities,
    split_unresolved,
)
from pipeline.retry import call_with_backoff, interruptible_sleep

logger = logging.getLogger("agents.translator_sarvam")

ENDPOINT = "https://api.sarvam.ai/translate"
MODEL = "sarvam-translate:v1"
# sarvam-translate:v1 accepts 2000 characters. The corpus averages 76 and peaks
# near 101, so this is a guard against a malformed record, not a real limit.
MAX_INPUT_CHARS = 2000

# Target codes sarvam-translate:v1 covers. The registry already uses Sarvam's
# own spellings, so no mapping table -- but an unsupported code must fail at
# startup, not 40,000 sentences into a run.
SUPPORTED = frozenset({
    "as-IN", "bn-IN", "brx-IN", "doi-IN", "en-IN", "gu-IN", "hi-IN", "kn-IN",
    "kok-IN", "ks-IN", "mai-IN", "ml-IN", "mni-IN", "mr-IN", "ne-IN", "od-IN",
    "pa-IN", "sa-IN", "sat-IN", "sd-IN", "ta-IN", "te-IN", "ur-IN",
})

# sd-IN is deliberately absent from any recommendation to use this provider:
# measured, sarvam-translate:v1 returned Sindhi in DEVANAGARI for 7 of 8
# sentences and Perso-Arabic for 1, and the model exposes neither output_script
# nor transliteration. It stays in SUPPORTED because the API does accept it;
# config/languages.yaml records why it must not be routed here.


# The literal placeholder from every example of the export line. Pasting the
# example unchanged sets the variable to this, which is not a missing key and so
# passed every check there used to be.
_KEY_PLACEHOLDER = {"sk_...", "sk_xxx", "sk_your_key_here", "<your-key>"}


def _api_key() -> str:
    """The Sarvam key, validated for SHAPE as well as presence.

    Presence alone is not enough, and the ks-IN run of 2026-11-03 12:15 is why.
    The variable held an entire three-line shell block -- `cd ...\nexport
    SARVAM_API_KEY=sk_...\nsetsid nohup python3 ...` -- because the whole
    snippet was captured as the value. It was non-empty, so the old check
    passed; .strip() only touches the ENDS, so the embedded newlines survived;
    and `requests` then refused it as a header value once per attempt, four
    attempts per chunk, for two and a half minutes, logging a retry warning
    each time and translating nothing. The failure was reported as a transient
    network problem because that is the shape it arrived in.

    TWO things are therefore checked here rather than at the HTTP layer:

      * Shape, so an unusable value fails ONCE on the main thread with a
        message that says what is wrong, instead of being retried forever as if
        the network were flaky.

      * That the value never reaches a header at all -- because when `requests`
        rejects one it puts THE WHOLE VALUE in the exception text, and that
        exception is logged. With a real key, the previous behaviour would have
        written the secret into logs/ks-IN.run.log in cleartext on every retry.
        The messages below deliberately report only the length and the fault.
    """
    raw = os.environ.get("SARVAM_API_KEY")
    if raw is None or not raw.strip():
        raise RuntimeError(
            "SARVAM_API_KEY is not set. Export it before running:\n"
            "    export SARVAM_API_KEY='sk_...'    # the real key, not this text\n"
            "It is read from the environment deliberately -- do not put it in "
            "config.yaml, which is tracked by git."
        )
    key = raw.strip()
    # Nothing below ever includes `key` itself.
    if key in _KEY_PLACEHOLDER:
        raise RuntimeError(
            "SARVAM_API_KEY is still the placeholder from the example "
            f"({key!r}), not a real key. Export the actual value."
        )
    if any(ch.isspace() for ch in key):
        lines = key.splitlines()
        hint = (f" It spans {len(lines)} lines, so it looks like a whole shell "
                "command was captured rather than just the key -- re-export it "
                "with only the key in quotes."
                if len(lines) > 1 else
                " It contains a space or tab.")
        raise RuntimeError(
            f"SARVAM_API_KEY contains whitespace ({len(key)} characters)."
            f"{hint}\n"
            "    export SARVAM_API_KEY='sk_...'\n"
            "(The value is not shown here on purpose: it would be written to "
            "the log, and on a request failure the HTTP layer puts the whole "
            "header value in its error message.)"
        )
    if len(key) < 16:
        raise RuntimeError(
            f"SARVAM_API_KEY is only {len(key)} characters, too short to be a "
            "real key. Check what was exported."
        )
    if not key.startswith("sk_"):
        # A warning, not a refusal: the key format is Sarvam's to change, and
        # refusing a valid future key would be worse than running with a note.
        logger.warning("SARVAM_API_KEY does not start with 'sk_' (%d "
                       "characters). Continuing, but check it is the right "
                       "value if requests come back unauthorized.", len(key))
    return key


class _Throttle:
    """Process-wide request pacing. Sarvam's limit is per ACCOUNT, not per key,
    so every worker thread shares one bucket -- a per-thread limiter would
    multiply the configured rate by the pool size and collect 429s. It is also
    why running three languages at once finishes no sooner than running them in
    sequence: they share this budget."""

    def __init__(self, per_minute: int) -> None:
        self._min_interval = 60.0 / max(1, per_minute)
        self._lock = threading.Lock()
        self._next_at = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next_at - now)
            self._next_at = max(now, self._next_at) + self._min_interval
        if sleep_for > 0:
            # interruptible: this single sleep can legitimately be several
            # minutes once requests queue up, and on an abort shutdown(wait=True)
            # would wait out every one of them.
            interruptible_sleep(sleep_for)


_throttle: _Throttle | None = None
_throttle_lock = threading.Lock()


def _get_throttle(config: dict) -> _Throttle:
    global _throttle
    with _throttle_lock:
        if _throttle is None:
            rpm = int(config.get("sarvam", {}).get("requests_per_minute", 60))
            logger.info("sarvam throttle: %d requests/minute (account-wide)", rpm)
            _throttle = _Throttle(rpm)
    return _throttle


def _post(english: str, target: str, key: str, timeout: float) -> str:
    response = requests.post(
        ENDPOINT,
        headers={"api-subscription-key": key, "Content-Type": "application/json"},
        json={
            "input": english,
            "source_language_code": "en-IN",
            "target_language_code": target,
            "model": MODEL,
            "mode": "formal",
            # See the module docstring: native digits would fail
            # validation.digits_preserved on every sentence holding a number.
            "numerals_format": "international",
        },
        timeout=timeout,
    )
    if response.status_code == 200:
        text = (response.json() or {}).get("translated_text") or ""
        if not text.strip():
            # Answered with nothing. Retry it rather than record an empty
            # translation, and let the chunk fail if it never recovers.
            raise RuntimeError("sarvam returned an empty translated_text")
        return text
    body = response.text[:300]
    # 402/403 are permanent: no amount of backoff produces credits or a valid
    # key, and the markers below are matched by pipeline.retry.is_permanent so
    # the run aborts loudly instead of burning the retry budget.
    if response.status_code == 402:
        raise RuntimeError(f"sarvam insufficient_quota_error (402): credits exhausted -- {body}")
    if response.status_code == 403:
        raise RuntimeError(f"sarvam forbidden (403): api key not valid -- {body}")
    # 429 and 5xx are transient and fall through to backoff.
    raise RuntimeError(f"sarvam HTTP {response.status_code}: {body}")


def check_config(config: dict, prompts_dir: str) -> None:
    """Fail on the main thread for anything every chunk would hit."""
    _api_key()
    code = config["_language"].code
    if code not in SUPPORTED:
        raise ValueError(
            f"{code} is not supported by {MODEL}. Supported: "
            f"{', '.join(sorted(SUPPORTED))}"
        )
    # The hazard is re-rolling the SAME deterministic model, not this provider
    # appearing on tier 2 at all. A genuinely different vendor behind tier 2
    # would be real escalation; Sarvam behind Sarvam is the livelock seen in
    # as/ne/od, where re-running produced byte-identical failures 18 attempts
    # running.
    providers = {tier: (config["translation"].get(tier) or {}).get("provider")
                 for tier in ("tier1", "tier2")
                 if config["translation"].get(tier)}
    if providers.get("tier1") == "sarvam" and providers.get("tier2") == "sarvam":
        raise ValueError(
            f"both tiers use provider 'sarvam', which cannot escalate: {MODEL} "
            f"is the only model covering {code}, supports formal mode only, and "
            "returns the same bytes for the same input -- so tier 2 would "
            "re-roll the model that just failed. ks-IN and brx-IN have no "
            "other provider at all, so leave tier 2 off and configure a "
            "single tier with max_attempts_per_sentence: 1."
        )


# Sentence separator for batching several sentences into one request.
#
# /translate takes ONE string and returns ONE string, so batching means joining
# sentences with a marker and splitting the result back. That is only safe
# because the marker form is measured, not assumed:
# tools/probe_sarvam_placeholders.py put nine candidate forms through up to six
# placeholders per sentence and "[[N]]" survived every one byte-identical.
#
# 'S' keeps it disjoint from the entity placeholders, whose regex matches
# digits only -- "[[S3]]" can never be mistaken for entity "[[3]]".
#
# At the corpus's 76-character mean this packs ~23 sentences into the
# 2,000-character limit, turning 50 requests/minute into ~1,150 sentences a
# minute: 66.7 hours for a language becomes under 3.
_SENTENCE_MARKER = "[[S{i}]]"
_SENTENCE_MARKER_RE = re.compile(r"\[\[S(\d+)\]\]")
_MARKER_OVERHEAD = 10  # "[[S99]] " plus a separating space

# --- adaptive batch size ----------------------------------------------------
#
# `sarvam.batch_size` is a CEILING, not a promise. Measured, batches of 20, of
# 12 and of 4 have all come back with their sentence markers rewritten, so the
# size that survives is a property of this account and this model on the day,
# not something a config file can know in advance.
#
# A batch that loses its markers is SAFE -- _split_batch refuses to guess and
# the caller re-sends one sentence at a time -- but it is not free, and the
# arithmetic of when it is worth it is exact rather than a matter of taste.
# For a batch of n with a marker-survival rate p:
#
#     a surviving batch  ..... 1 request      for n sentences
#     a failed batch ......... 1 + n requests for n sentences
#     expected requests/sentence = [p + (1 - p)(1 + n)] / n
#
# which is below 1 -- i.e. batching beats not batching -- exactly when
#
#     p > 1 / n
#
# So at n=4 batching pays above a 25% survival rate, and at n=2 above 50%. That
# is the rule used below, and it is why the first version of this was wrong.
#
# WHAT THE FIRST VERSION GOT WRONG, measured on the 19:47 ks-IN run: it stepped
# down after 3 CONSECUTIVE failures. Over 80 seconds that run logged 12 failed
# batches of 4 and stepped down exactly once, because successes in between kept
# resetting the streak. A consecutive-failure rule cannot see a 40% survival
# rate -- the regime that actually matters, since 1/n sits right in it -- and
# under-reacts for as long as the two interleave. A RATE over a window sees it.
#
# The survival count is also logged, periodically and on every step. Without
# that, the one number that decides whether batching pays is invisible: the old
# version logged only failures, so a 40% survival rate and a 0% survival rate
# produced the same log, and the 12-failure run above cannot be read either way
# after the fact.
#
# The size never climbs back. Re-learning the same fact costs real requests, and
# a batch that survives at a larger size proves only that this one response did.
#
# State is per PROCESS, not per language: two languages run as two processes and
# learn separately, which is right -- Kashmiri is Perso-Arabic and Bodo is
# Devanagari, and the markers need not fare the same in both. A chunk already
# packed keeps its packing, so a reduction takes effect within one chunk.
# A step down is PERMANENT for the run, so the bar for taking one has to be
# evidence and not noise. Measured on the ks-IN run of 2026-11-03, which is why
# these are what they are:
#
#   batch 4 held 38-44% survival over 200 batches, comfortably above its 25%
#   break-even -- and was then thrown away by a run of 10 consecutive failures.
#   At a 58% failure rate P(ten in a row) = 0.43%, and 200 batches hold 191
#   overlapping windows, so the expected number of such runs is 0.82. The
#   streak rule was MORE LIKELY THAN NOT to fire on a configuration it had
#   itself measured working, and it cost about 1.1 days on that language.
#
# So the streak is now only a PRE-SAMPLE shortcut: it exists to kill a size that
# is plainly dead without waiting out the full sample, and once there is a real
# sample the measured rate is the only thing that decides. After _MIN_SAMPLE a
# losing streak is just variance and is ignored.
_MIN_SAMPLE = 40          # batches at a size before its rate is believed
_HOPELESS_STREAK = 10     # a shortcut BEFORE that sample exists, never after
_REPORT_EVERY = 50        # batches between survival-rate log lines

_batch_lock = threading.Lock()
_batch_size_now: int | None = None
_batch_tried = 0          # batches attempted at the CURRENT size
_batch_survived = 0       # ... of which the markers came back intact
_batch_streak = 0         # consecutive failures, for the hopeless fast path
_batch_seen = 0           # batches since the last report, for logging only


def _effective_batch_size(configured: int) -> int:
    """The batch size to use now: `configured`, or lower if that has been earned."""
    global _batch_size_now
    with _batch_lock:
        if _batch_size_now is None:
            _batch_size_now = max(1, configured)
        return _batch_size_now


def _note_batch_outcome(markers_survived: bool) -> None:
    """Record one batched response, stepping the size down once it stops paying."""
    global _batch_size_now, _batch_tried, _batch_survived, _batch_streak, _batch_seen
    with _batch_lock:
        if _batch_size_now is None or _batch_size_now <= 1:
            return
        size = _batch_size_now
        _batch_tried += 1
        _batch_seen += 1
        if markers_survived:
            _batch_survived += 1
            _batch_streak = 0
        else:
            _batch_streak += 1

        if _batch_seen >= _REPORT_EVERY:
            logger.info("sarvam batching: %d of %d batches of %d survived "
                        "(%.0f%%; it pays above %.0f%%)",
                        _batch_survived, _batch_tried, size,
                        100.0 * _batch_survived / _batch_tried, 100.0 / size)
            _batch_seen = 0

        # Laplace-smoothed, so a thin or unlucky sample cannot force a
        # permanent step down: +1 success and +1 failure pulls a small sample
        # toward "keep", which is the recoverable direction when the decision
        # only goes one way. At the exact break-even (10 of 40 at n=4) it reads
        # 11/42 = 26% and keeps batching, as it should.
        rate = (_batch_survived + 1) / (_batch_tried + 2)
        # A streak only counts while there is no sample to contradict it.
        hopeless = (_batch_streak >= _HOPELESS_STREAK
                    and _batch_tried < _MIN_SAMPLE)
        if not hopeless and (_batch_tried < _MIN_SAMPLE or rate > 1.0 / size):
            return

        _batch_size_now = max(1, size // 2)
        why = (f"{_batch_streak} failures running before any sample existed"
               if hopeless else
               f"{_batch_survived}/{_batch_tried} survived = {rate:.0%} smoothed, "
               f"at or below the {1.0 / size:.0%} a batch of {size} needs to pay")
        if _batch_size_now == 1:
            logger.warning(
                "sarvam batching: %s -- BATCHING OFF for the rest of this run, "
                "one sentence per request. No translation was lost: every failed "
                "batch was re-sent individually.", why)
        else:
            logger.warning("sarvam batching: %s -- batch size reduced to %d.",
                           why, _batch_size_now)
        _batch_tried = _batch_survived = _batch_streak = _batch_seen = 0


def _batch_stats() -> tuple[int | None, int, int]:
    """(current size, batches tried at it, batches survived). For tests and logs."""
    with _batch_lock:
        return _batch_size_now, _batch_tried, _batch_survived


def _reset_batch_state() -> None:
    """Forget what was learned. For tests only -- a run learns once."""
    global _batch_size_now, _batch_tried, _batch_survived, _batch_streak, _batch_seen
    with _batch_lock:
        _batch_size_now = None
        _batch_tried = _batch_survived = _batch_streak = _batch_seen = 0


def _pack(items: list[tuple], max_chars: int, max_items: int,
          max_tokens: int = 12) -> list[list[tuple]]:
    """Group (sid, masked, mapping) triples into request-sized batches.

    Budgets on BRACKET-TOKEN COUNT as well as characters, which characters
    alone miss. Measured on 2026-10-31: a batch of 10 entity-heavy sentences
    carried 10 sentence markers plus ~30 entity placeholders -- about 40 tokens
    in 1,500 characters -- and the markers did not survive. The placeholder
    probe had only ever validated six in one request.

    So a sentence's cost is 1 for its own marker plus 1 per entity it carries.
    Entity-free sentences, which are 79% of the corpus (158,490 of 200,165),
    pack `max_tokens` at a time; a 6-entity sentence takes 7 slots and batches
    shrink accordingly. The pathological rows end up alone, which is exactly
    the old one-per-request behaviour and no worse than it.
    """
    batches, current, size, tokens = [], [], 0, 0
    for item in items:
        cost = len(item[1]) + _MARKER_OVERHEAD
        tok = 1 + len(item[2])
        if current and (size + cost > max_chars
                        or len(current) >= max_items
                        or tokens + tok > max_tokens):
            batches.append(current)
            current, size, tokens = [], 0, 0
        current.append(item)
        size += cost
        tokens += tok
    if current:
        batches.append(current)
    return batches


def _split_batch(text: str, expected: int) -> list[str] | None:
    """Split a batched response back into `expected` segments, or None.

    None means the markers did not come back intact, and the caller must fall
    back to one sentence per request rather than guess. Mis-pairing sentence 7's
    translation with sentence 8's source would be invisible downstream: both are
    fluent, both are in the right script, and every automated check would pass.
    That is the one failure this whole design has to make impossible.
    """
    found = list(_SENTENCE_MARKER_RE.finditer(text))
    if len(found) != expected:
        return None
    if [int(m.group(1)) for m in found] != list(range(expected)):
        return None  # dropped, duplicated or reordered
    segments = []
    for i, match in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else len(text)
        segments.append(text[match.end():end].strip())
    if any(not s for s in segments):
        return None  # a marker survived but its sentence did not
    return segments


def translate_chunk(records: list[dict], config: dict, prompts_dir: str,
                    tier: str) -> dict[str, str]:
    """Translate one chunk via Sarvam. Returns {sentence_id: translation}.

    `prompts_dir` is unused -- Sarvam takes no prompt -- and is accepted only
    to keep the signature identical to the Gemini translator.

    Raises when a CALL fails after retries, so the orchestrator can tell an
    infrastructure failure (which must not cost the sentence an attempt) from a
    sentence the translator answered badly. A sentence whose entity
    placeholders did not survive is omitted from the returned dict, which the
    orchestrator already treats as "answered but dropped this one".
    """
    if not records:
        return {}
    if tier == "tier2":
        raise RuntimeError(
            f"tier2 escalation is not available on sarvam ({MODEL} is "
            f"deterministic and single-mode); see check_config."
        )

    key = _api_key()
    target = config["_language"].code
    sarvam_cfg = config.get("sarvam", {})
    timeout = float(sarvam_cfg.get("timeout_seconds", 30))
    retry_cfg = config.get("retry", {})
    throttle = _get_throttle(config)
    # Masking protects entities the prompt cannot, but it is not free: a
    # placeholder the translator eats costs the whole sentence. Measured on 10
    # entity-heavy sentences, 1 in 10 (mai-IN) to 3 in 10 (ks-IN) were dropped
    # that way. If Sarvam preserves URLs, emails and numbers natively -- which
    # NMT systems often do -- masking trades a solved problem for a new one, so
    # it is a switch and not an assumption. Measure both with
    # tools/verify_translator.py --no-mask before choosing.
    mask = bool(sarvam_cfg.get("mask_entities", True))

    # The config value is a ceiling; this is what the run has learned.
    batch_size = _effective_batch_size(int(sarvam_cfg.get("batch_size", 1)))

    def _send(text: str) -> str:
        def _call():
            throttle.wait()
            return _post(text, target, key, timeout)
        return call_with_backoff(
            _call,
            max_attempts=int(retry_cfg.get("max_attempts", 4)),
            base_backoff_seconds=float(retry_cfg.get("base_backoff_seconds", 2.0)),
            max_backoff_seconds=float(retry_cfg.get("max_backoff_seconds", 30.0)),
        )

    def _accept(sid: str, translated: str, mapping: dict, out: dict) -> None:
        """Restore entities and keep the sentence, or drop it saying why."""
        restored, missing = restore_entities(translated, mapping)
        if missing:
            # The entity's position in the output is unknown, so the sentence
            # cannot be trusted. Omitting it costs one attempt and sends it
            # round again; shipping it would put a corrupted URL or ID into the
            # corpus, which no downstream check would catch as *this* bug.
            #
            # Lost and stray are reported apart because they are different
            # faults: a token the translator ATE means the entity has no
            # position in the output, while one it DUPLICATED or invented means
            # the position is ambiguous.
            lost, stray = split_unresolved(missing, mapping)
            logger.warning(
                "%s: entity placeholders unresolved -- %d lost (%s), %d stray (%s); dropping",
                sid, len(lost), ", ".join(lost[:3]) or "-",
                len(stray), ", ".join(stray[:3]) or "-")
            return
        out[sid] = restored

    # Mask everything first; only what masks cleanly can be packed.
    prepared: list[tuple[str, str, dict]] = []
    for record in records:
        sid = record["sentence_id"]
        english = record["english_sentence"]
        if len(english) > MAX_INPUT_CHARS:
            logger.error("%s: source is %d chars, over the %d limit; skipping",
                         sid, len(english), MAX_INPUT_CHARS)
            continue
        try:
            masked, mapping = (
                mask_entities_for_translation(english, record.get("entities"))
                if mask else (english, {})
            )
        except ValueError as exc:
            # A source that already looks placeholder-shaped cannot be masked
            # unambiguously. One sentence, not the run.
            logger.warning("%s: cannot mask entities (%s); dropping", sid, exc)
            continue
        prepared.append((sid, masked, mapping))

    out: dict[str, str] = {}
    max_tokens = int(sarvam_cfg.get("max_tokens_per_batch", 12))
    for batch in _pack(prepared, MAX_INPUT_CHARS - _MARKER_OVERHEAD,
                       batch_size, max_tokens):
        if len(batch) == 1:
            sid, masked, mapping = batch[0]
            _accept(sid, _send(masked), mapping, out)
            continue

        joined = " ".join(f"{_SENTENCE_MARKER.format(i=i)} {m}"
                          for i, (_sid, m, _map) in enumerate(batch))
        segments = _split_batch(_send(joined), len(batch))
        _note_batch_outcome(segments is not None)
        if segments is None:
            # The markers did not survive, so which translation belongs to
            # which sentence is unknown. Re-send one at a time rather than
            # guess: a mis-paired sentence is fluent, correctly scripted and
            # passes every automated check downstream, which makes it far
            # worse than a dropped one.
            logger.warning("batch of %d lost its sentence markers; "
                           "falling back to one request per sentence", len(batch))
            for sid, masked, mapping in batch:
                _accept(sid, _send(masked), mapping, out)
            continue
        for (sid, _masked, mapping), translated in zip(batch, segments):
            _accept(sid, translated, mapping, out)
    return out
