"""Deterministic validation that sits between the translation agents and the
pipeline state/storage layers.

Two things are intentionally NOT trusted from the models:
  1. The translator's output is rule-checked locally (script, leakage, length,
     entity preservation) BEFORE it is allowed to cost a judge call. A model
     asked politely to preserve numbers will still occasionally drop one, so
     these rules verify the translation prompt's requirements rather than
     trusting that prompting them was enough.
  2. The judge's self-reported `decision`/`overall_score` are recorded for
     audit only; the real PASS/FAIL gate is recomputed here from the judge's
     per-dimension scores against config.yaml's judge_thresholds.

Near-duplicate rejection is NOT done here -- that lives in
embedding/similarity.py, which pipeline/orchestrator.py calls directly.
"""

from __future__ import annotations

import math
import re

DIMENSION_KEYS = [
    "meaning_preservation",
    "completeness",
    "hallucination",
    "target_word_accuracy",
    "grammar",
    "naturalness",
    "context_preservation",
]

_LATIN_RUN_RE = re.compile(r"[A-Za-z]+")
# A digit run that is a NUMBER -- not one glued to letters. The lookarounds
# matter: this corpus teaches SMS vocabulary, and "4U", "B4", "GR8" and "4EVER"
# are words whose digits stand in for letters. Their correct Telugu carries no
# numeral at all ("4U" -> "మీకోసం"), so a bare \d+ rule rejected 39 perfectly
# good translations for "dropping" a number that was never a number. Quantities,
# years and prices are still caught, because those stand alone.
_DIGIT_RUN_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])")


def target_script_ratio(text: str, language) -> float:
    """Share of alphabetic characters written in the target language's script.

    Digits, punctuation and whitespace are excluded from both sides, so "15%" or
    a preserved brand name does not drag the ratio down on its own.

    The script comes from the language profile rather than a constant: this used
    to be the Telugu block, and running Hindi through it would have scored every
    correct sentence at 0.00 and rejected the lot.
    """
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    in_script = sum(1 for ch in letters if language.in_script(ch))
    return in_script / len(letters)


def longest_latin_run(text: str) -> int:
    """Longest unbroken run of Latin letters, ignoring spaces between words.

    A preserved proper noun ("Bluetooth") is short; an untranslated English
    clause is long. Runs are measured per whitespace-separated span so that a
    multi-word English phrase counts as one long run rather than several short
    ones."""
    longest = 0
    for span in re.split(r"[^A-Za-z\s]+", text):
        letters_only = re.sub(r"\s+", "", span)
        if _LATIN_RUN_RE.fullmatch(letters_only or "x") and letters_only:
            longest = max(longest, len(letters_only))
    return longest


def digits_preserved(english: str, telugu: str) -> tuple[bool, list[str]]:
    """Every digit sequence in the source must survive into the translation.

    Only checks presence, not position -- Telugu word order differs from
    English, so a positional check would produce false failures."""
    source_digits = _DIGIT_RUN_RE.findall(english)
    if not source_digits:
        return True, []
    missing = [d for d in source_digits if d not in telugu]
    return (not missing), missing


def target_token_overlap(a: str, b: str, language) -> float:
    """Jaccard overlap of the target-script word forms in two translations.

    This is the second half of the near-duplicate test, and it exists because
    the embedding half cannot carry it alone. Measured over the 4,439 sentences
    the 0.95-cosine rule rejected on the full run, multilingual-e5-base's cosine
    barely moves with actual duplication: pairs whose ENGLISH sources share
    almost no words still score a median 0.957, while pairs whose English is
    near-identical score 0.974. Sixteen thousandths separates "unrelated
    sentences about the same subject" from "the same sentence twice", so any
    cosine cut in that band is arbitrary. Plain word overlap tracks real
    duplication better (r=0.49 against English overlap, versus 0.37 for the
    cosine) and has the dynamic range to be thresholded.

    Compares surface forms, so inflected variants of the same word count as
    different. That is the conservative direction here: it can only make two
    translations look less alike, never more.
    """
    word_re = language.script_word_re()
    left = set(word_re.findall(a or ""))
    right = set(word_re.findall(b or ""))
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


# A numeric run: digits plus the separators INTERNAL to a number. The comma
# matters most -- it keeps Indian grouping intact, so a translation that turns
# 1,23,456 into 123456 fails rather than passing as "the digits are all there".
_NUM_RUN = re.compile(r"\d+(?:[.,:/\-]\d+)*")


def numeric_runs(text: str) -> list[str]:
    """The numeric cores of an entity, in order. ``"15 August 2026"`` gives
    ``["15", "2026"]``; ``"₹1,23,456"`` gives ``["1,23,456"]``."""
    return _NUM_RUN.findall(text or "")


def _run_positions(text: str, run: str) -> list[int]:
    """Where `run` appears in `text` as a COMPLETE number.

    Bounded by digits on both sides, because a plain substring test is wrong in
    a way that passes silently: the run "9" from "9 July 2029" is a substring of
    "2029", so a translation that dropped the day entirely would still look like
    it had kept it. Every numeric check here goes through this.
    """
    return [m.start() for m in
            re.finditer(r"(?<!\d)" + re.escape(run) + r"(?!\d)", text)]


# U+FFFC OBJECT REPLACEMENT CHARACTER. Deliberately not a readable placeholder
# like "<URLS>": this mask exists so the script and leakage rules can measure
# the text AROUND the entities, and a placeholder made of Latin letters would
# be counted as exactly the Latin leakage it is supposed to remove. A four-
# entity sentence masked with "<URLS>"-style tags scored 0.44 on a ratio that
# needs 0.50, failing a perfect translation because of the mask itself.
# isalpha() is False for this character, so it vanishes from every measurement.
_ENTITY_PLACEHOLDER = "￼"


def mask_entities(text: str, entities: list[dict] | None) -> str:
    """Replace each entity with a single non-alphabetic placeholder.

    Longest first, so an entity containing another (a UPI ID built on a mobile
    number) is not half-masked, which would leave a stray fragment behind and
    skew every measurement taken on the result.
    """
    out = text or ""
    for entity in sorted(entities or [], key=lambda e: len(e.get("text") or ""), reverse=True):
        value = entity.get("text")
        if value:
            out = out.replace(value, _ENTITY_PLACEHOLDER)
    return out


def entities_preserved(telugu: str, entities: list[dict]) -> tuple[bool, str]:
    """Did every planted entity survive into the Telugu?

    These sentences were built around exact strings that the corpus exists to
    teach a model to carry across untouched, so the pipeline knows precisely
    what to look for. That makes this a fact rather than a judgement -- no
    threshold, no calibration, no model opinion.

    Each entity carries its own policy, because byte-identity is the wrong bar
    for half of them:

      exact   the whole string, unchanged. URLs, emails, UPI IDs, GSTINs. A
              translated URL is a broken URL.
      digits  every numeric run, in order, with its internal separators. The
              words around it may translate -- "15 August 2026" SHOULD become
              "15 ఆగస్టు 2026", and demanding the English month back would
              teach the model to leave English inside Telugu output.
    """
    if not entities:
        return True, ""
    failures = []
    for entity in entities:
        text = entity.get("text") or ""
        if not text:
            continue
        policy = entity.get("policy", "exact")
        label = entity.get("category", "entity")
        if policy == "exact":
            if text not in telugu:
                failures.append(f"{label}:{text!r} not preserved exactly")
            continue
        runs = numeric_runs(text)
        if not runs:
            if text not in telugu:
                failures.append(f"{label}:{text!r} did not survive")
            continue

        # Dates are the one category where re-ordering the numeric parts is a
        # language difference rather than an error. Telugu routinely writes a
        # formal date year-first -- "9 July 2029" becomes "2029 జూలై 9" -- and
        # the parts stay unambiguous because a day and a year cannot be
        # mistaken for one another. Order is still enforced everywhere else: a
        # phone number whose groups are shuffled IS broken, and a slash date
        # like 15/08/2026 is a single run, so 08/15/2026 fails as a lost part
        # rather than a reordered one and is still caught.
        if label == "dates":
            lost = [run for run in runs if not _run_positions(telugu, run)]
            if lost:
                failures.append(f"{label}:{text!r} lost numeric part(s) {lost}")
            continue

        cursor = 0
        for run in runs:
            positions = _run_positions(telugu, run)
            ahead = [p for p in positions if p >= cursor]
            if not ahead:
                if positions:
                    failures.append(f"{label}:{text!r} numeric parts out of order ({run!r})")
                else:
                    failures.append(f"{label}:{text!r} lost numeric part {run!r}")
                break
            cursor = ahead[0] + len(run)
    if failures:
        return False, "; ".join(failures)
    return True, ""


def check_translation_rules(
    english: str,
    telugu: str,
    rules: dict,
    language,
    entities: list[dict] | None = None,
) -> tuple[bool, str]:
    """Deterministic gate applied to every translation before it reaches the
    judge. Returns (passed, reason).

    `entities` is present only for rows from the entity corpus; ordinary
    vocabulary sentences pass None and the preservation check is skipped."""
    if not telugu or not telugu.strip():
        return False, "empty translation"

    telugu = telugu.strip()

    # The script and leakage rules must ignore the entities, because entities
    # are SUPPOSED to be Latin. A single URL like
    # "https://dhara.telangana.gov.in/tickets" is a 38-character Latin run, so
    # max_latin_run_chars (25) would reject a perfect translation, and a
    # multi-entity sentence carrying a URL, an email and an order ID drops
    # below min_telugu_letter_ratio on arithmetic alone. Measuring the masked
    # text asks the question actually intended: is everything AROUND the
    # entities properly Telugu?
    measured = mask_entities(telugu, entities) if entities else telugu
    if not measured.strip():
        return False, "translation is nothing but the entities"

    ratio = target_script_ratio(measured, language)
    min_ratio = language.min_target_letter_ratio
    if ratio < min_ratio:
        return False, (f"{language.name} script ratio {ratio:.2f} < {min_ratio:.2f} "
                       f"(not {language.script} script / romanized)")

    latin_run = longest_latin_run(measured)
    max_run = rules["max_latin_run_chars"]
    if latin_run > max_run:
        return False, f"untranslated English leakage: {latin_run}-char Latin run > {max_run}"

    english_measured = mask_entities(english, entities) if entities else english
    english_len = len(english_measured.strip())
    if english_len:
        length_ratio = len(measured) / english_len
        if length_ratio < rules["min_length_ratio"]:
            return False, f"translation too short: length ratio {length_ratio:.2f} < {rules['min_length_ratio']:.2f}"
        if length_ratio > rules["max_length_ratio"]:
            return False, f"translation too long (possible repetition): length ratio {length_ratio:.2f} > {rules['max_length_ratio']:.2f}"

    if rules.get("require_digit_preservation", True):
        ok, missing = digits_preserved(english, telugu)
        if not ok:
            return False, f"numbers dropped from translation: {missing}"

    # Last, because it is the most specific: a row from the entity corpus knows
    # the exact strings it planted, so failures here name what was lost rather
    # than reporting a generic missing digit.
    ok, reason = entities_preserved(telugu, entities or [])
    if not ok:
        return False, f"entity not preserved: {reason}"

    return True, ""


def _as_score(value) -> float | None:
    """A usable judge score, or None. Rejects null, non-numeric text, booleans,
    NaN/inf and anything outside 0.0-1.0. A numeric string ("0.95") is accepted:
    the value is unambiguous and models quote numbers often enough that
    rejecting it would fail good translations for a formatting quirk.

    Both exclusions are about scores that would otherwise PASS everything rather
    than fail loudly:

      NaN         Every comparison with NaN is False, so `score < threshold`
                  never fires and the score sails through every check.
      out of range  A judge that answers on a 0-100 scale -- ordinary model
                  drift, and the prompt's output example only shows 0.00-style
                  literals -- makes every threshold trivially satisfied. A whole
                  chunk would be accepted with no quality gate at all, leaving
                  only the semantic floor, which this config says outright
                  cannot police meaning.

    Out-of-range means the judge misunderstood the scale, and its scores cannot
    be rescued by rescaling: 95 might be 0.95 on a 0-100 scale, or a garbled
    0.9. FAIL is the honest answer, and the sentence still gets its Tier-2
    attempt.
    """
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def compute_translation_decision(
    scores: dict,
    thresholds: dict,
    semantic_similarity: float | None,
    semantic_threshold: float,
) -> tuple[str, float, str]:
    """Recompute PASS/FAIL deterministically from the judge's per-dimension
    scores plus the local cross-lingual semantic similarity.

    Returns (decision, overall_score, reason). overall_score is the plain mean
    of the seven judge dimensions, computed here rather than trusted from the
    judge's own response.
    """
    missing = [k for k in DIMENSION_KEYS if k not in scores]
    if missing:
        return "FAIL", 0.0, f"judge response missing dimension(s): {missing}"

    values = {k: _as_score(scores[k]) for k in DIMENSION_KEYS}
    unusable = [k for k, v in values.items() if v is None]
    if unusable:
        # Show what arrived, not just which keys: "0-100 scale" and "returned a
        # string" need very different responses, and the reason string is all
        # the audit trail a rejected sentence keeps.
        got = ", ".join(f"{k}={scores[k]!r}" for k in unusable)
        return "FAIL", 0.0, f"judge score(s) not a number in 0.0-1.0: {got}"
    overall_score = sum(values.values()) / len(values)

    failures = [
        f"{dim} {values[dim]:.2f} < {thresholds[dim]:.2f}"
        for dim in DIMENSION_KEYS
        if dim in thresholds and values[dim] < thresholds[dim]
    ]

    if semantic_similarity is None:
        failures.append("semantic similarity unavailable")
    elif semantic_similarity < semantic_threshold:
        failures.append(f"semantic_similarity {semantic_similarity:.2f} < {semantic_threshold:.2f}")

    if failures:
        return "FAIL", overall_score, "; ".join(failures)
    return "PASS", overall_score, ""
