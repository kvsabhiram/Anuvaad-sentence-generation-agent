"""Deterministic checks on entity sentences, in English and in Telugu.

This is the payoff of synthesising entities in code. Everywhere else in this
project quality is a model's opinion scored 0.0-1.0; here the pipeline knows the
exact string that was planted, so "did it survive?" is a fact. No judge call, no
threshold, no calibration.

Two checks, at two different points:

  check_english()      after generation. The entity must be present, verbatim
                       and once. A sentence that paraphrases "+91 98765 43210"
                       into "his mobile number" is useless for this corpus.

  check_preservation() after translation. THE gate this whole category exists
                       for -- did the entity survive into Telugu intact?

Preservation is not one rule, because byte-identity is the wrong bar for half
the categories. "15 August 2026" SHOULD come out as "15 ఆగస్టు 2026"; demanding
the English month name back would teach the model to leave English in Telugu
output. So each entity carries a policy:

  exact    the whole string, unchanged. URLs, emails, UPI IDs, GSTINs --
           anything that is an address or an identifier. A translated URL is a
           broken URL.
  digits   every numeric run, in order, with its internal separators. The words
           around it may translate. This is what protects "1,23,456" from
           becoming "123456" while still allowing "lakh" to become "లక్ష".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# A numeric run: digits, plus separators that are INTERNAL to the number.
# ',' keeps Indian grouping intact (1,23,456 stays one run, so a translation
# that drops the commas fails). ':' holds clock times together, '-' and '/'
# hold dates and toll-free numbers together, '.' holds decimals and versions.
_NUM_RUN = re.compile(r"\d+(?:[.,:/\-]\d+)*")


@dataclass(frozen=True)
class Check:
    ok: bool
    reason: str = ""


def numeric_runs(text: str) -> list[str]:
    """The numeric cores of an entity, in order.

        "₹1,23,456"        -> ["1,23,456"]
        "15 August 2026"   -> ["15", "2026"]
        "+91 98765 43210"  -> ["91", "98765", "43210"]
        "6:30 PM"          -> ["6:30"]
        "1800-123-4567"    -> ["1800-123-4567"]
        "FY 2025-26"       -> ["2025-26"]
    """
    return _NUM_RUN.findall(text or "")


# --------------------------------------------------------------------------
# English side
# --------------------------------------------------------------------------

def check_english(sentence: str, entities) -> Check:
    """Every entity present in the English sentence, verbatim and exactly once.

    Exactly once, not at least once: a model that repeats the entity has
    usually restated it ("call 100, yes 100") rather than used it, and a
    duplicate makes the Telugu check ambiguous -- one surviving copy would pass
    while the other silently vanished.
    """
    if not sentence or not sentence.strip():
        return Check(False, "empty sentence")
    missing, repeated = [], []
    for entity in entities:
        count = sentence.count(entity.text)
        if count == 0:
            missing.append(entity.text)
        elif count > 1:
            repeated.append(f"{entity.text} x{count}")
    if missing:
        return Check(False, f"entity missing from english: {missing}")
    if repeated:
        return Check(False, f"entity repeated in english: {repeated}")
    return Check(True)


# --------------------------------------------------------------------------
# Telugu side -- the gate
# --------------------------------------------------------------------------

def _check_one(entity, telugu: str) -> str | None:
    if entity.policy == "exact":
        if entity.text not in telugu:
            return f"{entity.category}:{entity.text!r} not preserved exactly"
        return None

    if entity.policy == "digits":
        runs = numeric_runs(entity.text)
        if not runs:
            # No digits to police (e.g. a word-only amount). Fall back to
            # requiring the string itself rather than passing vacuously.
            return None if entity.text in telugu else \
                f"{entity.category}:{entity.text!r} has no digits and did not survive"
        cursor = 0
        for run in runs:
            found = telugu.find(run, cursor)
            if found < 0:
                # Distinguish "gone" from "reordered": a translation that
                # rewrites 15/08 as 08/15 is a different, worse bug than one
                # that drops the date, and the reason string is what an
                # operator reads when deciding whether to fix the prompt.
                if run in telugu:
                    return (f"{entity.category}:{entity.text!r} numeric parts out of "
                            f"order (got {run!r} before an earlier part)")
                return f"{entity.category}:{entity.text!r} lost numeric part {run!r}"
            cursor = found + len(run)
        return None

    return f"unknown preservation policy {entity.policy!r}"


def check_preservation(telugu: str, entities) -> Check:
    """Did every entity survive the translation, under its own policy?"""
    if not telugu or not telugu.strip():
        return Check(False, "empty translation")
    failures = [f for f in (_check_one(e, telugu) for e in entities) if f]
    if failures:
        return Check(False, "; ".join(failures))
    return Check(True)


# --------------------------------------------------------------------------
# Template masking, for de-duplication
# --------------------------------------------------------------------------

def mask(sentence: str, entities) -> str:
    """Replace each entity with a category placeholder.

    Dedup MUST run on the masked form. Unmasked, "Please call me at
    +91 98765 43210" and "Please call me at +91 77123 45678" look like
    different sentences to any embedding or hash -- so a corpus could end up
    with 5,250 copies of one template wearing different numbers, which teaches
    the model that template and nothing else.

    Longest first, so an entity that contains another (a UPI ID built on a
    mobile number) does not get half-masked.
    """
    out = sentence or ""
    for entity in sorted(entities, key=lambda e: len(e.text), reverse=True):
        out = out.replace(entity.text, f"<{entity.category.upper()}>")
    return out
