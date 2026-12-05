"""Deterministic structural checks on generated chat candidates, run before any
judge call -- same principle as pipeline/validation.py and entities/validate.py:
the generator's own claim of compliance is never trusted on its own.
"""

from __future__ import annotations


def _nonempty(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_general(candidate: dict, seed_source: str, seed_target: str) -> tuple[bool, str]:
    source = candidate.get("source", "")
    transliteration = candidate.get("transliteration")
    target = candidate.get("target", "")
    if not (_nonempty(source) and _nonempty(target)):
        return False, "empty source/target"
    # None (not "") means "not produced yet" -- the Sarvam path (ks-IN,
    # brx-IN) has no transliteration until the judge supplies one (see
    # chat/agent.py and prompts/chat_judge.txt). An empty STRING is still a
    # real failure: the generator answered and left it blank.
    if transliteration is not None and not _nonempty(transliteration):
        return False, "empty transliteration"
    if source.strip() == (seed_source or "").strip():
        return False, "identical to its own seed -- not a new sentence"
    return True, ""


# No literal containment check for the seed word here, unlike the English
# word pipeline's contains_target_word. Measured on the --limit 20 pilot: seed
# "మోసగాడు" (fraudster) lost all 9 of its round-1 candidates to a literal-
# substring check, because every one of them was grammatically correct and
# NONE contained the bare dictionary form -- Telugu is agglutinative, so a
# noun used as an object/instrumental/genitive takes a case suffix and often
# a sandhi vowel change at the boundary (మోసగాడు -> మోసగాడిని, మోసగాళ్ళ), not
# just the bare stem plus an appended string. A regex can't safely tell a
# correctly inflected form from the word being absent -- recognizing that
# needs real language understanding, which is exactly what the judge's
# target_word_usage dimension is for. So this dataset leans on that judged
# dimension as the actual gate instead of a structural pre-check.
validate_offensive = validate_general

VALIDATORS = {"general": validate_general, "offensive": validate_offensive}
