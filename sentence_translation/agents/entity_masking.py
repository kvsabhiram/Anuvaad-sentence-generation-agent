"""Protect planted entities across a translator that takes no prompt.

Gemini is *told* to keep URLs, emails and IDs byte-identical, which is how 12 of
13 shipped languages hold 100.000% entity preservation. Sarvam has no system
prompt, so there is nobody to tell -- entities are masked to placeholders
before the call and substituted back after.

Used by agents/translator_sarvam.py. It lives in its own module, not inline in
that one, because both bugs this code has already had were exactly the kind a
future non-prompted provider's copy-pasted version would repeat:

  * The entity field is `text`, matching validation.mask_entities and
    entities_preserved. An earlier version read `value`, which masked NOTHING,
    sent every entity to the translator unprotected, and then found no
    placeholder missing -- reporting success while shipping exactly the damage
    this module exists to prevent.

  * Substitution is ONE regex pass. The corpus holds 565 entities of three
    characters or fewer, some of length one, and replacing those in sequence
    rewrote placeholders already in the text: an entity "2" turned an earlier
    "[[2]]" into "[[[[N]]]]", losing both entities at once.

Both are pinned in tests/test_multilang.py under M9.
"""

from __future__ import annotations

import re

# Digits in an ASCII bracket pair. Measured against Sarvam with 9 candidate
# forms at up to 6 placeholders per sentence: "[[N]]", "<N>", "{N}", "@N@",
# "__N__" and "XXNXX" all survived intact, while "#N#" and the exotic
# "⟦N⟧" were mangled. Keep this ASCII -- tokenizers drop unusual
# glyphs silently, which looks identical to a translator eating the token.
_PLACEHOLDER = "[[{i}]]"
_PLACEHOLDER_RE = re.compile(r"\[\[\s*(\d+)\s*\]\]")


def mask_entities_for_translation(text: str, entities: list[dict] | None
                                  ) -> tuple[str, dict[str, str]]:
    """Replace each entity value with a numbered placeholder.

    Returns (masked_text, {placeholder: original}). Differs from
    validation.mask_entities, which collapses every entity to one placeholder
    because it only needs them gone before measuring a ratio. Here each entity
    has to come back, in the right place, byte-identical.

    Ordering the alternation longest-first keeps a short entity from biting into
    a longer one ("10" inside "2010-10-08"). A single pass never revisits what
    it has written.

    Raises ValueError if the source already contains something shaped like a
    placeholder, since restore could not then tell its own tokens from the
    sentence's own text.
    """
    if not entities:
        return text, {}
    if _PLACEHOLDER_RE.search(text):
        raise ValueError(
            f"source already contains a placeholder-shaped token: {text[:60]!r}"
        )
    values = sorted(
        {e["text"] for e in entities
         if isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"]},
        key=len, reverse=True,
    )
    if not values:
        return text, {}
    mapping: dict[str, str] = {}
    assigned: dict[str, str] = {}

    def _replace(match: re.Match) -> str:
        value = match.group(0)
        if value not in assigned:
            token = _PLACEHOLDER.format(i=len(assigned))
            assigned[value] = token
            mapping[token] = value
        # The same entity twice in one sentence reuses its token, so restore
        # puts the identical string back in both places.
        return assigned[value]

    pattern = re.compile("|".join(re.escape(v) for v in values))
    return pattern.sub(_replace, text), mapping


def restore_entities(text: str, mapping: dict[str, str]) -> tuple[str, list[str]]:
    """Put the original entity values back.

    Returns (restored_text, unresolved). A non-empty second element means the
    entity's position in the output is unknown and the sentence must not be
    shipped. Callers separate the two kinds before logging: a token in
    `mapping` was EATEN by the translator, while one that is not was
    DUPLICATED or invented, and they call for different responses.
    """
    if not mapping:
        return text, []
    out, missing = text, []
    for token, value in mapping.items():
        if token in out:
            out = out.replace(token, value)
        else:
            missing.append(token)
    stray = [m.group(0) for m in _PLACEHOLDER_RE.finditer(out)]
    if stray:
        missing.extend(stray)
    return out, missing


def split_unresolved(missing: list[str], mapping: dict[str, str]
                     ) -> tuple[list[str], list[str]]:
    """(eaten, invented) from restore_entities' unresolved list."""
    return ([t for t in missing if t in mapping],
            [t for t in missing if t not in mapping])
