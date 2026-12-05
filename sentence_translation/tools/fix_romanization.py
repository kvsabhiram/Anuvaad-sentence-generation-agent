"""Repair romanizations that came back missing or half-transliterated.

Romanization normally rides along on the judge's response, which costs nothing
extra but means its quality is incidental to the judge's real job. Across
200,165 rows that left a small tail: some rows never reached the judge, and
some came back with a Telugu character or two still sitting in the Roman field
("sandarsincheటappudu", "mimmల్ని").

This is a transliteration-only pass over exactly those rows. It is deliberately
narrow: it never touches the Telugu sentence, never re-judges, and never changes
a row's accept/reject status. It only fills in or replaces telugu_romanized.

    python3 tools/fix_romanization.py --dry-run     # free: show what would run
    python3 tools/fix_romanization.py

Accepted rows are repaired in place in state.json. Rows that never passed QC are
repaired too, so the unresolved export carries a usable romanization as well --
they are still marked below_threshold either way.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.vertex_client import (  # noqa: E402
    block_reason,
    build_thinking_config,
    get_client,
    truncation_reason,
)
from pipeline.retry import call_with_backoff  # noqa: E402
from pipeline.state import PipelineState  # noqa: E402

from google.genai import types  # noqa: E402

logger = logging.getLogger("tools.fix_romanization")

# Set from the language profile in main(); the default keeps Telugu working.
_TELUGU = re.compile(r"[ఀ-౿]")


# Deterministic fallback for the last few strays.
#
# After the model pass, what survives is not a hard transliteration problem --
# it is one character the model keeps skipping. All nine remaining rows in the
# 200,165-row corpus were the same "ట" inside "-ేటప్పుడు" ("while doing X"),
# giving "sandarsincheటappudu" where "sandarsinchetappudu" was meant. Asking a
# model again for one letter it has already declined to write twice is worse
# than looking it up.
#
# Applied ONLY to a field that is otherwise already Roman (see the cap in
# _sweep_strays). It is a repair for residue, not a transliteration engine: run
# over a whole Telugu sentence it would produce something unreadable, which is
# exactly why the cap is there.
_TELUGU_FALLBACK = {
    "అ": "a", "ఆ": "aa", "ఇ": "i", "ఈ": "ee", "ఉ": "u", "ఊ": "oo",
    "ఋ": "ru", "ఎ": "e", "ఏ": "e", "ఐ": "ai", "ఒ": "o", "ఓ": "o", "ఔ": "au",
    "క": "ka", "ఖ": "kha", "గ": "ga", "ఘ": "gha", "ఙ": "nga",
    "చ": "cha", "ఛ": "chha", "జ": "ja", "ఝ": "jha", "ఞ": "nya",
    "ట": "ta", "ఠ": "tha", "డ": "da", "ఢ": "dha", "ణ": "na",
    "త": "ta", "థ": "tha", "ద": "da", "ధ": "dha", "న": "na",
    "ప": "pa", "ఫ": "pha", "బ": "ba", "భ": "bha", "మ": "ma",
    "య": "ya", "ర": "ra", "ల": "la", "వ": "va", "శ": "sha",
    "ష": "sha", "స": "sa", "హ": "ha", "ళ": "la", "ఱ": "ra",
    # Vowel signs and the virama attach to the preceding consonant, so a stray
    # one contributes only its vowel.
    "ా": "a", "ి": "i", "ీ": "ee", "ు": "u", "ూ": "oo", "ృ": "ru",
    "ె": "e", "ే": "e", "ై": "ai", "ొ": "o", "ో": "o", "ౌ": "au",
    "ం": "m", "ః": "h", "్": "",
}

# A field with more strays than this is not residue -- it is an untransliterated
# sentence, and substituting character by character would produce nonsense that
# LOOKS repaired. Those are left flagged instead.
_MAX_STRAYS_TO_SWEEP = 4


_ROMAN_VOWELS = frozenset("aeiou")


def _sweep_strays(value: str) -> str | None:
    """Replace a handful of leftover Telugu characters, or None if unsafe.

    Position-aware, because a bare Telugu consonant carries an inherent "a" that
    the surrounding Roman text has often already written. In
    "sandarshincheటappudu" the "ట" is followed by "appudu", which supplies the
    vowel -- so it becomes "t" and the word reads "sandarshinchetappudu". Mapping
    it to "ta" regardless would give "sandarshinchetaappudu", trading a visible
    Telugu character for an invisible spelling error, which is worse: the first
    is caught by a flag and the second ships.
    """
    strays = _TELUGU.findall(value)
    if not strays or len(strays) > _MAX_STRAYS_TO_SWEEP:
        return None
    if any(ch not in _TELUGU_FALLBACK for ch in strays):
        return None

    out = []
    for index, ch in enumerate(value):
        replacement = _TELUGU_FALLBACK.get(ch) if _TELUGU.match(ch) else None
        if replacement is None:
            out.append(ch)
            continue
        following = value[index + 1:index + 2].lower()
        if (replacement.endswith("a") and len(replacement) > 1
                and following in _ROMAN_VOWELS):
            replacement = replacement[:-1]
        out.append(replacement)
    swept = "".join(out)
    return None if _TELUGU.search(swept) else swept


def needs_repair(entry: dict) -> str | None:
    """Why this row needs a new romanization, or None if it is fine."""
    if not entry.get("telugu_sentence"):
        return None
    value = (entry.get("telugu_romanized") or "").strip()
    if not value:
        return "missing"
    if _TELUGU.search(value):
        return "contains Telugu script"
    return None


def _parse(raw_text: str) -> dict[str, str]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.error("romanizer returned invalid JSON: %s", raw_text[:400])
        return {}
    items = parsed.get("romanizations") if isinstance(parsed, dict) else parsed
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return {}
    out = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        sid = item.get("sentence_id")
        value = item.get("romanized") or item.get("telugu_romanized")
        if sid and isinstance(value, str) and value.strip():
            out[str(sid)] = value.strip()
    return out


def romanize_chunk(rows: list[dict], config: dict, system_prompt: str) -> dict[str, str]:
    client = get_client(config)
    judge_cfg = config["judge"]
    retry_cfg = config.get("retry", {})
    payload = [{"sentence_id": r["sentence_id"], "source_sentence": r["telugu_sentence"]}
               for r in rows]
    user_message = (
        "Transliterate every record in `records` below into the Roman alphabet, "
        "following your instructions exactly.\n"
        'Return a single JSON object of shape {"romanizations": [<one object per '
        "input record, in the same order>]}.\n\n"
        f"records = {json.dumps(payload, ensure_ascii=False)}"
    )

    def _call():
        response = client.models.generate_content(
            model=judge_cfg["model"],
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=judge_cfg.get("temperature", 0.0),
                max_output_tokens=judge_cfg.get("max_output_tokens", 32768),
                response_mime_type="application/json",
                **({"thinking_config": t}
                   if (t := build_thinking_config(judge_cfg, "judge")) else {}),
            ),
        )
        truncated = truncation_reason(response)
        if truncated:
            raise RuntimeError(f"romanizer {truncated}")
        if not response.text:
            if block_reason(response) is None:
                raise RuntimeError("romanizer returned an empty response that was not a refusal")
            return {}
        parsed = _parse(response.text)
        if not parsed:
            raise RuntimeError(f"romanizer parsed to nothing for {len(rows)} row(s)")
        return parsed

    return call_with_backoff(
        _call,
        max_attempts=retry_cfg.get("max_api_attempts", 6),
        base_backoff_seconds=retry_cfg.get("base_backoff_seconds", 2.0),
        max_backoff_seconds=retry_cfg.get("max_backoff_seconds", 60.0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config/config_gemini.yaml")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what needs repair and exit. No API calls, no cost.")
    parser.add_argument("--chunk-size", type=int, default=20)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    state = PipelineState(config["paths"]["state_file"])
    todo, reasons = [], {}
    for entry in state.all_entries():
        why = needs_repair(entry)
        if why:
            todo.append(entry)
            reasons[why] = reasons.get(why, 0) + 1

    print(f"rows needing a new romanization: {len(todo):,}")
    for why, count in sorted(reasons.items()):
        print(f"  {why:<24} {count:>6,}")
    if not todo:
        print("nothing to do.")
        return
    if args.dry_run:
        print("\n--- samples ---")
        for entry in todo[:3]:
            print(f"\n  TE : {entry['telugu_sentence'][:110]}")
            print(f"  ROM: {(entry.get('telugu_romanized') or '(missing)')[:110]}")
        print("\nNothing was sent to Vertex. Re-run without --dry-run to repair.")
        return

    # Sweep first: a row whose only fault is a leftover character is fixed
    # here for free, and never reaches a paid call.
    pre_swept = 0
    remaining = []
    for entry in todo:
        value = (entry.get("telugu_romanized") or "").strip()
        cleaned = _sweep_strays(value) if value else None
        if cleaned:
            entry["telugu_romanized"] = cleaned
            pre_swept += 1
        else:
            remaining.append(entry)
    if pre_swept:
        state.save()
        print(f"swept {pre_swept:,} row(s) clean with no API call")
    todo = remaining
    if not todo:
        from pipeline.orchestrator import export_final
        export_final(state, config, config["paths"])
        print("re-exported. Now: python3 tools/build_dataset.py --include-unresolved")
        return

    prompts_dir = config["paths"]["prompts_dir"]
    with open(os.path.join(prompts_dir, "romanize.txt"), "r", encoding="utf-8") as f:
        system_prompt = f.read()

    chunks = [todo[i:i + args.chunk_size] for i in range(0, len(todo), args.chunk_size)]
    fixed = still_bad = swept = 0
    for index, chunk in enumerate(chunks, start=1):
        try:
            results = romanize_chunk(chunk, config, system_prompt)
        except Exception as exc:  # noqa: BLE001
            logger.warning("chunk %d/%d failed, leaving those rows unchanged: %s",
                           index, len(chunks), exc)
            continue
        for entry in chunk:
            value = results.get(str(entry["sentence_id"]))
            if value and _TELUGU.search(value):
                # The model answered but left a character or two behind. Sweep
                # them deterministically rather than accepting a "repair" that
                # is still broken.
                value = _sweep_strays(value)
                if value:
                    swept += 1
            if not value or _TELUGU.search(value):
                still_bad += 1
                continue
            entry["telugu_romanized"] = value
            fixed += 1
        if index % 10 == 0:
            state.save()
            logger.info("%d/%d chunk(s) done -- %d repaired", index, len(chunks), fixed)

    state.save()
    print(f"\nrepaired {fixed:,} row(s)"
          + (f" ({swept:,} needed a stray-character sweep)" if swept else "")
          + f"; {still_bad:,} still not clean")

    # Re-export here rather than telling the operator to run main.py next.
    # Repairs live in state.json, but every consumer reads the exported JSONL,
    # so a repair that stops at state.json looks exactly like one that never
    # ran -- which is what happened the first time this tool was offered as
    # step one of three.
    from pipeline.orchestrator import export_final
    export_final(state, config, config["paths"])
    print("re-exported final_translations.jsonl and unresolved_translations.jsonl")
    print("\nNow rebuild the dataset:")
    print("    python3 tools/build_dataset.py --include-unresolved")


if __name__ == "__main__":
    main()
