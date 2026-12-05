"""Target-language profiles: the one place that knows what language we translate into.

Everything that was hardcoded to Telugu -- the script's Unicode range, the
language name that goes into prompts, the thresholds -- is loaded from
config/languages.yaml through here. Adding a language is a config entry.

The profile is passed down rather than read from a global, so a mistake shows up
as a missing argument at import time instead of as a run that quietly scored
Hindi against the Telugu Unicode block and rejected every sentence.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import yaml

_REGISTRY_CACHE: dict[str, dict] = {}


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    script: str
    script_ranges: tuple[str, ...]
    direction: str
    script_note: str
    min_target_letter_ratio: float
    semantic_similarity_threshold: float
    near_duplicate_similarity_threshold: float
    near_duplicate_token_overlap_threshold: float
    calibrated: bool
    enabled: bool
    _char_re: re.Pattern = field(repr=False, compare=False, default=None)
    _word_re: re.Pattern = field(repr=False, compare=False, default=None)

    def script_char_re(self) -> re.Pattern:
        return self._char_re

    def script_word_re(self) -> re.Pattern:
        return self._word_re

    def in_script(self, ch: str) -> bool:
        return bool(self._char_re.match(ch))


def _compile(ranges: tuple[str, ...]) -> tuple[re.Pattern, re.Pattern]:
    body = "".join(ranges)
    return re.compile(f"[{body}]"), re.compile(f"[{body}]+")


def load_registry(path: str = "config/languages.yaml") -> dict:
    key = os.path.abspath(path)
    if key not in _REGISTRY_CACHE:
        with open(path, "r", encoding="utf-8") as f:
            _REGISTRY_CACHE[key] = yaml.safe_load(f)
    return _REGISTRY_CACHE[key]


def get(code: str, path: str = "config/languages.yaml") -> Language:
    """The profile for `code`, or a ValueError naming what is available.

    Refuses a language marked `enabled: false` rather than running it: those are
    the ones with no published model support and probably no embedding coverage,
    so a run would burn hours producing rows the quality gates cannot judge.
    """
    registry = load_registry(path)
    languages = registry.get("languages") or {}
    if code not in languages:
        available = ", ".join(sorted(k for k, v in languages.items()
                                     if v.get("enabled", True)))
        raise ValueError(f"unknown language {code!r}. Available: {available}")

    defaults = registry.get("defaults") or {}
    entry = {**defaults, **languages[code]}
    if not entry.get("enabled", True):
        raise ValueError(
            f"{code} ({entry.get('name', code)}) is disabled in languages.yaml. "
            f"It has no published model support and likely no embedding coverage, "
            f"so the semantic floor and duplicate check would score noise. Run "
            f"tools/check_embedding_support.py first, then set enabled: true."
        )

    ranges = tuple(entry["script_ranges"])
    char_re, word_re = _compile(ranges)
    return Language(
        code=code,
        name=entry["name"],
        script=entry.get("script", entry["name"]),
        script_ranges=ranges,
        direction=entry.get("direction", "ltr"),
        script_note=entry.get("script_note", ""),
        min_target_letter_ratio=float(entry["min_target_letter_ratio"]),
        semantic_similarity_threshold=float(entry["semantic_similarity_threshold"]),
        near_duplicate_similarity_threshold=float(entry["near_duplicate_similarity_threshold"]),
        near_duplicate_token_overlap_threshold=float(entry["near_duplicate_token_overlap_threshold"]),
        calibrated=bool(entry.get("calibrated", False)),
        enabled=True,
        _char_re=char_re,
        _word_re=word_re,
    )


def profile_ignoring_enabled(code: str, path: str = "config/languages.yaml") -> Language:
    """A profile for `code` even when it is `enabled: false`. FOR PILOT TOOLS ONLY.

    get() refuses a disabled language because a full run would spend hours
    producing rows the quality gates cannot judge. But measuring whether those
    gates work is exactly how a language earns `enabled: true`, and that
    measurement needs a profile -- so pilots need a way in that does not
    involve editing languages.yaml, because flipping the flag to run 25
    sentences also permits a run of 200,165.

    The name is deliberately blunt: anything in pipeline/ or agents/ calling
    this is a bug, and should be obvious as one in review.
    """
    registry = load_registry(path)
    languages = registry.get("languages") or {}
    if code not in languages:
        raise ValueError(f"unknown language {code!r}. Known: {', '.join(sorted(languages))}")
    entry = {**(registry.get("defaults") or {}), **languages[code]}
    ranges = tuple(entry["script_ranges"])
    char_re, word_re = _compile(ranges)
    return Language(
        code=code,
        name=entry["name"],
        script=entry.get("script", entry["name"]),
        script_ranges=ranges,
        direction=entry.get("direction", "ltr"),
        script_note=entry.get("script_note", ""),
        min_target_letter_ratio=float(entry["min_target_letter_ratio"]),
        semantic_similarity_threshold=float(entry["semantic_similarity_threshold"]),
        near_duplicate_similarity_threshold=float(entry["near_duplicate_similarity_threshold"]),
        near_duplicate_token_overlap_threshold=float(entry["near_duplicate_token_overlap_threshold"]),
        calibrated=bool(entry.get("calibrated", False)),
        enabled=False,
        _char_re=char_re,
        _word_re=word_re,
    )


# te-IN keeps the original un-suffixed layout: its 200,165 finished rows are
# already at data/final, and relocating them would orphan every path the eval
# set, the dataset builder and the published artifact already point at.
_LEGACY_CODE = "te-IN"


def resolve_path(value: str, code: str) -> str:
    """Substitute {lang} in one config path or filename for the language code.

    Handles both shapes the config uses: a directory segment (`data/{lang}/raw`)
    and a filename infix (`pipeline.{lang}.log`). For the legacy language the
    placeholder is removed rather than filled, collapsing `data/{lang}/raw` back
    to `data/raw` and `pipeline.{lang}.log` to `pipeline.log`.
    """
    if not isinstance(value, str):
        return value
    if code == _LEGACY_CODE:
        return value.replace("/{lang}/", "/").replace(".{lang}", "")
    return value.replace("{lang}", code)


def resolve_paths(paths: dict, code: str) -> dict:
    """The config's `paths:` block with every {lang} resolved for `code`.

    One function rather than the same two-line comprehension in the
    orchestrator, the monitor, the calibrator and the dataset builder: they must
    agree on where a language's state file and exports live, and four copies of
    the rule is four chances for one of them to read an empty directory and
    report a language as unstarted when it has finished.
    """
    return {k: resolve_path(v, code) for k, v in paths.items()}


def enabled_codes(path: str = "config/languages.yaml") -> list[str]:
    languages = (load_registry(path).get("languages") or {})
    return sorted(k for k, v in languages.items() if v.get("enabled", True))


def render_prompt(template: str, language: Language) -> str:
    """Fill a prompt template's language placeholders.

    Prompts are written with {{LANGUAGE}} rather than a language name so the
    translator, judge and romanizer cannot drift apart -- one of them still
    saying "Telugu" while the run translates Hindi is the kind of mistake that
    produces fluent, confident, wrong output and passes every structural check.
    """
    return (template
            .replace("{{LANGUAGE}}", language.name)
            .replace("{{SCRIPT}}", language.script)
            .replace("{{LANGUAGE_CODE}}", language.code)
            .replace("{{SCRIPT_NOTE}}", language.script_note.rstrip())
            .replace("{{DIRECTION}}",
                     "RIGHT-TO-LEFT" if language.direction == "rtl" else "LEFT-TO-RIGHT"))
