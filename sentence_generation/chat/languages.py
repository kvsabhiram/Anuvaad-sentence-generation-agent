"""Target-language profiles for the chat extension.

Trimmed sibling of sentence_translation/pipeline/language.py's registry --
same shape (load_registry/get/render_prompt/resolve_paths), minus the
script-ratio and semantic-similarity thresholds that pipeline needs and this
one doesn't: chat has no deterministic script gate or cross-lingual embedding
floor, so the judge is the only semantic check, same as it already was for
Telugu. Not a cross-import from sentence_translation/ -- the two pipelines are
deliberately independent (own venv, own config, own data).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import yaml

_REGISTRY_CACHE: dict[str, dict] = {}


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    script: str
    direction: str
    script_note: str
    provider: str  # "gemini" | "sarvam"


# Pseudo-profile used only internally, for the Sarvam languages' first step:
# Gemini writes English paraphrases of the seed meaning (see chat/agent.py),
# which Sarvam then translates. Never a real --language choice.
ENGLISH = Language(code="en", name="English", script="Latin", direction="ltr",
                   script_note="", provider="gemini")


def load_registry(path: str = "config/chat_languages.yaml") -> dict:
    key = os.path.abspath(path)
    if key not in _REGISTRY_CACHE:
        with open(path, "r", encoding="utf-8") as f:
            _REGISTRY_CACHE[key] = yaml.safe_load(f)
    return _REGISTRY_CACHE[key]


def get(code: str, path: str = "config/chat_languages.yaml") -> Language:
    registry = load_registry(path)
    languages = registry.get("languages") or {}
    if code not in languages:
        raise ValueError(f"unknown language {code!r}. Available: {', '.join(sorted(languages))}")
    defaults = registry.get("defaults") or {}
    entry = {**defaults, **languages[code]}
    return Language(
        code=code,
        name=entry["name"],
        script=entry.get("script", entry["name"]),
        direction=entry.get("direction", "ltr"),
        script_note=entry.get("script_note", ""),
        provider=entry.get("provider", "gemini"),
    )


def all_codes(path: str = "config/chat_languages.yaml") -> list[str]:
    return sorted((load_registry(path).get("languages") or {}))


# te-IN is NOT a legacy exception here (contrast
# sentence_translation/pipeline/language.py's _LEGACY_CODE): the chat
# extension's Telugu output is a 20-seed pilot, not 200k finished rows, so it
# was migrated to the same {lang}-templated layout as every other language
# rather than kept as a special case.
def resolve_path(value, code: str) -> str:
    """Substitute {lang} in one config path or filename for the language code."""
    if not isinstance(value, str):
        return value
    return value.replace("{lang}", code)


def resolve_paths(paths: dict, code: str) -> dict:
    return {k: resolve_path(v, code) for k, v in paths.items()}


def render_prompt(template: str, language: Language) -> str:
    """Fill a prompt template's language placeholders. Same contract as
    sentence_translation/pipeline/language.py::render_prompt, so the two
    pipelines' prompt-writing convention stays recognizable."""
    return (template
            .replace("{{LANGUAGE}}", language.name)
            .replace("{{SCRIPT}}", language.script)
            .replace("{{LANGUAGE_CODE}}", language.code)
            .replace("{{SCRIPT_NOTE}}", language.script_note.rstrip())
            .replace("{{DIRECTION}}",
                     "RIGHT-TO-LEFT" if language.direction == "rtl" else "LEFT-TO-RIGHT"))
