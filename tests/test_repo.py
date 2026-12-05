"""Repo-level guarantees: the data contracts are real, and nothing private ships.

Offline, no credentials, no cost. The pipelines' own behaviour is covered by
sentence_translation/tests/test_multilang.py; this file protects the things that
sit *around* the code and are easiest to let rot:

  * every example file validates against its JSON Schema, so the documented
    input/output contracts and the samples cannot drift apart
  * the schemas themselves are valid JSON Schema
  * no committed config carries a GCP project identifier or a bucket
  * the repository hygiene check passes on the working tree
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pytest
import yaml
from jsonschema import Draft202012Validator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCHEMAS = os.path.join(ROOT, "docs", "schemas")
EXAMPLES = os.path.join(ROOT, "examples")

# example file -> the schema that describes it
EXAMPLE_CONTRACTS = {
    "generation/word_sentences.sample.jsonl": "word_sentence",
    "generation/entity_sentences.sample.jsonl": "entity_sentence",
    "generation/chat_sentences.sample.jsonl": "chat_sentence",
    "translation/english_sentences.sample.jsonl": "translation_input",
    "translation/translation_audit.sample.jsonl": "translation_audit",
    "translation/parallel_corpus.sample.jsonl": "parallel_corpus",
}


def _schema(name: str) -> Draft202012Validator:
    with open(os.path.join(SCHEMAS, f"{name}.schema.json"), encoding="utf-8") as fh:
        return Draft202012Validator(json.load(fh))


def _rows(rel: str):
    with open(os.path.join(EXAMPLES, rel), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@pytest.mark.parametrize("name", sorted(set(EXAMPLE_CONTRACTS.values())))
def test_schema_is_valid_json_schema(name):
    with open(os.path.join(SCHEMAS, f"{name}.schema.json"), encoding="utf-8") as fh:
        Draft202012Validator.check_schema(json.load(fh))


@pytest.mark.parametrize("example,schema", sorted(EXAMPLE_CONTRACTS.items()))
def test_example_matches_its_contract(example, schema):
    validator = _schema(schema)
    rows = _rows(example)
    assert rows, f"{example} is empty"
    for i, row in enumerate(rows, 1):
        errors = sorted(validator.iter_errors(row), key=lambda e: list(e.path))
        assert not errors, f"{example} row {i}: {errors[0].message}"


def test_every_schema_has_an_example():
    shipped = {f[: -len(".schema.json")] for f in os.listdir(SCHEMAS) if f.endswith(".schema.json")}
    assert shipped == set(EXAMPLE_CONTRACTS.values())


def test_sentence_ids_are_unique_within_each_example():
    # The translation pipeline refuses a file with a repeated sentence_id, and the
    # generation pipeline once minted 70 of them. The samples must not model that.
    for example in EXAMPLE_CONTRACTS:
        ids = [r.get("sentence_id") or r.get("item_id") for r in _rows(example)]
        assert len(ids) == len(set(ids)), example


def test_entity_examples_really_contain_their_entities():
    # The whole point of an entity row: the planted string is in the sentence.
    for row in _rows("generation/entity_sentences.sample.jsonl"):
        for entity in row["entities"]:
            assert entity["text"] in row["english_sentence"], row["sentence_id"]


def test_word_examples_really_contain_their_word():
    for row in _rows("generation/word_sentences.sample.jsonl"):
        pattern = r"(?<!\w)" + re.escape(row["word"]) + r"(?!\w)"
        assert re.search(pattern, row["sentence"], re.IGNORECASE), row["sentence_id"]


def test_translation_example_preserves_entities():
    audit = {r["sentence_id"]: r for r in _rows("translation/translation_audit.sample.jsonl")}
    source = {r["sentence_id"]: r for r in _rows("translation/english_sentences.sample.jsonl")}
    checked = 0
    for sid, row in source.items():
        for entity in row.get("entities", []):
            assert entity["text"] in audit[sid]["telugu_sentence"], sid
            checked += 1
    assert checked, "no entity example was exercised"


def _config_files():
    for project in ("sentence_generation", "sentence_translation"):
        cfg_dir = os.path.join(ROOT, project, "config")
        for name in sorted(os.listdir(cfg_dir)):
            if name.endswith(".yaml") and name != "languages.yaml" and name != "chat_languages.yaml":
                yield os.path.join(cfg_dir, name)


@pytest.mark.parametrize("path", list(_config_files()), ids=lambda p: os.path.relpath(p, ROOT))
def test_config_commits_no_project_or_bucket(path):
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    project = (cfg.get("vertex") or {}).get("project")
    assert project is None or str(project).startswith("${"), (
        f"{os.path.relpath(path, ROOT)} hardcodes vertex.project={project!r}; "
        "use ${GOOGLE_CLOUD_PROJECT}")
    bucket = (cfg.get("paths") or {}).get("gcs_bucket")
    assert not bucket, f"{os.path.relpath(path, ROOT)} hardcodes gcs_bucket={bucket!r}"


def test_hygiene_check_passes_on_the_working_tree():
    result = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "check_repo_hygiene.py")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
