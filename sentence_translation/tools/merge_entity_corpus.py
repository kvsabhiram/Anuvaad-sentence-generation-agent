"""Merge the entity corpus into the translation pipeline's input.

The entity sentences are produced by sentence_generation/main_entities.py and
are translated by this pipeline like any other English sentence -- with one
addition: each row carries its `entities`, so pipeline/validation.py can verify
the planted strings survived into the Telugu.

Refuses rather than overwrites. The existing input is a finished 158,490-row
corpus whose translations are already paid for, so this writes a NEW file by
default and checks for id collisions before writing anything -- a repeated
sentence_id silently merges two different sentences into one state entry.

    python3 tools/merge_entity_corpus.py \
        --entities ../sentence_generation/data/entities/entity_sentences.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# The vocabulary corpus and the entity corpus grew up in different pipelines and
# name the sentence differently. Normalising here rather than teaching every
# downstream consumer both spellings keeps the merged file a single shape.
BASE_FIELDS = ["row_id", "sentence_id", "domain", "category", "word",
               "sentence", "context", "overall_score"]


def normalise_entity_row(row: dict) -> dict:
    out = {
        "row_id": row.get("row_id"),
        "sentence_id": row.get("sentence_id"),
        "domain": row.get("domain", "entities"),
        "category": row.get("category", ""),
        "word": row.get("word", ""),
        # english_sentence -> sentence
        "sentence": row.get("english_sentence") or row.get("sentence"),
        # `context` carries the scenario, which is what it means for these rows.
        "context": row.get("scenario", ""),
        "overall_score": row.get("overall_score"),
    }
    # Carried beyond the shared schema on purpose: the translation pipeline
    # needs `entities` to verify the planted strings survived, and the rest
    # lets the finished corpus be filtered by entity type without a join.
    for key in ("entities", "entity_category", "entity_variant",
                "is_multi_entity", "generator_model", "judge_model"):
        if row.get(key) is not None:
            out[key] = row[key]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", default="input/english_sentences.jsonl",
                        help="The existing English corpus (read only).")
    parser.add_argument("--entities", required=True,
                        help="entity_sentences.jsonl from the entity pipeline.")
    parser.add_argument("--out", default="input/english_sentences.with_entities.jsonl",
                        help="Where to write the merged corpus. Never the base file "
                             "unless you pass it explicitly.")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite --out if it already exists.")
    args = parser.parse_args()

    for path in (args.base, args.entities):
        if not os.path.exists(path):
            print(f"ERROR: {path} not found", file=sys.stderr)
            return sys.exit(1)
    if os.path.exists(args.out) and not args.force:
        print(f"ERROR: {args.out} exists. Pass --force to overwrite.", file=sys.stderr)
        return sys.exit(1)

    base = list(read_jsonl(args.base))
    extra = [normalise_entity_row(r) for r in read_jsonl(args.entities)]

    empty = [r for r in extra if not (r.get("sentence") or "").strip()]
    if empty:
        print(f"ERROR: {len(empty)} entity row(s) have no sentence. Nothing was written.",
              file=sys.stderr)
        return sys.exit(1)

    ids = collections.Counter(str(r.get("sentence_id")) for r in base + extra)
    clashes = [i for i, n in ids.items() if n > 1]
    if clashes:
        print(f"ERROR: {len(clashes)} duplicate sentence_id(s), e.g. {clashes[:5]}.\n"
              f"State is keyed by sentence_id -- merging would pair translations with "
              f"the wrong source. Nothing was written.", file=sys.stderr)
        return sys.exit(1)

    missing_entities = [r for r in extra if not r.get("entities")]
    if missing_entities:
        print(f"ERROR: {len(missing_entities)} entity row(s) carry no `entities` field, "
              f"so their translations could not be checked for preservation. "
              f"Nothing was written.", file=sys.stderr)
        return sys.exit(1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in base:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        for row in extra:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_cat = collections.Counter(r.get("entity_category") for r in extra)
    multi = sum(1 for r in extra if r.get("is_multi_entity"))
    shared = [r for r in extra if set(BASE_FIELDS) - set(r)]
    if shared:
        print(f"WARNING: {len(shared)} entity row(s) are missing a shared field",
              file=sys.stderr)
    print(f"wrote {args.out}")
    print(f"  existing corpus : {len(base):,}")
    print(f"  entity corpus   : {len(extra):,}  ({multi:,} multi-entity, "
          f"{multi / len(extra) * 100:.1f}%)" if extra else "  entity corpus   : 0")
    print(f"  TOTAL           : {len(base) + len(extra):,}")
    for cat, n in sorted(by_cat.items()):
        print(f"      {str(cat):<16} {n:>7,}")
    print(f"\nPoint paths.input_file at {args.out} in config/config_gemini.yaml, then run main.py.")


if __name__ == "__main__":
    main()
