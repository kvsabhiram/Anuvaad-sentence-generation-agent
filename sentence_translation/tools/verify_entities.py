"""Independent entity-preservation check against a SHIPPED dataset.

The pipeline already checks entity preservation while it runs, and records the
verdict in state.json. This re-checks the FILE you are about to hand someone:
it reads anuvaad_en_<xx>.jsonl, joins each row back to the entity corpus by
sentence_id, and re-runs the preservation rules on the exported translation.

That distinction is the whole point. A pipeline that believes it preserved an
entity and an export that actually contains it are two different claims, and
only the second one matters to a consumer. This answers the second.

Read-only: no API calls, no state.json, safe against a live run.

    python3 tools/verify_entities.py hi-IN ta-IN        # one or more codes
    python3 tools/verify_entities.py --all              # every built dataset
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

import pipeline.language as language_registry  # noqa: E402
from pipeline.validation import entities_preserved  # noqa: E402


def load_entity_corpus(path: str) -> dict[str, dict]:
    """{sentence_id: row} for the input rows that carry planted entities."""
    want: dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            # Cheap prefilter: 158k of the 200k rows have no entities at all,
            # and json.loads on every one of them dominates the runtime.
            if '"entities"' not in line:
                continue
            record = json.loads(line)
            if record.get("entities"):
                want[str(record["sentence_id"])] = record
    return want


def check(code: str, want: dict[str, dict], paths: dict) -> bool:
    final_dir = language_registry.resolve_path(paths["data_final"], code)
    stem = f"anuvaad_en_{code.split('-')[0]}"
    path = os.path.join(final_dir, f"{stem}.jsonl")
    if not os.path.exists(path):
        print(f"{code:<8} not built -- run tools/build_dataset.py --language {code}")
        return True

    total = intact = 0
    reasons: collections.Counter = collections.Counter()
    examples: list[tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            source = want.get(str(row.get("sentence_id", "")))
            if not source:
                continue
            total += 1
            ok, why = entities_preserved(row.get("telugu_sentence") or "",
                                         source["entities"])
            if ok:
                intact += 1
            else:
                reasons[why.split(":")[0]] += 1
                if len(examples) < 5:
                    examples.append((str(row["sentence_id"]), why))

    pct = (intact / total * 100) if total else 0.0
    missing = len(want) - total
    print(f"{code:<8} {intact:>7,}/{total:<7,} = {pct:7.3f}%   "
          f"({missing:,} of {len(want):,} entity rows did not reach the export)")
    for reason, n in reasons.most_common():
        print(f"           {reason:<18} {n:,}")
    for sid, why in examples:
        print(f"           e.g. {sid}: {why[:110]}")
    return total == intact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("languages", nargs="*", help="language codes to check")
    parser.add_argument("--all", action="store_true",
                        help="check every enabled language that has a built dataset")
    parser.add_argument("--config", default="config/config_gemini.yaml")
    args = parser.parse_args()

    codes = language_registry.enabled_codes() if args.all else args.languages
    if not codes:
        parser.error("name at least one language code, or pass --all")

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    paths = config["paths"]

    want = load_entity_corpus(paths["input_file"])
    print(f"entity corpus: {len(want):,} rows with planted entities\n")

    # Exit non-zero if any language lost an entity, so this can gate a release.
    all_clean = all(check(code, want, paths) for code in codes)
    sys.exit(0 if all_clean else 1)


if __name__ == "__main__":
    main()
