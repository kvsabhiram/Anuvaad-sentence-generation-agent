"""Compile the shippable English-to-target parallel corpus from the pipeline's
export, in both the native script and Roman.

`data/<lang>/final/final_translations.jsonl` is the pipeline's own record: it
carries every judge score, similarity, model stamp and status, because that is
what you need to audit a run. This produces the thing you hand to a training job
or a collaborator instead -- the sentence pair, the two scripts, and enough
metadata to slice it -- and re-checks the properties a consumer will assume hold.

Read-only with respect to the pipeline: it never touches state.json, makes no
API calls, and is safe to re-run after every pipeline run -- including while
another language is mid-flight.

    python3 tools/build_dataset.py --language hi-IN

--language is required. It used to default to Telugu, which was correct while
Telugu was the only corpus; once a second language existed, a defaulted run
silently rebuilt te-IN's dataset while reporting success for whichever language
you had in mind.

Outputs, into that language's final/ directory (te-IN keeps data/final):
    anuvaad_en_<xx>.jsonl   one record per sentence pair
    anuvaad_en_<xx>.csv     the same, for spreadsheets
    anuvaad_en_<xx>.report  what was checked and what it found
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

import pipeline.language as language_registry  # noqa: E402

# The columns a consumer actually needs. Judge scores stay in the audit export.
FIELDS = [
    "sentence_id",
    "row_id",
    "domain",
    "category",
    "word",
    "english_sentence",
    "telugu_sentence",
    "telugu_romanized",
    "translation_model",
    "judge_model",
    # "accepted"          passed every judge threshold and the similarity floor
    # "below_threshold"   has a translation, did not pass. Only present with
    #                     --include-unresolved. `quality_reason` says which
    #                     check it missed, so a training job can drop or
    #                     down-weight exactly the ones it cares about instead of
    #                     taking the whole tail on trust.
    "quality",
    "quality_reason",
    # False when the judge left some native script in the field that should be
    # its Roman rendering. The sentence PAIR is unaffected, so the row still
    # ships -- dropping a good translation over a cosmetic flaw in a secondary
    # field would cost more than it protects. Filter on this if you are
    # consuming the romanization specifically.
    "romanization_clean",
]


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def build(config_path: str, code: str, include_unresolved: bool = False) -> int:
    config = load_config(config_path)
    profile = language_registry.get(code)
    # Same substitution the pipeline used when it wrote these files, from the
    # same function -- so the builder cannot look in a directory the run never
    # wrote to and report an empty corpus as a finished one.
    paths = language_registry.resolve_paths(config["paths"], profile.code)
    final_dir = paths["data_final"]
    # The script test comes from the language profile, not a literal: a Telugu
    # regex run over Hindi matches nothing, which would quarantine every single
    # row as "no target script" and still exit 0.
    script_re = profile.script_char_re()
    stem = f"anuvaad_en_{profile.code.split('-')[0]}"
    source = os.path.join(final_dir, "final_translations.jsonl")
    if not os.path.exists(source):
        print(f"ERROR: {source} not found -- run the pipeline for "
              f"{profile.name} first:\n"
              f"  python3 main.py --language {profile.code}", file=sys.stderr)
        return 1

    incoming = [(r, "accepted") for r in _read_jsonl(source)]
    unresolved_path = os.path.join(final_dir, "unresolved_translations.jsonl")
    if include_unresolved:
        if not os.path.exists(unresolved_path):
            print(f"ERROR: --include-unresolved needs {unresolved_path}, which the "
                  f"pipeline writes on its next run.", file=sys.stderr)
            return 1
        incoming += [(r, "below_threshold") for r in _read_jsonl(unresolved_path)]

    rows: list[dict] = []
    seen_ids: set[str] = set()
    problems: collections.Counter = collections.Counter()
    flags: collections.Counter = collections.Counter()
    # Held back rather than dropped silently: a consumer that assumed
    # romanization is Roman-only would be wrong about these, and a duplicate id
    # breaks any downstream join.
    quarantined: list[dict] = []

    for record, quality in incoming:
            sid = str(record.get("sentence_id", ""))
            english = (record.get("english_sentence") or "").strip()
            telugu = (record.get("telugu_sentence") or "").strip()
            romanized = (record.get("telugu_romanized") or "").strip()

            # Excluded only when the PAIR itself is unusable. Everything else is
            # flagged on the row and still shipped.
            reason = None
            if not sid:
                reason = "missing sentence_id"
            elif sid in seen_ids:
                reason = "duplicate sentence_id"
            elif not english or not telugu:
                reason = "empty english or telugu"
            elif not script_re.search(telugu):
                reason = f"translation has no {profile.script} script"

            if reason:
                problems[reason] += 1
                quarantined.append({**{k: record.get(k) for k in FIELDS if k != "romanization_clean"},
                                    "problem": reason})
                if reason != "duplicate sentence_id":
                    seen_ids.add(sid)
                continue

            seen_ids.add(sid)
            if not romanized:
                flags["missing romanization"] += 1
            elif script_re.search(romanized):
                flags[f"romanization contains some {profile.script} script"] += 1
            if quality != "accepted":
                flags[f"quality = {quality}"] += 1
            row = {k: record.get(k) for k in FIELDS}
            row["romanization_clean"] = bool(romanized) and not script_re.search(romanized)
            row["quality"] = quality
            row["quality_reason"] = (record.get("reason") or "") if quality != "accepted" else ""
            rows.append(row)

    rows.sort(key=lambda r: (int(r["row_id"]), str(r["sentence_id"])))

    jsonl_path = os.path.join(final_dir, f"{stem}.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_path = os.path.join(final_dir, f"{stem}.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    if quarantined:
        held_path = os.path.join(final_dir, f"{stem}.excluded.jsonl")
        with open(held_path, "w", encoding="utf-8") as f:
            for row in quarantined:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # --- report -------------------------------------------------------------
    total_input = 0
    input_file = paths["input_file"]
    if os.path.exists(input_file):
        with open(input_file, "r", encoding="utf-8") as f:
            total_input = sum(1 for line in f if line.strip())

    by_model = collections.Counter(r["translation_model"] for r in rows)
    words = {r["word"] for r in rows}
    per_word = collections.Counter(r["row_id"] for r in rows)

    accepted_rows = sum(1 for r in rows if r["quality"] == "accepted")
    lines = [
        f"Anuvaad Forge -- English/{profile.name} parallel corpus",
        "=" * 60,
        f"language              : {profile.code} ({profile.name}, {profile.script})",
        f"source                : {source}",
    ]
    if include_unresolved:
        lines.append(f"                      + {unresolved_path}")
    lines.append(f"sentence pairs        : {len(rows):,}")
    if include_unresolved:
        lines += [
            f"  quality=accepted    : {accepted_rows:,}",
            f"  quality=below_threshold : {len(rows) - accepted_rows:,}  "
            f"(filter on the `quality` column)",
        ]
    if total_input:
        lines.append(f"coverage of input     : {len(rows):,} / {total_input:,} "
                     f"({len(rows) / total_input * 100:.2f}%)")
    lines += [
        f"distinct words        : {len(words):,}",
        f"sentences per word    : min {min(per_word.values())}, "
        f"median {sorted(per_word.values())[len(per_word) // 2]}, max {max(per_word.values())}"
        if per_word else "sentences per word    : n/a",
        "",
        f"Both scripts on every exported row ({profile.script} and Roman):",
        f"  native script       : {sum(1 for r in rows if r['telugu_sentence']):,}",
        f"  romanized           : {sum(1 for r in rows if r['telugu_romanized']):,}",
        f"  romanization_clean  : {sum(1 for r in rows if r['romanization_clean']):,}",
        "",
        "Translated by:",
    ]
    for model, count in by_model.most_common():
        lines.append(f"  {model or 'unknown':<24} {count:>8,}  ({count / len(rows) * 100:.1f}%)")

    lines += ["", "Shipped, but flagged on the row (filter on `quality` / `romanization_clean`):"]
    if flags:
        for reason, count in flags.most_common():
            lines.append(f"  {reason:<42} {count:>6,}")
    else:
        lines.append("  nothing")

    lines += ["", "Excluded -- the sentence pair itself is unusable:"]
    if problems:
        for reason, count in problems.most_common():
            lines.append(f"  {reason:<42} {count:>6,}")
    else:
        lines.append("  nothing -- every pair passed every check")

    lines += [
        "",
        "Files written:",
        f"  {jsonl_path}",
        f"  {csv_path}",
    ]
    if quarantined:
        lines.append(f"  {os.path.join(final_dir, stem + '.excluded.jsonl')}")

    report = "\n".join(lines)
    report_path = os.path.join(final_dir, f"{stem}.report")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # Required, not defaulted: see the module docstring. A wrong-language
    # rebuild looks exactly like a successful one.
    parser.add_argument("--language", required=True,
                        help="target language code, e.g. hi-IN. Available: "
                             + ", ".join(language_registry.enabled_codes()))
    parser.add_argument("--config", default="config/config_gemini.yaml")
    parser.add_argument(
        "--include-unresolved",
        action="store_true",
        help=(
            "Also export sentences that have a translation but never passed the "
            "quality gate, marked quality=below_threshold with the check they "
            "missed in quality_reason. Use this when you need full coverage of "
            "the input and intend to filter or down-weight the tail yourself; "
            "the default output is accepted pairs only."
        ),
    )
    args = parser.parse_args()
    sys.exit(build(args.config, args.language,
                   include_unresolved=args.include_unresolved))


if __name__ == "__main__":
    main()
