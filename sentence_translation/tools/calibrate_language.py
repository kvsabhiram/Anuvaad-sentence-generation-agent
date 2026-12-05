"""Read a language's pilot and print the thresholds its data actually supports.

    python3 tools/calibrate_language.py --language hi-IN

Free. Local. No API calls. Run it on a 200-sentence pilot before the full run.

WHY

Every threshold in config/languages.yaml starts as a copy of Telugu's, where it
was measured. Copied to another language it is a guess, and this project has
twice paid for a guessed threshold: a 0.95 cosine rule rejected 4,439 good
Telugu sentences, and a naturalness bar stranded 120 words of correct Indian
English. Both looked reasonable until someone plotted the distribution.

So this plots the distributions and tells you where the lines belong. It prints
a YAML block to paste into config/languages.yaml. It changes nothing itself:
you read the numbers and decide.

WHAT IT CANNOT TELL YOU

Whether the translations are any good. Every figure here describes the
distribution of what the pipeline produced and accepted -- if the model is
fluent and wrong, these numbers look excellent. Read a dozen sentences yourself.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

import embedding.similarity as similarity  # noqa: E402
import pipeline.language as language_registry  # noqa: E402
from pipeline.validation import (  # noqa: E402
    DIMENSION_KEYS,
    entities_preserved,
    mask_entities,
    target_script_ratio,
    target_token_overlap,
)


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * p))]


def spread(label: str, values: list[float], width: int = 26) -> str:
    if not values:
        return f"  {label:<{width}} (no data)"
    return (f"  {label:<{width}}n={len(values):>5}  min {min(values):6.3f}  "
            f"p01 {pct(values,0.01):6.3f}  p25 {pct(values,0.25):6.3f}  "
            f"med {pct(values,0.50):6.3f}  max {max(values):6.3f}")


def resolve_paths(config: dict, code: str) -> dict:
    return language_registry.resolve_paths(config["paths"], code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--language", required=True)
    parser.add_argument("--config", default="config/config_gemini.yaml")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    profile = language_registry.get(args.language)
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    paths = resolve_paths(config, args.language)

    state_path = paths["state_file"]
    if not os.path.exists(state_path):
        print(f"ERROR: no pilot for {profile.name}. Run one first:\n"
              f"  python3 main.py --language {args.language} --input <200 rows>",
              file=sys.stderr)
        sys.exit(1)
    with open(state_path, "r", encoding="utf-8") as f:
        entries = list(json.load(f)["sentences"].values())

    # state.json does NOT store `entities` -- they ride on the input record. The
    # first version of this tool therefore masked nothing, measured a 47-char
    # URL as non-script text, and recommended dropping the script floor from
    # 0.50 to 0.39 on the strength of it. Join them back.
    entities_by_id = {}
    input_file = paths.get("input_file")
    if input_file and os.path.exists(input_file):
        with open(input_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("entities"):
                    entities_by_id[str(row["sentence_id"])] = row["entities"]
    for e in entries:
        found = entities_by_id.get(str(e["sentence_id"]))
        if found:
            e["entities"] = found

    accepted = [e for e in entries if e["status"] == "complete"]
    if len(accepted) < 30:
        print(f"ERROR: only {len(accepted)} accepted sentences; need 30+ for the "
              f"distributions to mean anything.", file=sys.stderr)
        sys.exit(1)

    print(f"{profile.name} ({profile.code}) -- {profile.script} script, {profile.direction}")
    print(f"pilot: {state_path}")
    print("=" * 78)

    # --- outcomes ----------------------------------------------------------
    counts = collections.Counter(e["status"] for e in entries)
    tiers = collections.Counter(e["tier"] for e in entries if e.get("tier"))
    total = len(entries)
    print(f"\nOUTCOMES  ({total:,} sentences)")
    for status, n in counts.most_common():
        print(f"  {status:<22}{n:>6,}  {n / total * 100:5.1f}%")
    escalated = tiers.get(2, 0)
    print(f"  escalated to Tier 2   {escalated:>6,}  {escalated / total * 100:5.1f}%"
          f"   (Telugu measured 12%)")
    if counts.get("complete", 0) / total < 0.85:
        print("  ⚠ acceptance is well below Telugu's 97%. Before retuning anything,")
        print("    read the rejection reasons -- bad output and a mis-set threshold")
        print("    look identical in this table.")

    # --- why sentences were rejected ---------------------------------------
    reasons = collections.Counter()
    for e in entries:
        r = (e.get("reason") or "").strip()
        if r:
            reasons[r.split(";")[0].split(" 0.")[0][:46]] += 1
    if reasons:
        print("\nREJECTION REASONS (first clause)")
        for reason, n in reasons.most_common(8):
            print(f"  {n:>5}  {reason}")

    # --- judge dimensions ---------------------------------------------------
    # Only the REJECTED scores can say whether a bar is too tight. The accepted
    # set's minimum is the bar by definition, so a warning based on it fires
    # every time and means nothing.
    print("\nJUDGE DIMENSIONS -- how far BELOW the bar the rejections fell")
    print("  thresholds are global (config.yaml judge_thresholds), not per-language.")
    thresholds = config["judge_thresholds"]
    rejected = [e for e in entries if e["status"] != "complete"
                and isinstance(e.get("scores"), dict)]
    if not rejected:
        print("  nothing was rejected on judge scores in this pilot.")
    for dim in DIMENSION_KEYS:
        bar = thresholds.get(dim)
        below = [e["scores"][dim] for e in rejected
                 if isinstance(e["scores"].get(dim), (int, float))
                 and e["scores"][dim] < bar]
        if not below:
            continue
        near = sum(1 for v in below if bar - v <= 0.05)
        note = ("  ⚠ mostly near-misses: the bar may be slightly tight here"
                if near / len(below) >= 0.7 and len(below) >= 5 else "")
        print(f"  {dim:<24}n={len(below):>4}  worst {min(below):5.2f}  "
              f"best {max(below):5.2f}  bar {bar}{note}")

    # --- script ratio -------------------------------------------------------
    ratios = [target_script_ratio(mask_entities(e["telugu_sentence"], e.get("entities")),
                                  profile)
              for e in accepted if e.get("telugu_sentence")]
    print("\nSCRIPT RATIO -- measured with entities masked out")
    print(spread(f"{profile.script} ratio", ratios))
    # Recommend from the p01, not the minimum: one unusual sentence should not
    # set a corpus-wide floor. And never recommend loosening below the default
    # on a 200-row pilot -- that is not enough evidence to weaken a gate.
    # The floor separates "written in the target script" from "not written in
    # it at all" -- romanized output, English passed through, garbage. Those
    # score near zero, so any floor in the wide gap below the observed minimum
    # does the job. Tightening it toward the observed minimum buys nothing and
    # risks rejecting the entity-heavy sentences a 200-row pilot did not happen
    # to include. Recommend a change only when real rows are near or below it.
    default_floor = (language_registry.load_registry()["defaults"]
                     ["min_target_letter_ratio"])
    script_floor = default_floor
    if ratios and min(ratios) < default_floor + 0.1:
        script_floor = max(0.2, round(min(ratios) - 0.15, 2))
        print(f"  ⚠ lowest accepted row is {min(ratios):.3f}, close to the "
              f"{default_floor} floor -- recommending {script_floor}")
    elif ratios:
        print(f"  lowest accepted row {min(ratios):.3f} clears the {default_floor} "
              f"floor comfortably; no change needed")
    if ratios and pct(ratios, 0.01) < default_floor:
        print(f"  ⚠ {sum(1 for r in ratios if r < default_floor)} accepted row(s) sit below "
              f"the {default_floor} default. Check they are entity-heavy rather than "
              f"half-English before touching the floor.")

    # --- semantic similarity ------------------------------------------------
    emb = config["embedding"]
    rng = random.Random(args.seed)
    sample = accepted[:400]
    rng.shuffle(sample)
    english = [e["english_sentence"] for e in sample]
    target = [e["telugu_sentence"] for e in sample]
    matched = similarity.semantic_similarity_scores(
        list(zip(english, target)), model=emb["model"],
        query_prefix=emb.get("query_prefix", ""), passage_prefix=emb.get("passage_prefix", ""))
    mismatched = similarity.semantic_similarity_scores(
        list(zip(english, target[1:] + target[:1])), model=emb["model"],
        query_prefix=emb.get("query_prefix", ""), passage_prefix=emb.get("passage_prefix", ""))
    print("\nSEMANTIC SIMILARITY")
    print(spread("correct pairs", matched))
    print(spread("deliberately mismatched", mismatched))
    candidates = [round(x / 100, 2) for x in range(50, 100)]
    safe = [t for t in candidates
            if sum(1 for m in matched if m < t) / len(matched) <= 0.01]
    sem_floor = max(safe) if safe else 0.0
    caught = sum(1 for m in mismatched if m < sem_floor) / len(mismatched) if sem_floor else 0
    print(f"  -> floor {sem_floor}: rejects "
          f"{sum(1 for m in matched if m < sem_floor) / len(matched) * 100:.1f}% of correct, "
          f"catches {caught * 100:.1f}% of unrelated")
    if caught < 0.8:
        print("  ⚠ weak separation. The floor is a gross-failure detector here, not a")
        print("    meaning check -- let the judge carry quality.")

    # --- near-duplicate overlap --------------------------------------------
    by_row = collections.defaultdict(list)
    for e in accepted:
        if e.get("telugu_sentence"):
            by_row[e["row_id"]].append(e["telugu_sentence"])
    overlaps = []
    for texts in by_row.values():
        for i in range(1, len(texts)):
            overlaps.append(max(target_token_overlap(texts[i], t, profile)
                                for t in texts[:i]))
    print("\nNEAR-DUPLICATE -- word overlap between a word's sibling translations")
    if len(overlaps) < 20:
        print(f"  only {len(overlaps)} sibling pair(s) in this pilot -- too few to set a")
        print(f"  threshold. Keep {profile.near_duplicate_token_overlap_threshold} until a")
        print("  full run provides the data, or pilot on sentences sharing row_ids.")
        overlap_bar = profile.near_duplicate_token_overlap_threshold
    else:
        print(spread("sibling overlap", overlaps))
        overlap_bar = round(min(0.9, pct(overlaps, 0.99) + 0.05), 2)
        print(f"  -> {overlap_bar}: above the p99 of genuinely different siblings")

    # --- entity preservation ------------------------------------------------
    ent_rows = [e for e in accepted if e.get("entities")]
    if ent_rows:
        kept = sum(1 for e in ent_rows
                   if entities_preserved(e["telugu_sentence"], e["entities"])[0])
        print(f"\nENTITY PRESERVATION  {kept}/{len(ent_rows)} intact "
              f"({kept / len(ent_rows) * 100:.1f}%)")
        if kept < len(ent_rows):
            print("  ⚠ accepted sentences with broken entities means the rule check is")
            print("    not running on them -- investigate before the full run.")

    # --- the block to paste -------------------------------------------------
    print("\n" + "=" * 78)
    print(f"Paste into config/languages.yaml under `{profile.code}:`\n")
    print(f"  min_target_letter_ratio: {script_floor}")
    print(f"  semantic_similarity_threshold: {sem_floor}")
    print(f"  near_duplicate_similarity_threshold: "
          f"{profile.near_duplicate_similarity_threshold}")
    print(f"  near_duplicate_token_overlap_threshold: {overlap_bar}")
    print("  calibrated: true")
    print("\nRead a dozen translations before you trust any of it. These numbers")
    print("describe what the pipeline accepted, not whether it was right.")


if __name__ == "__main__":
    main()
