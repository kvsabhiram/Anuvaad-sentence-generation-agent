"""Does the embedding model actually understand this language?

    python3 tools/check_embedding_support.py --language hi-IN

Free. Local. No API calls. Run it before spending anything on a new language.

WHY THIS EXISTS

Two of the pipeline's gates are embedding-based: the cross-lingual similarity
floor (is the translation about the same thing as the English?) and the
near-duplicate check. Both assume multilingual-e5-base has real representations
for the target language. For the major Indic languages it does. For Bodo,
Manipuri, Maithili, Konkani and Kashmiri it very likely does not, and an
embedding model with no representation does not fail loudly -- it returns
confident numbers that mean nothing.

The test is simple and decisive. Embed real English/target pairs and score them.
Then score DELIBERATELY MISMATCHED pairs. If the model understands the language,
matched pairs score clearly higher than mismatched ones. If the two
distributions overlap, the similarity floor is a coin toss: it will reject
correct translations and accept unrelated ones, and no threshold can fix it
because there is no signal to threshold.

This is how Telugu's 0.80 floor was arrived at -- correct translations landed at
0.89-0.92, unrelated ones at 0.73-0.74, so 0.80 sat in the gap with room either
side. A language with no gap needs the semantic floor switched off rather than
retuned, and needs to lean on the judge and the rule checks instead.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

import embedding.similarity as similarity  # noqa: E402
import pipeline.language as language_registry  # noqa: E402


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * pct))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--language", required=True)
    parser.add_argument("--config", default="config/config_gemini.yaml")
    parser.add_argument("--pairs", default=None,
                        help="JSONL with english_sentence + telugu_sentence. "
                             "Defaults to the language's own accepted export.")
    parser.add_argument("--sample", type=int, default=200)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    profile = language_registry.get(args.language)
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    source = args.pairs
    if not source:
        final = language_registry.resolve_path(
            config["paths"]["data_final"], args.language)
        source = os.path.join(final, "final_translations.jsonl")
    if not os.path.exists(source):
        print(f"ERROR: {source} not found. Run a pilot for {profile.name} first:\n"
              f"  python3 main.py --language {args.language} --input <200 rows>",
              file=sys.stderr)
        sys.exit(1)

    rows = []
    with open(source, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("english_sentence") and r.get("telugu_sentence"):
                rows.append(r)
    if len(rows) < 30:
        print(f"ERROR: only {len(rows)} usable pairs in {source}; need at least 30 "
              f"for the comparison to mean anything.", file=sys.stderr)
        sys.exit(1)

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[:args.sample]

    emb = config["embedding"]
    english = [r["english_sentence"] for r in rows]
    target = [r["telugu_sentence"] for r in rows]

    print(f"{profile.name} ({profile.code}) -- {len(rows)} pairs from {source}")
    print("embedding:", emb["model"])
    print()

    matched = similarity.semantic_similarity_scores(
        list(zip(english, target)), model=emb["model"],
        query_prefix=emb.get("query_prefix", ""), passage_prefix=emb.get("passage_prefix", ""))

    # Mismatched: each English paired with someone else's translation. Rotating
    # by one guarantees nobody keeps their own partner.
    shuffled = target[1:] + target[:1]
    mismatched = similarity.semantic_similarity_scores(
        list(zip(english, shuffled)), model=emb["model"],
        query_prefix=emb.get("query_prefix", ""), passage_prefix=emb.get("passage_prefix", ""))

    print(f"{'':14}{'min':>8}{'p01':>8}{'p25':>8}{'median':>9}{'p75':>8}{'max':>8}")
    for label, vals in (("matched", matched), ("MISMATCHED", mismatched)):
        print(f"  {label:<12}{min(vals):>8.3f}{percentile(vals,0.01):>8.3f}"
              f"{percentile(vals,0.25):>8.3f}{percentile(vals,0.50):>9.3f}"
              f"{percentile(vals,0.75):>8.3f}{max(vals):>8.3f}")

    # Judge separability by ERROR RATES, not by the width of a gap. A gap of
    # 0.028 with zero overlap is a clean signal; a gap of 0.04 with correct
    # pairs scattered through the unrelated range is not. The first version of
    # this tool called Hindi "marginal" on a 0.03 gap cut while its own overlap
    # figure said 0.0%.
    def false_reject(t: float) -> float:
        return sum(1 for m in matched if m < t) / len(matched)

    def caught(t: float) -> float:
        return sum(1 for m in mismatched if m < t) / len(mismatched)

    # The highest floor that still passes essentially every correct translation.
    # The floor is a gross-failure detector -- wrong language, garbage, empty --
    # so rejecting correct work to catch subtle mismatches is the wrong trade.
    candidates = [round(x / 100, 2) for x in range(60, 100)]
    safe = [t for t in candidates if false_reject(t) <= 0.01]
    suggested = max(safe) if safe else 0.0
    overlap = sum(1 for m in matched if m <= percentile(mismatched, 0.99)) / len(matched)

    print(f"  correct pairs inside the unrelated range : {overlap * 100:.1f}%")
    print(f"  raw ranges overlap                       : "
          f"{'yes' if min(matched) < max(mismatched) else 'no'} "
          f"(matched min {min(matched):.3f}, unrelated max {max(mismatched):.3f})")
    print()

    if overlap <= 0.02 and suggested:
        print("VERDICT: usable. Correct and unrelated translations separate cleanly.")
        print(f"  semantic_similarity_threshold: {suggested}")
        print(f"    rejects {false_reject(suggested) * 100:.1f}% of correct translations")
        print(f"    catches {caught(suggested) * 100:.1f}% of unrelated ones")
    elif overlap <= 0.10 and suggested:
        print("VERDICT: usable, but set the floor low and let the judge decide quality.")
        print(f"  semantic_similarity_threshold: {suggested}")
        print(f"    rejects {false_reject(suggested) * 100:.1f}% of correct translations")
        print(f"    catches {caught(suggested) * 100:.1f}% of unrelated ones")
    else:
        print("VERDICT: NOT USABLE for this language.")
        print(f"  {overlap * 100:.0f}% of correct translations score no better than unrelated")
        print("  ones, so the similarity floor cannot tell them apart and the")
        print("  near-duplicate check is equally blind. Do not just lower the")
        print("  threshold -- there is no signal to threshold. Run this language with")
        print("  the semantic floor disabled and the judge carrying the decision.")


if __name__ == "__main__":
    main()
