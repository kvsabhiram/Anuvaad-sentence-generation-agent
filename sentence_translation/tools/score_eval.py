"""Score a model's Telugu output against the benchmark.

    python3 tools/score_eval.py --hyp my_model.te
    python3 tools/score_eval.py --hyp my_model.te --split dev --worst 10

`--hyp` is one translation per line, aligned to data/eval/test.en. A JSONL with
`sentence_id` and `telugu_sentence` works too, via --hyp-jsonl, and is safer
because it cannot silently go out of alignment.

WHAT IS REPORTED, AND WHY

chrF++ is the headline, not BLEU. Telugu is agglutinative: one Telugu word
carries what English spreads over three or four, so BLEU's whole-word matching
misses correct translations that merely inflect differently, and its scores on
Telugu are low and noisy enough to rank systems wrongly. chrF++ scores
character n-grams, which survives inflection. BLEU is printed only when
sacrebleu is installed, and only as a secondary number.

Entity preservation is reported separately and is not a similarity score at
all: it asks whether the exact planted string -- a URL, a UPI ID, Rs 1,23,456 --
came through intact. A model can score well on chrF++ while quietly rewriting
every amount, and for this corpus that failure matters more than fluency.

The two halves of the benchmark are reported separately on purpose. Averaging
an entity sentence and a plain vocabulary sentence into one number hides which
of the two a model is bad at.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline.language as language_registry  # noqa: E402
from pipeline.validation import (  # noqa: E402
    entities_preserved,
    mask_entities,
    target_script_ratio,
)

try:
    import sacrebleu  # noqa: F401
    HAVE_SACREBLEU = True
except ImportError:
    HAVE_SACREBLEU = False


# --------------------------------------------------------------------------
# chrF++ -- local implementation so the tool has no hard dependency
# --------------------------------------------------------------------------
# Follows sacrebleu's CHRF: character n-grams 1..6 and word n-grams 1..2,
# beta=2 (recall weighted four times precision), whitespace stripped from the
# character side, statistics summed over the corpus before the F is taken.
#
# Numbers from here are consistent run to run and good for tracking a model.
# For a figure anyone else will compare against, install sacrebleu and let the
# branch below use it -- small implementation differences are exactly the kind
# of thing that makes two "chrF++" numbers disagree by a point.

CHAR_ORDER, WORD_ORDER, BETA = 6, 2, 2.0


def _ngrams(tokens, n):
    return collections.Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _stats(hyp: str, ref: str):
    """Per-order (matched, hyp_total, ref_total) for char then word n-grams."""
    out = []
    h_chars, r_chars = re.sub(r"\s+", "", hyp), re.sub(r"\s+", "", ref)
    for n in range(1, CHAR_ORDER + 1):
        h, r = _ngrams(h_chars, n), _ngrams(r_chars, n)
        out.append((sum((h & r).values()), sum(h.values()), sum(r.values())))
    h_words, r_words = hyp.split(), ref.split()
    for n in range(1, WORD_ORDER + 1):
        h, r = _ngrams(h_words, n), _ngrams(r_words, n)
        out.append((sum((h & r).values()), sum(h.values()), sum(r.values())))
    return out


def chrf(pairs: list[tuple[str, str]]) -> float:
    """Corpus chrF++ in 0..100."""
    if not pairs:
        return 0.0
    orders = CHAR_ORDER + WORD_ORDER
    totals = [[0, 0, 0] for _ in range(orders)]
    for hyp, ref in pairs:
        for i, (m, h, r) in enumerate(_stats(hyp, ref)):
            totals[i][0] += m
            totals[i][1] += h
            totals[i][2] += r
    precisions, recalls = [], []
    for matched, hyp_total, ref_total in totals:
        # An order with no n-grams on a side contributes nothing rather than a
        # division by zero; scoring it as 1.0 would reward empty output.
        precisions.append(matched / hyp_total if hyp_total else 0.0)
        recalls.append(matched / ref_total if ref_total else 0.0)
    avg_p = sum(precisions) / orders
    avg_r = sum(recalls) / orders
    if avg_p + avg_r == 0:
        return 0.0
    beta_sq = BETA ** 2
    return 100 * (1 + beta_sq) * avg_p * avg_r / (beta_sq * avg_p + avg_r)


def sentence_chrf(hyp: str, ref: str) -> float:
    return chrf([(hyp, ref)])


# --------------------------------------------------------------------------

def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_hypotheses(args, refs: list[dict]) -> list[str] | None:
    if args.hyp_jsonl:
        by_id = {}
        for row in read_jsonl(args.hyp_jsonl):
            sid = str(row.get("sentence_id", ""))
            value = row.get("telugu_sentence") or row.get("translation") or row.get("hypothesis")
            if sid and isinstance(value, str):
                by_id[sid] = value.strip()
        missing = [r["sentence_id"] for r in refs if str(r["sentence_id"]) not in by_id]
        if missing:
            print(f"ERROR: {len(missing)} reference row(s) have no hypothesis, "
                  f"e.g. {missing[:5]}", file=sys.stderr)
            return None
        return [by_id[str(r["sentence_id"])] for r in refs]

    with open(args.hyp, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]
    if len(lines) != len(refs):
        # Refusing beats scoring a shifted file: a one-line offset produces a
        # plausible-looking low score rather than an obvious error.
        print(f"ERROR: {args.hyp} has {len(lines):,} lines but the split has "
              f"{len(refs):,} rows. One translation per line, same order as "
              f"{args.split}.en. Use --hyp-jsonl to match on sentence_id instead.",
              file=sys.stderr)
        return None
    return lines


def slice_report(name: str, rows: list[dict], hyps: list[str]) -> list[str]:
    if not rows:
        return []
    pairs = [(h, r["telugu_sentence"]) for r, h in zip(rows, hyps)]
    line = f"  {name:<28} n={len(rows):>5}   chrF++ {chrf(pairs):6.2f}"
    return [line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--eval-dir", default="data/eval")
    parser.add_argument("--language", default="te-IN",
                        help="Target language code, for the script check.")
    parser.add_argument("--split", default="test", choices=("test", "dev"))
    parser.add_argument("--hyp", help="One translation per line, aligned to <split>.en")
    parser.add_argument("--hyp-jsonl", help="JSONL with sentence_id + telugu_sentence")
    parser.add_argument("--worst", type=int, default=5,
                        help="Print this many lowest-scoring segments.")
    args = parser.parse_args()
    if not args.hyp and not args.hyp_jsonl:
        parser.error("give --hyp or --hyp-jsonl")

    ref_path = os.path.join(args.eval_dir, f"{args.split}.jsonl")
    if not os.path.exists(ref_path):
        print(f"ERROR: {ref_path} not found. Run tools/make_eval_set.py first.",
              file=sys.stderr)
        sys.exit(1)
    refs = list(read_jsonl(ref_path))
    hyps = load_hypotheses(args, refs)
    if hyps is None:
        sys.exit(1)

    out = [f"Benchmark: {args.split} ({len(refs):,} segments)", "=" * 64, ""]

    all_pairs = [(h, r["telugu_sentence"]) for r, h in zip(refs, hyps)]
    out.append(f"  OVERALL chrF++               {chrf(all_pairs):6.2f}")
    if HAVE_SACREBLEU:
        import sacrebleu as sb
        official = sb.CHRF(word_order=2).corpus_score(hyps, [[r["telugu_sentence"] for r in refs]])
        bleu = sb.BLEU().corpus_score(hyps, [[r["telugu_sentence"] for r in refs]])
        out.append(f"  OVERALL chrF++ (sacrebleu)   {official.score:6.2f}")
        out.append(f"  BLEU (weak on Telugu)        {bleu.score:6.2f}")
    else:
        out.append("  (pip install sacrebleu for an officially comparable chrF++ and BLEU)")
    out.append("")

    is_entity = [bool(r.get("entities")) for r in refs]
    out.append("BY HALF")
    out += slice_report("vocabulary",
                        [r for r, e in zip(refs, is_entity) if not e],
                        [h for h, e in zip(hyps, is_entity) if not e])
    out += slice_report("entity",
                        [r for r, e in zip(refs, is_entity) if e],
                        [h for h, e in zip(hyps, is_entity) if e])
    out.append("")

    ent_rows = [(r, h) for r, h in zip(refs, hyps) if r.get("entities")]
    if ent_rows:
        out.append("ENTITY PRESERVATION -- did the exact string survive?")
        by_cat: dict[str, list] = collections.defaultdict(list)
        for r, h in ent_rows:
            ok, reason = entities_preserved(h, r["entities"])
            by_cat[r["category"]].append((ok, reason))
            by_cat["multi-entity" if r.get("is_multi_entity") else "single-entity"].append((ok, reason))
            by_cat["ALL"].append((ok, reason))
        for key in ["ALL", "single-entity", "multi-entity"] + sorted(
                k for k in by_cat if k not in ("ALL", "single-entity", "multi-entity")):
            results = by_cat[key]
            kept = sum(1 for ok, _ in results if ok)
            marker = "  " if key != "ALL" else "* "
            out.append(f"{marker}{key:<28} n={len(results):>5}   "
                       f"{kept / len(results) * 100:6.2f}%  intact")
        out.append("")
        failures = collections.Counter()
        for _, reason in (x for v in [by_cat["ALL"]] for x in v):
            if reason:
                failures[reason.split(":")[0]] += 1
        if failures:
            out.append("  most common preservation failures:")
            for kind, n in failures.most_common(5):
                out.append(f"    {n:>5}  {kind}")
            out.append("")

    # A model that emits English or romanized text can still score on chrF++,
    # so check the output is actually Telugu script before trusting anything.
    #
    # Measured with the entities masked out. They are SUPPOSED to be Latin: one
    # 47-character URL drags a correct sentence under the threshold, and scoring
    # the references against themselves flagged 27 perfectly good rows before
    # this masking was added.
    profile = language_registry.get(args.language)
    bad_script = [i for i, (h, r) in enumerate(zip(hyps, refs))
                  if target_script_ratio(mask_entities(h, r.get("entities")),
                                         profile) < profile.min_target_letter_ratio]
    empty = sum(1 for h in hyps if not h.strip())
    out.append("OUTPUT SANITY")
    out.append(f"  empty outputs                {empty:>5}")
    out.append(f"  not mostly {profile.script:<10} {len(bad_script):>5}"
               + ("   <- check these before reading any score above" if bad_script else ""))
    out.append("")

    if args.worst:
        scored = sorted(
            ((sentence_chrf(h, r["telugu_sentence"]), r, h) for r, h in zip(refs, hyps)),
            key=lambda t: t[0])
        out.append(f"WORST {args.worst} SEGMENTS")
        for score, r, h in scored[:args.worst]:
            out.append(f"\n  chrF++ {score:5.1f}  [{r['category']}]  {r['sentence_id']}")
            out.append(f"    EN  {r['english_sentence'][:110]}")
            out.append(f"    REF {r['telugu_sentence'][:110]}")
            out.append(f"    HYP {h[:110]}")

    print("\n".join(out))


if __name__ == "__main__":
    main()
