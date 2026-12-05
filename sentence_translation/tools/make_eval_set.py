"""Carve a held-out benchmark out of the finished corpus.

    python3 tools/make_eval_set.py            # writes data/eval/
    python3 tools/make_eval_set.py --test 2000 --dev 1000

Produces dev/test/train splits that do not overlap, so a model trained on the
train split can be scored on test without having seen it.

THE SPLIT IS BY WORD, NOT BY SENTENCE, and that is the whole design.

The vocabulary half of this corpus holds a median of 11 sentences per
vocabulary word, written from the same word in the same domain -- "She checked
the parcel at the counter" and "He checked his bag at the counter" are
different rows under the same word. Split those at random and siblings of every
test sentence sit in the training data, so the model is scored on something it
has effectively already seen and the number comes out flattering and wrong.

So a word goes wholly to one side. A word chosen for evaluation contributes ONE
sentence to the benchmark and its remaining siblings go to
heldout_siblings.jsonl -- kept, not deleted, because they are good data and the
call about whether to train on them is yours (see the README this writes).

Entity rows need none of that: each is its own item with no siblings, so they
are sampled sentence-wise, stratified by entity category.

Only `quality == "accepted"` rows are used, since the references have to be
translations that passed the quality gate.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_plain(base: str, rows: list[dict]) -> None:
    """Line-aligned plain text, which is what sacrebleu and COMET expect."""
    for suffix, key in (("en", "english_sentence"), ("te", "telugu_sentence"),
                        ("rom", "telugu_romanized")):
        with open(f"{base}.{suffix}", "w", encoding="utf-8") as f:
            for row in rows:
                # One line per segment: a newline inside a sentence would shift
                # every later line out of alignment with its source.
                f.write((row.get(key) or "").replace("\n", " ").strip() + "\n")


def is_entity(row: dict) -> bool:
    return str(row.get("sentence_id", ""))[:1].isalpha()


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def take_stratified(groups: dict[str, list], total: int, rng: random.Random) -> list:
    """Spread `total` picks across groups in proportion to their size.

    Largest-remainder, so the picks sum to `total` and no group that exists is
    left with nothing.
    """
    sizes = {k: len(v) for k, v in groups.items() if v}
    if not sizes:
        return []
    pool = sum(sizes.values())
    total = min(total, pool)
    raw = {k: total * n / pool for k, n in sizes.items()}
    quota = {k: min(sizes[k], max(1, int(v))) for k, v in raw.items()}
    drift = total - sum(quota.values())
    order = sorted(raw, key=lambda k: raw[k] - int(raw[k]), reverse=True)
    i = 0
    while drift != 0 and order:
        k = order[i % len(order)]
        if drift > 0 and quota[k] < sizes[k]:
            quota[k] += 1
            drift -= 1
        elif drift < 0 and quota[k] > 1:
            quota[k] -= 1
            drift += 1
        i += 1
        if i > len(order) * 50:
            break
    picked = []
    for k, n in quota.items():
        items = list(groups[k])
        rng.shuffle(items)
        picked.extend(items[:n])
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="data/final/anuvaad_en_te.jsonl")
    parser.add_argument("--input", default="input/english_sentences.with_entities.jsonl",
                        help="Source corpus, read only to recover each entity row's "
                             "`entities` list -- the exported dataset drops it, and "
                             "entity-preservation scoring needs it.")
    parser.add_argument("--out", default="data/eval")
    parser.add_argument("--test", type=int, default=2000)
    parser.add_argument("--dev", type=int, default=1000)
    parser.add_argument("--entity-share", type=float, default=0.40,
                        help="Fraction of each split that is entity sentences. The "
                             "corpus is 21%% entity rows; 40%% here is deliberate, so "
                             "every entity category gets enough rows to score on its "
                             "own. Report the two halves separately, not as one mean.")
    parser.add_argument("--seed", type=int, default=20260921)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = [r for r in read_jsonl(args.dataset) if r.get("quality") == "accepted"]
    if not rows:
        print(f"ERROR: no accepted rows in {args.dataset}", file=sys.stderr)
        sys.exit(1)

    entities_by_id = {}
    if os.path.exists(args.input):
        for row in read_jsonl(args.input):
            if row.get("entities"):
                entities_by_id[str(row["sentence_id"])] = row["entities"]

    vocab = [r for r in rows if not is_entity(r)]
    entity = [r for r in rows if is_entity(r)]

    # --- vocabulary: choose WORDS, then one sentence from each ---------------
    by_word: dict[int, list[dict]] = collections.defaultdict(list)
    for r in vocab:
        by_word[r["row_id"]].append(r)
    # Stratify the word choice by domain so the benchmark covers the corpus
    # rather than whichever domains happen to be large.
    words_by_domain: dict[str, list[int]] = collections.defaultdict(list)
    for word_id, group in by_word.items():
        words_by_domain[group[0]["domain"]].append(word_id)

    need_vocab = round((args.test + args.dev) * (1 - args.entity_share))
    chosen_words = take_stratified(words_by_domain, need_vocab, rng)
    rng.shuffle(chosen_words)

    vocab_eval, siblings = [], []
    for word_id in chosen_words:
        group = list(by_word[word_id])
        rng.shuffle(group)
        vocab_eval.append(group[0])
        siblings.extend(group[1:])

    # --- entity: sentence-wise, stratified by category -----------------------
    by_category: dict[str, list[dict]] = collections.defaultdict(list)
    for r in entity:
        by_category[r["category"]].append(r)
    need_entity = (args.test + args.dev) - len(vocab_eval)
    entity_eval = take_stratified(by_category, need_entity, rng)

    # --- drop eval rows whose English also appears in training ---------------
    eval_rows = vocab_eval + entity_eval
    eval_ids = {r["sentence_id"] for r in eval_rows}
    sibling_ids = {r["sentence_id"] for r in siblings}
    train = [r for r in rows
             if r["sentence_id"] not in eval_ids and r["sentence_id"] not in sibling_ids]
    train_english = {norm(r["english_sentence"]) for r in train}
    # Two different words can produce the same English sentence. Scoring on one
    # whose twin is in training measures recall of a memorised pair.
    leaked = [r for r in eval_rows if norm(r["english_sentence"]) in train_english]
    if leaked:
        leaked_ids = {r["sentence_id"] for r in leaked}
        eval_rows = [r for r in eval_rows if r["sentence_id"] not in leaked_ids]

    rng.shuffle(eval_rows)
    test_rows = eval_rows[:args.test]
    dev_rows = eval_rows[args.test:args.test + args.dev]

    # Attach entity lists so the scorer can check preservation without a join.
    for row in test_rows + dev_rows:
        found = entities_by_id.get(str(row["sentence_id"]))
        if found:
            row["entities"] = found
            row["is_multi_entity"] = len(found) > 1

    os.makedirs(args.out, exist_ok=True)
    for name, rows_out in (("test", test_rows), ("dev", dev_rows)):
        write_jsonl(os.path.join(args.out, f"{name}.jsonl"), rows_out)
        write_plain(os.path.join(args.out, name), rows_out)
    write_jsonl(os.path.join(args.out, "train.jsonl"), train)
    write_jsonl(os.path.join(args.out, "heldout_siblings.jsonl"), siblings)

    def describe(rows_in: list[dict]) -> str:
        ent = [r for r in rows_in if is_entity(r)]
        multi = sum(1 for r in ent if r.get("is_multi_entity"))
        cats = collections.Counter(r["category"] for r in ent)
        per_cat = ", ".join(f"{k} {v}" for k, v in sorted(cats.items()))
        return (f"{len(rows_in):,} rows -- {len(rows_in) - len(ent):,} vocabulary, "
                f"{len(ent):,} entity ({multi} multi-entity)\n      {per_cat}")

    report = [
        "Anuvaad Forge -- evaluation benchmark",
        "=" * 64,
        f"source        : {args.dataset} (accepted rows only)",
        f"seed          : {args.seed}  (same seed reproduces this split exactly)",
        "",
        f"test          : {describe(test_rows)}",
        f"dev           : {describe(dev_rows)}",
        f"train         : {len(train):,} rows",
        f"held-out siblings : {len(siblings):,} rows  (see below)",
        f"dropped for duplicate English : {len(leaked):,}",
        "",
        "LEAKAGE CONTROL",
        "  Vocabulary words were split whole: every sentence of a word chosen for",
        "  dev/test is out of train. Each such word contributes ONE sentence to the",
        f"  benchmark; its {len(siblings):,} siblings are in heldout_siblings.jsonl.",
        "",
        "  Those siblings are good data. Training on them re-introduces the leak the",
        "  split exists to prevent, so the honest default is to leave them out. If you",
        "  need the volume more than the clean number, add them to train and say so",
        "  whenever you quote a score.",
        "",
        "WHAT THE REFERENCES ARE",
        "  Telugu produced by gemini-3.5-flash-lite (or 2.5-flash on escalation) and",
        "  passed by a gemini-3.7-flash judge plus local rule and similarity checks.",
        "  They are not human translations. A score here measures agreement with that",
        "  system, which is the right yardstick for tracking your own model over time",
        "  and the wrong one for claiming absolute quality.",
        "",
        "FILES",
        "  test.jsonl / dev.jsonl       full rows, with `entities` on entity rows",
        "  test.en / test.te / test.rom line-aligned plain text for sacrebleu, COMET",
        "  train.jsonl                  everything not in dev/test and not a sibling",
        "  heldout_siblings.jsonl       siblings of the evaluated words",
        "",
        "SCORING",
        "  python3 tools/score_eval.py --hyp my_model_output.te",
        "  (one translation per line, aligned to test.en)",
    ]
    text = "\n".join(report)
    with open(os.path.join(args.out, "README.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
