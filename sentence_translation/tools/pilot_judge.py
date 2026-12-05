"""Can gemini-3.7-flash judge THIS language? One billable question, ~Rs 10.

BILLABLE. Makes 4 judge calls over 40 records. Nothing else in the pipeline
runs and nothing is written to any data directory.

WHY THIS IS THE ONLY QUESTION LEFT FOR MANIPURI
-----------------------------------------------
The embedding gate is already measured and already dead for this script. On
200 authentic FLORES sentences (mni_Beng transliterated to Meetei Mayek -- same
sentences, same language, only the script differs):

    script          mean cosine   >= 0.80 floor   beats every wrong pairing
    Bengali              0.845            94%                       92.5%
    Meetei Mayek         0.783            25%                       59.0%
    (te control)         0.903           100%                      100.0%

59% is a coin flip. Worse, read 0.783 against this config's own calibration
table for semantic_similarity_threshold: a CORRECT Meetei Mayek translation
scores in the band that table reserves for a completely unrelated sentence
(0.73-0.74) -- below even "negation flipped" (0.85). The cosine floor cannot
be tuned into working here, because there is no signal to threshold.

So Manipuri in Meetei Mayek ships only if the JUDGE can read it alone. This
script asks exactly that and nothing more.

THE TEST
--------
Two sets of the same 20 English sentences:

    CORRECT    paired with its real Manipuri translation
    CORRUPTED  paired with a DIFFERENT sentence's translation

A judge that reads Meetei Mayek scores CORRECT high and CORRUPTED near zero.
A judge that cannot read it has no way to tell them apart and will score both
alike -- usually both high, because the text looks fluent and well-formed.

Swapping whole sentences is the easiest possible catch. A judge that fails
THIS has no chance at the subtle drift that actually threatens the corpus, so
a pass here is a floor, not a clearance.

    python3 tools/pilot_judge.py --flores <dir>   # dir holds flores200_dataset/

Reads the Manipuri profile straight from languages.yaml without honouring
`enabled`, deliberately: flipping `enabled: true` to run a pilot would also
let a full 200k run start, and this script is not evidence for that.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

import pipeline.language as language_registry  # noqa: E402
from agents.judge_translation_gemini import judge_chunk  # noqa: E402

N = 20
# Judge the meaning scores only. The others (grammar, naturalness) can look
# fine on text the judge cannot actually read, because fluent-looking script
# is exactly what a swapped translation still is.
KEYS = ("meaning_preservation", "completeness", "hallucination")


def profile_for(code: str, path: str = "config/languages.yaml") -> language_registry.Language:
    """The profile despite `enabled: false` -- see the module docstring for why a
    pilot must not flip that flag."""
    return language_registry.profile_ignoring_enabled(code, path)


def load_saved_pairs(path: str) -> list[tuple[str, str]]:
    """(english, translation) from a `verify_translator.py --save` JSONL.

    Konkani and Bodo are in no public parallel corpus, so a verified
    translation run is the ONLY source of judge test data for them.
    """
    import json
    pairs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("english_sentence") and row.get("translation"):
                pairs.append((row["english_sentence"], row["translation"]))
    return pairs


def load_pairs(flores_dir: str) -> list[tuple[str, str]]:
    """(english, meetei_mayek) from FLORES-200, transliterated from Bengali.

    FLORES ships Manipuri only as mni_Beng. Meetei Mayek and Bengali write the
    same language, so transliterating gives authentic Manipuri content in the
    script actually under test -- real sentences, not invented ones.
    """
    from aksharamukha import transliterate

    def read(code: str) -> list[str]:
        p = os.path.join(flores_dir, "flores200_dataset", "dev", f"{code}.dev")
        with open(p, encoding="utf-8") as f:
            return [line.strip() for line in f][:N]

    english = read("eng_Latn")
    bengali = read("mni_Beng")
    mtei = [transliterate.process("Bengali", "MeeteiMayek", s) for s in bengali]
    return list(zip(english, mtei))


def records_for(pairs: list[tuple[str, str]], corrupt: bool) -> list[dict]:
    out = []
    for i, (english, mtei) in enumerate(pairs):
        # Shift by half the set so no sentence keeps its own translation and
        # none lands next to a near neighbour.
        translation = pairs[(i + len(pairs) // 2) % len(pairs)][1] if corrupt else mtei
        out.append({
            "sentence_id": f"{'bad' if corrupt else 'ok'}_{i:03d}",
            "domain": "pilot",
            "category": "pilot",
            "word": "pilot",
            "english_sentence": english,
            # The field is named telugu_sentence throughout the judge agent;
            # it carries whatever the target language is.
            "telugu_sentence": translation,
        })
    return out


def run(records: list[dict], config: dict, prompts_dir: str, chunk: int) -> dict[str, dict]:
    evaluations: dict[str, dict] = {}
    for start in range(0, len(records), chunk):
        evaluations.update(judge_chunk(records[start:start + chunk], config, prompts_dir))
    return evaluations


def summarise(label: str, evaluations: dict[str, dict], total: int) -> dict[str, float]:
    print(f"\n{label}  ({len(evaluations)}/{total} returned)")
    means = {}
    for key in KEYS:
        scores = [float(e[key]) for e in evaluations.values()
                  if isinstance(e.get(key), (int, float))]
        if scores:
            means[key] = statistics.mean(scores)
            print(f"    {key:22} mean {means[key]:.3f}   "
                  f"min {min(scores):.2f}  max {max(scores):.2f}")
        else:
            print(f"    {key:22} absent from every evaluation")
    return means


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config/config_gemini.yaml")
    parser.add_argument("--prompts", default="prompts")
    parser.add_argument("--language", default="mni-IN",
                        help="Registry code, e.g. mni-IN / brx-IN / kok-IN")
    parser.add_argument("--flores", default=None,
                        help="Directory containing flores200_dataset/ (Manipuri "
                             "only -- transliterates mni_Beng to Meetei Mayek)")
    parser.add_argument("--pairs", default=None,
                        help="JSONL from verify_translator.py --save. Required "
                             "for any language FLORES does not cover.")
    parser.add_argument("--chunk", type=int, default=10)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["_language"] = profile_for(args.language)
    if args.pairs:
        pairs = load_saved_pairs(args.pairs)[:N]
    elif args.flores and args.language == "mni-IN":
        pairs = load_pairs(args.flores)
    else:
        raise SystemExit(
            f"{args.language} needs --pairs: FLORES-200 covers neither Konkani "
            f"nor Bodo, and only Manipuri has a transliteration route. Run\n"
            f"  python3 tools/verify_translator.py --language {args.language} "
            f"--limit 20 --entity-free --save pairs.jsonl\nfirst.")
    if len(pairs) < 4:
        raise SystemExit(f"only {len(pairs)} pair(s); need at least 4 to compare.")
    print(f"judge model : {config['judge']['model']}")
    print(f"language    : {config['_language'].name} / {config['_language'].script}")
    print(f"records     : {len(pairs)} correct + {len(pairs)} corrupted")
    print(f"\nexample correct pair:\n  EN   {pairs[0][0][:100]}\n  MNI  {pairs[0][1][:100]}")

    good = summarise("CORRECT", run(records_for(pairs, False), config, args.prompts,
                                    args.chunk), len(pairs))
    bad = summarise("CORRUPTED (translation belongs to another sentence)",
                    run(records_for(pairs, True), config, args.prompts,
                        args.chunk), len(pairs))

    print("\n" + "=" * 68)
    if not good or not bad:
        print("INCONCLUSIVE -- the judge returned no usable scores for one set.")
        print("Check the log for a refusal or a parse failure before re-running.")
        return
    key = "meaning_preservation"
    if key not in good or key not in bad:
        print(f"INCONCLUSIVE -- {key} missing; see the per-key lines above.")
        return
    gap = good[key] - bad[key]
    print(f"{key}:  correct {good[key]:.3f}   corrupted {bad[key]:.3f}   gap {gap:+.3f}")
    print(f"(threshold in config: {config['judge_thresholds'][key]})")
    if gap >= 0.40:
        print("\nREADS IT. The judge separates correct from swapped by a wide margin,")
        print("so it can carry the semantic gate alone and Manipuri is viable in")
        print("Meetei Mayek. Next: re-run with SUBTLE corruptions (changed numbers,")
        print("dropped clauses) before trusting it on 200k sentences.")
    elif gap >= 0.15:
        print("\nPARTIAL. Some signal, but a swapped whole sentence is the easiest")
        print("catch there is. This margin will not survive subtle drift. Do not")
        print("start a full run on this.")
    else:
        print("\nBLIND. The judge scores a translation of a DIFFERENT sentence about")
        print("as highly as the correct one, so it cannot read Meetei Mayek either.")
        print("With the cosine floor already dead at 59%, nothing in the pipeline")
        print("can verify this script. Manipuri is not shippable in Meetei Mayek.")
        print("Remaining options: ship it in Bengali script (0.845 / 94%), or drop")
        print("Manipuri.")


if __name__ == "__main__":
    main()
