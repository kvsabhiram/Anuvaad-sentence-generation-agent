"""End-to-end check of ANY translation provider on real corpus sentences.

BILLABLE and tiny: 10 sentences of ~76 characters is about Rs 1.60.

WHAT THIS CATCHES THAT THE PLACEHOLDER PROBE CANNOT
---------------------------------------------------
tools/probe_sarvam_placeholders.py showed all nine placeholder formats
surviving 3/3. That result is also exactly what passthrough looks like: if the
API returned the English input unchanged, every placeholder would survive
perfectly and the probe would call it a pass. The probe never checked that a
translation happened at all.

So this script checks the things that actually have to be true, on the real
translate_chunk code path, with real sentences and real entities from the
corpus input:

    1. OUTPUT IS IN THE TARGET SCRIPT, by the same
       validation.target_script_ratio the pipeline gates on. Catches
       passthrough, wrong-language output, and empty results.
    2. ENTITIES SURVIVE, by the same validation.entities_preserved the
       pipeline gates on -- not by my own re-implementation of the rule.
    3. NOTHING WAS SILENTLY DROPPED. A sentence missing from the result means
       its placeholders did not come back; that is correct behaviour, but you
       need to know the rate before costing a run.

It prints every translation so a reader who knows the language can judge them.
No automated check substitutes for that on the first ten sentences.

    export SARVAM_API_KEY='sk_...'
    python3 tools/verify_translator.py --language sd-IN --limit 10
"""

from __future__ import annotations

import argparse
import os
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

import pipeline.language as language_registry  # noqa: E402
import pipeline.orchestrator as orchestrator  # noqa: E402
import pipeline.validation as validation  # noqa: E402


def scripts_in(text: str) -> dict[str, int]:
    """Unicode script name -> letter count. Names what actually came back.

    A script-ratio of 0.00 has several very different causes and guessing wrong
    sends you after the wrong bug. Measured on sd-IN: Sarvam returned genuine
    Sindhi in DEVANAGARI for 7 of 8 sentences and Perso-Arabic for 1, which
    reads identically to passthrough through a ratio alone but means something
    completely different.
    """
    return dict(Counter(unicodedata.name(ch, "?").split()[0]
                        for ch in text if ch.isalpha()))


def pick_records(path: str, limit: int, entity_free: bool = False) -> list[dict]:
    """Real input sentences, preferring ones that carry entities.

    Goes through the orchestrator's own load_input_sentences rather than
    reading the JSONL directly, so these records have exactly the shape
    translate_chunk gets in production -- `english_sentence`, not the input
    file's `sentence`. Hand-rolling that mapping here is what hid the
    `value`/`text` entity-key bug in the first place.

    Entity-free sentences would pass the placeholder check trivially, which is
    the failure mode this script exists to rule out, so they come last.
    """
    records = orchestrator.load_input_sentences(path)
    with_entities = [r for r in records if r.get("entities")]
    without = [r for r in records if not r.get("entities")]
    # entity_free targets the 79% of the corpus that carries no entities, where
    # the gate has to score meaning alone. Entity-heavy sentences flatter every
    # score, because both sides share the identical Latin strings.
    ordered = (without + with_entities) if entity_free else (with_entities + without)
    return ordered[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config/config_gemini.yaml")
    parser.add_argument("--language", required=True, help="e.g. sd-IN / mai-IN / ks-IN")
    parser.add_argument("--provider", default="sarvam",
                        choices=("sarvam", "gemini-vertex"),
                        help="Which translator to exercise. sarvam silently "
                             "returned Sindhi in the wrong script once, so "
                             "verify, do not assume.")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--save", default=None,
                        help="Write the verified (english, translation) pairs to "
                             "this JSONL so tools/pilot_judge.py can ask whether "
                             "the judge can actually read the language. For a "
                             "language with no public parallel corpus (Konkani, "
                             "Bodo) this is the only way to get judge test data.")
    parser.add_argument("--entity-free", action="store_true",
                        help="Pick sentences with NO entities -- 79%% of the corpus "
                             "(158,490 of 200,165). Entity-heavy sentences inflate "
                             "every measurement, because both sides share the same "
                             "Latin URLs and IDs: Meetei Mayek scored 0.783/59%% on "
                             "entity-free FLORES text and 0.880/100%% on 6-entity "
                             "sentences. Use this for a gate reading that reflects "
                             "the bulk of the corpus.")
    parser.add_argument("--no-mask", action="store_true",
                        help="Send entities to Sarvam unmasked and check whether "
                             "it preserves them natively. Masking costs a whole "
                             "sentence whenever a placeholder is eaten, so if "
                             "native preservation holds, masking is the worse "
                             "trade. Compare both runs before deciding.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    profile = language_registry.profile_ignoring_enabled(args.language)
    config["_language"] = profile
    translator = orchestrator._translator_for({"provider": args.provider})
    if args.no_mask:
        config.setdefault("sarvam", {})["mask_entities"] = False

    # Through the shared resolver, not a raw read: it is the one place the
    # {lang} rule and te-IN's legacy layout are implemented.
    paths = language_registry.resolve_paths(config["paths"], profile.code)
    records = pick_records(paths["input_file"], args.limit,
                           entity_free=args.entity_free)
    if not records:
        raise SystemExit(f"no records read from {paths['input_file']}")
    n_ent = sum(1 for r in records if r.get("entities"))
    chars = sum(len(r["english_sentence"]) for r in records)
    print(f"provider   : {args.provider}")
    print(f"language   : {profile.name} ({profile.code}) / {profile.script}")
    print(f"sentences  : {len(records)}  ({n_ent} carrying entities)")
    print(f"entities   : {'MASKED (placeholders)' if not args.no_mask else 'UNMASKED (native preservation)'}")
    print(f"cost       : ~{chars:,} chars, about Rs {chars / 1000 * 2:.2f}\n")

    translator.check_config(config, "prompts")
    out = translator.translate_chunk(records, config, "prompts", "tier1")

    dropped = [r["sentence_id"] for r in records if r["sentence_id"] not in out]
    rule_fails, entity_fails = [], []
    for record in records:
        sid = record["sentence_id"]
        translation = out.get(sid)
        if not translation:
            continue
        entities = record.get("entities")
        # The production gate itself, not a hand-picked piece of it. Calling
        # target_script_ratio directly was wrong: the pipeline measures the
        # ratio with entities MASKED, because entities are supposed to be
        # Latin. On a sentence carrying a URL, an email and an order ID the
        # unmasked ratio falls below the floor on arithmetic alone, which
        # failed correct Kashmiri and Maithili translations here.
        passed, reason = validation.check_translation_rules(
            record["english_sentence"], translation, config["rules"], profile, entities)
        # Reported separately: entities_preserved is a fact about the output,
        # while check_translation_rules folds it in with script and leakage.
        ok_entities, detail = (True, "")
        if entities:
            ok_entities, detail = validation.entities_preserved(translation, entities)
        if not passed:
            rule_fails.append((sid, reason))
        if not ok_entities:
            entity_fails.append((sid, detail))
        # Ratio on the masked text, so the printed number is the one the gate
        # actually used.
        measured = validation.mask_entities(translation, entities) if entities else translation
        ratio = validation.target_script_ratio(measured, profile)
        flags = []
        if not passed:
            flags.append(f"RULE {reason[:46]}")
        if not ok_entities:
            flags.append(f"ENTITY {detail[:40]}")
        found = scripts_in(translation)
        shown = ", ".join(f"{k.title()} {v}" for k, v in
                          sorted(found.items(), key=lambda kv: -kv[1])[:3])
        print(f"[{sid}] masked-script {ratio:.2f} [{shown}] {'  '.join(flags)}")
        print(f"   EN : {record['english_sentence']}")
        print(f"   {profile.code} : {translation}")
        if record.get("entities"):
            print(f"   ent: {[e.get('value') for e in record['entities']]}")
        print()

    if args.save:
        import json as _json
        with open(args.save, "w", encoding="utf-8") as fh:
            for record in records:
                if out.get(record["sentence_id"]):
                    fh.write(_json.dumps({
                        "sentence_id": record["sentence_id"],
                        "english_sentence": record["english_sentence"],
                        "translation": out[record["sentence_id"]],
                    }, ensure_ascii=False) + "\n")
        print(f"saved {sum(1 for r in records if out.get(r['sentence_id']))} "
              f"pair(s) to {args.save}\n")

    print("=" * 70)
    translated = len(out)
    print(f"translated         : {translated}/{len(records)}")
    print(f"dropped (entity)   : {len(dropped)}" + (f"  {dropped}" if dropped else ""))
    print(f"rule failures      : {len(rule_fails)}")
    for sid, reason in rule_fails:
        print(f"    {sid}: {reason}")
    print(f"entity failures    : {len(entity_fails)}" + (f"  {entity_fails}" if entity_fails else ""))
    loss = len(dropped) / len(records) * 100
    print(f"placeholder loss   : {loss:.0f}% of this sample "
          f"(~{loss / 100 * 200165:,.0f} of 200,165 if representative -- it is "
          f"not, these were chosen entity-heavy)")

    if not translated:
        print("\nFAIL -- nothing came back. Check the key and the log.")
        return
    script_fails = [(sid, r) for sid, r in rule_fails if "script ratio" in r]
    if script_fails:
        print(f"\nFAIL -- {len(script_fails)} output(s) are not in {profile.script}.")
        # Read the bracketed script counts above before concluding anything.
        # Three causes look identical through the ratio alone:
        #   LATIN only        the API echoed the English back
        #   another Indic     real translation in the WRONG script. Measured on
        #                     sd-IN: 7 of 8 came back as Devanagari Sindhi, 1 as
        #                     Perso-Arabic. sarvam-translate:v1 supports neither
        #                     output_script nor transliteration, so this is not
        #                     controllable from the request, and aksharamukha
        #                     has no Sindhi target to convert it after the fact.
        #   mostly digits     the sentence is nearly all entities; raise --limit
        print("Check the bracketed script counts per line above: Latin-only means")
        print("the API echoed English, another Indic script means it translated")
        print("correctly into the wrong script -- a different and worse problem,")
        print("because output script is not a request parameter on this model.")
        return
    if rule_fails:
        print(f"\nPARTIAL -- translations are in {profile.script}, but "
              f"{len(rule_fails)} failed another rule (listed above).")
        return
    if entity_fails or dropped:
        print(f"\nPARTIAL -- script and rules pass. {len(entity_fails)} entity "
              f"failure(s), {len(dropped)} dropped to lost placeholders.")
        print("The dropped ones are the real cost here: each costs the sentence an")
        print("attempt, and the rate must be measured on a REPRESENTATIVE sample")
        print("(not this entity-heavy one) before costing a full run.")
        return
    print(f"\nPASS -- every sentence is in {profile.script} with entities intact.")
    print("Read the translations above before trusting this; the automated checks")
    print(f"confirm script and entities, not that the {profile.name} is any good.")


if __name__ == "__main__":
    main()
