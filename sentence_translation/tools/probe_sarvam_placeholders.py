"""Which entity placeholder survives a Sarvam translation?

BILLABLE, but trivially so: a few hundred characters at Rs 2 per 1,000, well
inside the Rs 100 free signup credit.

WHY THIS HAS TO BE MEASURED
---------------------------
Sarvam's /translate takes no prompt, so entity rules cannot be instructed the
way they are for Gemini. agents/translator_sarvam.py therefore masks every
entity to a placeholder, translates, and substitutes the original back. That
whole approach rests on one assumption nobody has checked: that the translator
passes the placeholder through UNCHANGED.

If it doesn't -- drops it, translates it, reorders it, inserts a space, or
transliterates the digits -- every sentence carrying a URL, an email or an ID
is dropped as unverifiable, and you find out after paying for the run instead
of before. This script asks the question for about Rs 5.

    export SARVAM_API_KEY='sk_...'
    python3 tools/probe_sarvam_placeholders.py --language sd-IN

A format passes only if the placeholder comes back BYTE-IDENTICAL and exactly
once. "Nearly right" is a failure: a placeholder with an inserted space no
longer matches, so the entity is lost just as completely as if it vanished.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.translator_sarvam import _post  # noqa: E402

# Candidate forms, roughly in order of how likely a subword tokenizer is to
# keep them intact. ASCII brackets and digits usually survive; exotic glyphs
# and bare digits usually do not.
CANDIDATES = [
    "[[{i}]]",
    "[{i}]",
    "<{i}>",
    "{{{i}}}",
    "#{i}#",
    "@{i}@",
    "__{i}__",
    "XX{i}XX",
    "⟦{i}⟧",
]

# Sentences shaped like the corpus: an entity mid-sentence, two entities in one
# sentence, and an entity at the very end where truncation would hide it.
TEMPLATES = [
    "Please visit {p0} before the deadline to confirm your booking.",
    "Send the invoice to {p0} and copy the reference number {p1} in the subject line.",
    "The application status was last updated on {p0}.",
    # The 1-2 placeholder cases above all passed 9/9 formats, and then real
    # 6-entity sentences lost placeholders anyway: brx-IN dropped 2 of 10,
    # ks-IN 3 of 10. Loss scales with placeholder COUNT, so the probe has to
    # test at the count that actually fails. These two mirror the corpus rows
    # that broke (dates_05250, numbers_05250).
    "Your ticket for {p0} at {p1} booked via {p2} with a {p3} tax totaling "
    "{p4} can be viewed at {p5}.",
    "Your token number is {p0} for the appointment on {p1} at {p2}, paid via "
    "{p3}, with guidelines at {p4} or by calling {p5}.",
]


def probe(fmt: str, language: str, key: str, timeout: float) -> tuple[int, int, list[str]]:
    """Returns (survived, total, notes) for one placeholder format."""
    survived, total, notes = 0, 0, []
    for template in TEMPLATES:
        tokens = [fmt.format(i=i) for i in range(template.count("{p"))]
        text = template
        for i, token in enumerate(tokens):
            text = text.replace(f"{{p{i}}}", token)
        total += 1
        try:
            out = _post(text, language, key, timeout)
        except Exception as exc:  # noqa: BLE001 - a probe reports, it does not retry
            notes.append(f"call failed: {str(exc)[:80]}")
            continue
        intact = all(out.count(token) == 1 for token in tokens)
        if intact:
            survived += 1
        else:
            got = {t: out.count(t) for t in tokens}
            notes.append(f"counts {got} in: {out[:70]}")
    return survived, total, notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--language", default="sd-IN",
                        help="Sarvam target code, e.g. sd-IN / mai-IN / ks-IN")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not key:
        raise SystemExit("export SARVAM_API_KEY first")

    chars = sum(len(t) for t in TEMPLATES) * len(CANDIDATES)
    print(f"target {args.language}   {len(CANDIDATES)} formats x {len(TEMPLATES)} sentences")
    print(f"~{chars:,} characters, about Rs {chars / 1000 * 2:.2f}\n")
    print(f"{'format':12}{'intact':>9}  notes")
    print("-" * 72)

    results = []
    for fmt in CANDIDATES:
        survived, total, notes = probe(fmt, args.language, key, args.timeout)
        results.append((survived, total, fmt))
        flag = "OK" if survived == total else ""
        print(f"{fmt.format(i='N'):12}{f'{survived}/{total}':>9}  {flag}")
        for note in notes[:2]:
            print(f"{'':21}  {note}")

    best = [f for s, t, f in results if s == t]
    print("\n" + "=" * 72)
    if best:
        print(f"USE: {best[0]!r}  (survived every sentence)")
        if best[0] != "[[{i}]]":
            print(f"\nagents/translator_sarvam.py currently uses '[[{{i}}]]'. Change")
            print(f"_PLACEHOLDER and _PLACEHOLDER_RE to match {best[0]!r} before running.")
        else:
            print("That is already the default in agents/translator_sarvam.py.")
    else:
        print("NO FORMAT SURVIVED INTACT.")
        print("Masking cannot protect entities on this provider, so every sentence")
        print("carrying a URL, email or ID would be dropped as unverifiable.")
        print("Options: translate entity-free sentences on Sarvam and route the")
        print("entity-bearing ones elsewhere, or drop Sarvam for this language.")
        print("Do NOT start a full run until this is resolved.")


if __name__ == "__main__":
    main()
