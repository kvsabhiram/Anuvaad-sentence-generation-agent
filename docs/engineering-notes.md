# Engineering notes: the bugs that shaped the design

Most of the unusual decisions in this repo - why a model never grades its own
output, why thresholds live in config next to the measurement that justified
them, why a failed API call is never charged to the work - exist because the
simpler version failed on real data at real scale. This page is that history.
Every number below is from this project's own runs, comments and tests.

---

## A model graded its own homework

**What happened.** The rule "the translator and the judge must be different
models" was written down but enforced nowhere. The config drifted until
Tier 2 and the judge were both `gemini-3.7-flash`, and **14,222 accepted
sentences - 9.2% of the corpus - were graded by the model that wrote them.**

**What changed.** `check_config_invariants` now *refuses to start* if the Tier-1
translator, the Tier-2 translator and the judge are not three different models.
A warning would have scrolled past in a multi-hour run; by the time anyone read
it the corpus would already hold sentences nothing checked independently. The
affected rows were left as they were and carry both model names in the export.
The generation and entity pipelines enforce the same rule for their generator
and judge.

**The lesson.** A convention that is only a comment is not a control.

## 70 sentences that shared an id

**What happened.** Sentence ids are `<row_id>_<n>`. When a word needed a second
round, the next `n` was computed as `len(accepted) + 1` - but accepted ids have
gaps wherever the judge rejected a candidate mid-sequence. Word 147 accepted
`147_3` in round 1, then round 2 numbered from 2 and accepted *its own* `147_3`.
**70 ids ended up naming two different sentences.**

**Why it mattered.** The translation pipeline keys its state by `sentence_id`,
so each collision would have paired a Telugu translation with the wrong English
sentence - silently, in a corpus of 158,490.

**What changed.** Numbering now starts one past the highest accepted suffix, so
an id can never be re-minted. The 70 later-accepted sentences were renamed to
the next free id (verified: exactly 70 lines differ, and only in
`sentence_id`). And the translation pipeline now **refuses to start** if any
id in its input repeats, before spending anything.

## A threshold that rejected 4,439 good sentences

**What happened.** Near-duplicate detection used an embedding cosine of 0.95.
`multilingual-e5-base` scores *every* sibling sentence high in Telugu, so the
rule threw away **4,439 good sentences** as "duplicates".

**What changed.** Near-duplicate now needs the embedding cosine **and** token
overlap to agree. And every threshold in
[`languages.yaml`](../sentence_translation/config/languages.yaml) is marked
`calibrated: false` until someone runs `tools/calibrate_language.py` on a
200-sentence pilot and reads the real distribution - because the second guessed
threshold had already cost real money too.

## 120 words stranded by a judge that did not know Indian English

**What happened.** The word pipeline's judge scored correct Indian English -
"Cousin Brother", "Loose Motion", "Marriage Anniversary" - as unnatural (0.45),
and the thresholds left no room to absorb it. **120 words ended `exhausted`**,
which is why Stage 1 stands at 15,370 of 15,490 words (99.2%) and not 100%.

**What changed.** The entity judge prompt now names Indian English as the target
variety, and its thresholds are deliberately a little below the word pipeline's
until they are measured. The 120 are retryable with `reset_word_for_retry`.

## The pilot that could not see the failure

**What happened.** The chat track's first full-scale run produced nothing. At
`chunk_size: 25`, one request asked for 25 seeds × 12 sentences = **300
sentences in a single response**, which the 8,192-token output budget cannot
hold. Every chunk hit `MAX_TOKENS`: **39 to 216 truncations per language, zero
successful chunks, across all 17 Gemini languages running at once.**

It never appeared in the `--limit 10` pilot, because pilot chunks held only 5
seeds.

**What changed.** `chunk_size` fell to 10 and the output budget doubled to
16,384, matching the word pipeline's proven ratio (25 words × 5 = 125
sentences at that budget). More importantly the client now treats a
`MAX_TOKENS` finish as a *configuration error*: it is detected before parsing
(a truncated response arrives as valid-looking partial JSON) and routed through
retry, never charged to the items inside it.

**The lesson.** A pilot only proves what it exercises. Know what shape of
request your pilot did *not* make.

## A quality gate that was measurably dead

**What happened.** The cross-lingual embedding floor assumes the embedding model
has real representations for the language. For Manipuri in Meetei Mayek it does
not. On 200 authentic sentences, with only the script changed:

| script | mean cosine | passes the 0.80 floor | beats every wrong pairing |
|--------|-------------|-----------------------|---------------------------|
| Bengali script | 0.845 | 94% | 92.5% |
| Meetei Mayek | 0.783 | 25% | 59.0% |

A dead gate does not fail loudly. It returns plausible numbers.

**What changed.** The floor is explicitly neutralised for `mni-IN` and `brx-IN`
(both Tibeto-Burman, with no high-resource relative for the model to borrow
from) instead of being left at a default that would reject correct translations
while looking like a translation fault. `tools/check_embedding_support.py` asks
"does this model understand this language?" *before* any money is spent on a new
one, and the test suite pins which languages have a measured-dead floor so an
unreviewed config edit cannot switch one on. A subtler point is also encoded:
Kashmiri's floor was measured *working* but isn't applied when judging is off -
*a language can have a healthy floor and no gate.*

## A flipped negation still scores 0.85

**What happened.** Measured against the exact embedding model in use: correct
translations score 0.89-0.92, unrelated sentences 0.73-0.74 - but a translation
with a **flipped negation still scores 0.85**. For Hindi, a pilot predicted that
raising the floor to 0.85 would reject 0.5% of correct translations; the full
run rejected 775.

**What changed.** The floor is documented as a *gross-failure detector* (wrong
language, unrelated output, garbage) and nothing subtler. Meaning,
completeness and hallucination belong to the judge. Raising the floor to chase
semantic errors only starts rejecting good work.

## `4U` is not a number

**What happened.** The rule "digits in the English must appear in the
translation" rejected **39 perfectly good translations** of SMS vocabulary:
`4U`, `B4`, `GR8`, `4EVER` are words whose digits stand in for letters, and
their correct translations contain no numeral at all.

**What changed.** The digit rule only counts a digit run that stands alone,
using lookarounds. Quantities, years and prices are still caught.

## A secret that would have logged itself

**What happened.** On 2026-11-03 the Sarvam API-key variable held an entire
three-line shell snippet (`cd ...` / `export SARVAM_API_KEY=sk_...` / `nohup
python ...`) instead of the key. It was non-empty, so the presence check passed;
`.strip()` only trims the ends, so the newlines survived; and `requests` then
refused it as a header value - four attempts per chunk, for two and a half
minutes, reported as a *transient network error*. Worse: with a real key, the
HTTP layer puts the whole rejected header value in its exception text, which was
being logged. The secret would have been written to the run log on every retry.

**What changed.** The key is validated for *shape* (length, whitespace, prefix)
on the main thread before any request, fails once with a message that says what
is wrong, and **never appears in any message**. The behaviour is pinned by tests
(`M14`) that assert the error text does not contain the value.

## A failed call must never cost an attempt

**What happened / what changed.** Under concurrency a `429` or a dropped
connection is routine and says nothing about the quality of the item being
processed. If it counted as a failed attempt, an outage would exhaust perfectly
good words. So only a response the model *actually gave* counts; transport
failures are retried in later passes at no cost to the item. Errors are then
classified: transient (retry with backoff and jitter) versus permanent (bad
credentials, missing permission, unknown model, an unset GCP project), which stop
the whole run at once.

A related incident: a Kashmiri run aborted on a `403` and then sat for over six
minutes with 64 threads asleep in a rate-limit throttle, looking like a live
run. Every sleep on a worker thread now goes through an *interruptible* sleep
that wakes the moment an abort is signalled.

## Judge thinking costs real money

**What happened.** Gemini 3.x defaults to `MEDIUM` thinking, and thinking tokens
bill at the output rate. The judge is ~69% of all tokens in a translation pass.
`thinking_level: LOW` was measured: **zero thinking tokens and 96.1% verdict
agreement with MEDIUM, disagreeing in the strict direction** - the safe way to be
wrong.

A related trap on the older `gemini-2.5-flash` Tier-2 model: it thinks by
default and *spends those tokens out of `max_output_tokens`*, so a JSON
response was cut off mid-string - every chunk billed in full, none usable.
Translation is not a reasoning task; `thinking_budget: 0` turns it off. (The two
generations of the setting are not interchangeable, and the client refuses a
config that sets both.)

## Evaluating without fooling yourself

The corpus ships with a benchmark builder and scorer, and both encode a lesson.

- **Split by word, not by sentence.** The vocabulary half holds a median of 11
  sentences per word, written from the same word in the same domain. Split those
  at random and siblings of every test sentence sit in the training data, so the
  score comes out flattering and wrong. A word goes wholly to one side; its
  siblings are kept in `heldout_siblings.jsonl` rather than deleted.
- **chrF++, not BLEU.** Telugu is agglutinative: one word carries what English
  spreads over three or four, so BLEU's whole-word matching misses correct
  translations that merely inflect differently.
- **Entity preservation is reported on its own.** A model can score well on
  chrF++ while quietly rewriting every amount, and for this corpus that failure
  matters more than fluency. The two halves of the benchmark are reported
  separately because averaging them hides which one a model is bad at.

## The tests that stayed

The offline regression suite's own header explains it: it "was written twice in
a scratchpad directory and deleted twice when that was cleared, both times
leaving a refactor of a 12-language, multi-lakh pipeline with no regression
cover at all." It now lives in the repo, and each of its sections is named for a
bug that was real - a language profile scoring another language's script as 0.00;
a prompt reaching the model still saying `{{LANGUAGE}}`, or telling Urdu it is
written left to right; two languages overwriting each other's state file; a model
emitting unquoted JSON keys that stranded 144 chunks on Hindi.

---

## What is still open

Honest edges, recorded where they were found:

- **Kashmiri and Bodo are partial** (88.8% and 49.9% coverage of the shared
  English set); both runs stopped, and both are documented as usable-with-caveats
  rather than complete.
- **Translation quality against a dedicated Indic MT engine is unsettled.** A
  25-sentence pilot put Sarvam ahead of Gemini on Telugu; a 384-sentence
  stratified run put Gemini ahead; the controlled head-to-head that would settle
  it was never completed.
- **Only Telugu and Hindi thresholds are calibrated.** The other 17 languages
  run on Telugu-derived starting points flagged `calibrated: false`.
- **Manipuri has no working embedding gate** (above), so its quality rests on the
  deterministic rules and, where enabled, the judge.
