# Stage 2 - Sentence translation (English → 19 Indic languages)

Translates the English sentences produced by [`../sentence_generation/`](../sentence_generation/)
into one target language per run, judges every translation, and exports only the
ones that pass every check. Telugu was built and calibrated first, so a few field
names still say `telugu_*`; they hold the translation into **whichever language
the run targets** (see the [data contracts](../docs/data-contracts.md)).

## Input → output

| | path | format |
|---|------|--------|
| **reads** | `input/english_sentences.jsonl` (or `--input`) | one English sentence per line, unique `sentence_id` - [schema](../docs/schemas/translation_input.schema.json), [sample](../examples/translation/english_sentences.sample.jsonl) |
| **writes** (audit) | `data/<lang>/final/final_translations.jsonl` (+ `.xlsx`) | translation, Roman form, 7 judge scores, similarity, model stamps - [schema](../docs/schemas/translation_audit.schema.json), [sample](../examples/translation/translation_audit.sample.jsonl) |
| **writes** (rejected) | `data/<lang>/final/unresolved_translations.jsonl` | translated but never passed, each with a `reason` |
| **ships** | `anuvaad_en_<xx>.jsonl` via `tools/build_dataset.py` | the 13-field parallel corpus - [schema](../docs/schemas/parallel_corpus.schema.json), [sample](../examples/translation/parallel_corpus.sample.jsonl) |

```bash
python main.py --language hi-IN                       # translate one language
python tools/build_dataset.py --language hi-IN        # compile the shippable corpus
```

`input/`, `data/` and `logs/` are git-ignored. Nothing in them is ever committed.

## Two pipelines

Selected by `--config`, both driving the same `main.py`/`pipeline/orchestrator.py`:

- **`config/config_gemini.yaml` (Pipeline A, default).** Gemini does
  translation (Tier 1 + Tier 2 escalation) and judging — three distinct
  models. For every language Gemini reaches.
- **`config/config_sarvam.yaml` (Pipeline B).** Sarvam translates, Gemini
  judges. For `ks-IN` (Kashmiri) and `brx-IN` (Bodo), the 2 languages with no
  Gemini path at all. No Tier 2: `sarvam-translate:v1` is the only model that
  reaches these languages, so there's nothing to escalate to.

`config/config_mni.yaml` is a documented override of Pipeline A (smaller
chunks, judge off) for Manipuri's script-repetition problem — not a third
pipeline. The sections below describe Pipeline A, the Telugu run; see
`config/config_sarvam.yaml`'s own comments for Pipeline B's specifics.

## Flow

```
input/english_sentences.jsonl  (e.g. 200,165 sentences)
        │
        ▼
  Tier 1 translate  (gemini-3.5-flash-lite)
        │
        ▼
  Deterministic rules   (local, free — no API cost)
    empty · Telugu script · English leakage · length anomaly
    · number preservation · near-duplicate
        │ FAIL ──────────────────► Tier 2: gemini-2.5-flash escalation
        ▼ PASS                            │
  Judge  (gemini-3.7-flash, thinking_level=LOW,  ◄┘
          7 dimensions + romanization)
        │
        ▼
  Local cross-lingual embedding  (multilingual-e5-base)
        │
        ▼
  Final QC  (thresholds recomputed locally, judge's own verdict ignored)
        │
   PASS ─┴─ FAIL → retry once via Tier 2, then needs_review
        ▼
  data/<lang>/final/final_translations.{jsonl,xlsx}
     native script + romanized, per sentence
```

Every Gemini call goes to **Vertex AI**, billed to the GCP project named by
`GOOGLE_CLOUD_PROJECT` and authenticated by Application Default Credentials —
there are no Vertex API keys, and no project identifier is committed.

Three models, and the separation is deliberate: the Tier-1 translator
(`gemini-3.5-flash-lite`), the Tier-2 escalation translator (`gemini-2.5-flash`,
thinking off) and the judge (`gemini-3.7-flash`) are all different. A model grading
its own output is not an independent gate, and a sentence that one model just
got wrong is better retried by a stronger model than by the same one again.

## Setup

```bash
cd sentence_translation
python3 -m venv .venv
.venv/bin/python3 -m pip install -r requirements.txt
# torch must match the NVIDIA driver, or embeddings silently fall back to CPU.
# For example, a driver 560 (CUDA 12.6) needs the cu126 build:
.venv/bin/python3 -m pip install "torch==2.14.0+cu126" \
  --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
```

Then authenticate **on the machine that runs the pipeline** (a login on another
machine does not carry over):

```bash
cp ../.env.example ../.env      # then set GOOGLE_CLOUD_PROJECT in it
gcloud auth application-default login
gcloud auth application-default set-quota-project "$GOOGLE_CLOUD_PROJECT"
```

`vertex.project` in `config/config_gemini.yaml` is `${GOOGLE_CLOUD_PROJECT}`,
read from the environment or `.env`; if it is unset the run stops at once with a
message that says so. `.env` holds that variable (and `SARVAM_API_KEY` for
`ks-IN` / `brx-IN`) and is git-ignored.

**Location must be `global`** (or the `us`/`eu` multi-regions). The Gemini 3.x
models this pipeline uses are not served from single regions like `us-central1`
and return 404 there. A `us-central1` test with `gemini-2.5-flash` succeeds —
that model *is* regional — which proves auth works but not that these models do.

Confirm access before a run. This should print a Telugu translation, not an
error:

```bash
.venv/bin/python3 -c "
from google import genai
import os
c = genai.Client(vertexai=True, project=os.environ['GOOGLE_CLOUD_PROJECT'], location='global')
for m in ('gemini-3.5-flash-lite', 'gemini-3.7-flash'):
    print(m, '->', c.models.generate_content(model=m, contents='Translate to Telugu: Good morning').text)"
```

## Running

Always pilot first — it exercises every stage end to end:

```bash
.venv/bin/python3 main.py --language hi-IN --limit 25
.venv/bin/python3 main.py --language hi-IN --input ../examples/translation/english_sentences.sample.jsonl
```

The second form runs the four hand-written sample sentences (including a
phone-number entity row). Use a throwaway clone for it: `--input` reads that file
but writes into the language's normal `data/<lang>/` state, so on a machine that
already holds a real run, demo rows would join it.

Full run (resumable; safe to interrupt and restart):

```bash
nohup .venv/bin/python3 main.py > logs/run.log 2>&1 < /dev/null &
disown
```

Progress:

```bash
tail -f logs/run.log
.venv/bin/python3 -c "
import json; from collections import Counter
d = json.load(open('data/state.json'))
print(Counter(v['status'] for v in d['sentences'].values()))"
```

## Things worth knowing before you run it

**Tokens for a full pass**, measured per sentence from live API calls against a
384-sentence stratified sample (24 domains, 375 distinct words) and scaled to the
corpus, assuming ~11% of sentences escalate to Tier 2:

| stage | model | tokens | requests |
|-------|-------|--------|----------|
| Tier-1 translate | gemini-3.5-flash-lite | 23.7M | ~6,300 |
| Judge + romanization | gemini-3.7-flash, thinking LOW | 59.6M | ~8,800 |
| Tier-2 escalate | gemini-3.7-flash at the time; now gemini-2.5-flash | 3.1M | ~700 |
| **total** | | **86.4M** | **~15,800** |

At synchronous list prices that is roughly **$175**, drawn from project credits.
The judge is ~69% of all tokens. Leaving `judge.thinking_level` unset reverts the
judge to its MEDIUM default and adds a large share of reasoning tokens for no
measured quality gain.

**Why every call is synchronous.** Vertex batch prediction does not accept
inline requests — only GCS or BigQuery input — so instead of batch jobs the
pipeline runs synchronous calls on a thread pool (`execution.max_workers`).
Throughput scales with workers until Vertex starts answering
`429 RESOURCE_EXHAUSTED`.

**A failed API call never costs a sentence an attempt.** Under concurrency a 429
or a dropped connection is routine and says nothing about translation quality.
Such a chunk is retried in later passes; if it still fails, its sentences are
left untouched and the run ends with a warning to re-run. Only a response the
model actually gave — including one that drops or refuses a sentence — counts
as an attempt. Permanent failures (missing credentials, missing permission,
unknown model) stop the run immediately instead of failing every chunk.

**Retries escalate rather than repeat.** A sentence Tier 1 got wrong is a hard
case for that model, so it goes to a *different, stronger* model rather than
back to the one that just failed it. (Not because re-asking is deterministic:
these Gemini 3.x models ignore `temperature: 0.0`, so a retry could differ --
but a stronger model is a far better bet than a reroll.)
`translation.tier1.model`, `translation.tier2.model` and `judge.model` must all
be different. No model may both write a sentence and judge it — a model grading
its own output is not an independent gate. `check_config_invariants` refuses to
start otherwise, and that refusal is deliberate: this rule was documented here
but enforced nowhere, and the config drifted to `gemini-3.7-flash` for both
Tier 2 and the judge, so 14,222 accepted sentences (9.2% of the corpus) were
graded by the model that translated them. Those rows are left as they are and
carry both model names in the export; the rule applies from 2026-09-18 on.

**Translation quality against a dedicated Indic MT engine is unsettled.** A
25-sentence pilot put Sarvam's Telugu ahead of Gemini's; a 384-sentence
stratified run put Gemini ahead; the controlled head-to-head that would settle
it was never completed. The pipeline now runs fully on Gemini — if translation
quality disappoints in production, this is the first assumption to re-examine.

**What the semantic similarity check can and cannot do.** Measured against this
exact model: correct translations score 0.89–0.92, unrelated sentences 0.73–0.74,
but a *flipped negation* still scores 0.85. So the 0.80 threshold catches gross
failures (wrong language, unrelated output, garbage) and nothing subtler.
Meaning, completeness and hallucination are the judge's job. Raising this
threshold to try to catch semantic errors will only start rejecting good
translations.

**GPU is optional, but check it's actually in use.** On CPU, embedding between
the translate and judge stages leaves the API worker pool idle — measured at
roughly 40 minutes over a full run. The pipeline logs the device at startup and
warns if it fell back to CPU. The usual cause is a torch build newer than the
NVIDIA driver supports: a CUDA 13.0 build cannot use a 560 driver, for example.
See Setup.

**Duplicate sentence_ids are refused.** State is keyed by `sentence_id`, so a
repeated id would pair a translation with the wrong English sentence. A run
checks the sentences it will process and stops before any API call if any id
repeats. (The generation corpus had 70 such ids from a numbering bug; they were
repaired on 2026-09-17 — see [`../docs/generation-pipeline-record.txt`](../docs/generation-pipeline-record.txt).)

**Romanized output rides along with the judge.** Every accepted sentence is
exported in both native Telugu script (`telugu_sentence`) and Roman script
(`telugu_romanized`). The Gemini judge returns the romanization in the same
response as its scores, so this costs no extra API call, no extra rate-limit
budget, and no extra translation spend — the alternative, a dedicated
transliteration endpoint, would have meant a second paid call per sentence.

Romanization is treated as a deliverable, not a quality signal: if the judge
omits it, the sentence is still accepted on its scores and the omission is
logged as a warning. It never causes a rejection.

## Layout

| path | role |
|------|------|
| `agents/vertex_client.py` | The one shared Vertex AI client (ADC auth) |
| `agents/translator_gemini.py` | Tier 1 and Tier 2 translation |
| `agents/judge_translation_gemini.py` | Judge + romanization |
| `pipeline/validation.py` | Deterministic rules + final QC recompute |
| `pipeline/orchestrator.py` | Stage wiring, thread pool, resume, export |
| `pipeline/state.py` | Resumable per-sentence state (`data/state.json`) |
| `embedding/` | Local cross-lingual embeddings + similarity |
| `prompts/judge_translation.txt` | Judge prompt |
| `prompts/translator.txt` | Translation prompt, shared by Tier 1 and Tier 2 |
| `config/config_gemini.yaml` | Pipeline A tunables, with rationale in comments |
| `config/config_sarvam.yaml` | Pipeline B tunables (Sarvam translate, Gemini judge) |
| `agents/translator_sarvam.py` | Pipeline B's Tier-1 translator |
| `agents/entity_masking.py` | Entity placeholder masking for Sarvam (no system prompt there) |
| `config/languages.yaml` | The 19 language profiles: script ranges, direction, thresholds, `calibrated` flag |
| `pipeline/language.py` | Language registry and per-language path resolution |
| `tools/` | Calibration, live monitoring, dataset build, entity verification, benchmark split and scoring |
| `tests/test_multilang.py` | Offline regression suite against a fake Vertex client - no network, no cost |

### Tools

| tool | purpose | cost |
|------|---------|------|
| `tools/build_dataset.py` | compile the shippable `anuvaad_en_<xx>.jsonl` | free |
| `tools/calibrate_language.py` | read a pilot and print the thresholds its data supports | free |
| `tools/check_embedding_support.py` | does the embedding model understand this language? | free |
| `tools/monitor.py` | live progress, rate and ETA across all languages | free |
| `tools/export_snapshot.py` | export what a still-running language has accepted so far | free |
| `tools/verify_entities.py` | re-check entity preservation against a *shipped* file | free |
| `tools/make_eval_set.py` / `score_eval.py` | leakage-safe dev/test split, chrF++ and entity-preservation scoring | free |
| `tools/fix_romanization.py` | transliteration-only repair pass | billable |
| `tools/pilot_judge.py`, `verify_translator.py`, `calibrate_sarvam.py`, `probe_sarvam_placeholders.py` | measure a provider before trusting it | billable, pennies |

Run the regression suite with `GOOGLE_CLOUD_PROJECT=test python3 tests/test_multilang.py`.
