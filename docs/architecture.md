# Architecture

Anuvaad Forge is a two-stage factory. **Stage 1** manufactures high-quality
English training sentences along three tracks; **Stage 2** translates them into
19 Indic languages and audits every translation. Both stages share one idea:
generation is cheap and unreliable, so the value is in the *gates* around it.

```mermaid
flowchart TD
    subgraph S1["Stage 1 - sentence_generation/  (English data)"]
        direction TB
        W["words.csv<br/>domain, category, word"] --> GW["Vocabulary sentences<br/>main.py"]
        E["seeded entity synthesiser<br/>8 Indian-format categories"] --> GE["Entity sentences<br/>main_entities.py"]
        C["chat seeds (2 CSVs)"] --> GC["Chat phrases x 19 languages<br/>main_chat.py"]
    end

    GW -->|final_sentences.jsonl| IN["english_sentences.jsonl<br/>one file, unique sentence_id"]
    GE -->|entity_sentences.jsonl| IN

    subgraph S2["Stage 2 - sentence_translation/  (one run per language)"]
        direction TB
        IN --> T["Tier-1 translate"]
        T --> R["Deterministic rules<br/>script, leakage, length, numbers, entities, near-dupes"]
        R -->|fail| T2["Tier-2 escalation, next round<br/>different, stronger model"]
        R -->|pass| J["Judge + romanize<br/>7 dimensions"]
        T2 --> J
        J --> Q["Embedding cross-check + final QC<br/>thresholds recomputed locally"]
        Q -->|fail| T2
        Q -->|pass| OUT["final_translations.jsonl"]
    end

    OUT --> B["tools/build_dataset.py"]
    B --> P[("anuvaad_en_xx.jsonl<br/>19 languages")]
    GC --> CH[("chat dataset<br/>per language")]
```

## The loop every pipeline shares

Whatever it is producing, each item moves through the same shape of loop:

| step | where | who decides | costs |
|------|-------|-------------|-------|
| 1. **Chunk** the pending items | `pipeline/batching.py` | code | free |
| 2. **Generate / translate** a chunk | `agents/` | an LLM | paid |
| 3. **Structural validation** | `pipeline/validation.py` | code (regex, script ranges, entity strings) | free |
| 4. **Near-duplicate rejection** | `embedding/` | a *local* embedding model | free |
| 5. **Judge**: score on N dimensions | `agents/judge*.py` | a *different* LLM | paid |
| 6. **Decide** PASS/FAIL | `pipeline/validation.py` | code, from the judge's scores | free |
| 7. **Checkpoint** | `pipeline/state.py` | code (atomic write) | free |
| 8. **Backfill or give up** | `pipeline/orchestrator.py` | code (round budgets) | - |
| 9. **Export** | `storage/` | code | free |

Two properties are worth noticing. The paid, probabilistic steps (2 and 5) are
sandwiched between free, deterministic ones (3, 4, 6), so most bad output is
rejected before it costs a judge call. And **no step lets a model grade its own
work**: the judge is a different model from the generator, and even then the
accept/reject decision is recomputed in code from the judge's per-dimension
scores. The judge's own `PASS` is logged and ignored.

## Stage 1 - three tracks, one engine

| track | entry point | what it produces | what makes it hard |
|-------|-------------|------------------|--------------------|
| **Vocabulary sentences** | `main.py` | 3-5 natural sentences per vocabulary word, in its domain and category | the word must actually appear and be used correctly; siblings must not be near-duplicates |
| **Entity sentences** | `main_entities.py` | sentences around exact strings - phone numbers, rupee amounts, dates, URLs, emails, IDs - in Indian formats | the string must survive translation byte-for-byte (or digit-for-digit) later |
| **Chat phrases** | `main_chat.py` | conversational phrases in a target language, with transliteration and English meaning, expanded from a small seed set | register: natural everyday speech, not translationese; plus a safety-vocabulary variant for moderation work |

### Entities are synthesised, not generated

The entity track inverts the usual trust model. The strings themselves
(`+91 98765 43210`, `₹1,23,456`, `15/08/2026`, a GSTIN, a UPI handle) are
produced by **seeded code** in `entities/synth.py`, following Indian formats -
lakh/crore digit grouping, day-first dates, STD codes weighted toward
Telugu-speaking states. The LLM only writes the sentence *around* them.

That gives the pipeline ground truth. "Did the phone number survive translation?"
stops being a judgement and becomes `entity in translation` - a check no judge
can be talked out of. Each entity carries a **policy**: `exact` (URLs, emails,
IDs: the whole string unchanged) or `digits` (every digit run, in order, while
the words around it may be translated). 12% of sentences combine 3-6 entity
types, because preserving six at once without dropping or swapping any is the
failure that actually bites, and single-entity data never teaches it. The
seeded generator makes the whole 42,000-item corpus reproducible.

### Languages with no Gemini path

Kashmiri (`ks-IN`) and Bodo (`brx-IN`) are not reachable through Gemini at all.
They run on a second provider (Sarvam) that **translates but cannot follow
instructions**, so the pipeline adapts around it: entities are masked to
placeholders before translation and restored after, requests are throttled to
the provider's measured rate limit, and Gemini - still available as a judge -
grades the output.

## Stage 2 - translation

```mermaid
flowchart LR
    A["English sentence"] --> B["Tier 1<br/>gemini-3.5-flash-lite"]
    B --> C{"Local rules +<br/>near-duplicate check"}
    C -->|pass| D["Judge + romanize<br/>gemini-3.7-flash, thinking LOW"]
    D --> E{"Final QC<br/>judge scores + embedding floor<br/>thresholds applied in code"}
    E -->|pass| F(["accepted"])
    C -->|fail| G["Tier 2, next round<br/>gemini-2.5-flash, thinking off"]
    E -->|fail| G
    G --> C
    G -.->|"attempts exhausted"| H(["needs_review"])
```

**Three different models, enforced.** The Tier-1 translator, the Tier-2
escalation translator and the judge must all differ, and
`check_config_invariants` *refuses to start* otherwise. This used to be only a
comment, and the config drifted until 14,222 accepted sentences (9.2% of the
corpus) had been graded by the model that wrote them - see
[engineering-notes.md](engineering-notes.md).

**Retries escalate instead of repeating.** A sentence Tier 1 got wrong is a hard
case for that model, so the retry goes to a different, stronger one.

**The deterministic rules** (`pipeline/validation.py`) run before any judge call:
non-empty; share of letters in the target script (measured with entities
masked out); no English leakage beyond a Latin-run budget; length ratio against
the English; numbers preserved (but not the digits inside words like `4U`);
entities preserved under their policy; no near-duplicate sibling.

**The embedding cross-check** is independent of the judge. It catches gross
failures - wrong language, unrelated output, garbage - and nothing subtler:
measured on this model, a *flipped negation* still scores 0.85 against a 0.80
floor. Meaning, completeness and hallucination are the judge's job, which is
why the floor is deliberately not raised.

### One engine, 19 languages

Everything that used to be hardcoded to Telugu lives in
[`config/languages.yaml`](../sentence_translation/config/languages.yaml): the
script's Unicode ranges, writing direction (Urdu, Kashmiri and Sindhi are
right-to-left), thresholds, and prompt wording. Adding a language is a config
entry, not a code change. Prompts use a `{{LANGUAGE}}` placeholder so the
translator, judge and romanizer cannot drift apart. Every per-language path is
namespaced (`data/<code>/...`), so two languages can run side by side and never
overwrite each other.

Thresholds start as copies of Telugu's - where they were *measured* - and are
flagged `calibrated: false` until someone runs
`tools/calibrate_language.py` on a pilot and reads the real distributions.

| language | code | script | | language | code | script |
|----------|------|--------|-|----------|------|--------|
| Assamese | `as-IN` | Bengali | | Marathi | `mr-IN` | Devanagari |
| Bengali | `bn-IN` | Bengali | | Nepali | `ne-IN` | Devanagari |
| Bodo | `brx-IN` | Devanagari | | Odia | `od-IN` | Odia |
| Gujarati | `gu-IN` | Gujarati | | Punjabi | `pa-IN` | Gurmukhi |
| Hindi | `hi-IN` | Devanagari | | Sindhi | `sd-IN` | Perso-Arabic |
| Kannada | `kn-IN` | Kannada | | Tamil | `ta-IN` | Tamil |
| Kashmiri | `ks-IN` | Perso-Arabic | | Telugu | `te-IN` | Telugu |
| Konkani | `kok-IN` | Devanagari | | Urdu | `ur-IN` | Perso-Arabic |
| Maithili | `mai-IN` | Devanagari | | Manipuri | `mni-IN` | Meetei Mayek |
| Malayalam | `ml-IN` | Malayalam | | | | |

## Execution model

**Synchronous calls on a thread pool.** Vertex AI batch prediction does not
accept inline requests (only GCS or BigQuery input), so each pipeline runs
ordinary calls across `execution.max_workers` threads. Throughput scales with
workers until Vertex starts answering `429`.

**Failed calls are not failed work.** Under concurrency a `429` or a dropped
connection says nothing about the quality of an item. Such a chunk is retried
in a later pass and **never costs the item an attempt**; only a response the
model actually gave counts. Errors are classified in `pipeline/retry.py`:
transient (retry with backoff and jitter) versus permanent - bad credentials,
missing permission, unknown model, an unset GCP project - which stop the whole
run immediately instead of failing every chunk in turn. A bug in the pipeline's
own code (a `KeyError`, say) stops the run too, rather than being retried as if
the network were flaky.

**Truncation is a configuration error, not an answer.** A response that hits
`MAX_TOKENS` arrives as valid-looking partial JSON. It is detected before
parsing and routed through the retry path, never charged to the items in it.

**Resumable by construction.** All progress lives in a per-run `state.json`
written atomically (temp file, then `os.replace`) every `save_every_chunks`
chunks. A crash loses at most that many chunks; a re-run skips everything
already accepted and pays for nothing twice. In the translation pipeline a
lock file refuses a second writer on the same state file and recovers from a
dead holder.

**Structured for audit.** Rejections are written, with their reasons, to
`data/<...>/rejected/`; raw model output is kept in `data/<...>/raw/`, which is
what lets `--replay` re-judge a word's whole candidate pool after a threshold
change without paying to generate anything again.

## Where things live

```
sentence_generation/            Stage 1
  main.py                       vocabulary sentences
  main_entities.py              entity sentences
  main_chat.py                  chat phrases (one process per language)
  agents/                       generator, judge, shared Vertex client
  pipeline/                     orchestrator, validation, retry, state, batching
  entities/                     synth (the format taxonomy), compose, validate, run
  chat/                         compose, validate, languages, state, run
  embedding/                    local sentence-transformers wrapper + similarity
  storage/                      JSONL + Excel I/O
  prompts/  prompts_retry/      every prompt, as plain text
  config/                       one YAML per pipeline, thresholds documented inline

sentence_translation/           Stage 2
  main.py                       translate one language
  agents/                       Tier-1/Tier-2 translators, judge, Sarvam, entity masking
  pipeline/                     orchestrator, validation, language registry, state, retry
  embedding/                    cross-lingual similarity
  config/                       config_gemini / config_sarvam / config_mni + languages.yaml
  tools/                        calibration, monitoring, dataset build, verification
  tests/                        offline regression suite (fake Vertex client)
```
