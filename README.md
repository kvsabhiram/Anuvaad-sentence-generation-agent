# Anuvaad Forge

**A synthetic-data factory for Indic-language AI. It writes, judges, translates and audits training corpora - 3.59 million English→Indic sentence pairs across 19 languages.**

[![CI](https://github.com/kvsabhiram/Anuvaad-sentence-generation-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/kvsabhiram/Anuvaad-sentence-generation-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Gemini on Vertex AI](https://img.shields.io/badge/LLMs-Gemini%20on%20Vertex%20AI%20%2B%20Sarvam-4285F4)

*Anuvaad* (अनुवाद) means "translation".

Most synthetic-data projects stop at *"prompt an LLM and save what comes back."*
This one treats data generation as production software: every sentence has to
pass **deterministic gates, an independent judge and a local embedding check**
before it is allowed into the corpus - and the whole thing is resumable,
cost-measured and tested.

## By the numbers

| | |
|---|---|
| **19** languages, **11** scripts | 17 complete, 2 partial; includes three right-to-left languages |
| **3,587,980** | verified English→Indic sentence pairs |
| **200,165** | English source sentences - 158,490 vocabulary sentences + 41,675 entity-bearing ones |
| **217,004** | conversational phrases across the 19 languages |
| **99.2%** | of 15,490 vocabulary words covered (15,370) |
| **8** | entity categories (phone numbers, ₹ amounts, dates, URLs, emails, IDs...) with **ground-truth** preservation checks |
| **7** | judge dimensions per sentence, with the accept/reject decision made **in code, not by the model** |

*Row counts match the release manifests and were re-checked against the data
files. The datasets themselves are not in this repository.*

## What it does

```mermaid
flowchart LR
    subgraph S1["Stage 1 - generate English"]
        direction TB
        W["vocabulary list"] --> GW["vocabulary sentences"]
        E["seeded entity synthesiser"] --> GE["entity sentences"]
        C["chat seeds"] --> GC["chat phrases<br/>x 19 languages"]
    end
    GW --> IN["english_sentences.jsonl"]
    GE --> IN
    subgraph S2["Stage 2 - translate, one run per language"]
        direction TB
        IN --> T["translate"] --> R["rules"] --> J["independent judge<br/>+ romanization"] --> Q["embedding check<br/>+ final QC"]
    end
    Q --> P[("parallel corpus<br/>anuvaad_en_xx.jsonl")]
```

- **Stage 1 - [`sentence_generation/`](sentence_generation/)** manufactures English data on three tracks:
  *vocabulary sentences* (natural sentences that use a target word correctly, in its domain),
  *entity sentences* (text built around exact phone numbers, rupee amounts, dates, URLs, emails and IDs that must survive translation intact),
  and *chat phrases* (everyday conversational language, plus a safety-vocabulary set for moderation work).
- **Stage 2 - [`sentence_translation/`](sentence_translation/)** translates into one Indic language per run, judges every translation, cross-checks it with a local multilingual embedding model, and exports the survivors in **native script and Roman script**.

## What makes it different

**No model grades its own work - and the judge doesn't get the final say.**
The generator, the retry translator and the judge must be three different
models, and the pipeline *refuses to start* otherwise. Judges return
per-dimension scores; PASS/FAIL is recomputed in code from thresholds in config.
A judge that says "PASS" on failing scores is overruled. (This rule exists
because it was once only a comment, and 9.2% of a corpus got graded by its own
author - [the story](docs/engineering-notes.md#a-model-graded-its-own-homework).)

**Entity preservation is a fact, not an opinion.** Phone numbers, `₹1,23,456`
amounts, day-first dates, GSTINs and UPI handles are *synthesised in code* in
Indian formats, so the pipeline knows the exact string it planted and checks it
survived translation - no judge to talk around. 12% of sentences pack 3-6
entities into one line, because that is the failure single-entity data never
teaches.

**Built to survive 200,000-row, multi-day runs.** Atomic checkpoints, resume
without repeating paid work, transient errors (`429`, dropped connections)
retried at no cost to the item, permanent errors (bad credentials, unknown
model, unset project) stop the run at once, truncated responses detected before
they're mistaken for answers, and (in translation) a lock that refuses a second
writer on the same state file.

**Thresholds are measured, not guessed.** Each one sits in the config next to the
data that justified it - and the notes record what guessing cost: a 0.95 cosine
rule that threw away 4,439 good sentences; a quality gate for Manipuri that
looked fine and was [measurably dead](docs/engineering-notes.md#a-quality-gate-that-was-measurably-dead).

**Languages Gemini can't reach still get the same standard.** Kashmiri and Bodo
run through a second provider that translates but can't follow instructions, so
the pipeline masks entities to placeholders and restores them, throttles to the
provider's measured limit, and still has Gemini judge the output.

**It evaluates honestly.** The benchmark builder splits **by word, not by
sentence** (siblings of a test sentence would otherwise leak into training),
scores with chrF++ rather than BLEU, and reports entity preservation separately
so fluent-but-rewrites-every-amount models can't hide.

## Input → output

Every pipeline has one kind of input and one kind of output, each pinned down by a
[JSON Schema](docs/schemas/) that CI validates against hand-written
[examples](examples/).

| stage | command | reads | writes |
|-------|---------|-------|--------|
| 1a. vocabulary sentences | `python main.py` | `input/words.csv` (`domain, category, word`) | `data/final/final_sentences.jsonl` |
| 1b. entity sentences | `python main_entities.py` | *nothing - synthesised from a seed* | `data/entities/entity_sentences.jsonl` |
| 1c. chat phrases | `python main_chat.py --language hi-IN` | `input/general_chat_dataset.csv`, `offensive_vocab.csv` | `data/chat/<lang>/final/*.jsonl` |
| 2. translation | `python main.py --language hi-IN` | `input/english_sentences.jsonl` | `data/<lang>/final/final_translations.jsonl` |
| 2b. ship it | `python tools/build_dataset.py --language hi-IN` | the translation output | `anuvaad_en_hi.jsonl` - the 13-field parallel corpus |

Field-by-field definitions: **[docs/data-contracts.md](docs/data-contracts.md)**.

One record of the final corpus (an invented example, all 13 fields):

```json
{
  "sentence_id": "demo_phone_01",
  "row_id": -4,
  "domain": "entities",
  "category": "phone_numbers",
  "word": "+91 98765 43210",
  "english_sentence": "For any delivery issue, please call our support team at +91 98765 43210.",
  "telugu_sentence": "डिलीवरी से जुड़ी किसी भी समस्या के लिए कृपया हमारी सहायता टीम को +91 98765 43210 पर कॉल करें।",
  "telugu_romanized": "delivery se judi kisi bhi samasya ke liye kripya hamari sahayata team ko +91 98765 43210 par call karein.",
  "translation_model": "gemini-3.5-flash-lite",
  "judge_model": "gemini-3.7-flash",
  "quality": "accepted",
  "quality_reason": "",
  "romanization_clean": true
}
```

> The translation lives in a field called `telugu_sentence` for *every* language -
> the pipeline was built for Telugu first and the name stuck. It holds the target
> language; the data contracts explain.

## Try it

**Free - no credentials, no network, no cost:**

```bash
git clone https://github.com/kvsabhiram/Anuvaad-sentence-generation-agent.git
cd Anuvaad-sentence-generation-agent
pip install -r requirements-dev.txt

make check            # hygiene, lint, contract tests, and the translation regression suite
make demo-entities    # preview the deterministic entity corpus
make demo-chat        # preview chat seeds built from the shipped samples
```

**A real run** (billable; an 8-word pilot costs pennies):

```bash
cp .env.example .env                      # set GOOGLE_CLOUD_PROJECT
gcloud auth application-default login

cd sentence_generation && pip install -r requirements.txt
python main.py --input ../examples/generation/words.sample.csv
```

Setup details, models, flags and operational notes live in each pipeline's README:
[generation](sentence_generation/README.md) · [translation](sentence_translation/README.md).

## Repository layout

```
.
├── sentence_generation/     Stage 1 - English data (vocabulary / entities / chat)
├── sentence_translation/    Stage 2 - translation, judging, QC, dataset build, benchmark
├── docs/
│   ├── architecture.md      how it fits together
│   ├── data-contracts.md    every input and output, field by field
│   ├── engineering-notes.md the real failures behind each design decision
│   └── schemas/             JSON Schema for every contract (validated in CI)
├── examples/                tiny hand-written sample inputs and outputs
├── tests/                   contract + repo-hygiene tests
├── scripts/                 check_repo_hygiene.py
├── .github/workflows/       CI: hygiene, lint, tests, free demos
└── Makefile                 make help
```

## Documentation

- **[Architecture](docs/architecture.md)** - the shared pipeline loop, model routing, execution model, the 19 language profiles
- **[Data contracts](docs/data-contracts.md)** - inputs and outputs, with schemas and examples
- **[Engineering notes](docs/engineering-notes.md)** - the real failures behind the design (duplicate IDs, a dead quality gate, a pilot that couldn't see the bug...) and what each changed
- **[Original generation record](docs/generation-pipeline-record.txt)** - the engineering log of the first 158,490-sentence run

## Tech

Python · Google Gen AI SDK on **Vertex AI** (Gemini 3.x and 2.5) · **Sarvam** translate ·
sentence-transformers (`multilingual-e5-base`, `all-MiniLM-L6-v2`) running locally on GPU ·
PyYAML · pandas · pytest · ruff · GitHub Actions

## What is *not* in this repository

**No data, no logs, no credentials** - by construction, not by promise.
Inputs, run outputs and logs live in git-ignored `input/`, `data/` and `logs/`;
no GCP project identifier is committed (it is read from `GOOGLE_CLOUD_PROJECT`);
and `scripts/check_repo_hygiene.py` fails CI if any data file, archive, key-shaped
string, home-directory path or oversized file is about to be committed.

## Status and honest limits

- Stage 1 is complete: 158,490 vocabulary sentences, 41,675 entity sentences, 217,004 chat phrases.
- Stage 2: 17 languages complete. **Kashmiri (88.8%) and Bodo (49.9%) stopped partway** and are documented as usable-with-caveats.
- Only Telugu and Hindi have calibrated quality thresholds; the other 17 run on Telugu-derived starting points flagged `calibrated: false`.
- Manipuri has no working embedding gate (measured), so its quality rests on the deterministic rules and the judge.
- Whether Gemini or a dedicated Indic MT engine translates better is **unsettled** - the controlled head-to-head was never completed.

## Author

Built by **Abhiram Kurapati** ([@kvsabhiram](https://github.com/kvsabhiram)).

Released under the [MIT License](LICENSE).
