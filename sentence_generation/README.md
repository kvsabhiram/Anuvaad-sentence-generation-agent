# Stage 1 - Sentence generation (English)

Manufactures English training sentences along **three tracks**, every one of them
judged by a different model than the one that wrote it, with the accept/reject
decision made in code. Its output feeds [`../sentence_translation/`](../sentence_translation/)
(the vocabulary and entity tracks) and stands alone (the chat track).

| track | command | reads | writes |
|-------|---------|-------|--------|
| **Vocabulary sentences** | `python main.py` | `input/words.csv` | `data/final/final_sentences.jsonl` (+ `.xlsx`) |
| **Entity sentences** | `python main_entities.py` | nothing - entities are synthesised from a seed | `data/entities/entity_sentences.jsonl` |
| **Chat phrases** | `python main_chat.py --language hi-IN` | `input/general_chat_dataset.csv`, `input/offensive_vocab.csv` | `data/chat/<lang>/final/*.jsonl` |

Field-by-field definitions, invariants and JSON Schemas for all of these are in
[`../docs/data-contracts.md`](../docs/data-contracts.md); runnable samples are in
[`../examples/generation/`](../examples/generation/).

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

cp ../.env.example ../.env            # then set GOOGLE_CLOUD_PROJECT in it
gcloud auth application-default login
gcloud auth application-default set-quota-project "$GOOGLE_CLOUD_PROJECT"
```

Vertex AI is authenticated by Application Default Credentials: there are no API
keys, and the GCP project is read from `GOOGLE_CLOUD_PROJECT` (environment or
`.env`) - no project identifier is committed. If it is unset, the run stops
immediately with a message saying so, rather than retrying every chunk. Only
`ks-IN` / `brx-IN` chat runs need an extra key (`SARVAM_API_KEY`).

## Try it without spending anything

Two of the tracks have a free `--preview` that makes no network call and needs no
credentials - it prints exactly what *would* be generated:

```bash
python main_entities.py --preview --limit 12

python main_chat.py --language hi-IN --preview \
    --general-csv ../examples/generation/chat_general_seeds.sample.csv \
    --offensive-csv ../examples/generation/chat_offensive_seeds.sample.csv
```

Run a preview before every paid run: it catches a CSV-parsing bug or a bad
scenario before any money is spent.

## Running

### Vocabulary sentences

```bash
python main.py --input ../examples/generation/words.sample.csv   # 8-word pilot (billable, pennies)
python main.py                                                   # the full list in input/words.csv
python main.py --replay                                          # re-judge existing raw output, generate nothing
python main.py --config config/config_retry_action_labels.yaml   # the retry prompts
```

`--input` runs in its own sandbox (`data/pilots/<name>/`), so a pilot can never
touch the real run's state - state is keyed by `row_id`, and a sample file's row 1
would otherwise collide with the real corpus's row 1.

Every word needs `min_passing_sentences_per_word` accepted sentences; words short
of that get more rounds, up to `max_generation_rounds`, then become `exhausted`.
A round is only spent on a word once it gets a real answer - a failed API call
(quota, network) does not use one up, so an outage can't exhaust good words. The
run is complete when re-running generates nothing and re-exports the same data.
To retry exhausted words, reset them first with
`PipelineState.reset_word_for_retry(row_id)`.

### Entity sentences

```bash
python main_entities.py --limit 40      # small paid pilot, spread across all 8 categories
python main_entities.py                 # the full 42,000
python main_entities.py --repair        # reopen needs_review items after changing the composer
```

Entities (phone numbers, rupee amounts, dates, times, numbers, URLs, emails,
IDs) are produced by seeded code in `entities/synth.py`, in Indian formats, so
"did it survive translation?" is a fact and not a judgement. The seed in
`config/entities.yaml` makes the corpus reproducible.

### Chat phrases

```bash
python main_chat.py --language hi-IN --limit 20     # small paid pilot
python main_chat.py --language hi-IN                # the full run for one language
python main_chat.py --language hi-IN --repair       # reopen exhausted seeds
./monitor_chat.sh                                   # live status of all 19 runs (use with `watch -n 10`)
```

One process per language (they share nothing); the 19 profiles live in
`config/chat_languages.yaml`. `ks-IN` and `brx-IN` have no Gemini path, so Gemini
writes English paraphrases and Sarvam translates them, with no judge call.

## Models

All calls go to **Gemini on Vertex AI** (`vertex.location` must be `global`: the
Gemini 3.x models are not served from single regions and return 404 there).

| role | model |
|------|-------|
| generation | `gemini-3.5-flash-lite` |
| judging | `gemini-3.7-flash`, thinking `LOW` |
| near-duplicate detection | `sentence-transformers/all-MiniLM-L6-v2`, local |

The generator and judge **must differ**; every pipeline refuses to start
otherwise. The first corpus (158,490 sentences) was produced with a different
provider before the move to Vertex - see
[`../docs/generation-pipeline-record.txt`](../docs/generation-pipeline-record.txt).
New sentences carry `generator_model` / `judge_model`; older ones do not.

## Layout

| path | role |
|------|------|
| `main.py`, `main_entities.py`, `main_chat.py` | the three CLIs |
| `agents/` | generator, judge, and the one shared Vertex client |
| `pipeline/` | orchestrator, deterministic validation, retry classification, resumable state |
| `entities/` | `synth.py` (format taxonomy), `compose.py`, `validate.py`, `agent.py`, `run.py` |
| `chat/` | seed composition, validation, language profiles, state, run |
| `embedding/` | local sentence-transformers wrapper and similarity |
| `storage/` | JSONL and Excel I/O |
| `prompts/`, `prompts_retry/` | every prompt, as plain text |
| `config/` | one YAML per pipeline; thresholds carry the measurement that justified them |
| `input/`, `data/`, `logs/` | **git-ignored**: your inputs, run outputs, and logs |
