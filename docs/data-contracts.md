# Data contracts

Every pipeline in this repo has exactly one kind of input and one kind of output,
and each is pinned down twice: described here, and enforced by a
[JSON Schema](schemas/) that CI validates against hand-written
[examples](../examples/). If a contract changes, a test fails until the schema,
the example and this page agree.

> **No data lives in this repository.** Inputs are read from a pipeline's
> `input/`, outputs are written to its `data/`, logs go to `logs/` - all three
> are git-ignored, and `scripts/check_repo_hygiene.py` fails the build if any of
> them (or any archive, key or oversized file) is about to be committed. The
> only data files tracked are the few invented rows under `examples/`.

## At a glance

| # | contract | direction | where | format | schema | example |
|---|----------|-----------|-------|--------|--------|---------|
| 1 | Vocabulary list | **in** → generation | `sentence_generation/input/words.csv` | CSV | *(below)* | [`words.sample.csv`](../examples/generation/words.sample.csv) |
| 2 | Vocabulary sentences | **out** of generation | `sentence_generation/data/final/final_sentences.jsonl` | JSONL (+ `.xlsx`) | [`word_sentence`](schemas/word_sentence.schema.json) | [sample](../examples/generation/word_sentences.sample.jsonl) |
| 3 | Entity sentences | **out** of generation | `sentence_generation/data/entities/entity_sentences.jsonl` | JSONL | [`entity_sentence`](schemas/entity_sentence.schema.json) | [sample](../examples/generation/entity_sentences.sample.jsonl) |
| 4 | Chat seeds | **in** → generation | `sentence_generation/input/general_chat_dataset.csv`, `offensive_vocab.csv` | CSV | *(below)* | [general](../examples/generation/chat_general_seeds.sample.csv), [offensive](../examples/generation/chat_offensive_seeds.sample.csv) |
| 5 | Chat phrases | **out** of generation | `sentence_generation/data/chat/<lang>/final/*.jsonl` | JSONL | [`chat_sentence`](schemas/chat_sentence.schema.json) | [sample](../examples/generation/chat_sentences.sample.jsonl) |
| 6 | English sentences | **in** → translation | `sentence_translation/input/english_sentences.jsonl` | JSONL | [`translation_input`](schemas/translation_input.schema.json) | [sample](../examples/translation/english_sentences.sample.jsonl) |
| 7 | Translation audit | **out** of translation | `sentence_translation/data/<lang>/final/final_translations.jsonl` | JSONL (+ `.xlsx`) | [`translation_audit`](schemas/translation_audit.schema.json) | [sample](../examples/translation/translation_audit.sample.jsonl) |
| 8 | **Parallel corpus** | **out** - the deliverable | `anuvaad_en_<xx>.jsonl` from `tools/build_dataset.py` | JSONL (+ `.csv`) | [`parallel_corpus`](schemas/parallel_corpus.schema.json) | [sample](../examples/translation/parallel_corpus.sample.jsonl) |

```
 1 words.csv ───────────► [vocabulary]  ──► 2 final_sentences.jsonl ─┐
                                                                     ├─► 6 english_sentences.jsonl
   (seeded, no input) ──► [entities]    ──► 3 entity_sentences.jsonl ─┘            │
                                                                                    ▼
 4 chat seeds ──────────► [chat] ──► 5 chat phrases (per language)        [translate, one run per language]
                                                                                    │
                                                              7 final_translations.jsonl  ──► 8 anuvaad_en_<xx>.jsonl
```

All JSONL is UTF-8, one JSON object per line, written with `ensure_ascii=False`
(so Telugu is Telugu, not `త...`).

---

## 1. Vocabulary list - `input/words.csv`

The only thing the vocabulary track needs. CSV or Excel; header names are
case-insensitive.

| column | required | meaning |
|--------|----------|---------|
| `domain` | yes | broad topic, e.g. `Money & Banking` |
| `category` | yes | kind of word within the domain, e.g. `Banking Term` |
| `word` | yes | the word or phrase to write sentences for; multi-word phrases (`Ration Card`) are matched as a literal phrase |
| `row_id` | no | integer identity; assigned 1..N if absent. Becomes the sentence-id prefix, so keep it stable between runs |

**Run it:** `cd sentence_generation && python main.py` (or `--input path/to/words.csv`)

## 2. Vocabulary sentences - `data/final/final_sentences.jsonl`

One accepted English sentence per line. By default each word needs at least
**3 accepted sentences** (`min_passing_sentences_per_word`) out of 5 requested
per round, over up to 3 rounds; words that never reach 3 are marked `exhausted`
in `state.json` and keep whatever they did earn.

Invariants a consumer can rely on:

- `word` appears in `sentence` (literal, case-insensitive, word-boundary match - checked in code, never trusted from the generator)
- `sentence_id` is `<row_id>_<n>` and **unique corpus-wide** (see [engineering notes](engineering-notes.md#70-sentences-that-shared-an-id))
- no two sentences of one word have embedding cosine ≥ 0.92
- every accepted sentence cleared all seven judge thresholds, recomputed locally

Fields: `row_id`, `sentence_id`, `domain`, `category`, `word`, `sentence`,
`context`, `overall_score`, and (on sentences from 2026-09 onward)
`generator_model`, `judge_model`. Full definitions: [schema](schemas/word_sentence.schema.json).

## 3. Entity sentences - `data/entities/entity_sentences.jsonl`

**Input: none.** The entities are synthesised from a seed in
`config/entities.yaml` (`entities.seed`), so the same seed rebuilds the same
42,000 work items. `--preview` shows them for free.

Eight categories, 5,250 each by default: `phone_numbers`, `currencies`, `dates`,
`times`, `numbers`, `urls`, `emails`, `user_ids`. 12% of items combine 3-6
entities of different categories.

Every row carries its `entities` list:

```json
{"category": "phone_numbers", "variant": "mobile_e164", "text": "+91 98765 43210", "policy": "digits"}
```

`policy` is how the string must survive translation: **`exact`** (the whole
string unchanged: URLs, emails, IDs) or **`digits`** (every digit run, in order,
with its separators; surrounding words may be translated).

Rows that exhausted their attempts are written to
`entity_sentences.unresolved.jsonl` with extra `status` and `reason` fields,
never mixed into the accepted file. [schema](schemas/entity_sentence.schema.json)

## 4. Chat seeds - `input/general_chat_dataset.csv`, `input/offensive_vocab.csv`

Two small seed files; each seed is expanded into 10 new phrases per language.

`general_chat_dataset.csv`

| column | meaning |
|--------|---------|
| `source` | the seed phrase in its own script |
| `transliteration` | Roman-script rendering |
| `target` | English meaning - the anchor generation works from |

`offensive_vocab.csv` has the same columns plus `normalized_roman_text`. It
seeds a **moderation / safety vocabulary**: the generator writes *example usages*
of slang and abusive words, framed in its prompt as training data for a
profanity filter, never as content for its own sake. It is a separate dataset
with its own thresholds, kept apart because it is the sensitive one.

The seed language does not constrain the output: a Telugu seed is expanded into
natural phrases in whichever of the 19 target languages you select, written in
that language's own register rather than translated from the seed.

**Run it (free preview first):**
`cd sentence_generation && python main_chat.py --language hi-IN --preview`

## 5. Chat phrases - `data/chat/<lang>/final/`

Two files per language, `general_chat_sentences.jsonl` and
`offensive_vocab_sentences.jsonl`. The language is the directory name, not a
field.

| field | meaning |
|-------|---------|
| `seed_id`, `item_id` | the seed it came from, and `<seed_id>_<n>` |
| `dataset` | `general` or `offensive` |
| `source` | the phrase in the target language's script |
| `transliteration` | Roman rendering of `source` |
| `target` | its English meaning |
| `overall_score`, `generator_model`, `judge_model` | provenance and quality |

For `ks-IN` and `brx-IN`, which have no Gemini path, rows are accepted on
structural validation and near-duplicate checks alone: `judge_model` reads
`"NONE (judging disabled)"` and `overall_score` is `null`. [schema](schemas/chat_sentence.schema.json)

---

## 6. English sentences - `sentence_translation/input/english_sentences.jsonl`

The translation stage's only input. Generation's outputs are accepted as they
are - word sentences carry `sentence`, entity sentences carry
`english_sentence`, and the loader takes either.

| field | required | meaning |
|-------|----------|---------|
| `sentence_id` | **yes** | unique across the file. State is keyed by it; a repeated id would pair a translation with the wrong English sentence, so the run refuses to start if any repeats |
| `sentence` or `english_sentence` | **yes** | the English text |
| `row_id` | no | groups a word's siblings for near-duplicate detection; non-integers get a synthetic unique negative id |
| `domain`, `category`, `word` | no | carried through to the output |
| `entities` | no | present on entity rows; each planted string is verified to survive translation |

**Building it from Stage 1:**

```bash
cp sentence_generation/data/final/final_sentences.jsonl sentence_translation/input/english_sentences.jsonl
cd sentence_translation
python tools/merge_entity_corpus.py --entities ../sentence_generation/data/entities/entity_sentences.jsonl
#  -> input/english_sentences.with_entities.jsonl   (the default input in config_gemini.yaml)
```

The merge tool refuses to overwrite an existing corpus and checks for
`sentence_id` collisions before writing anything. [schema](schemas/translation_input.schema.json)

## 7. Translation audit - `data/<lang>/final/final_translations.jsonl`

The pipeline's own record: every accepted translation with all seven judge
scores, the embedding similarity and the model that produced each stage.
Accepted rows only (`status: "accepted"`); anything that has a translation but
never passed lands in `unresolved_translations.jsonl` beside it, so this file
always means "accepted".

> **Legacy field names.** The pipeline was built for Telugu first, so the
> translation lives in `telugu_sentence` and its Roman form in
> `telugu_romanized` - **whatever the target language is**. `target_language`
> says which. The names are kept so existing runs and consumers keep working.

Each language writes to its own directory (`data/hi-IN/...`), so languages can
run side by side. Telugu keeps the original un-suffixed paths (`data/final/`)
because its 200,165 finished rows were already there. [schema](schemas/translation_audit.schema.json)

## 8. Parallel corpus - `anuvaad_en_<xx>.jsonl`

What you hand to a training job. `tools/build_dataset.py --language hi-IN`
compiles it from the audit export (read-only: it never touches state and makes
no API calls) and re-checks the properties a consumer will assume.

13 fields, identical across all languages:

| field | meaning |
|-------|---------|
| `sentence_id` | unique within a file; **joins the same English sentence across languages** |
| `row_id` | groups sentences of one vocabulary word; negative for entity rows |
| `domain`, `category`, `word` | topic labels; `domain: "entities"` marks the entity subset |
| `english_sentence` | source |
| `telugu_sentence` | translation, native script *(legacy name - see above)* |
| `telugu_romanized` | Roman transliteration, or `null` |
| `translation_model`, `judge_model` | provenance |
| `quality` | `accepted` (default) or `below_threshold` (only with `--include-unresolved`) |
| `quality_reason` | empty for accepted rows |
| `romanization_clean` | a romanization exists and contains no target-script characters |

Because every language is generated from the same English set, the files are
aligned on `sentence_id`. Counts differ per language only because rows that
failed quality checks were dropped per language. [schema](schemas/parallel_corpus.schema.json)

---

## Internal files (not contracts)

| file | what it is | ship it? |
|------|------------|----------|
| `data/**/state.json` | resumable working memory: every attempt, score and rejection, keyed by id. Tens of MB at full scale | **never** |
| `data/**/raw/` | every raw model response, kept so `--replay` can re-judge without regenerating | never |
| `data/**/rejected/` | rejected candidates with the reason each failed | never |
| `logs/` | run logs | never |
