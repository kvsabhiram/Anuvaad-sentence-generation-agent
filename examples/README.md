# Examples

Tiny, **hand-written** files that show the exact shape of every input and output.
They are invented for documentation - not model output, and not rows from any
real corpus. The scores are illustrative.

They are the only data files this repository tracks. Each one is validated
against its JSON Schema in CI (`tests/test_repo.py`), so the documented contract
and the sample cannot drift apart.

| file | contract | direction |
|------|----------|-----------|
| [`generation/words.sample.csv`](generation/words.sample.csv) | vocabulary list | input |
| [`generation/word_sentences.sample.jsonl`](generation/word_sentences.sample.jsonl) | [`word_sentence`](../docs/schemas/word_sentence.schema.json) | output |
| [`generation/entity_sentences.sample.jsonl`](generation/entity_sentences.sample.jsonl) | [`entity_sentence`](../docs/schemas/entity_sentence.schema.json) | output |
| [`generation/chat_general_seeds.sample.csv`](generation/chat_general_seeds.sample.csv) | chat seeds (general) | input |
| [`generation/chat_offensive_seeds.sample.csv`](generation/chat_offensive_seeds.sample.csv) | chat seeds (moderation vocabulary, mild examples only) | input |
| [`generation/chat_sentences.sample.jsonl`](generation/chat_sentences.sample.jsonl) | [`chat_sentence`](../docs/schemas/chat_sentence.schema.json) | output |
| [`translation/english_sentences.sample.jsonl`](translation/english_sentences.sample.jsonl) | [`translation_input`](../docs/schemas/translation_input.schema.json) | input |
| [`translation/translation_audit.sample.jsonl`](translation/translation_audit.sample.jsonl) | [`translation_audit`](../docs/schemas/translation_audit.schema.json) | output |
| [`translation/parallel_corpus.sample.jsonl`](translation/parallel_corpus.sample.jsonl) | [`parallel_corpus`](../docs/schemas/parallel_corpus.schema.json) | output |

## Using them

```bash
# Free - no credentials, no network:
make demo-chat                  # previews chat seeds built from the two seed samples
make demo-entities              # previews the deterministic entity corpus

# Billable, pennies - needs GOOGLE_CLOUD_PROJECT and Application Default Credentials:
cd sentence_generation  && python main.py --input ../examples/generation/words.sample.csv
cd sentence_translation && python main.py --language hi-IN \
                              --input ../examples/translation/english_sentences.sample.jsonl
```

The translation samples show Hindi: note that the field holding the translation
is named `telugu_sentence` - a legacy name from when the pipeline only did
Telugu. It holds the target language, whatever it is; see
[data contracts](../docs/data-contracts.md#7-translation-audit---datalangfinalfinal_translationsjsonl).

The chat seeds are Telugu phrases and the chat sample is Hindi on purpose: a seed
anchors *meaning*, and the output is written in the selected target language's
own natural register rather than translated from the seed.
