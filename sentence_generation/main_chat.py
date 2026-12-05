"""CLI for the chat extension -- expands chating_data/'s two seed CSVs with
Gemini (and, for ks-IN/brx-IN, Sarvam) into a larger conversational dataset,
one language at a time.

    python3 main_chat.py --language hi-IN --preview   # free: show composed seeds
    python3 main_chat.py --language hi-IN --limit 20  # small paid pilot
    python3 main_chat.py --language hi-IN              # the full run for hi-IN
    python3 main_chat.py --language hi-IN --repair      # reopen exhausted seeds

--preview costs nothing and makes no network call. Run it first: it prints
the composed seeds, so a CSV-parsing bug is caught before any money is spent.
It also works on the hand-written samples in ../examples/generation/ with no
credentials at all:

    python3 main_chat.py --language hi-IN --preview \
        --general-csv ../examples/generation/chat_general_seeds.sample.csv \
        --offensive-csv ../examples/generation/chat_offensive_seeds.sample.csv

Run one process per language (python3 main_chat.py --language <code> &, or a
separate terminal/nohup per language) to do all 19 at once -- see
config/chat_languages.yaml for the list and config/chat.yaml's
execution.max_workers comment for the concurrency trade-off.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import chat.languages as languages  # noqa: E402
from chat.compose import build, summarise  # noqa: E402
from chat.run import load_config, run  # noqa: E402


def _select_items(items: list, limit: int | None) -> list:
    if not limit:
        return items
    by_dataset: dict[str, list] = {"general": [], "offensive": []}
    for item in items:
        by_dataset[item.dataset].append(item)
    picked = []
    while len(picked) < limit and any(by_dataset.values()):
        for dataset in ("general", "offensive"):
            pool = by_dataset[dataset]
            if not pool:
                continue
            picked.append(pool.pop(0))
            if len(picked) >= limit:
                break
    return picked[:limit]


def preview(items: list) -> None:
    print(json.dumps(summarise(items), indent=2))
    for dataset in ("general", "offensive"):
        print(f"\n--- sample {dataset} seeds ---")
        for item in [i for i in items if i.dataset == dataset][:5]:
            print(f"  {item.seed_id}  {item.seed_source!r} -> {item.seed_target!r}")
    print("\nNothing was sent to Vertex. Re-run without --preview to generate.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config/chat.yaml")
    parser.add_argument(
        "--language", default=None,
        help=(
            "Target language code from config/chat_languages.yaml (hi-IN, "
            "ta-IN, ks-IN, ...). Overrides the config's `language:` key. "
            "Selects the prompt wording, the script, the generation path "
            "(Gemini direct, or Gemini-then-Sarvam for ks-IN/brx-IN) AND the "
            "output paths, so two languages never collide."
        ),
    )
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N seeds, interleaved across "
                             "both datasets. Use for a pilot.")
    parser.add_argument("--repair", action="store_true",
                        help="Reopen seeds stuck 'exhausted' for another round.")
    parser.add_argument("--general-csv", default=None,
                        help="Seed file for the general dataset, instead of "
                             "paths.general_chat_csv. --preview only.")
    parser.add_argument("--offensive-csv", default=None,
                        help="Seed file for the offensive-vocabulary dataset, instead of "
                             "paths.offensive_vocab_csv. --preview only.")
    parser.add_argument("--preview", action="store_true",
                        help="Print what would be built and exit. No API calls, no cost.")
    args = parser.parse_args()

    config = load_config(args.config)
    language_code = args.language or config.get("language", "te-IN")
    language = languages.get(language_code)

    # State is keyed by seed_id (gc_1, off_1, ...) and shared per language, so a
    # run on another seed file would collide with the real run's state. Overrides
    # are therefore preview-only; point the config at a different file for a real run.
    if (args.general_csv or args.offensive_csv) and not args.preview:
        parser.error("--general-csv/--offensive-csv are preview-only: seed ids would "
                     "collide with this language's real state. Edit paths.* in the config "
                     "for a real run.")
    items = build(args.general_csv or config["paths"]["general_chat_csv"],
                  args.offensive_csv or config["paths"]["offensive_vocab_csv"])
    items = _select_items(items, args.limit)

    if args.preview:
        print(f"language: {language.code} ({language.name}), provider={language.provider}\n")
        preview(items)
        return

    run(
        config_path=args.config,
        items=items,
        state_path=languages.resolve_path(config["paths"]["state_file"], language.code),
        prompts_dir=config["paths"]["prompts_dir"],
        language=language,
        repair=args.repair,
    )


if __name__ == "__main__":
    main()
