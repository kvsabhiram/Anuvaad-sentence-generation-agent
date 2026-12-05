"""CLI entrypoint for the synthetic sentence generation pipeline."""

from __future__ import annotations

import argparse

from pipeline.orchestrator import replay_from_raw, run


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic sentence generation pipeline")
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to the pipeline config file (default: config/config.yaml)",
    )
    parser.add_argument(
        "--input",
        default=None,
        help=(
            "Read the vocabulary (CSV/XLSX with domain, category, word columns) "
            "from this file instead of paths.input_file. Use it to pilot a "
            "hand-picked subset -- e.g. ../examples/generation/words.sample.csv "
            "-- without editing the config."
        ),
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help=(
            "Reprocess whatever generator output already exists in the raw log "
            "(merging every word's candidates across all prior generation attempts) "
            "and judge it, without generating anything new. Words still short of "
            "their quota afterward are left pending for a normal run later."
        ),
    )
    args = parser.parse_args()
    if args.replay:
        replay_from_raw(config_path=args.config, input_file=args.input)
    else:
        run(config_path=args.config, input_file=args.input)


if __name__ == "__main__":
    main()
