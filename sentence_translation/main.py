"""CLI entrypoint for the English -> Telugu translation pipeline."""

from __future__ import annotations

import argparse

from pipeline.orchestrator import run


def main() -> None:
    parser = argparse.ArgumentParser(description="English to Telugu translation pipeline")
    parser.add_argument(
        "--config",
        default="config/config_gemini.yaml",
        help=(
            "Path to the pipeline config file (default: config/config_gemini.yaml, "
            "Pipeline A). Use config/config_sarvam.yaml (Pipeline B) for ks-IN and "
            "brx-IN, the 2 languages Gemini cannot reach."
        ),
    )
    parser.add_argument(
        "--language",
        default=None,
        help=(
            "Target language code from config/languages.yaml (hi-IN, ta-IN, ...). "
            "Overrides the config's `language:` key. It selects the script rules, "
            "the thresholds, the prompt wording AND the output paths, so two "
            "languages never collide."
        ),
    )
    parser.add_argument(
        "--input",
        default=None,
        help=(
            "Read sentences from this file instead of paths.input_file. Use it to "
            "pilot a hand-picked subset without editing the config and having to "
            "remember to change it back."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Process only the first N sentences OF THE INPUT FILE. Note that it "
            "slices before any status check, so pointing it at a corpus whose "
            "first rows are already translated runs nothing at all -- pair it "
            "with --input, or pass a file whose first rows are the ones you "
            "actually want to test."
        ),
    )
    parser.add_argument(
        "--retry-needs-review",
        choices=("auto", "judge", "translate"),
        default=None,
        help=(
            "Before running, bring sentences already marked needs_review back into "
            "play. That status is otherwise terminal, so use this only after "
            "changing the rule that rejected them. 'judge' re-judges the stored "
            "translation (no translation call); 'translate' asks Tier 2 for a new "
            "one; 'auto' picks per sentence from the recorded reason and is what "
            "you normally want."
        ),
    )
    judge = parser.add_mutually_exclusive_group()
    judge.add_argument(
        "--judge",
        dest="judge",
        action="store_true",
        default=None,
        help=(
            "Force judging ON for this run, whatever the config says. The judge "
            "is the only thing that checks a translation MEANS what the English "
            "meant -- the embedding floor catches gross failures and little else "
            "(measured on ks-IN: of 1,161 rejected rows it caught 16). It is "
            "billed to Vertex credits rather than cash, and on a Sarvam language "
            "it costs no wall-clock either, because the provider's request rate "
            "is the bottleneck and judging runs parallel to it."
        ),
    )
    judge.add_argument(
        "--no-judge",
        dest="judge",
        action="store_false",
        default=None,
        help=(
            "Force judging OFF for this run. Rows are then accepted on the "
            "deterministic rules alone and carry judge_model "
            "'NONE (judging disabled)'; they also get no romanization, which "
            "rides along in the judge's response."
        ),
    )
    args = parser.parse_args()
    run(
        config_path=args.config,
        limit=args.limit,
        retry_needs_review=args.retry_needs_review,
        input_file=args.input,
        language=args.language,
        judge=args.judge,
    )


if __name__ == "__main__":
    main()
