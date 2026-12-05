"""Export the accepted translations a run has produced SO FAR, without waiting
for it to finish and without disturbing it.

The pipeline writes `final/final_translations.jsonl` exactly once, from
`export_final()` after its last round. Everything before that lives only in
`state.json`, which is the run's working memory rather than a deliverable: 114MB
of every attempt, score and rejection for one language, keyed by sentence id.

So midway through a multi-day language the export file on disk is whatever the
PREVIOUS completed run left there -- and it looks, convincingly, like the run has
produced almost nothing. On ks-IN that file held 3,978 rows while state.json held
23,916 accepted translations. Nothing was lost; there was simply no file to read
them from yet.

This writes that file, on demand, into a snapshot directory beside the real one:

    python3 tools/export_snapshot.py --config config/config_sarvam.yaml --language ks-IN

Safe against a live run, deliberately:
  * it opens state.json read-only and never takes the state lock, so it cannot
    block the pipeline or be blocked by it. save() writes a temp file and
    os.replace()s it, so a reader sees either the whole old file or the whole
    new one -- never a half-written one.
  * it writes to `<final>/snapshot/`, never to `final/` itself. The canonical
    filename has to keep meaning "the finished corpus"; a partial file under
    that name would be indistinguishable from a complete one, which is the
    confusion this tool exists to end, not to relocate.

It calls the pipeline's own export_final() rather than re-implementing the record
layout, so a snapshot is byte-identical in schema to the final export and
tools/build_dataset.py can consume it unchanged.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pipeline.language as language_registry  # noqa: E402
from pipeline.orchestrator import export_final, load_config  # noqa: E402
from pipeline.state import PipelineState  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export accepted translations from a run still in progress.")
    parser.add_argument("--config", default="config/config_gemini.yaml",
                        help="Pipeline config (default: config/config_gemini.yaml). Must"
                             "be the SAME one the run is using, because it names "
                             "the source language and the judge provider that get "
                             "stamped on every exported row.")
    parser.add_argument("--language", required=True,
                        help="Target language code, e.g. ks-IN. Required: a "
                             "defaulted language would quietly snapshot the wrong "
                             "corpus and report success.")
    parser.add_argument("--out", default=None,
                        help="Directory to write into (default: "
                             "<data_final>/snapshot). Pointing this at the real "
                             "final/ directory is possible but not advised -- see "
                             "the module docstring.")
    args = parser.parse_args()

    config = load_config(args.config)
    profile = language_registry.get(args.language)
    config["_language"] = profile
    paths = language_registry.resolve_paths(config["paths"], profile.code)
    config["paths"] = paths

    state_path = paths["state_file"]
    if not os.path.exists(state_path):
        print(f"ERROR: {state_path} does not exist -- nothing has run for "
              f"{profile.name} yet.", file=sys.stderr)
        return 1

    # lock=False is the whole point: the live run holds the exclusive lock, and a
    # reader that asked for it would either fail or, worse, wait forever.
    state = PipelineState(state_path, lock=False)
    counts = state.status_counts()

    out_dir = args.out or os.path.join(paths["data_final"], "snapshot")
    paths["data_final"] = out_dir
    export_final(state, config, paths)

    accepted = counts.get("complete", 0)
    total = sum(counts.values())
    print()
    print(f"{profile.name} ({profile.code}) snapshot")
    print(f"  state file   : {state_path}")
    print(f"  written to   : {out_dir}")
    print(f"  accepted     : {accepted:,} of {total:,} "
          f"({accepted / total * 100:.1f}%)" if total else "  accepted: 0")
    for status in ("translated", "pending", "needs_review"):
        if counts.get(status):
            print(f"  {status:<13}: {counts[status]:,}")
    print()
    print("A run in progress will keep adding to state.json; re-run this for a "
          "fresher snapshot.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
