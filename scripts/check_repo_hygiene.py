#!/usr/bin/env python3
"""Fail if anything that must not be public is about to be committed.

This repository ships code, prompts, config, docs and a few tiny hand-written
examples -- never corpora, run state, logs, model weights or credentials.
`.gitignore` is the first line of defence; this script is the second, because a
`.gitignore` is silently bypassed by `git add -f`, by a file that was tracked
before the rule existed, and by a rule that was never written for a new kind of
file.

It checks every file git would include: tracked files plus untracked files that
are not ignored -- exactly what `git add -A` would stage.

    python3 scripts/check_repo_hygiene.py            # exit 1 on any problem
    python3 scripts/check_repo_hygiene.py --verbose  # also list what was scanned

Checks
    1. data / archive / log / weight files outside examples/
    2. files living under data-ish directories (data/, input/, logs/, ...)
    3. oversized files (examples may be at most 200 KB, anything else 1 MB)
    4. credentials: key-shaped tokens, private-key blocks, home-directory paths
    5. optional local denylist: one literal string per line in
       `.hygiene-denylist` (git-ignored). Put private values there -- a GCP
       project number, a bucket name -- so they can never be committed, without
       the script itself having to contain them.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import PurePosixPath

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SELF = "scripts/check_repo_hygiene.py"

# Allowed only under examples/, where each file is a small hand-written sample.
DATA_SUFFIXES = {
    ".csv", ".tsv", ".jsonl", ".xlsx", ".xls", ".parquet", ".arrow",
    ".zip", ".tar", ".gz", ".tgz", ".7z", ".rar",
    ".log", ".pid", ".pkl", ".pickle", ".pt", ".pth", ".bin", ".safetensors", ".onnx",
}
SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}
FORBIDDEN_DIRS = {"data", "input", "output", "outputs", "logs", ".venv", "venv",
                  "final-data_set", "chat-dataset", "chating_data", "__pycache__"}
FORBIDDEN_NAMES = {".env", "state.json", "application_default_credentials.json"}

MAX_BYTES = 1_000_000
MAX_EXAMPLE_BYTES = 200_000

SECRET_PATTERNS = [
    ("Sarvam-style API key", re.compile(r"\bsk_[A-Za-z0-9]{6,}_[A-Za-z0-9]{12,}\b")),
    ("OpenAI-style API key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("service-account JSON", re.compile(r'"private_key_id"\s*:')),
    ("home-directory path", re.compile(r"(?:/home/[a-z_][a-z0-9_-]*/|/Users/[A-Za-z0-9_.-]+/|C:\\Users\\)")),
]


def git_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, check=True, capture_output=True,
    ).stdout.decode("utf-8")
    return sorted(p for p in out.split("\0") if p)


def load_denylist() -> list[str]:
    path = os.path.join(ROOT, ".hygiene-denylist")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]


def is_text(blob: bytes) -> bool:
    return b"\0" not in blob[:4096]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    problems: list[str] = []
    denylist = load_denylist()
    files = git_files()

    for rel in files:
        path = PurePosixPath(rel)
        in_examples = path.parts[0] == "examples"
        abs_path = os.path.join(ROOT, rel)
        if not os.path.isfile(abs_path):  # deleted but not yet committed
            continue
        suffix = path.suffix.lower()
        size = os.path.getsize(abs_path)

        if path.name in FORBIDDEN_NAMES:
            problems.append(f"{rel}: this file must never be committed")
        if suffix in SECRET_SUFFIXES:
            problems.append(f"{rel}: key/certificate file")
        if suffix in DATA_SUFFIXES and not in_examples:
            problems.append(f"{rel}: data/log/archive file outside examples/")
        bad_dir = FORBIDDEN_DIRS.intersection(path.parts[:-1])
        if bad_dir:
            problems.append(f"{rel}: lives under a data/log directory ({sorted(bad_dir)[0]}/)")
        limit = MAX_EXAMPLE_BYTES if in_examples else MAX_BYTES
        if size > limit:
            problems.append(f"{rel}: {size:,} bytes exceeds the {limit:,}-byte limit")

        if size > 5_000_000 or rel == SELF:
            continue
        with open(abs_path, "rb") as fh:
            blob = fh.read()
        if not is_text(blob):
            continue
        text = blob.decode("utf-8", errors="replace")
        for label, pattern in SECRET_PATTERNS:
            match = pattern.search(text)
            if match:
                line = text.count("\n", 0, match.start()) + 1
                # never echo the matched text: it may be a live secret
                problems.append(f"{rel}:{line}: looks like a {label}")
        for needle in denylist:
            if needle in text:
                line = text.count("\n", 0, text.index(needle)) + 1
                problems.append(f"{rel}:{line}: contains a string from .hygiene-denylist")

    if args.verbose:
        print(f"scanned {len(files)} files that git would include")
    if problems:
        print("repository hygiene check FAILED:\n")
        for p in problems:
            print(f"  - {p}")
        print(f"\n{len(problems)} problem(s). Nothing here may be committed.")
        return 1
    print(f"repository hygiene OK ({len(files)} files that git would include: "
          "no data, logs, archives, credentials or oversized files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
