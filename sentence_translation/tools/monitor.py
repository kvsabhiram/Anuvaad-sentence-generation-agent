"""Live progress across every language being translated.

    python3 tools/monitor.py              # one snapshot
    python3 tools/monitor.py --watch      # refresh until you stop it

Reads each language's state.json and log. Makes no API calls and writes
nothing, so it is safe to run against a pipeline that is mid-flight.

Rate and ETA come from comparing successive snapshots, not from the log, so a
language that has stalled shows 0/min and a blank ETA rather than the average it
managed before it stopped -- the whole point of watching a four-day run is
noticing the hour it stops making progress.

Cost is estimated from the measured Telugu rates (see config/languages.yaml and
the billing notes): about Rs 0.189 per finished sentence at a 12% escalation
rate. It is an estimate, not a bill. The authoritative figure is the GCP billing
console, and the credits line there is what says whether you are paying.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

import pipeline.language as language_registry  # noqa: E402

# Rs per resolved sentence, from the measured Vertex bill: Tier-1 translation
# plus judging plus a 12% escalation share.
COST_PER_SENTENCE = 0.189

# Per-language override, because the corpus is no longer single-provider and a
# flat rate now understates the Sarvam languages by about a third.
#
#   Gemini   Rs 0.189/sentence  -- tier-1 + judge + a 12% escalation share,
#                                  measured off the Vertex bill.
#   Sarvam   Rs 0.151/sentence  -- Rs 2.00 per 1,000 input characters at the
#                                  corpus's measured 75.7-character mean.
#                                  Translation ONLY: config_sarvam.yaml sets
#                                  judge.enabled: false, so the Rs 0.144 Gemini
#                                  judge that used to ride along is gone and a
#                                  Sarvam run now makes no Google calls at all.
#                                  Excludes 18% GST, which Sarvam bills on top
#                                  and Vertex credits used to absorb.
#
# This rate understates a Sarvam language that was PARTLY judged before judging
# was turned off: ks-IN carries 5,124 rows that did cost a judge call. The
# difference is Rs 736 and is left uncorrected rather than special-cased by
# date -- a monitor that needs a changelog to read is worse than one that is
# Rs 736 light on a Rs 60,000 line.
#
# Still an estimate, not a bill. The authoritative figures are the GCP billing
# console and the Sarvam dashboard.
SARVAM_COST_PER_SENTENCE = 0.151
SARVAM_LANGUAGES = frozenset({"ks-IN", "brx-IN"})


def cost_per_sentence(code: str) -> float:
    return (SARVAM_COST_PER_SENTENCE if code in SARVAM_LANGUAGES
            else COST_PER_SENTENCE)


def paths_for(config: dict, code: str) -> dict:
    return language_registry.resolve_paths(config["paths"], code)


def read_state(path: str) -> dict[str, int] | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        # A snapshot taken mid-save is normal, not an error worth stopping for.
        return {"_unreadable": 1}
    counts: dict[str, int] = {}
    for entry in (data.get("sentences") or {}).values():
        status = entry.get("status", "?")
        counts[status] = counts.get(status, 0) + 1
    return counts


def fmt_eta(seconds: float | None) -> str:
    if not seconds or seconds <= 0 or seconds > 86400 * 30:
        return "--"
    delta = timedelta(seconds=int(seconds))
    hours, rest = divmod(delta.seconds, 3600)
    return f"{delta.days * 24 + hours}h{rest // 60:02d}m"


def snapshot(config: dict, codes: list[str]) -> dict[str, dict]:
    out = {}
    for code in codes:
        counts = read_state(paths_for(config, code)["state_file"])
        if counts is None:
            try:
                enabled = code in language_registry.enabled_codes()
            except Exception:  # noqa: BLE001
                enabled = True
            out[code] = {"state": "not started" if enabled else "disabled"}
            continue
        if "_unreadable" in counts:
            out[code] = {"state": "saving"}
            continue
        done = counts.get("complete", 0)
        review = counts.get("needs_review", 0)
        total = sum(counts.values())
        out[code] = {
            "state": "running",
            "complete": done,
            "needs_review": review,
            "pending": counts.get("pending", 0) + counts.get("translated", 0),
            "total": total,
            "resolved": done + review,
        }
    return out


def render(now: dict, previous: dict | None, elapsed: float,
           registry_codes: list[str]) -> str:
    lines = [
        f"Anuvaad Forge -- translation progress   {datetime.now():%Y-%m-%d %H:%M:%S}",
        "=" * 86,
        f"{'lang':8}{'language':11}{'done':>9}{'review':>8}{'left':>9}"
        f"{'%':>7}{'rate/min':>10}{'ETA':>9}{'est Rs':>10}",
        "-" * 86,
    ]
    # `done` and `resolved` are deliberately separate. resolved drives the
    # progress percentage and the ETA -- a sentence written off to
    # needs_review is finished work, and counting it as outstanding would
    # leave a completed run showing an ETA forever. complete drives the
    # TOTAL of the `done` column, because that column means accepted pairs
    # in every language row above it and the total has to mean the same
    # thing. Summing resolved there overstated the shipped corpus by the
    # whole needs_review tail -- 35,244 pairs across the 13 languages.
    grand_done = grand_total = grand_cost = 0.0
    grand_complete = grand_review = 0
    active = 0
    for code in registry_codes:
        row = now.get(code, {})
        # A disabled language is a legitimate thing to ask about -- it is how
        # you see that Bodo is still parked -- so look the name up without the
        # enabled check. get() refuses them, and a monitor that raises is worse
        # than useless: it is the one command you run when something is already
        # going wrong.
        try:
            name = language_registry.profile_ignoring_enabled(code).name
        except (ValueError, KeyError):
            name = code
        if row.get("state") != "running":
            lines.append(f"{code:8}{name:11}{row.get('state', '?'):>43}")
            continue
        total = row["total"] or 1
        pct = row["resolved"] / total * 100
        rate = eta = None
        before = (previous or {}).get(code)
        if before and before.get("state") == "running" and elapsed > 0:
            gained = row["resolved"] - before["resolved"]
            rate = gained / (elapsed / 60)
            if rate > 0:
                eta = (total - row["resolved"]) / rate * 60
                active += 1
        cost = row["resolved"] * cost_per_sentence(code)
        grand_done += row["resolved"]
        grand_complete += row["complete"]
        grand_review += row["needs_review"]
        grand_total += total
        grand_cost += cost
        lines.append(
            f"{code:8}{name:11}{row['complete']:>9,}{row['needs_review']:>8,}"
            f"{row['pending']:>9,}{pct:>6.1f}%"
            f"{(f'{rate:,.0f}' if rate is not None else '--'):>10}"
            f"{fmt_eta(eta):>9}{cost:>10,.0f}"
        )
    lines.append("-" * 86)
    if grand_total:
        lines.append(
            f"{'TOTAL':19}{grand_complete:>9,.0f}{grand_review:>8,.0f}"
            f"{grand_total - grand_done:>9,.0f}"
            f"{grand_done / grand_total * 100:>6.1f}%{'':>10}{'':>9}{grand_cost:>10,.0f}"
        )
    if grand_total:
        # Spelled out because the % column is progress (resolved/total), not
        # acceptance, and the two being different is the whole point.
        lines.append(
            f"{'':19}{'accepted':>9} {grand_complete / grand_total * 100:.2f}% "
            f"of {grand_total:,.0f} -- {grand_review:,} to needs_review, "
            f"{grand_total - grand_done:,.0f} unresolved")
    if previous is None:
        lines.append("\n(rate and ETA appear on the next refresh -- they need two snapshots)")
    elif active == 0:
        # "No progress" has two very different causes and crying wolf over the
        # harmless one is how a monitor gets ignored. A run that exited cleanly
        # leaving a few unresolved rows is FINISHED; one whose process is gone
        # with lots of work left has STOPPED EARLY; one still running and not
        # advancing is genuinely stuck.
        import subprocess
        try:
            running = subprocess.run(["pgrep", "-f", "main.py --language"],
                                     capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:  # noqa: BLE001
            running = ""
        left = grand_total - grand_done
        if not running and left == 0:
            lines.append("\n✓  finished -- every sentence resolved, no process running.")
        elif not running and left < grand_total * 0.05:
            lines.append(f"\n✓  finished -- {left:,.0f} row(s) left unresolved "
                         f"({left / grand_total * 100:.1f}%). Re-run the same command "
                         f"to retry them, or leave them.")
        elif not running:
            lines.append(f"\n⚠  STOPPED EARLY -- no process running and {left:,.0f} rows "
                         f"still to do. Check the log for a permanent failure "
                         f"(expired credentials are the usual one).")
        else:
            lines.append("\n⚠  running but no progress since the last refresh. "
                         "Check the log: retry backoff can look like this for a "
                         "few minutes, longer means stuck.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config/config_gemini.yaml")
    parser.add_argument("--watch", action="store_true", help="Refresh until stopped.")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between refreshes.")
    parser.add_argument("--languages", default=None,
                        help="Comma-separated codes. Default: every enabled language.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    codes = ([c.strip() for c in args.languages.split(",")] if args.languages
             else language_registry.enabled_codes())

    previous, last_time = None, None
    try:
        while True:
            now = snapshot(config, codes)
            elapsed = (time.time() - last_time) if last_time else 0
            text = render(now, previous, elapsed, codes)
            if args.watch:
                # Clear and redraw, so a long watch does not fill the scrollback.
                print("\033[2J\033[H" + text, flush=True)
            else:
                print(text)
                return
            previous, last_time = now, time.time()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nstopped watching (the pipeline is unaffected)")


if __name__ == "__main__":
    main()
