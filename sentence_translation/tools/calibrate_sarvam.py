"""Measure Sarvam's two unknowns instead of guessing at them. ~Rs 3, 3 minutes.

Two settings have now been guessed wrong twice each, costing a restart every
time:

  requests_per_minute   60 gave a 429 storm. 50 gave a 429 storm. The
                        documented pay-as-you-go ceiling is 60, so whatever
                        this account enforces is well under it -- but bisecting
                        by restarting a 200,165-sentence run is a slow way to
                        find out.

  batch_size            /translate takes one string, so batching joins
                        sentences with [[S0]] markers and splits the result.
                        That survived in the placeholder probe but failed at 12
                        sentences in practice, even with no entity placeholders
                        present. Somewhere between 1 and 12 it stops working,
                        and a batch that fails costs ONE WASTED REQUEST PLUS
                        the individual re-sends -- strictly worse than not
                        batching -- so a wrong value here is not merely slow.

This answers both directly.

    export SARVAM_API_KEY='sk_...'
    python3 tools/calibrate_sarvam.py --language ks-IN

Then put the printed values in config/config_sarvam.yaml.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.translator_sarvam import (  # noqa: E402
    _SENTENCE_MARKER, _post, _split_batch,
)

SENTENCES = [
    "Shopping for groceries is easier when I prepare a list beforehand.",
    "Online shopping lets customers compare prices from several stores quickly.",
    "We spent the afternoon shopping for clothes and household supplies.",
    "Holiday shopping can become stressful when stores are crowded.",
    "She enjoys shopping at local businesses whenever possible.",
    "I need to shop for a birthday present this weekend.",
    "That small shop sells handmade candles and soaps.",
    "We stopped at the shop to buy fresh bread.",
]
BATCH_SIZES = (2, 3, 4, 6, 8)


def test_batching(language: str, key: str, timeout: float) -> int:
    """Largest batch size whose markers come back intact, or 1 for none."""
    print(f"{'batch':>7}  {'markers intact':>15}")
    print("-" * 26)
    best = 1
    for n in BATCH_SIZES:
        items = SENTENCES[:n]
        joined = " ".join(f"{_SENTENCE_MARKER.format(i=i)} {s}"
                          for i, s in enumerate(items))
        try:
            out = _post(joined, language, key, timeout)
        except Exception as exc:  # noqa: BLE001 - a probe reports, it does not retry
            print(f"{n:>7}  {'call failed':>15}  {str(exc)[:50]}")
            continue
        ok = _split_batch(out, n) is not None
        print(f"{n:>7}  {('yes' if ok else 'NO'):>15}")
        if ok:
            best = n
        else:
            # Monotonic in practice: if n markers do not survive, more will not.
            break
        time.sleep(1.5)
    return best


def test_rate(language: str, key: str, timeout: float) -> int:
    """Highest requests/minute that completed a burst with no 429."""
    print(f"\n{'req/min':>8}  {'sent':>5}  {'429s':>5}  {'verdict':>8}")
    print("-" * 34)
    good = 0
    for rpm in (10, 20, 30, 40, 60):
        interval, burst, errors = 60.0 / rpm, 10, 0
        for i in range(burst):
            start = time.monotonic()
            try:
                _post("This is a short calibration sentence.", language, key, timeout)
            except Exception as exc:  # noqa: BLE001
                if "429" in str(exc):
                    errors += 1
                else:
                    print(f"{rpm:>8}  {i:>5}  {'-':>5}  {str(exc)[:40]}")
                    return good
            slept = time.monotonic() - start
            if slept < interval:
                time.sleep(interval - slept)
        verdict = "clean" if errors == 0 else "THROTTLED"
        print(f"{rpm:>8}  {burst:>5}  {errors:>5}  {verdict:>8}")
        if errors:
            break
        good = rpm
    return good


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--language", default="ks-IN")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--skip-rate", action="store_true",
                        help="Only test batching (the rate sweep takes ~2 minutes).")
    args = parser.parse_args()

    key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not key:
        raise SystemExit("export SARVAM_API_KEY first")

    print(f"target {args.language}\n")
    print("=== 1. how many sentences survive in one request ===")
    best_batch = test_batching(args.language, key, args.timeout)

    best_rate = None
    if not args.skip_rate:
        print("\n=== 2. sustainable request rate ===")
        best_rate = test_rate(args.language, key, args.timeout)

    print("\n" + "=" * 60)
    print("Put these in config/config_sarvam.yaml under `sarvam:`")
    print(f"  batch_size: {best_batch}" + ("            # batching does not work; 1 disables it"
                                           if best_batch == 1 else ""))
    if best_rate is not None:
        # Back off one step from the highest clean rate: a burst of 10 proves
        # less than a run of 200,165, and the cost of being wrong is a storm.
        safe = max(5, int(best_rate * 0.75))
        print(f"  requests_per_minute: {safe}   # 75% of the highest clean rate ({best_rate})")
        per_min = safe * best_batch
        print(f"\n  -> {per_min} sentences/minute, "
              f"{200165 / per_min / 60:.1f} hours for a 200,165-sentence language")
        if best_batch == 1:
            print("     Batching off, so throughput is the request rate. If that is")
            print("     too slow, the remaining levers are a Sarvam plan upgrade")
            print("     (Pro = 200/min) or a different provider for this language.")


if __name__ == "__main__":
    main()
