"""
Shows how far step5_run_rm.py has come (for the CURRENT sample in step4_rm_commits.csv).

One-time check:      python check_progress.py
Live view (updates every 60 s, shows speed and a rough time left):
                     python check_progress.py --watch
Stop the live view with Ctrl+C. It does not disturb the running job.

Note: commits that fail (e.g. no internet, repository deleted) never get a JSON file,
so the percentage can stay a bit below 100% when the run has finished.
"""
import argparse
import os
import time

import pandas as pd

COMMITS_CSV = "step4_rm_commits.csv"
JSON_DIR = os.path.join("work", "rm_json")


def count_done(wanted):
    have = set(os.listdir(JSON_DIR)) if os.path.isdir(JSON_DIR) else set()
    return sum(1 for name in wanted if name in have)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()

    c = pd.read_csv(COMMITS_CSV).drop_duplicates(["pr_id", "sha"])
    wanted = [f"{p}_{s}.json" for p, s in zip(c["pr_id"], c["sha"])]
    total = len(wanted)

    done = count_done(wanted)
    print(f"{done} / {total} commits finished ({100 * done / total:.1f}%)")
    if not args.watch:
        return

    t0, d0 = time.time(), done
    while True:
        time.sleep(60)
        done = count_done(wanted)
        mins = (time.time() - t0) / 60
        rate = (done - d0) / mins if mins > 0 else 0
        left = total - done
        eta = f"about {left / rate:.0f} min left" if rate > 0 else "speed not measurable yet"
        print(f"{done} / {total} ({100 * done / total:.1f}%) | {rate:.1f} commits/min | {eta}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
