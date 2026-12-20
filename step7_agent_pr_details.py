"""
Step 7: read the same PR details for the AGENT PRs that we already read for the
human PRs in step 6 (size, files, commits, comments), so both groups can be compared.

Which PRs: the agent PRs of step2_sample.csv that belong to the repositories processed
in step 6 (step6_done_repos.txt). Resumable: PRs already in step7_agent_pr_details.csv
are skipped.

Needs GITHUB_TOKEN and PyGithub (same as step 6).
TEST:  python step7_agent_pr_details.py --limit 5
FULL:  python step7_agent_pr_details.py
Outputs: step7_agent_pr_details.csv, step7_report.txt
"""
import argparse
import csv
import io
import os
import sys
import time

import pandas as pd

SAMPLE_CSV = "step2_sample.csv"
DONE_REPOS = "step6_done_repos.txt"
OUT_CSV = "step7_agent_pr_details.csv"
REPORT = "step7_report.txt"
COLUMNS = ["id", "repo", "number", "agent", "outcome_aidev", "merged_github", "created_at",
           "closed_at", "additions", "deletions", "changed_files", "commits", "comments",
           "review_comments", "head_ref", "status"]
GONE = "GONE"


def select_prs(sample, done_repos, already):
    s = sample[sample["full_name"].isin(done_repos)].copy()
    s = s[s["outcome"].isin(["merged", "closed_unmerged"])]
    key = list(zip(s["full_name"], s["number"]))
    return s[[k not in already for k in key]]


def build_row(r, raw):
    return {"id": r["id"], "repo": r["full_name"], "number": int(r["number"]), "agent": r["agent"],
            "outcome_aidev": r["outcome"], "merged_github": bool(raw.get("merged")),
            "created_at": raw.get("created_at"), "closed_at": raw.get("closed_at"),
            "additions": raw.get("additions"), "deletions": raw.get("deletions"),
            "changed_files": raw.get("changed_files"), "commits": raw.get("commits"),
            "comments": raw.get("comments"), "review_comments": raw.get("review_comments"),
            "head_ref": ((raw.get("head") or {}).get("ref")) or "", "status": "ok"}


def failed_row(r, status):
    row = {c: None for c in COLUMNS}
    row.update({"id": r["id"], "repo": r["full_name"], "number": int(r["number"]),
                "agent": r["agent"], "outcome_aidev": r["outcome"], "status": status})
    return row


def call_with_retry(fn, tries=6):
    from github import GithubException, RateLimitExceededException
    for i in range(tries):
        try:
            return fn()
        except RateLimitExceededException:
            print("  rate limit reached, waiting 65 s ...", flush=True)
            time.sleep(65)
        except GithubException as e:
            if e.status in (403, 429):
                print("  GitHub asked to slow down, waiting 65 s ...", flush=True)
                time.sleep(65)
            elif e.status in (404, 451):
                return GONE
            else:
                time.sleep(5 * (i + 1))
        except Exception as e:
            print(f"  network problem ({type(e).__name__}), retrying in 20 s ...", flush=True)
            time.sleep(20)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        sys.exit("GITHUB_TOKEN is not set.")
    from github import Auth, Github
    g = Github(auth=Auth.Token(token), per_page=50)

    sample = pd.read_csv(SAMPLE_CSV)
    done_repos = set(open(DONE_REPOS, encoding="utf-8").read().split())
    already = set()
    if os.path.exists(OUT_CSV):
        old = pd.read_csv(OUT_CSV)
        already = set(zip(old[old["status"].isin(["ok", "gone"])]["repo"],
                          old[old["status"].isin(["ok", "gone"])]["number"]))
    todo = select_prs(sample, done_repos, already)
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(todo)} agent PRs to read", flush=True)

    new_file = not os.path.exists(OUT_CSV)
    fh = open(OUT_CSV, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=COLUMNS)
    if new_file:
        w.writeheader()

    repo_cache = {}
    for i, (_, r) in enumerate(todo.iterrows(), 1):
        full = r["full_name"]
        if full not in repo_cache:
            repo_cache[full] = call_with_retry(lambda: g.get_repo(full))
        repo = repo_cache[full]
        if repo is None:
            print(f"[{i}/{len(todo)}] {full}: temporary failure, will retry next run", flush=True)
            repo_cache.pop(full, None)
            continue
        if repo == GONE:
            w.writerow(failed_row(r, "gone"))
            continue
        raw = call_with_retry(lambda: repo.get_pull(int(r["number"])).raw_data)
        if raw is None:
            continue
        w.writerow(failed_row(r, "gone") if raw == GONE else build_row(r, raw))
        if i % 25 == 0:
            fh.flush()
            print(f"[{i}/{len(todo)}] done", flush=True)
    fh.close()
    write_report()


def write_report():
    buf = io.StringIO()

    def log(*a):
        print(*a)
        print(*a, file=buf)
    d = pd.read_csv(OUT_CSV).drop_duplicates(["repo", "number"], keep="last")
    log("rows:", len(d))
    log(d["status"].value_counts().to_string())
    ok = d[d["status"] == "ok"]
    log("\nok rows by agent:")
    log(ok["agent"].value_counts().to_string())
    mism = (ok["merged_github"] != (ok["outcome_aidev"] == "merged")).sum()
    log("\nrows where GitHub's merged flag disagrees with the AIDev outcome:", int(mism))
    log("\nsize (ok rows):")
    log(ok[["additions", "deletions", "changed_files", "commits"]].describe().round(1).to_string())
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    print(f"\nReport saved to {REPORT}")


if __name__ == "__main__":
    main()
