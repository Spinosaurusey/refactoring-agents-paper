"""
Step 5: run RefactoringMiner on the selected PRs.

For every PR in step4_rm_prs.csv:
  1. fetch ONLY that PR's commits from GitHub (shallow, git ref pull/<number>/head)
     into a small local repository  work/repos/<owner>__<name>
  2. run RefactoringMiner (-c <repo> <sha>) on each commit of the PR
  3. save one JSON per commit in work/rm_json/ (the script is RESUMABLE: finished
     commits are skipped if you run it again)

At the end it writes:
    step5_log.csv            one row per commit: status, time, number of refactorings
    step5_refactorings.csv   one row per detected refactoring (pr_id, sha, type)
    step5_report.txt         summary -> send this to Claude

FIRST TEST (5 PRs only):
    python step5_run_rm.py --limit 5
FULL RUN (can take hours; you can stop with Ctrl+C and start again later):
    python step5_run_rm.py --workers 2

Needs: Java, git, step4_rm_prs.csv, step4_rm_commits.csv in the same folder.
No GitHub token is needed (public repositories).
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

RM_HOME = r"C:\refactoring-paper\tools\RefactoringMiner-3.1.6"
MAIN_CLASS = "org.refactoringminer.RefactoringMiner"
JAVA_OPTS = ["-Xmx2g"]

PRS_CSV = "step4_rm_prs.csv"
COMMITS_CSV = "step4_rm_commits.csv"
WORK = "work"
REPOS = os.path.join(WORK, "repos")
JSON_DIR = os.path.join(WORK, "rm_json")
LOG_CSV = "step5_log.csv"
REFS_CSV = "step5_refactorings.csv"
REPORT = "step5_report.txt"

GIT_TIMEOUT = 600      # seconds for one git fetch
RM_TIMEOUT = 300       # seconds for one RefactoringMiner run

ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0")


def run(cmd, timeout, cwd=None):
    return subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True,
                          timeout=timeout, encoding="utf-8", errors="replace")


def safe_name(full_name):
    return full_name.replace("/", "__")


def ensure_repo(full_name, clone_url):
    path = os.path.join(REPOS, safe_name(full_name))
    if not os.path.isdir(os.path.join(path, ".git")):
        os.makedirs(path, exist_ok=True)
        run(["git", "init", "-q"], 60, cwd=path)
        run(["git", "config", "core.longpaths", "true"], 60, cwd=path)
        run(["git", "remote", "add", "origin", clone_url], 60, cwd=path)
    return path


def fetch_pr(repo_path, number, depth):
    ref = f"+refs/pull/{int(number)}/head:refs/pr/{int(number)}"
    r = run(["git", "fetch", "-q", f"--depth={depth}", "origin", ref], GIT_TIMEOUT, cwd=repo_path)
    return r.returncode == 0, (r.stderr or "").strip()[:200]


def commit_available(repo_path, sha):
    r = run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], 60, cwd=repo_path)
    return r.returncode == 0


def is_merge(repo_path, sha):
    r = run(["git", "rev-list", "--parents", "-n", "1", sha], 60, cwd=repo_path)
    return len(r.stdout.split()) > 2


def run_rm(repo_path, sha, out_json, merge):
    cmd = ["java", *JAVA_OPTS, "-cp", os.path.join(RM_HOME, "lib", "*"), MAIN_CLASS,
           "-c", repo_path, sha]
    if merge:
        cmd += ["--parent-index", "0"]
    cmd += ["-json", out_json]
    r = run(cmd, RM_TIMEOUT)
    return r.returncode == 0 and os.path.exists(out_json), (r.stderr or r.stdout or "").strip()[-200:]


def count_refactorings(json_path):
    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)
    return [r.get("type", "?") for c in data.get("commits", []) for r in c.get("refactorings", [])]


def process_repo(job):
    """job = (full_name, clone_url, [ (pr_id, number, [shas]) ... ])"""
    full_name, clone_url, prs = job
    rows = []
    repo_path = ensure_repo(full_name, clone_url)
    for pr_id, number, shas in prs:
        todo = [s for s in shas if not os.path.exists(os.path.join(JSON_DIR, f"{pr_id}_{s}.json"))]
        for s in shas:
            if s not in todo:   # finished in an earlier run: just log it
                try:
                    n = len(count_refactorings(os.path.join(JSON_DIR, f"{pr_id}_{s}.json")))
                    rows.append((pr_id, s, full_name, "ok_cached", n, 0, ""))
                except Exception as e:
                    rows.append((pr_id, s, full_name, "bad_json", 0, 0, repr(e)[:200]))
        if not todo:
            continue
        t0 = time.time()
        try:
            ok, err = fetch_pr(repo_path, number, depth=len(shas) + 2)
        except subprocess.TimeoutExpired:
            ok, err = False, "git fetch timeout"
        if not ok:
            for s in todo:
                rows.append((pr_id, s, full_name, "fetch_failed", 0, round(time.time() - t0, 1), err))
            continue
        for s in todo:
            t1 = time.time()
            if not commit_available(repo_path, s):
                rows.append((pr_id, s, full_name, "commit_missing", 0, 0, "sha not in PR history"))
                continue
            out_json = os.path.join(JSON_DIR, f"{pr_id}_{s}.json")
            try:
                ok, err = run_rm(repo_path, s, out_json, is_merge(repo_path, s))
            except subprocess.TimeoutExpired:
                ok, err = False, "RefactoringMiner timeout"
            if ok:
                try:
                    n = len(count_refactorings(out_json))
                    rows.append((pr_id, s, full_name, "ok", n, round(time.time() - t1, 1), ""))
                except Exception as e:  # bad json
                    rows.append((pr_id, s, full_name, "bad_json", 0, round(time.time() - t1, 1), repr(e)[:200]))
            else:
                rows.append((pr_id, s, full_name, "rm_failed", 0, round(time.time() - t1, 1), err))
        print(f"  done PR {pr_id} ({full_name} #{number})", flush=True)
    return rows


def build_jobs(prs, commits, limit):
    if limit:
        prs = prs.head(limit)
    by_pr = commits.groupby("pr_id")["sha"].apply(list).to_dict()
    jobs = {}
    for r in prs.itertuples():
        shas = by_pr.get(r.id, [])
        if not shas:
            continue
        jobs.setdefault((r.full_name, r.clone_url), []).append((r.id, r.number, shas))
    return [(k[0], k[1], v) for k, v in jobs.items()]


def collect_outputs():
    """read every JSON in work/rm_json -> step5_refactorings.csv"""
    rows = []
    for fn in sorted(os.listdir(JSON_DIR)) if os.path.isdir(JSON_DIR) else []:
        if not fn.endswith(".json"):
            continue
        pr_id, sha = fn[:-5].split("_", 1)
        try:
            for t in count_refactorings(os.path.join(JSON_DIR, fn)):
                rows.append((int(pr_id), sha, t))
        except Exception:
            pass
    return pd.DataFrame(rows, columns=["pr_id", "sha", "type"])


def write_report(log_df, refs_df, text_out):
    def log(*a):
        print(*a)
        print(*a, file=text_out)
    log("commit rows in this run's log:", len(log_df))
    if len(log_df):
        log("\nstatus counts:")
        log(log_df["status"].value_counts().to_string())
        log("\nmedian seconds per newly processed commit:",
            log_df[log_df["status"] == "ok"]["seconds"].median())
        bad = log_df[log_df["status"] != "ok"]["note"].value_counts().head(8)
        if len(bad):
            log("\nmost common failure notes:")
            log(bad.to_string())
    log("\nrefactorings detected so far (all JSON files):", len(refs_df))
    if len(refs_df):
        log("PRs with at least one refactoring:", refs_df["pr_id"].nunique())
        log("\ntop 15 refactoring types:")
        log(refs_df["type"].value_counts().head(15).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N PRs (test run)")
    ap.add_argument("--workers", type=int, default=2, help="repositories processed in parallel")
    args = ap.parse_args()

    os.makedirs(REPOS, exist_ok=True)
    os.makedirs(JSON_DIR, exist_ok=True)
    prs = pd.read_csv(PRS_CSV)
    commits = pd.read_csv(COMMITS_CSV).drop_duplicates(["pr_id", "sha"])
    jobs = build_jobs(prs, commits, args.limit)
    print(f"{len(jobs)} repositories to process (workers={args.workers})", flush=True)

    all_rows = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for rows in ex.map(process_repo, jobs):
                all_rows.extend(rows)
    except KeyboardInterrupt:
        print("\nStopped by user. Run again to continue; finished commits are skipped.")

    cols = ["pr_id", "sha", "repo", "status", "n_refactorings", "seconds", "note"]
    log_df = pd.DataFrame(all_rows, columns=cols)
    # append to the log file so earlier runs are kept
    log_df.to_csv(LOG_CSV, mode="a", header=not os.path.exists(LOG_CSV), index=False, encoding="utf-8")
    refs_df = collect_outputs()
    refs_df = refs_df[refs_df["pr_id"].isin(prs["id"])]   # only PRs of the current sample
    refs_df.to_csv(REFS_CSV, index=False, encoding="utf-8")

    buf = io.StringIO()
    write_report(log_df, refs_df, buf)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    print(f"\nReport saved to {REPORT}")


if __name__ == "__main__":
    main()
