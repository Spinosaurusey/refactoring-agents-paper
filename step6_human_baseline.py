"""
Step 6: collect a human baseline - closed PRs with "refactor" in the title, opened by
humans in the SAME repositories as our agent sample, created since 2025-01-01.

For every repository in step4_rm_prs.csv:
  1. GitHub search: closed PRs, "refactor" in title, created >= 2025-01-01
  2. drop bots and every PR that is already an agent PR of AIDev
  3. keep at most PER_REPO PRs per repository (random, fixed seed)
  4. read PR details (size, files, commits, comments, branch name, merged or not)
  5. flag PRs that still look AI-generated (text/branch signatures) -> flag_ai_signature

Resumable: finished repositories are listed in step6_done_repos.txt and skipped.

Needs the environment variable GITHUB_TOKEN (read-only token for public repos).
    pip install PyGithub
TEST (3 repositories):   python step6_human_baseline.py --limit-repos 3
FULL RUN:                python step6_human_baseline.py
Outputs: step6_human_prs.csv, step6_done_repos.txt, step6_report.txt
"""
import argparse
import csv
import io
import os
import random
import sys
import time
from itertools import islice

import pandas as pd

PRS_CSV = "step4_rm_prs.csv"
CANDIDATES_CSV = "step1_candidates.csv"
OUT_CSV = "step6_human_prs.csv"
DONE_TXT = "step6_done_repos.txt"
REPORT = "step6_report.txt"

SINCE = "2025-01-01"
PER_REPO = 5
FETCH_UP_TO = 30          # look at most this many search results per repository
SEED = 42
SEARCH_PAUSE = 2.5        # seconds between search calls (limit: 30 per minute)

AI_WORDS = ["claude code", "co-authored-by: claude", "generated with", "codex", "copilot",
            "cursor agent", "devin", "jules", "ai-generated", "🤖"]
AI_BRANCH_PREFIXES = ("codex/", "copilot/", "claude/", "cursor/", "devin/", "jules", "ai/")

COLUMNS = ["repo", "number", "title", "author", "author_type", "created_at", "closed_at",
           "merged", "additions", "deletions", "changed_files", "commits", "comments",
           "review_comments", "head_ref", "flag_ai_signature", "html_url"]


def is_bot(raw):
    u = raw.get("user") or {}
    login = (u.get("login") or "").lower()
    return u.get("type") == "Bot" or login.endswith("[bot]")


def has_ai_signature(title, body, head_ref):
    text = f"{title or ''} {body or ''}".lower()
    if any(w in text for w in AI_WORDS):
        return True
    return (head_ref or "").lower().startswith(AI_BRANCH_PREFIXES)


def keep_candidate(raw, repo, agent_numbers):
    """raw = search result (issue json). True if it may be a human refactoring PR."""
    if "refactor" not in (raw.get("title") or "").lower():
        return False
    if raw.get("state") != "closed" or is_bot(raw):
        return False
    return (repo, raw.get("number")) not in agent_numbers


def pick(cands, per_repo, seed, repo):
    rnd = random.Random(f"{seed}-{repo}")
    cands = list(cands)
    rnd.shuffle(cands)
    return cands[:per_repo]


def build_row(repo, raw_issue, raw_pr):
    head_ref = ((raw_pr.get("head") or {}).get("ref")) or ""
    return {
        "repo": repo, "number": raw_issue["number"], "title": raw_issue.get("title"),
        "author": (raw_issue.get("user") or {}).get("login"),
        "author_type": (raw_issue.get("user") or {}).get("type"),
        "created_at": raw_issue.get("created_at"), "closed_at": raw_issue.get("closed_at"),
        "merged": bool(raw_pr.get("merged")),
        "additions": raw_pr.get("additions"), "deletions": raw_pr.get("deletions"),
        "changed_files": raw_pr.get("changed_files"), "commits": raw_pr.get("commits"),
        "comments": raw_pr.get("comments"), "review_comments": raw_pr.get("review_comments"),
        "head_ref": head_ref,
        "flag_ai_signature": has_ai_signature(raw_issue.get("title"), raw_issue.get("body"), head_ref),
        "html_url": raw_issue.get("html_url"),
    }


def load_agent_numbers():
    c = pd.read_csv(CANDIDATES_CSV, usecols=["full_name", "number"])
    return set(zip(c["full_name"], c["number"]))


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
                return None          # repository/PR gone
            else:
                time.sleep(5 * (i + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-repos", type=int, default=0)
    args = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        sys.exit("GITHUB_TOKEN is not set. Set it with setx, then restart VS Code.")
    from github import Auth, Github
    g = Github(auth=Auth.Token(token), per_page=50)

    repos = sorted(pd.read_csv(PRS_CSV)["full_name"].unique())
    done = set(open(DONE_TXT, encoding="utf-8").read().split()) if os.path.exists(DONE_TXT) else set()
    repos = [r for r in repos if r not in done]
    if args.limit_repos:
        repos = repos[:args.limit_repos]
    agent_numbers = load_agent_numbers()
    print(f"{len(repos)} repositories to process", flush=True)

    new_file = not os.path.exists(OUT_CSV)
    out_fh = open(OUT_CSV, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_fh, fieldnames=COLUMNS)
    if new_file:
        writer.writeheader()

    for i, repo in enumerate(repos, 1):
        query = f"repo:{repo} is:pr is:closed refactor OR refactoring in:title created:>={SINCE}"
        time.sleep(SEARCH_PAUSE)
        found = call_with_retry(lambda: [x.raw_data for x in islice(
            g.search_issues(query, sort="created", order="desc"), FETCH_UP_TO)])
        if found is None:
            print(f"[{i}/{len(repos)}] {repo}: search failed or repository unavailable", flush=True)
        else:
            cands = [r for r in found if keep_candidate(r, repo, agent_numbers)]
            chosen = pick(cands, PER_REPO, SEED, repo)
            n_saved = 0
            for raw_issue in chosen:
                raw_pr = call_with_retry(lambda: g.get_repo(repo).get_pull(raw_issue["number"]).raw_data)
                if raw_pr is None:
                    continue
                writer.writerow(build_row(repo, raw_issue, raw_pr))
                n_saved += 1
            out_fh.flush()
            print(f"[{i}/{len(repos)}] {repo}: {len(found)} found, {len(cands)} usable, {n_saved} saved", flush=True)
        with open(DONE_TXT, "a", encoding="utf-8") as fh:
            fh.write(repo + "\n")
    out_fh.close()

    write_report()


def write_report():
    buf = io.StringIO()

    def log(*a):
        print(*a)
        print(*a, file=buf)
    d = pd.read_csv(OUT_CSV)
    done = open(DONE_TXT, encoding="utf-8").read().split()
    log("repositories processed:", len(done))
    log("human PR rows:", len(d), "| repositories with at least one:", d["repo"].nunique())
    log("flagged as possibly AI-generated:", int(d["flag_ai_signature"].sum()))
    clean = d[~d["flag_ai_signature"]]
    log("not flagged:", len(clean))
    if len(clean):
        log("merge rate (not flagged):", round(clean["merged"].mean(), 3))
        log("\nsize (not flagged):")
        log(clean[["additions", "deletions", "changed_files", "commits"]].describe().round(1).to_string())
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    print(f"\nReport saved to {REPORT}")


if __name__ == "__main__":
    main()
