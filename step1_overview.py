"""
Step 1: overview of the PR table + first candidate list for refactoring PRs.

Downloads ONLY two small-ish files (about 365 MB total):
    pull_request.parquet  (~362 MB)
    repository.parquet    (~1.5 MB)

Outputs:
    step1_report.txt        -> send this file to Claude
    step1_candidates.csv    -> PRs whose title/body mention refactoring keywords

Install once (already done in step 0):
    pip install huggingface_hub pandas pyarrow
Run:
    python step1_overview.py
"""
import io

import pandas as pd

REPO = "hao-li/AIDev"
REPORT = "step1_report.txt"
CANDIDATES = "step1_candidates.csv"

# strict = the word "refactor" itself; broad = also common related words
STRICT = r"refactor"
BROAD = r"refactor|restructur|clean[- ]?up|simplif|renam|extract|dedup|reorganiz|decoupl"

out = io.StringIO()


def log(*args):
    print(*args)
    print(*args, file=out)


def outcome(df):
    """merged / closed_unmerged / open"""
    merged = df["merged_at"].notna()
    closed = df["closed_at"].notna()
    res = pd.Series("open", index=df.index)
    res[closed & ~merged] = "closed_unmerged"
    res[merged] = "merged"
    return res


def summarize(df, label):
    log(f"\n--- {label}: {len(df)} PRs ---")
    t = pd.crosstab(df["agent"], df["outcome"])
    for c in ["merged", "closed_unmerged", "open"]:
        if c not in t.columns:
            t[c] = 0
    t["total"] = t[["merged", "closed_unmerged", "open"]].sum(axis=1)
    closed = (t["merged"] + t["closed_unmerged"]).astype(float)
    closed = closed.where(closed > 0)          # 0 -> NaN, avoids division by zero
    t["merge_rate_among_closed"] = (t["merged"] / closed).round(3)
    log(t[["total", "merged", "closed_unmerged", "open", "merge_rate_among_closed"]].to_string())


def main():
    from huggingface_hub import hf_hub_download

    pr_path = hf_hub_download(REPO, "pull_request.parquet", repo_type="dataset")
    repo_path = hf_hub_download(REPO, "repository.parquet", repo_type="dataset")
    pr = pd.read_parquet(pr_path)
    repo = pd.read_parquet(repo_path)
    run(pr, repo)


def run(pr, repo):
    log("PR table rows:", len(pr), "| repository table rows:", len(repo))
    log("\nagent values:")
    log(pr["agent"].value_counts(dropna=False).to_string())
    log("\nstate values:")
    log(pr["state"].value_counts(dropna=False).to_string())

    pr["outcome"] = outcome(pr)
    pr["year"] = pd.to_datetime(pr["created_at"], errors="coerce", utc=True).dt.year
    log("\nPRs per year of creation:")
    log(pr["year"].value_counts(dropna=False).sort_index().to_string())

    pr = pr.merge(
        repo[["id", "full_name", "language", "stars"]].rename(
            columns={"id": "repo_id", "language": "repo_language"}),
        on="repo_id", how="left")
    log("\nPRs with no matching repository row:", int(pr["full_name"].isna().sum()))
    log("\nrepository language of PRs (top 12):")
    log(pr["repo_language"].value_counts(dropna=False).head(12).to_string())

    text = (pr["title"].fillna("") + " " + pr["body"].fillna("")).str.lower()
    pr["kw_strict"] = text.str.contains(STRICT, regex=True)
    pr["kw_broad"] = text.str.contains(BROAD, regex=True)

    summarize(pr, "ALL PRs")
    summarize(pr[pr["kw_strict"]], "PRs mentioning 'refactor' (title or body)")
    summarize(pr[pr["kw_broad"] & ~pr["kw_strict"]], "broad-only keywords (not 'refactor')")

    log("\nstrict candidates by repo language (top 10):")
    log(pr[pr["kw_strict"]]["repo_language"].value_counts(dropna=False).head(10).to_string())

    cand = pr[pr["kw_broad"]][[
        "id", "number", "agent", "state", "outcome", "created_at", "closed_at",
        "merged_at", "repo_id", "full_name", "repo_language", "stars",
        "html_url", "title", "kw_strict"]]
    cand.to_csv(CANDIDATES, index=False, encoding="utf-8")
    log(f"\nSaved {len(cand)} candidate PRs to {CANDIDATES}")

    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(out.getvalue())
    print(f"\nDone. Report saved to {REPORT}")


if __name__ == "__main__":
    main()
