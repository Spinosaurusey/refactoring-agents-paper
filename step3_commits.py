"""
Step 3: map the sampled PRs to their commit SHAs (needed later by RefactoringMiner)
and estimate how much work the refactoring detection will be.

Downloads pr_commits.parquet (~341 MB), reads only the 'sha' and 'pr_id' columns,
and keeps only the PRs in step2_sample.csv.

Needs: step2_sample.csv in the same folder. Java is NOT needed yet.

Run:
    python step3_commits.py
Send step3_report.txt to Claude. Keep step3_commits.csv.
"""
import io

import pandas as pd

REPO = "hao-li/AIDev"
SAMPLE = "step2_sample.csv"
OUT_CSV = "step3_commits.csv"
REPORT = "step3_report.txt"

out = io.StringIO()


def log(*args):
    print(*args)
    print(*args, file=out)


def run(sample, commits):
    commits = commits.drop_duplicates(["pr_id", "sha"])
    per_pr = commits.groupby("pr_id").size().rename("n_commits")
    s = sample.merge(per_pr, left_on="id", right_index=True, how="left")
    s["n_commits"] = s["n_commits"].fillna(0).astype(int)

    log("sample PRs:", len(s), "| repos:", s["full_name"].nunique())
    log("commit rows kept:", len(commits))
    log("PRs with 0 commits in the table:", int((s["n_commits"] == 0).sum()))
    log("\ncommits per PR (describe):")
    log(s["n_commits"].describe().round(2).to_string())
    log("\nPRs with more than 20 commits:", int((s["n_commits"] > 20).sum()))
    log("PRs with more than 50 commits:", int((s["n_commits"] > 50).sum()))

    log("\ncommits per agent (sum / median per PR):")
    log(s.groupby("agent")["n_commits"].agg(["count", "sum", "median"]).to_string())

    log("\nworkload estimate:")
    log("  repos to clone:", s["full_name"].nunique())
    log("  commits to analyse:", int(s["n_commits"].sum()))

    keep = commits[commits["pr_id"].isin(s["id"])]
    keep = keep.merge(s[["id", "full_name", "agent", "outcome", "repo_language"]],
                      left_on="pr_id", right_on="id", how="left").drop(columns="id")
    keep.to_csv(OUT_CSV, index=False, encoding="utf-8")
    log(f"\nSaved {len(keep)} rows to {OUT_CSV}")


def main():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    sample = pd.read_csv(SAMPLE)
    path = hf_hub_download(REPO, "pr_commits.parquet", repo_type="dataset")
    ids = [int(x) for x in sample["id"].tolist()]
    table = pq.read_table(path, columns=["sha", "pr_id"], filters=[("pr_id", "in", ids)])
    commits = table.to_pandas()
    run(sample, commits)

    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(out.getvalue())
    print(f"\nDone. Report saved to {REPORT}")


if __name__ == "__main__":
    main()
