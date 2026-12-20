"""
Step 4: choose the smaller, reproducible subset of PRs that will be analysed with
RefactoringMiner (no network and no Java needed for this step).

Rules:
  - keep PRs that have between 1 and MAX_COMMITS commits
  - big agents (Claude_Code, Copilot, OpenAI_Codex): random N_BIG PRs each
  - small agents (Cursor, Devin, Google_Jules): random N_SMALL PRs each (or all if fewer)
  - fixed random seed

Needs in the same folder: step2_sample.csv, step3_commits.csv

Run:
    python step4_select_for_rm.py
Outputs: step4_rm_prs.csv, step4_rm_commits.csv, step4_report.txt (send the report)
"""
import io

import pandas as pd

SAMPLE = "step2_sample.csv"
COMMITS = "step3_commits.csv"
OUT_PRS = "step4_rm_prs.csv"
OUT_COMMITS = "step4_rm_commits.csv"
REPORT = "step4_report.txt"

MAX_COMMITS = 20
N_BIG = 40            # PRs per large agent
N_SMALL = 60          # max PRs per small agent (Cursor, Devin, Google_Jules)
BIG = ["Claude_Code", "Copilot", "OpenAI_Codex"]
SEED = 42

out = io.StringIO()


def log(*args):
    print(*args)
    print(*args, file=out)


def run(sample, commits):
    commits = commits.drop_duplicates(["pr_id", "sha"])
    n = commits.groupby("pr_id").size().rename("n_commits")
    s = sample.merge(n, left_on="id", right_index=True, how="left")
    s["n_commits"] = s["n_commits"].fillna(0).astype(int)

    log("sample PRs:", len(s))
    log("dropped (0 commits):", int((s["n_commits"] == 0).sum()))
    log(f"dropped (more than {MAX_COMMITS} commits):", int((s["n_commits"] > MAX_COMMITS).sum()))
    s = s[(s["n_commits"] >= 1) & (s["n_commits"] <= MAX_COMMITS)]

    s = s.sample(frac=1, random_state=SEED)
    big = s[s["agent"].isin(BIG)].groupby("agent").head(N_BIG)
    small = s[~s["agent"].isin(BIG)].groupby("agent").head(N_SMALL)
    sel = pd.concat([big, small]).sort_values("id")

    sel["clone_url"] = "https://github.com/" + sel["full_name"] + ".git"
    sel.to_csv(OUT_PRS, index=False, encoding="utf-8")

    c = commits[commits["pr_id"].isin(sel["id"])]
    c = c.merge(sel[["id", "clone_url"]], left_on="pr_id", right_on="id", how="left").drop(columns="id")
    c.to_csv(OUT_COMMITS, index=False, encoding="utf-8")

    log("\n--- selected for RefactoringMiner ---")
    log("PRs:", len(sel), "| repos:", sel["full_name"].nunique(), "| commits:", len(c))
    log("\nby agent / outcome:")
    log(pd.crosstab(sel["agent"], sel["outcome"]).to_string())
    log("\nby language:")
    log(sel["repo_language"].value_counts().to_string())
    log(f"\nSaved {OUT_PRS} and {OUT_COMMITS}")


def main():
    sample = pd.read_csv(SAMPLE)
    commits = pd.read_csv(COMMITS)
    run(sample, commits)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(out.getvalue())
    print(f"\nDone. Report saved to {REPORT}")


if __name__ == "__main__":
    main()
