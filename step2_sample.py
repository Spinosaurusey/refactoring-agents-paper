"""
Step 2:
  (a) Check whether the big table all_pull_request contains human PRs
      (reads ONLY the 'agent' column, not the whole 6.7 GB file).
  (b) Tighten the candidate list: keep PRs with 'refactor' in the TITLE.
  (c) Show how concentrated the PRs are in a few repositories.
  (d) Build a reproducible stratified sample for the RefactoringMiner step.

Needs step1_candidates.csv (made by step1_overview.py) in the same folder.

Run:
    python step2_sample.py
Send step2_report.txt to Claude. Keep step2_sample.csv.
"""
import io

import pandas as pd

REPO = "hao-li/AIDev"
IN_CSV = "step1_candidates.csv"
OUT_CSV = "step2_sample.csv"
REPORT = "step2_report.txt"

LANGS = ["Python", "TypeScript", "JavaScript", "Java"]   # supported by RefactoringMiner
CAP_PER_REPO = 5          # max PRs taken from one repository
N_PER_AGENT = 500         # max PRs per agent in the sample
SEED = 42                 # fixed seed -> reproducible sample

out = io.StringIO()


def log(*args):
    print(*args)
    print(*args, file=out)


def agent_values_in_big_table():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    path = f"datasets/{REPO}/all_pull_request.parquet"
    with fs.open(path, "rb") as fh:
        t = pq.read_table(fh, columns=["agent"])
    return t.to_pandas()["agent"].value_counts(dropna=False)


def run(cand):
    cand = cand.copy()
    cand["title_refactor"] = cand["title"].fillna("").str.lower().str.contains("refactor")
    log("candidate rows read:", len(cand))
    log("with 'refactor' in title:", int(cand["title_refactor"].sum()))

    t = cand[cand["title_refactor"]]
    log("\n--- title-based refactor PRs by agent / outcome ---")
    tab = pd.crosstab(t["agent"], t["outcome"])
    for c in ["merged", "closed_unmerged", "open"]:
        if c not in tab.columns:
            tab[c] = 0
    log(tab.to_string())

    closed = t[t["outcome"].isin(["merged", "closed_unmerged"])]
    log("\nclosed title-refactor PRs:", len(closed),
        "| distinct repos:", closed["full_name"].nunique())

    log("\n--- repository concentration (closed title-refactor PRs) ---")
    per_repo = closed["full_name"].value_counts()
    log("top 10 repos by number of PRs:")
    log(per_repo.head(10).to_string())
    if len(closed):
        log(f"share of PRs in the top 10 repos: {per_repo.head(10).sum() / len(closed):.3f}")
        log(f"share of PRs in the top 1% of repos: "
            f"{per_repo.head(max(1, int(len(per_repo) * 0.01))).sum() / len(closed):.3f}")

    log("\n--- by repo language (closed title-refactor PRs, top 12) ---")
    log(closed["repo_language"].value_counts(dropna=False).head(12).to_string())

    pool = closed[closed["repo_language"].isin(LANGS)]
    log(f"\npool in languages {LANGS}: {len(pool)} PRs, {pool['full_name'].nunique()} repos")

    # reproducible sampling: shuffle, cap per repo, then cap per agent
    pool = pool.sample(frac=1, random_state=SEED)
    pool = pool.groupby("full_name").head(CAP_PER_REPO)
    pool = pool.sample(frac=1, random_state=SEED + 1)
    sample = pool.groupby("agent").head(N_PER_AGENT)

    log(f"\n--- sample (cap {CAP_PER_REPO}/repo, {N_PER_AGENT}/agent, seed {SEED}) ---")
    log("size:", len(sample), "| repos:", sample["full_name"].nunique())
    s_tab = pd.crosstab(sample["agent"], sample["outcome"])
    log(s_tab.to_string())
    log("\nsample by language:")
    log(sample["repo_language"].value_counts().to_string())

    sample.to_csv(OUT_CSV, index=False, encoding="utf-8")
    log(f"\nSaved {OUT_CSV}")


def main():
    log("--- agent values in all_pull_request (is there a human baseline?) ---")
    try:
        log(agent_values_in_big_table().to_string())
    except Exception as e:
        log("could not read the agent column remotely:", repr(e))

    cand = pd.read_csv(IN_CSV)
    run(cand)

    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(out.getvalue())
    print(f"\nDone. Report saved to {REPORT}")


if __name__ == "__main__":
    main()
