"""
Step 8: statistical analysis for RQ1-RQ3 (uses only numpy, pandas and scipy).

Input files (all in the same folder, produced by steps 1-7):
  step1_candidates.csv, step2_sample.csv, step4_rm_prs.csv, step4_rm_commits.csv,
  step5_log.csv, step5_refactorings.csv, step6_human_prs.csv, step7_agent_pr_details.csv

Install once:   pip install scipy
Run:            python step8_analysis.py
Output:         step8_report.txt (send it to Claude) and CSV tables in the folder results/

RQ1: which refactorings do agents perform (PR level, per agent / language)
RQ2: acceptance (merge) rate of agent PRs, and agents vs. humans
RQ3: factors associated with acceptance (logistic regression, standard errors
     clustered by repository)
All numbers in the paper must come from this report, not from anywhere else.
"""
import io
import os
import platform
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import scipy
from scipy import stats

warnings.filterwarnings("ignore")

OUT_DIR = "results"
REPORT = "step8_report.txt"
LANGS = ["Python", "TypeScript", "JavaScript", "Java"]
MAIN_AGENTS_RM = ["Claude_Code", "Copilot", "OpenAI_Codex"]

buf = io.StringIO()


def log(*a):
    print(*a)
    print(*a, file=buf)


# ----------------------------------------------------------------- helpers
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def rate_table(df, group_col, merged_col="merged"):
    rows = []
    for g, d in df.groupby(group_col):
        k, n = int(d[merged_col].sum()), len(d)
        lo, hi = wilson(k, n)
        rows.append({group_col: g, "n_closed": n, "merged": k, "merge_rate": round(k / n, 3),
                     "ci95_low": round(lo, 3), "ci95_high": round(hi, 3)})
    return pd.DataFrame(rows)


def odds_ratio(a, b, c, d):
    """a,b = group1 merged/unmerged ; c,d = group2 merged/unmerged (0.5 added if a zero)"""
    if min(a, b, c, d) == 0:
        a, b, c, d = a + .5, b + .5, c + .5, d + .5
    return (a * d) / (b * c)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cliffs_delta(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    d = 2 * u / (len(x) * len(y)) - 1
    a = abs(d)
    mag = "negligible" if a < .147 else "small" if a < .33 else "medium" if a < .474 else "large"
    return d, mag, p


def mantel_haenszel(strata):
    """strata: list of (a,b,c,d). Returns OR_MH, chi2 (continuity corrected), p, n_strata used."""
    num = den = 0.0
    sum_dev = sum_var = 0.0
    used = 0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n < 2:
            continue
        used += 1
        num += a * d / n
        den += b * c / n
        e = (a + b) * (a + c) / n
        v = (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
        sum_dev += a - e
        sum_var += v
    if den == 0 or sum_var == 0:
        return np.nan, np.nan, np.nan, used
    chi2 = (abs(sum_dev) - 0.5) ** 2 / sum_var
    return num / den, chi2, stats.chi2.sf(chi2, 1), used


def design(df, numeric, cats):
    cols = {}
    for c in numeric:
        cols[c] = df[c].astype(float).values
    for c, ref in cats.items():
        for lev in sorted(df[c].dropna().unique()):
            if lev != ref:
                cols[f"{c}={lev}"] = (df[c] == lev).astype(float).values
    names = [n for n, v in cols.items() if np.std(v) > 0]
    dropped = [n for n in cols if n not in names]
    X = np.column_stack([cols[n] for n in names]) if names else np.zeros((len(df), 0))
    return X, names, dropped


def fit_logit(X, y, clusters=None, iters=100):
    """Logistic regression by IRLS; cluster-robust (sandwich) standard errors."""
    n = len(y)
    X = np.column_stack([np.ones(n), X])
    k = X.shape[1]
    beta = np.zeros(k)
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = np.maximum(p * (1 - p), 1e-9)
        z = eta + (y - p) / w
        xtw = X.T * w
        new = np.linalg.solve(xtw @ X + 1e-8 * np.eye(k), xtw @ z)
        if np.max(np.abs(new - beta)) < 1e-9:
            beta = new
            break
        beta = new
    eta = np.clip(X @ beta, -30, 30)
    p = 1 / (1 + np.exp(-eta))
    w = np.maximum(p * (1 - p), 1e-9)
    bread = np.linalg.inv((X.T * w) @ X + 1e-8 * np.eye(k))
    scores = X * (y - p)[:, None]
    if clusters is not None:
        s = pd.DataFrame(scores).groupby(np.asarray(clusters)).sum().values
        g = s.shape[0]
        meat = s.T @ s
        meat *= (g / max(g - 1, 1)) * ((n - 1) / max(n - k, 1))
    else:
        meat = scores.T @ scores
    cov = bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    return beta, se, k


def logit_table(df, y_col, numeric, cats, cluster_col, title):
    log(f"\n{title}")
    d = df.dropna(subset=[y_col] + numeric + list(cats)).copy()
    y = d[y_col].astype(float).values
    n, ev = len(d), int(y.sum())
    nonev = n - ev
    log(f"  rows: {n} | merged: {ev} | not merged: {nonev} | repositories: {d[cluster_col].nunique()}")
    X, names, dropped = design(d, numeric, cats)
    if dropped:
        log("  dropped (no variation):", dropped)
    if min(ev, nonev) < 10 * max(len(names), 1):
        log(f"  WARNING: only {min(ev, nonev)} events in the smaller class for {len(names)} predictors "
            f"(rule of thumb: 10 per predictor) -> interpret with great caution")
    try:
        beta, se, k = fit_logit(X, y, d[cluster_col].values)
    except np.linalg.LinAlgError:
        log("  model could not be fitted (singular matrix)")
        return None
    zs = beta / np.where(se > 0, se, np.nan)
    pv = 2 * stats.norm.sf(np.abs(zs))
    rows = []
    for i, nm in enumerate(["(intercept)"] + names):
        rows.append({"term": nm, "odds_ratio": round(float(np.exp(beta[i])), 3),
                     "ci95_low": round(float(np.exp(beta[i] - 1.96 * se[i])), 3),
                     "ci95_high": round(float(np.exp(beta[i] + 1.96 * se[i])), 3),
                     "p_value": round(float(pv[i]), 4)})
    t = pd.DataFrame(rows)
    if np.max(np.abs(beta)) > 12:
        log("  WARNING: very large coefficient -> possible (quasi-)separation, results unreliable")
    log(t.to_string(index=False))
    return t


def category(t):
    s = t.lower()
    if "extract" in s:
        return "extract"
    if s.startswith(("move", "pull up", "push down")):
        return "move"
    if s.startswith("rename"):
        return "rename"
    if s.startswith("inline"):
        return "inline"
    if s.startswith("change") or "parameter" in s:
        return "signature_or_type"
    return "other"


def lang_group(x):
    return x if x in LANGS else "Other"


def read(path, **kw):
    if not os.path.exists(path):
        sys.exit(f"Missing file: {path}")
    return pd.read_csv(path, **kw)


# ------------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log("=" * 70)
    log("Run date:", datetime.now().strftime("%Y-%m-%d %H:%M"))
    log("Python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__,
        "| scipy", scipy.__version__)

    cands = read("step1_candidates.csv")
    s2 = read("step2_sample.csv")
    rm_prs = read("step4_rm_prs.csv")
    rm_commits = read("step4_rm_commits.csv").drop_duplicates(["pr_id", "sha"])
    refs = read("step5_refactorings.csv")
    human = read("step6_human_prs.csv").drop_duplicates(["repo", "number"], keep="last")
    agent = read("step7_agent_pr_details.csv").drop_duplicates(["repo", "number"], keep="last")
    for nm, d in [("step1_candidates", cands), ("step2_sample", s2), ("step4_rm_prs", rm_prs),
                  ("step4_rm_commits", rm_commits), ("step5_refactorings", refs),
                  ("step6_human_prs (deduplicated)", human), ("step7_agent_pr_details (deduplicated)", agent)]:
        log(f"  {nm}: {len(d)} rows")

    repo_info = s2.drop_duplicates("full_name")[["full_name", "repo_language", "stars"]]

    # ================================================================ RQ1
    log("\n" + "=" * 70 + "\nRQ1 - which refactorings do agents perform?\n" + "=" * 70)
    if os.path.exists("step5_log.csv"):
        lg = read("step5_log.csv").drop_duplicates(["pr_id", "sha"], keep="last")
        okset = set(zip(lg[lg["status"].isin(["ok", "ok_cached"])]["pr_id"],
                        lg[lg["status"].isin(["ok", "ok_cached"])]["sha"]))
    else:
        okset = {(p, s) for p, s in zip(rm_commits["pr_id"], rm_commits["sha"])
                 if os.path.exists(os.path.join("work", "rm_json", f"{p}_{s}.json"))}
        log("(step5_log.csv missing: completeness taken from the JSON files)")
    rm_commits["ok"] = [(p, s) in okset for p, s in zip(rm_commits["pr_id"], rm_commits["sha"])]
    complete = rm_commits.groupby("pr_id")["ok"].all()
    complete_ids = set(complete[complete].index)

    p = rm_prs.copy()
    p["lang_group"] = p["repo_language"].map(lang_group)
    p["complete"] = p["id"].isin(complete_ids)
    refs = refs[refs["pr_id"].isin(p["id"])].copy()
    refs["category"] = refs["type"].map(category)
    n_refs = refs.groupby("pr_id").size()
    p["n_refs"] = p["id"].map(n_refs).fillna(0).astype(int)
    log(f"PRs in the detection sample: {len(p)} | all commits analysed successfully: "
        f"{int(p['complete'].sum())} ({100 * p['complete'].mean():.1f}%)")
    pc = p[p["complete"]].copy()

    rows = []
    for g, d in pc.groupby("agent"):
        rows.append({"agent": g, "prs_analysed": len(d),
                     "prs_with_refactoring": int((d["n_refs"] > 0).sum()),
                     "pct_with_refactoring": round(100 * (d["n_refs"] > 0).mean(), 1),
                     "median_refactorings_per_pr": float(d["n_refs"].median()),
                     "mean_refactorings_per_pr": round(d["n_refs"].mean(), 1),
                     "max_refactorings_in_one_pr": int(d["n_refs"].max())})
    t1 = pd.DataFrame(rows)
    log("\nPR-level summary per agent:")
    log(t1.to_string(index=False))
    t1.to_csv(f"{OUT_DIR}/rq1_pr_level_by_agent.csv", index=False)

    rows = []
    for g, d in pc.groupby("lang_group"):
        rows.append({"language": g, "prs_analysed": len(d),
                     "pct_with_refactoring": round(100 * (d["n_refs"] > 0).mean(), 1),
                     "total_refactorings": int(d["n_refs"].sum()),
                     "median_per_pr": float(d["n_refs"].median())})
    log("\nBy repository language:")
    log(pd.DataFrame(rows).to_string(index=False))

    top = pc.sort_values("n_refs", ascending=False).head(5)
    tot = pc["n_refs"].sum()
    log(f"\nConcentration: the 5 PRs with most refactorings hold "
        f"{100 * top['n_refs'].sum() / max(tot, 1):.1f}% of all {int(tot)} detected refactorings.")
    log(top[["id", "agent", "lang_group", "n_refs"]].to_string(index=False))

    r = refs[refs["pr_id"].isin(complete_ids)]
    pr_type = r.drop_duplicates(["pr_id", "type"])
    npr = len(pc)
    tt = pr_type.groupby("type")["pr_id"].nunique().sort_values(ascending=False)
    t_over = pd.DataFrame({"type": tt.index, "prs_containing": tt.values,
                           "pct_of_analysed_prs": (100 * tt.values / npr).round(1),
                           "total_occurrences": [int((r["type"] == x).sum()) for x in tt.index]})
    log("\nTop 15 refactoring types by number of PRs containing them (PR level):")
    log(t_over.head(15).to_string(index=False))
    t_over.to_csv(f"{OUT_DIR}/rq1_types_overall.csv", index=False)

    ag_n = pc.groupby("agent").size()
    m = pr_type.merge(pc[["id", "agent"]], left_on="pr_id", right_on="id")
    mat = m.groupby(["type", "agent"])["pr_id"].nunique().unstack(fill_value=0)
    pct = (mat / ag_n.reindex(mat.columns) * 100).round(1)
    pct = pct.loc[tt.index[:10]]
    log("\nTop 10 types: % of each agent's analysed PRs that contain the type:")
    log(pct.to_string())
    pct.to_csv(f"{OUT_DIR}/rq1_top10_types_by_agent_pct.csv")

    cat_pr = r.drop_duplicates(["pr_id", "category"]).groupby("category")["pr_id"].nunique()
    log("\nBroad categories (PRs containing at least one):")
    log((cat_pr / npr * 100).round(1).sort_values(ascending=False).to_string())

    # ================================================================ RQ2
    log("\n" + "=" * 70 + "\nRQ2 - acceptance rate: agents, and agents vs. humans\n" + "=" * 70)
    c = cands.copy()
    c = c[c["title"].fillna("").str.lower().str.contains("refactor") &
          c["outcome"].isin(["merged", "closed_unmerged"])]
    c["merged"] = (c["outcome"] == "merged").astype(int)
    log(f"(a) All closed agent PRs with 'refactor' in the title: {len(c)} PRs, "
        f"{c['full_name'].nunique()} repositories")
    t2a = rate_table(c, "agent")
    allk, alln = int(c["merged"].sum()), len(c)
    lo, hi = wilson(allk, alln)
    log(t2a.to_string(index=False))
    log(f"  all agents together: {allk}/{alln} = {allk / alln:.3f} (95% CI {lo:.3f}-{hi:.3f})")
    t2a.to_csv(f"{OUT_DIR}/rq2_merge_rate_all_closed_agent_prs.csv", index=False)

    a = agent[agent["status"] == "ok"].merge(s2[["id", "repo_language", "stars"]], on="id", how="left")
    a["group"] = a["agent"]
    a["merged"] = a["merged_github"].astype(int)
    h = human[~human["flag_ai_signature"].astype(bool)].copy()
    h = h.merge(repo_info, left_on="repo", right_on="full_name", how="left")
    h["group"] = "Human"
    h["agent"] = "Human"
    h["merged"] = h["merged"].astype(int)
    cols = ["repo", "number", "group", "agent", "merged", "additions", "deletions", "changed_files",
            "commits", "comments", "review_comments", "repo_language", "stars"]
    allp = pd.concat([a[cols], h[cols]], ignore_index=True)
    allp["is_agent"] = (allp["group"] != "Human").astype(int)
    allp["size"] = allp["additions"].fillna(0) + allp["deletions"].fillna(0)
    allp["log_size"] = np.log1p(allp["size"])
    allp["log_files"] = np.log1p(allp["changed_files"].fillna(0))
    allp["log_commits"] = np.log1p(allp["commits"].fillna(0))
    allp["log_stars"] = np.log1p(allp["stars"].fillna(0))
    allp["lang_group"] = allp["repo_language"].map(lang_group)
    log(f"\n(b) Comparison set (same repositories): agent PRs {int(allp['is_agent'].sum())}, "
        f"human PRs (not flagged as AI) {int((1 - allp['is_agent']).sum())}")
    t2b = rate_table(allp, "group")
    log(t2b.to_string(index=False))
    t2b.to_csv(f"{OUT_DIR}/rq2_merge_rate_comparison_set.csv", index=False)

    ag, hu = allp[allp["is_agent"] == 1], allp[allp["is_agent"] == 0]
    A, B = int(ag["merged"].sum()), int(len(ag) - ag["merged"].sum())
    C, D = int(hu["merged"].sum()), int(len(hu) - hu["merged"].sum())
    orr = odds_ratio(A, B, C, D)
    pf = stats.fisher_exact([[A, B], [C, D]])[1]
    log(f"\nAll agents vs humans (unadjusted): OR = {orr:.2f} (agent vs human), Fisher p = {pf:.4f}")

    rows = []
    for g in sorted(ag["group"].unique()):
        d = ag[ag["group"] == g]
        a1, b1 = int(d["merged"].sum()), int(len(d) - d["merged"].sum())
        rows.append({"agent": g, "n": len(d), "odds_ratio_vs_human": round(odds_ratio(a1, b1, C, D), 2),
                     "fisher_p": stats.fisher_exact([[a1, b1], [C, D]])[1]})
    t2c = pd.DataFrame(rows)
    t2c["p_holm"] = holm(t2c["fisher_p"].values)
    t2c["fisher_p"] = t2c["fisher_p"].round(4)
    t2c["p_holm"] = t2c["p_holm"].round(4)
    log("\nEach agent vs humans (Holm-adjusted p-values):")
    log(t2c.to_string(index=False))
    t2c.to_csv(f"{OUT_DIR}/rq2_each_agent_vs_human.csv", index=False)

    strata = []
    for repo, d in allp.groupby("repo"):
        x, y = d[d["is_agent"] == 1], d[d["is_agent"] == 0]
        if len(x) and len(y):
            strata.append((int(x["merged"].sum()), int(len(x) - x["merged"].sum()),
                           int(y["merged"].sum()), int(len(y) - y["merged"].sum())))
    orm, chi, pm, used = mantel_haenszel(strata)
    log(f"\nRepository-matched (Mantel-Haenszel): {used} repositories contain both agent and human PRs; "
        f"OR_MH = {orm:.2f}, chi2 = {chi:.2f}, p = {pm:.4f}")

    log("\n(c) PR characteristics, agents vs humans (median, Mann-Whitney p, Cliff's delta):")
    rows = []
    for col, nm in [("size", "lines changed (additions+deletions)"), ("changed_files", "files changed"),
                    ("commits", "commits")]:
        x, y = ag[col].dropna(), hu[col].dropna()
        d, mag, pp = cliffs_delta(x, y)
        rows.append({"variable": nm, "median_agent": float(x.median()), "median_human": float(y.median()),
                     "p_value": round(pp, 4), "cliffs_delta": round(d, 3), "magnitude": mag})
    t2d = pd.DataFrame(rows)
    log(t2d.to_string(index=False))
    t2d.to_csv(f"{OUT_DIR}/rq2_pr_characteristics.csv", index=False)

    # ================================================================ RQ3
    log("\n" + "=" * 70 + "\nRQ3 - factors associated with acceptance (logistic regression,\n"
        "      standard errors clustered by repository; odds ratios > 1 = more often merged)\n" + "=" * 70)
    log("Note: associations, not causal effects. Review comments are not used as predictors")
    log("because they happen after submission and may be a consequence of the outcome.")
    num = ["log_size", "log_files", "log_commits", "log_stars"]
    t3a = logit_table(allp, "merged", ["is_agent"] + num, {"lang_group": "Python"}, "repo",
                      "Model 1: agent PRs vs human PRs")
    t3b = logit_table(ag.copy(), "merged", num, {"agent": "OpenAI_Codex", "lang_group": "Python"}, "repo",
                      "Model 2: agent PRs only, agent as predictor (reference = OpenAI_Codex)")
    for nm, t in [("rq3_model1_agent_vs_human", t3a), ("rq3_model2_agent_only", t3b)]:
        if t is not None:
            t.to_csv(f"{OUT_DIR}/{nm}.csv", index=False)

    d3 = pc.merge(agent[agent["status"] == "ok"][["id", "additions", "deletions", "changed_files",
                                                   "commits", "merged_github"]], on="id", how="inner")
    d3["merged"] = d3["merged_github"].astype(int)
    d3["log_size"] = np.log1p(d3["additions"].fillna(0) + d3["deletions"].fillna(0))
    d3["log_files"] = np.log1p(d3["changed_files"].fillna(0))
    d3["agent_group"] = d3["agent"].where(d3["agent"].isin(MAIN_AGENTS_RM), "Other_agents")
    d3["lang_group"] = d3["repo_language"].map(lang_group)
    d3["repo"] = d3["full_name"]
    pcat = r.drop_duplicates(["pr_id", "category"])
    for cat in ["extract", "move", "rename", "signature_or_type"]:
        ids = set(pcat[pcat["category"] == cat]["pr_id"])
        d3[f"has_{cat}"] = d3["id"].isin(ids).astype(int)
    d3["log_n_refs"] = np.log1p(d3["n_refs"])
    t3c = logit_table(d3, "merged", ["log_size", "log_files", "log_n_refs", "has_extract", "has_move",
                                     "has_rename", "has_signature_or_type"],
                      {"agent_group": "OpenAI_Codex"}, "repo",
                      "Model 3: PRs analysed with RefactoringMiner, refactoring categories as predictors")
    if t3c is not None:
        t3c.to_csv(f"{OUT_DIR}/rq3_model3_refactoring_categories.csv", index=False)

    log("\nDone.")
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    print(f"\nReport saved to {REPORT} (tables in the folder {OUT_DIR}/)")


if __name__ == "__main__":
    main()
