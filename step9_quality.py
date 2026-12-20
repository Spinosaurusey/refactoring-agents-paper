"""
Step 9 (RQ3 - effect on code quality): how do the code metrics of the files changed by
an agent PR differ before and after the PR?

For every PR of the RefactoringMiner sample (step4_rm_prs.csv) it uses the local
repositories created by step 5 (work/repos/...; NO internet needed):
  head = refs/pr/<number>   (the PR's last commit)
  base = first parent of the PR's earliest commit (approximation of the code before the PR)
and measures, with the tool "lizard", the MODIFIED source files (Python, TypeScript,
JavaScript, Java; test files, generated and vendored files are skipped):
  - lines of code (NLOC), number of functions
  - mean cyclomatic complexity (CCN) per function
  - mean function length (NLOC per function)
  - number of high-complexity functions (CCN > 10)
and writes the change (after - before) per PR.

Install once:   pip install lizard
Run:            python step9_quality.py
Output:         step9_report.txt (send it to Claude), results/rq3_quality_by_pr.csv

These metrics are rough proxies of code quality (not readability or correctness).
"""
import io
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPOS = os.path.join("work", "repos")
RM_PRS = "step4_rm_prs.csv"
RM_COMMITS = "step4_rm_commits.csv"
REFS_CSV = "step5_refactorings.csv"
OUT_DIR = "results"
OUT_CSV = os.path.join(OUT_DIR, "rq3_quality_by_pr.csv")
REPORT = "step9_report.txt"

EXTS = (".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".java")
SKIP_PARTS = ("node_modules/", "/dist/", "/build/", "/vendor/", ".min.", ".d.ts", "/generated/",
              "__pycache__", "package-lock", "/migrations/")
TEST_RE = re.compile(r"(^|/)(tests?|__tests__|specs?)/|\.(test|spec)\.[a-z]+$|(^|/)test_[^/]*\.py$|"
                     r"_test\.py$|Tests?\.java$", re.I)
MAX_FILES = 150
MAX_BYTES = 400_000
HIGH_CCN = 10

buf = io.StringIO()


def log(*a):
    print(*a)
    print(*a, file=buf)


# ------------------------------------------------------------------ git
def git(repo, *args, timeout=120, raw=False):
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        return None
    return r.stdout if raw else r.stdout.decode("utf-8", errors="replace")


def has_commit(repo, rev):
    return git(repo, "cat-file", "-e", f"{rev}^{{commit}}") is not None


def find_base_head(repo, number, shas):
    head = git(repo, "rev-parse", "--verify", "-q", f"refs/pr/{int(number)}^{{commit}}")
    if not head:
        return None, None, "head_missing"
    head = head.strip()
    avail = [s for s in shas if has_commit(repo, s)]
    if not avail:
        return None, head, "commits_missing"
    sset = set(avail)
    roots = []
    for s in avail:
        parts = (git(repo, "rev-list", "--parents", "-n", "1", s) or "").split()
        parents = parts[1:]
        if not parents:
            continue
        if parents[0] not in sset:
            t = git(repo, "show", "-s", "--format=%ct", s)
            roots.append((int(t.strip()) if t and t.strip().isdigit() else 0, parents[0]))
    if not roots:
        return None, head, "no_base"
    base = sorted(roots)[0][1]
    if not has_commit(repo, base):
        return None, head, "base_missing"
    return base, head, "ok"


def changed_pairs(repo, base, head):
    out = git(repo, "diff", "--name-status", "-M", base, head, timeout=180)
    if out is None:
        return None
    pairs = []
    for line in out.splitlines():
        p = line.split("\t")
        if p[0] == "M" and len(p) >= 2:
            pairs.append((p[1], p[1]))
        elif p[0].startswith("R") and len(p) >= 3 and p[0] != "R100":
            pairs.append((p[1], p[2]))
    return pairs


def usable(path):
    low = path.lower()
    if not low.endswith(EXTS):
        return False
    if any(x in "/" + low for x in SKIP_PARTS):
        return False
    return not TEST_RE.search(path)


def blob(repo, rev, path):
    data = git(repo, "show", f"{rev}:{path}", raw=True, timeout=60)
    if data is None or len(data) > MAX_BYTES:
        return None
    return data.decode("utf-8", errors="replace")


# ------------------------------------------------------------- metrics
def measure(filename, code):
    """returns (nloc, [(ccn, nloc_of_function), ...]) or None"""
    import lizard
    try:
        info = lizard.analyze_file.analyze_source_code(filename, code)
        return info.nloc, [(f.cyclomatic_complexity, f.nloc) for f in info.function_list]
    except Exception:
        return None


def lizard_selftest():
    try:
        import lizard  # noqa: F401
    except ImportError:
        sys.exit("The package 'lizard' is missing. Install it with:  pip install lizard")
    r = measure("t.py", "def f(x):\n    if x:\n        return 1\n    return 2\n")
    if not r or len(r[1]) != 1 or r[1][0][0] != 2:
        sys.exit(f"lizard self-test failed (got {r}). Send this message to Claude.")
    print("lizard self-test passed.")


def pr_metrics(repo, base, head):
    pairs = changed_pairs(repo, base, head)
    if pairs is None:
        return None, "diff_failed"
    pairs = [p for p in pairs if usable(p[1])]
    if not pairs:
        return None, "no_source_files"
    pairs = pairs[:MAX_FILES]
    nb = na = 0
    fb, fa = [], []
    used = 0
    for old, new in pairs:
        cb, ca = blob(repo, base, old), blob(repo, head, new)
        if cb is None or ca is None:
            continue
        mb, ma = measure(old, cb), measure(new, ca)
        if mb is None or ma is None:
            continue
        used += 1
        nb += mb[0]
        na += ma[0]
        fb += mb[1]
        fa += ma[1]
    if used == 0:
        return None, "unreadable"

    def mean(xs, k):
        return float(np.mean([x[k] for x in xs])) if xs else np.nan
    row = {"files_measured": used, "nloc_before": nb, "nloc_after": na, "d_nloc": na - nb,
           "functions_before": len(fb), "functions_after": len(fa), "d_functions": len(fa) - len(fb),
           "mean_ccn_before": mean(fb, 0), "mean_ccn_after": mean(fa, 0),
           "mean_fn_nloc_before": mean(fb, 1), "mean_fn_nloc_after": mean(fa, 1),
           "high_ccn_before": sum(1 for x in fb if x[0] > HIGH_CCN),
           "high_ccn_after": sum(1 for x in fa if x[0] > HIGH_CCN)}
    row["d_mean_ccn"] = row["mean_ccn_after"] - row["mean_ccn_before"]
    row["d_mean_fn_nloc"] = row["mean_fn_nloc_after"] - row["mean_fn_nloc_before"]
    row["d_high_ccn"] = row["high_ccn_after"] - row["high_ccn_before"]
    return row, "ok"


# ------------------------------------------------------------ statistics
def cliffs_delta(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    d = 2 * u / (len(x) * len(y)) - 1
    a = abs(d)
    mag = "negligible" if a < .147 else "small" if a < .33 else "medium" if a < .474 else "large"
    return d, mag, p


def wilcoxon_p(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 5 or np.all(x == 0):
        return np.nan
    try:
        return stats.wilcoxon(x).pvalue
    except Exception:
        return np.nan


def summarize(df):
    ok = df[df["status"] == "ok"].copy()
    log(f"PRs in the sample: {len(df)} | measured: {len(ok)}")
    log("\nstatus counts:")
    log(df["status"].value_counts().to_string())
    if ok.empty:
        return
    log("\nChange per PR (after - before) in the modified files; median [Q1, Q3]; Wilcoxon p vs 0:")
    rows = []
    for col, nm in [("d_nloc", "lines of code (NLOC)"), ("d_functions", "number of functions"),
                    ("d_mean_ccn", "mean cyclomatic complexity per function"),
                    ("d_mean_fn_nloc", "mean function length (NLOC)"),
                    ("d_high_ccn", "functions with CCN > 10")]:
        x = ok[col].dropna()
        rows.append({"metric": nm, "n": len(x), "median": round(float(x.median()), 3),
                     "q1": round(float(x.quantile(.25)), 3), "q3": round(float(x.quantile(.75)), 3),
                     "pct_decreased": round(100 * (x < 0).mean(), 1),
                     "pct_increased": round(100 * (x > 0).mean(), 1),
                     "wilcoxon_p": round(float(wilcoxon_p(x)), 4) if not np.isnan(wilcoxon_p(x)) else np.nan})
    log(pd.DataFrame(rows).to_string(index=False))

    log("\nBy agent (median change in mean CCN and in mean function length):")
    g = ok.groupby("agent").agg(n=("id", "size"), median_d_mean_ccn=("d_mean_ccn", "median"),
                                median_d_fn_nloc=("d_mean_fn_nloc", "median"),
                                median_d_nloc=("d_nloc", "median"),
                                pct_ccn_decreased=("d_mean_ccn", lambda s: round(100 * (s < 0).mean(), 1)))
    log(g.round(3).to_string())

    if "n_refs" in ok.columns:
        log("\nPRs with detected refactoring vs. without (Mann-Whitney, Cliff's delta):")
        a, b = ok[ok["n_refs"] > 0], ok[ok["n_refs"] == 0]
        log(f"  with refactoring: {len(a)} PRs | without: {len(b)} PRs")
        rows = []
        for col, nm in [("d_mean_ccn", "change in mean CCN"), ("d_mean_fn_nloc", "change in mean function length"),
                        ("d_nloc", "change in NLOC")]:
            x, y = a[col].dropna(), b[col].dropna()
            if len(x) >= 3 and len(y) >= 3:
                d, mag, p = cliffs_delta(x, y)
                rows.append({"metric": nm, "median_with": round(float(x.median()), 3),
                             "median_without": round(float(y.median()), 3),
                             "p_value": round(p, 4), "cliffs_delta": round(d, 3), "magnitude": mag})
        if rows:
            log(pd.DataFrame(rows).to_string(index=False))


def main():
    lizard_selftest()
    os.makedirs(OUT_DIR, exist_ok=True)
    prs = pd.read_csv(RM_PRS)
    commits = pd.read_csv(RM_COMMITS).drop_duplicates(["pr_id", "sha"])
    by_pr = commits.groupby("pr_id")["sha"].apply(list).to_dict()
    rows = []
    for i, r in enumerate(prs.itertuples(), 1):
        repo = os.path.join(REPOS, r.full_name.replace("/", "__"))
        base_row = {"id": r.id, "agent": r.agent, "repo": r.full_name, "outcome": r.outcome,
                    "repo_language": r.repo_language}
        if not os.path.isdir(os.path.join(repo, ".git")):
            rows.append({**base_row, "status": "repo_missing"})
            continue
        base, head, why = find_base_head(repo, r.number, by_pr.get(r.id, []))
        if why != "ok":
            rows.append({**base_row, "status": why})
            continue
        m, why = pr_metrics(repo, base, head)
        rows.append({**base_row, **(m or {}), "status": why})
        if i % 25 == 0:
            print(f"[{i}/{len(prs)}] done", flush=True)
    df = pd.DataFrame(rows)
    if os.path.exists(REFS_CSV):
        n = pd.read_csv(REFS_CSV).groupby("pr_id").size()
        df["n_refs"] = df["id"].map(n).fillna(0).astype(int)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    summarize(df)
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    print(f"\nReport saved to {REPORT} (per-PR table: {OUT_CSV})")


if __name__ == "__main__":
    main()
