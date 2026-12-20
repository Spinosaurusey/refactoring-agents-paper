# Refactoring by AI coding agents in GitHub pull requests: replication package

Code, logs and result tables for the paper *Refactoring by AI Coding Agents: A Mining Study of Pull Requests*
(Jamshid Afshani, Alireza Sadeghi Shalamzari; Institute for Higher Education, ACECR, Khouzestan).

## What is (and is not) here
- `step*.py`: the scripts, in the order they were run. `step*_report.txt`: the console reports of each run.
- `step2_sample.csv`, `step4_rm_*.csv`, `step5_refactorings.csv`, `step5_log.csv`, `step6_human_prs.csv`
  (user names removed), `step7_agent_pr_details.csv`: the sampled PRs and the extracted data.
- `results/`: the tables used in the paper. `step8_report.txt` / `step9_report.txt`: all reported statistics.
- `step1_candidates.csv` (85,375 rows) is not included because of its size; `step1_overview.py` recreates it.
- **Not included:** the AIDev dataset itself (download it from its authors, see below), the cloned
  repositories and RefactoringMiner outputs (`work/`), and any access token.

## Data source
AIDev dataset (Hugging Face: `hao-li/AIDev`), downloaded on 2026-12-01. Tables used: `pull_request`,
`repository`, `pr_commits`. Human PRs were collected with the GitHub REST API (PyGithub).

## Software (versions used)
Python 3.14.7, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, lizard 1.26.1, PyGithub 2.10.0,
RefactoringMiner 3.1.6 (Temurin JDK 25.0.5.1), git 2.56.1.windows.2.

## How to reproduce
```
pip install huggingface_hub pandas pyarrow scipy lizard PyGithub
python step0_inspect_aidev.py        # schema of the dataset
python step1_overview.py             # overview + keyword candidates
python step2_sample.py               # filters + reproducible sample (seed 42)
python step3_commits.py              # commit SHAs of the sampled PRs
python step4_select_for_rm.py        # subsample for RefactoringMiner (seed 42)
python step5_run_rm.py --workers 3   # needs RefactoringMiner in tools/RefactoringMiner-3.1.6 (edit RM_HOME)
python step6_human_baseline.py       # needs the environment variable GITHUB_TOKEN (read-only, public repos)
python step7_agent_pr_details.py     # needs GITHUB_TOKEN
python step8_analysis.py             # RQ1, RQ2, RQ4
python step9_quality.py              # RQ3
```
The GitHub token is read only from the environment variable `GITHUB_TOKEN` and is never stored in the code.
Results can differ slightly from the paper if the dataset or GitHub changed after the download date.

## AI assistance
The analysis scripts and a first draft of the text were produced with the help of Claude (Anthropic,
Claude Sonnet 5.5, December 2026). All code was run and checked by the authors; the text was rewritten by the authors.

## License
Code: MIT (see LICENSE, add the file on GitHub: "Add file, Create new file, LICENSE, choose MIT").
Please respect the licenses of AIDev and of the analysed repositories.
