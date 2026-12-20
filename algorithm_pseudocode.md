# Algorithm 1: Data collection and refactoring detection (draft v1)

```
Input : AIDev tables P (pull requests) and R (repositories)
        language set L = {Python, TypeScript, JavaScript, Java}
        caps: c_repo = 5 PRs per repository, c_agent = 500 PRs per agent
        commit bounds [1, 20], subsample size n_big per large agent, seed s
Output: set of detected refactorings D, human baseline set H

 1  C <- { p in P : p is closed  AND  "refactor" in lower(p.title) }
 2  for each p in C do
 3      p.outcome <- merged if p.merged_at is not null else rejected
 4      p.language <- R[p.repo_id].language
 5  end for
 6  Accept <- acceptance rate per agent, computed on all of C           (RQ2, agents)
 7  S <- { p in C : p.language in L }
 8  S <- shuffle(S, seed = s)
 9  S <- first c_repo PRs of each repository in S
10  S <- first c_agent PRs of each agent in S
11  S' <- { p in S : 1 <= |commits(p)| <= 20 }
12  S' <- random subset of n_big PRs for each large agent, all PRs of the other agents
13  D <- empty set
14  for each repository r in S' do
15      for each PR p of r in S' do
16          fetch refs/pull/{p.number}/head of r with depth |commits(p)| + 2
17          for each commit k in commits(p) do
18              if k is not available locally then mark k as missing; continue
19              D <- D  U  RefactoringMiner(r, k)          // refactoring type per commit
20          end for
21      end for
22  end for
23  H <- human-authored closed PRs with "refactor" in the title,
24       collected with the GitHub API (PyGithub) from the repositories of S'
25       in the same time period, bot accounts and known agent PRs excluded
26  X <- features(S', H)   // agent, refactoring type, size, files, tests, CI, stars
27  return D, H, X
```

Notes for the paper
- Step 6 uses all closed refactoring PRs (not only the sample) so acceptance rates do not depend on the sampling caps.
- Steps 14-22 are resumable: finished commits are skipped on re-run.
- Steps 23-25 (human baseline) are planned and not implemented yet; update this text after that step is done.
