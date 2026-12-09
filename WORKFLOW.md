# Development workflow

## Solo project, honest statement

This repository was built by **one person, Praveen Saxena, working solo**.
There is no team, no collaborator, and no external code reviewer. The
branches and pull requests below were used as a **self-review mechanism**:
each piece of work was developed on its own branch, opened as a pull
request, checked (tests run, diff re-read), and then merged — the same
mechanics as collaborative Git development, without claiming any
collaboration that did not happen.

## Branches and pull requests (all merged into `main`)

| PR | Branch | What it added |
|---|---|---|
| #1 | `feat/data-pipeline` | pandas data pipeline: load, clean, feature engineering, stratified split + 4 pytest tests |
| #2 | `feat/pytorch-model` | PyTorch MLP + training loop, sklearn baseline, end-to-end `main.py` + 5 pytest tests |
| #3 | `feat/eval-report` | Full README with real metrics, `EXPERIMENTS.md`, GenAI demo, `results/metrics.json` |

Each PR was merged with a merge commit (`gh pr merge --merge`) after the
test suite passed on that branch's code.

## How to reproduce the workflow

```bash
git checkout -b feat/<short-name>   # one branch per piece of work
# ... make the change, add tests ...
python -m pytest tests/ -q          # tests must pass before opening the PR
git push -u origin feat/<short-name>
gh pr create --title "feat: ..." --body "..."
gh pr merge <number> --merge --delete-branch
git checkout main && git pull
```

## Conventions

- `main` is always green: nothing merges without passing tests.
- Commits are scoped to one change; PR descriptions state what was added
  and the test evidence.
- No force-pushes to `main`; no direct commits to `main` after the
  initial skeleton commit.
