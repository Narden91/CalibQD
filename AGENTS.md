# Project Guidelines (`AGENTS.md`)

## 1. Active Scope
- **Active project**: `CalibQD` (`src/calibqd/`), targeting **RLC 2027** (~March 2027) / **NeurIPS 2027** (~May 2027) and a decoupled PyPI release (`calibqd v0.1.0`).
- **Docs location**: Research docs live under `doc/` (`overview.md`, `design.md`, `research_gaps.md`, `prior_work.md`, `design_review.md`).
- **Tracking files**: `AGENT_LEARNING.md` (concrete engineering and research lessons) and `GOAL_PROGRESS.md` (substantive progress toward validation, full benchmarks, and release).

## 2. Engineering & Research Rules
1. Keep runs reproducible: pin seeds, store experiment settings in `configs/*.json`, and save metrics next to the exact config that produced them.
2. Never introduce train/calibration/test data leakage or silently alter dataset splits, thresholds, or metrics.
3. Keep `calibqd.conformal.MondrianEnsembleCalibrator` and `calibqd.qd.UncertaintyCMAMAE` independent of `mujoco` and `minari`.
4. Verify primary citations against live APIs (`export.arxiv.org`, `api.crossref.org`, `api.github.com`) before adding any new `[C#]` entry.
5. Run targeted checks (`uv run pytest tests/test_core.py -q --tb=short -x`) after code edits, leave no `.agents/` or temp files in the repo, and run no git write commands unless asked.
