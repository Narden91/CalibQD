# Project Guidelines (`AGENTS.md`)

## 1. Active Scope
- **Active project**: `CalibQD` (`src/calibqd/`), targeting **Springer *Machine Learning*** (with RLC / NeurIPS double-blind option) and a decoupled PyPI release (`calibqd v0.1.0`).
- **Docs**: `doc/overview.md` (plain walkthrough and module map) and `doc/design.md` (locked design and held-out results).
- **Tracking files**: `AGENT_LEARNING.md` (engineering and research lessons) and `GOAL_PROGRESS.md` (milestone log).

## 2. Engineering & Research Rules
1. Keep runs reproducible: pin seeds, store settings in `configs/*.json`, and save metrics alongside the exact config hash that produced them.
2. Never introduce train/calibration/test data leakage or silently alter dataset splits, thresholds, or metrics.
3. Keep `calibqd.conformal.MondrianEnsembleCalibrator` and `calibqd.qd.UncertaintyCMAMAE` independent of `mujoco` and `minari`.
4. Verify primary citations against live APIs (`export.arxiv.org`, `api.crossref.org`, `api.github.com`) before adding any BibTeX entry.
5. Run targeted checks (`pytest tests/test_core.py -q --tb=short -x` and `ruff check`) after code edits, leave no `.agents/` or temp files in the repo, and run no git write commands unless asked.
