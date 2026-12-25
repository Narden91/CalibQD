# CalibQD Manuscript (`manuscript/`)

Target Q1 journal: **Springer Nature** (*Machine Learning*).

## Directory Layout

- `main.tex`: Single-file LaTeX manuscript with author metadata filled (`Emanuele Nardone`, UEF, ORCID `0009-0005-8718-5435`). Loads `sn-jnl.cls` automatically if present in `manuscript/`, and falls back to `article` + `natbib` (`plainnat`) otherwise.
- `figures/`: Vector `TikZ` and `pgfplots` figures (`fig_architecture.tex`, `fig_calibration.tex`, `fig_pareto_shifts.tex`) and synced `.dat` plot tables (`plot_*.dat`).
- `references.bib`: Live-verified BibTeX database (`76` entries verified against primary APIs).
- `scripts/sync_results.py`: Reads repository JSON outputs under `outputs/` (`walker2d_validation/`, `benchmarks_v2/`, `ablations/`) and regenerates `generated/*.tex`, `generated/sync_audit_summary.json`, and `figures/plot_*.dat`.
- `generated/`: Auto-generated LaTeX macros, `booktabs` tables, and `sync_audit_summary.json`.

## Build Commands

Refresh macros, tables, plot data, and check integrity from `outputs/`:

```powershell
.venv\Scripts\python.exe manuscript/scripts/sync_results.py
```

Require zero `[PENDING]` cells and zero NaNs before final submission:

```powershell
.venv\Scripts\python.exe manuscript/scripts/sync_results.py --strict
```

Compile PDF with TeX Live (`pdflatex` + `bibtex`):

```powershell
Push-Location manuscript
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
Pop-Location
```

## Switching to the Official Springer Nature Template

Place `sn-jnl.cls` and `sn-basic.bst` from the Springer Nature LaTeX Author Support Kit into `manuscript/` and recompile (`main.tex` detects `sn-jnl.cls` automatically via `\IfFileExists{sn-jnl.cls}`).
