# CalibQD Manuscript (`manuscript/`)

Target journal: **Springer Nature (*Machine Learning*)**.

## Directory Layout

- `main.tex`: Single-file LaTeX manuscript (`sn-jnl.cls` if present, otherwise `article` + `natbib`).
- `figures/`: Vector `TikZ`/`pgfplots` figures (`fig_architecture.tex`, `fig_calibration.tex`, `fig_ablations.tex`, `fig_multiseed.tex`, `fig_pareto_shifts.tex`) and synced `.dat` plot tables.
- `references.bib`: Live-verified BibTeX database (`57` entries verified against primary APIs).
- `scripts/sync_results.py`: Reads verified JSON outputs under `outputs/` (`benchmarks_v3_heldout/`, `m3_ablations/`, `m3_ablations_heldout/`, `ablations/`, `walker2d_validation/`) and regenerates `generated/*.tex`, `generated/sync_audit_summary.json`, and `figures/plot_*.dat`.
- `generated/`: Auto-generated `booktabs` tables and `sync_audit_summary.json`.

## Build Commands

Sync tables, plot data, and verify zero NaNs, pending cells, missing citations, or undefined references:

```powershell
.venv\Scripts\python.exe manuscript/scripts/sync_results.py --strict
```

Compile PDF with TeX Live (`pdflatex` + `bibtex`):

```powershell
Push-Location manuscript
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
Pop-Location
```

## Official Springer Nature Template

Place `sn-jnl.cls` and `sn-basic.bst` from the Springer Nature LaTeX Author Support Kit in `manuscript/` and recompile (`main.tex` loads `sn-jnl.cls` automatically via `\IfFileExists{sn-jnl.cls}`).
