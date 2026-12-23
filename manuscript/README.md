# CalibQD Manuscript (`manuscript/`)

Target Q1 journal: **Springer Nature** (*Machine Learning* or *Autonomous Robots*).

## Directory Layout

- `main.tex`: Master LaTeX file. Uses `sn-jnl.cls` automatically if present in `manuscript/`, and falls back to clean `article` + `natbib` (author-year) otherwise.
- `sections/`: Modular manuscript chapters (`00_abstract.tex` through `08_declarations.tex`).
- `figures/`: Vector `TikZ` and `pgfplots` figures (`fig_architecture.tex`, `fig_calibration.tex`, `fig_pareto_shifts.tex`).
- `references.bib`: Live-verified BibTeX database (`35` entries with arXiv IDs or DOIs).
- `scripts/sync_results.py`: Reads repository JSON files under `outputs/` and regenerates `generated/metrics.tex`, all result tables, and all plot `.dat` files.
- `generated/`: Auto-generated LaTeX macros, `booktabs` tables, and `pgfplots` data files.

## Build Commands

Refresh macros, tables, and plot data from `outputs/`:

```powershell
.venv\Scripts\python.exe manuscript/scripts/sync_results.py
```

Compile PDF with TeX Live (`pdflatex` + `bibtex`):

```powershell
Push-Location manuscript
latexmk -pdf -interaction=nonstopmode main.tex
Pop-Location
```

## Switching to the Official Springer Nature Template

1. Download the official Springer Nature LaTeX Author Support Kit and place `sn-jnl.cls` and `sn-basic.bst` into `manuscript/`.
2. Replace the placeholder affiliation, email, ORCID, and funding text in `main.tex` and `sections/08_declarations.tex`.
3. Run the multi-initialization sweeps (`scripts/run_benchmark.py --config configs/phase2_pilot.json --task <task> --seeds 0 1 2 3 4 5 --uncertainty-source rms --perturbation-suite all --eval-episodes 3 --resume --output-dir outputs/benchmarks_v2`), then rerun `manuscript/scripts/sync_results.py` to replace `[PENDING]` cells in Table 4 automatically.
