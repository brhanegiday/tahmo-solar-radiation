# Claude Code instructions

This file is read automatically by Claude Code. It captures project-specific context and conventions so suggestions stay consistent.

## Project

Zindi competition: predict incoming shortwave radiation at 15-min intervals for missing even months across TAHMO weather stations. Sensors drift nonlinearly after ~2 years; we model the true signal.

Eval metric: weighted mean of `|MBE|` (50%) + `RMSE` (50%). Submission columns: `ID, TargetMBE, TargetRMSE` with identical values per row.

## Conventions

- **Python 3.11**, dependencies via `uv` and `pyproject.toml`. Add new deps with `uv add <pkg>`, not by hand-editing `pyproject.toml`.
- **Package layout:** all importable code lives in `src/tahmo/`. Notebooks are `.py` files with `# %%` cell markers (VS Code Interactive Window) — not `.ipynb`. This keeps diffs clean and reviewable.
- **Paths:** never hardcode. Always go through `tahmo.utils.paths()` which reads `configs/config.yaml`.
- **Seeds:** every entry point calls `tahmo.utils.set_seed(cfg.seed)`. Never trust a model's score if seeds weren't set.
- **Logging:** use `loguru` (`from loguru import logger`), not `print`.
- **Style:** ruff handles formatting and lint. Run `make lint` before committing.
- **No data in git.** `data/` and `submissions/` are gitignored.

## Domain notes

- `pvlib` is the workhorse for solar geometry. Always compute clear-sky GHI/DNI/DHI and solar zenith as features — these capture what the radiation *should* be at a given location and time.
- **Drift is the target signal**, not noise. The residual between observed radiation and pvlib clear-sky over time is informative. Engineer features that capture sensor age, cumulative exposure, and seasonal patterns.
- **Test split = even months of year 1.** Validation folds must mimic this exactly. A random k-fold will leak and overestimate performance.
- **The metric punishes bias.** A small global offset is worse than a slightly noisier but balanced model. Watch the `|MBE|` term carefully on local validation.

## When suggesting code

- Prefer `polars` for heavy aggregations, `pandas` for sklearn-adjacent flows.
- LightGBM is the default tabular baseline. Don't reach for deep learning until the GBM ceiling is clear.
- For per-station modeling, decide explicitly between (a) one global model with station ID as a categorical, (b) per-station models, or (c) hierarchical. Default to (a) — it generalizes better to unseen station-conditions.
- When writing a new module, add a tiny test in `tests/` even if it just checks shape/dtype.

## What NOT to do

- Don't introduce AutoML libraries (banned by competition rules).
- Don't suggest paid APIs or services that need a credit card.
- Don't pull external datasets that aren't operationally available within 1 month (rules out experimental research datasets).
- Don't write to `data/raw/` — it's read-only by convention.
