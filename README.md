# TAHMO Incoming Solar Radiation Prediction Challenge

Zindi competition: <https://zindi.africa/competitions/tahmo-incoming-solar-radiation-prediction-challenge>

Predict incoming shortwave radiation at 15-minute intervals for missing even months of year 1, across TAHMO's network of African weather stations. The sensors drift nonlinearly after ~2 years, so the task is effectively learning to reconstruct/correct the true signal.

**Eval metric:** weighted mean of `|MBE|` (50%) and `RMSE` (50%). Submission needs identical `TargetMBE` and `TargetRMSE` values per row.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create env and install
uv sync

# Activate
source .venv/bin/activate

# Register the kernel for Jupyter / VS Code
python -m ipykernel install --user --name tahmo --display-name "Python (tahmo)"
```

Drop the competition data (e.g., `Train.csv`, `Test.csv`, `SampleSubmission.csv`) directly into the `data/` folder.

## Project layout

```
tahmo-solar-radiation/
├── tahmo_starter_notebook.ipynb  # Starter notebook from the competition
├── configs/config.yaml      # paths, seeds, hyperparameters
├── data/
│   ├── Train.csv            # Training data
│   ├── Test.csv             # Testing data
│   ├── SampleSubmission.csv # Sample submission format
│   ├── dataset_data_dictionary.csv # Data dictionary
│   ├── interim/             # cleaned, joined intermediates
│   └── processed/           # feature-engineered, ready for modeling
├── notebooks/
│   └── 01_eda.py            # VS Code interactive cells (.py + # %%)
├── src/tahmo/
│   ├── utils.py             # paths, seeding, logging
│   ├── data.py              # loading & cleaning
│   ├── features.py          # pvlib solar geometry + temporal features
│   ├── validation.py        # CV folds that mimic the test split
│   ├── models.py            # LightGBM baseline + ensembling
│   └── predict.py           # build submission CSV
├── submissions/             # output CSVs (gitignored)
├── tests/                   # quick sanity tests
├── pyproject.toml
├── Makefile
└── CLAUDE.md                # context for Claude Code
```

## Workflow

1. **EDA** — `notebooks/01_eda.py`. Open in VS Code, run cells with the Interactive Window. Visualize observed vs `pvlib` clear-sky for several stations to see the drift signature.
2. **Features** — `src/tahmo/features.py` builds solar geometry (zenith, azimuth, clearsky GHI/DNI/DHI, air mass), temporal cyclics, station metadata, and lag/rolling stats.
3. **Validate** — `src/tahmo/validation.py` defines CV folds that hold out **even months** to mimic the private leaderboard split. Don't leak future timestamps into past folds.
4. **Train** — `make train` runs LightGBM with the configured features and seed. Add CatBoost/XGBoost variants and ensemble.
5. **Submit** — `make submit` writes a Zindi-formatted CSV to `submissions/`.

## Make targets

```
make install      # uv sync
make eda          # run EDA notebook headlessly
make features     # build feature parquet from raw data
make train        # train baseline model with seed
make submit       # generate submission CSV
make test         # run unit tests
make lint         # ruff
make clean        # wipe interim/processed/submissions
```

## Rules reminders

- **Open-source tools only.** No paid APIs, no AutoML.
- **Set seeds everywhere.** Top-10 code is reproduced; non-determinism can shift your rank.
- **External data must be operationally available within 1 month** (so ERA5, CAMS, Meteosat-derived products are fine; experimental closed datasets are not).
- **10 submissions/day, 100 total.** Pick the 2 final scoring submissions carefully.
- **Top 10 must submit code + report within 48h** of close.
