# TabFM Prototype

A CLI prototype built on Google's [TabFM](https://github.com/google-research/tabfm) — a
zero-shot tabular foundation model. Supports zero-shot classification, regression, and
missing-value imputation on any CSV, with no per-dataset training.

## Setup

Requires Python >= 3.11.

```bash
git clone https://github.com/sunilgattupalle/tabfm-prototype.git
cd tabfm-prototype

git clone https://github.com/google-research/tabfm.git tabfm_repo

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ./tabfm_repo[pytorch]
pip install safetensors  # not pinned correctly by tabfm's deps as of v1.0.0
```

Optional: set an HF token for faster/more reliable weight downloads from Hugging Face Hub:

```bash
export HF_TOKEN=<your huggingface token>
```

## Usage

### Classification

```bash
python prototype.py --backend pytorch classify --csv sample_data.csv --target risk
```

Without `--test-csv`, this does an 80/20 split of `--csv` and prints accuracy. With
`--test-csv`, it fits on the full `--csv` and writes predictions for `--test-csv` to
`--out` (default `predictions.csv`).

### Regression

```bash
python prototype.py --backend pytorch regress --csv sample_data.csv --target income
```

Same `--test-csv`/`--out` behavior as classification; without `--test-csv` it prints
MAE and RMSE on an 80/20 split.

### Missing value imputation

```bash
python prototype.py --backend pytorch impute --csv data_with_gaps.csv --out imputed.csv
```

For every column with missing values, rows with a value become in-context training
data and rows missing it are predicted zero-shot — classification for text columns,
regression for numeric columns. Writes the filled dataset to `--out` (default
`imputed.csv`).

### Backend

Pass `--backend jax` instead of `--backend pytorch` to use the JAX backend (install
`tabfm_repo[jax]` instead of `[pytorch]`).

## Notes

- `sample_data.csv` is a small toy dataset for trying out the commands.
- Model weights are downloaded automatically from Hugging Face Hub on first run and
  cached locally afterward.
- TabFM performs no training — `.fit()` only prepares data encoders/scalers, and
  predictions are made via in-context learning at inference time.
