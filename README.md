# Alternating least squares on Last.fm 360k

Replication of Hu, Koren & Volinsky (2008), "Collaborative Filtering for Implicit Feedback Datasets",
on the Last.fm 360k dataset. The write-up is in `writeup/`.

## Setup

Install dependencies with `uv sync`. Run every script from the project root with `PYTHONPATH=code`,
for example `PYTHONPATH=code uv run python code/main.py`. The raw data
(`usersha1-artmbid-artname-plays.tsv`) goes in `data/raw/` and is not included.

## Reproducing the results, in order

| Step | Script | Writes |
|---|---|---|
| 1. Clean the data (artists with >= 20 listeners, then users with >= 10 artists) | `code/scripts/load_and_clean.py` | `data/prepped/data.parquet` |
| 2. Hold out 20% of each user's rows | `code/scripts/make_train_split.py` | `data/prepped/train.parquet`, `test.parquet` |
| 3. Small tuning subset (20% of training users) | `code/scripts/make_small_dataset.py` | `data/prepped/small/` |
| 4. Tuning round 1 (20 random trials) | `code/scripts/tune_params.py` | `results/tuning.csv` |
| 5. Tuning round 2 and full-data rerun of the best 3 | `code/scripts/tune_params_round2.py` | `results/tuning_2.csv`, `results/tuning_full.csv` |
| 6. Final parameters, copied by hand from the best row of `tuning_full.csv` | `code/config.py` | |
| 7. ALS, popularity and neighborhood models on the test set | `code/main.py` | `results/fit_and_eval_results.csv` |
| 8. Sweep over f and lambda | `code/scripts/run_factor_diffs.py` | `results/lambda_factor_results.csv` |
| 9. Figures | `code/make_figures/*.py` | `results/figures/` |

`code/scripts/dataset_sizes.py` prints the size of the data at each stage.
`model_timing.png` (from `make_timing_fig.py`) is not used in the paper.

## Layout

- `code/als_implementation.py`: the ALS loop (`run_als`) and `build_matrix`
- `code/recommender.py`: ALS, popularity and neighborhood recommenders
- `code/utils.py`: data loading, the train/test split, and the percentile-rank metric
