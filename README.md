# H&M Personalized Fashion Recommendation Engine

A research-oriented recommendation system built with the H&M Personalized Fashion Recommendations dataset. The project compares popularity-based, collaborative-filtering, content-based and hybrid recommendation methods, then presents the saved recommendations and experiment results in a Streamlit application.

> **Dataset note:** The Kaggle dataset is not included in this repository. Download it from the H&M Personalized Fashion Recommendations competition and place the three CSV files in the local `data/raw/` directory. Do not commit the raw data or customer-level source files.

## Research objective

Investigate whether combining collaborative filtering, product metadata and customer attributes improves personalized fashion product recommendations compared with individual recommendation approaches.

### Research questions

- **RQ1:** Does collaborative filtering outperform popularity-based recommendations?
- **RQ2:** Does product metadata improve recommendation quality?
- **RQ3:** Does a hybrid model outperform individual recommendation methods?
- **RQ4:** Do customer attributes provide additional recommendation value?
- **RQ5:** How do models perform under cold-start conditions?
- **RQ6:** Does hybrid recommendation improve catalogue coverage?

## Recommendation models

| Model | Approach |
|---|---|
| M0 | Popularity-based baseline |
| M1 | Implicit Alternating Least Squares (ALS) |
| M2 | Item-item collaborative filtering with cosine similarity |
| M3 | TF-IDF content-based recommendation |
| M4 | Weighted rank-fusion hybrid of M0–M3 |
| M5 | Customer-aware hybrid with age-group and membership-segment popularity |

## Dataset and temporal evaluation design

The project uses the following H&M files:

- `transactions_train.csv`
- `articles.csv`
- `customers.csv`

The transaction data contains 31,788,324 records covering 20 September 2018 to 22 September 2020.

| Period | Dates | Purpose |
|---|---|---|
| Training | 2018-09-20 – 2020-07-31 | Fit recommendation models |
| Validation | 2020-08-01 – 2020-08-31 | Compare approaches and select hybrid weights |
| Final test | 2020-09-01 – 2020-09-22 | One final evaluation after model selection |

A deterministic sample of 50,000 training customers is used for the computationally intensive recommendation experiments. The same sampled customer cohort and its training catalogue are used across M0–M5 to support a consistent comparison. The popularity baseline notebook also retains its broader descriptive baseline analysis; the hybrid export is restricted to the shared sample.

Ranking metrics are Precision@K, Recall@K, MAP@K and NDCG@K for K = 5, 10 and 12. Catalogue coverage and metadata-based intra-list diversity are also reported. Warm-start ranking metrics are reported separately from cold-start customer and article counts.

**Important:** validation results are used to choose model configuration and hybrid weights. Notebook 13 is the only notebook intended to access the September test period. Do not tune hyperparameters or weights after reviewing final test results.

## Repository structure

```text
hm-recommendation-engine/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/                         # Local Kaggle CSV files (not committed)
│   └── processed/                   # Local DuckDB database and artifacts (not committed)
├── models/                          # Local fitted model binaries (not committed)
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_temporal_data_splitting.ipynb
│   ├── 04_customer_analysis.ipynb
│   ├── 05_item_analysis.ipynb
│   ├── 06_popularity_recommendation.ipynb
│   ├── 07_implicit_als_recommendation.ipynb
│   ├── 08_item_item_cf_recommendation.ipynb
│   ├── 09_content_based_recommendation.ipynb
│   ├── 10_weighted_hybrid_recommendation.ipynb
│   ├── 11_customer_aware_hybrid_recommendation.ipynb
│   ├── 12_experimental_evaluation.ipynb
│   └── 13_final_test_evaluation.ipynb
├── reports/
│   ├── research_methodology.md
│   ├── experimental_results.md
│   ├── final_research_report.md
│   └── model_card.md
├── scripts/
│   ├── run_recommendation_pipeline.py
│   └── README.md
├── src/
│   ├── __init__.py
│   └── evaluation.py
├── tests/
│   ├── test_evaluation.py
│   └── test_notebook_syntax.py
├── .github/
│   └── workflows/
│       └── quality.yml
├── requirements.txt
├── pytest.ini
└── README.md
```

## Setup

Use Python 3.12 and run the commands from the repository root.

### 1. Create an environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Add the dataset

Create the local data directory and place the Kaggle files there:

```text
data/raw/transactions_train.csv
data/raw/articles.csv
data/raw/customers.csv
```

The raw and processed data directories are ignored by Git. The dataset must be obtained separately under the terms of its Kaggle competition access and licence.

### 3. Run the recommendation pipeline

The repository includes a local sequential runner. From the repository root, run:

```bash
.venv/bin/python scripts/run_recommendation_pipeline.py
```

It checks the three source CSV files and required DuckDB tables, then executes notebooks 06–13 in order. It saves executed notebook copies and failure checkpoints locally under `data/processed/executed_notebooks/`. Generated artifacts remain under `data/processed/recommendation_artifacts/`. Neither the source data nor generated artifacts are uploaded to GitHub.

To run only a specific part of the workflow, use `--start` and `--end`, for example:

```bash
.venv/bin/python scripts/run_recommendation_pipeline.py --start 10 --end 13
```

See [scripts/README.md](scripts/README.md) for recovery and troubleshooting instructions.

### 4. Run notebooks manually (alternative)

Launch Jupyter from the notebooks directory so the relative paths used in the notebooks resolve correctly:

```bash
cd notebooks
jupyter lab
```

Run the notebooks in numerical order:

1. **01–05:** exploratory analysis, data preparation, temporal splits, customer analysis and item analysis.
2. **06:** M0 popularity baseline and export of sampled-cohort recommendations.
3. **07:** M1 implicit ALS and export of validation recommendations.
4. **08:** M2 item-item collaborative filtering and export of validation recommendations.
5. **09:** M3 TF-IDF content-based filtering; exports recommendations and the local content model used by the similar-products app.
6. **10:** M4 weighted hybrid; selects component weights using August validation data.
7. **11:** M5 customer-aware hybrid; tunes the segment contribution using August validation data.
8. **12:** common-cohort validation comparison, cold-start analysis, ablation and customer activity segment analysis.
9. **13:** final September test evaluation using the validation-selected configurations.

Notebook 02 creates the local DuckDB database at `data/processed/hm_recommendations.duckdb`. The recommendation notebooks write derived CSV outputs to `data/processed/recommendation_artifacts/`. Notebook 09 writes `models/m3_content_model.joblib`. These generated files are intentionally not tracked in Git.

## Test the application

After notebooks 06–13 complete, run the Streamlit headless smoke test from the repository root:

```bash
.venv/bin/python scripts/smoke_test_streamlit.py
```

This checks that the local database, generated recommendations, fitted M3 content model and four application tabs can be loaded without an uncaught Streamlit exception.

## Run the application

After running notebooks 06–13, return to the repository root and launch:

```bash
streamlit run app/streamlit_app.py
```

The app provides:

- Customer-specific recommendations from M0–M5
- Similar-product lookup using the fitted M3 TF-IDF model
- Validation and final test metric comparisons
- Cold-start summaries and customer attributes

The app reads local experiment artifacts; it does not train the models on page load. If a model or result is missing, run the corresponding notebook first.

## Reproducibility and research safeguards

- The training, validation and test periods are chronological.
- Model fitting and feature construction use training-period information only.
- The intensive model experiments use a reproducible 50,000-customer sample, selected by DuckDB hash ordering.
- Hybrid weights are selected using validation data and frozen before final test evaluation.
- The final test period is accessed only in notebook 13.
- Raw competition data, processed transaction data, fitted model binaries, virtual environments and secrets are excluded from Git.

## Current execution status

**Local execution completed:** On 22 December 2026, notebooks 06–13 completed successfully in sequence against the local H&M CSV files and DuckDB database using `scripts/run_recommendation_pipeline.py`. Executed notebook copies were saved under `data/processed/executed_notebooks/`; generated evaluation artifacts are under `data/processed/recommendation_artifacts/`.

The aggregate results have been reviewed and documented in [reports/experimental_results.md](reports/experimental_results.md). The report draft and model card have also been updated with measured findings. M5 was selected on validation, but its NDCG@12 advantage did not generalize to the final September test; M4 and ALS were very close on final-test NDCG@12. Raw data, the DuckDB database, executed notebooks and recommendation-level artifacts remain local and are not committed to GitHub.

The Streamlit application still requires a local smoke test with the generated artifacts before this pull request is considered ready to merge.

## Research methodology

See [reports/research_methodology.md](reports/research_methodology.md) for the project objective, hypotheses, models, metrics, research experiments and safeguards.


## Automated quality checks

The GitHub Actions workflow compiles the application and source modules, validates the JSON and Python syntax of notebooks 08–13, and runs unit tests for the reusable evaluation utilities.

Run the same lightweight checks locally from the repository root:

```bash
python -m pip install pytest numpy
python -m compileall -q app src tests
pytest -q
```

The end-to-end model experiments still require the local H&M dataset and are not run by the lightweight CI workflow.


After running the local pipeline, print the generated experiment metrics with:

```bash
.venv/bin/python scripts/summarize_results.py
```

See [scripts/results_summary_README.md](scripts/results_summary_README.md) for details.
