# Local recommendation pipeline runner

The repository's raw Kaggle data, DuckDB database and generated recommendation files stay on the user's Mac. GitHub Actions cannot access those local files, so the end-to-end model notebooks must run locally.

From the repository root, first update the branch:

```bash
git switch feature/project-completion
git pull --ff-only origin feature/project-completion
```

Then execute all recommendation notebooks using the project's virtual environment:

```bash
.venv/bin/python scripts/run_recommendation_pipeline.py
```

The runner checks that all three source CSVs and the required DuckDB tables exist, then runs notebooks 06–13 sequentially. It executes each notebook in the `notebooks/` working directory, as expected by the existing relative paths.

Executed notebook copies and error checkpoints are written locally to:

```text
data/processed/executed_notebooks/
```

Generated recommendation artifacts remain under:

```text
data/processed/recommendation_artifacts/
```

Both locations are ignored by Git because they contain generated outputs and may be large.

To run a smaller range, use for example:

```bash
.venv/bin/python scripts/run_recommendation_pipeline.py --start 6 --end 9
```

To resume after a failure at notebook 10:

```bash
.venv/bin/python scripts/run_recommendation_pipeline.py --start 10 --end 13
```

The runner stops at the first notebook error and saves the failed notebook with its execution output for debugging. It does not modify the source notebooks or upload datasets and generated artifacts.


## Streamlit application smoke test

After running notebooks 06–13, verify the local application and generated inputs:

```bash
.venv/bin/python scripts/smoke_test_streamlit.py
```

The smoke test checks the DuckDB database, fitted M3 model, all six recommendation CSVs and evaluation summaries, then launches the app using Streamlit's headless AppTest harness. It reports whether the page starts without an uncaught exception and exposes the expected four tabs.
