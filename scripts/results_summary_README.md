# Summarize local experiment outputs

After the local pipeline has completed, run this from the repository root:

```bash
.venv/bin/python scripts/summarize_results.py
```

The script prints the validation ranking comparison, selected hybrid weights, ablation results, customer activity segments, cold-start summaries, catalogue coverage, diversity and final September test metrics.

The CSV and JSON files remain in `data/processed/recommendation_artifacts/` and are not tracked by Git. Share the printed summary for review; do not upload the raw customer-level dataset or local DuckDB database.
