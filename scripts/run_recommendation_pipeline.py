#!/usr/bin/env python3
"""Execute the H&M recommendation notebooks sequentially on the local dataset.

Run from the repository root:
    .venv/bin/python scripts/run_recommendation_pipeline.py

Execution checkpoints are written under data/processed/executed_notebooks/.
The script never uploads data or generated model outputs to GitHub.
"""
from __future__ import annotations

import argparse
import copy
import sys
import traceback
from pathlib import Path

import duckdb
import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = ROOT / "notebooks"
DB_PATH = ROOT / "data" / "processed" / "hm_recommendations.duckdb"
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed" / "executed_notebooks"

PIPELINE = [
    (6, "06_popularity_recommendation.ipynb"),
    (7, "07_implicit_als_recommendation.ipynb"),
    (8, "08_item_item_cf_recommendation.ipynb"),
    (9, "09_content_based_recommendation.ipynb"),
    (10, "10_weighted_hybrid_recommendation.ipynb"),
    (11, "11_customer_aware_hybrid_recommendation.ipynb"),
    (12, "12_experimental_evaluation.ipynb"),
    (13, "13_final_test_evaluation.ipynb"),
]
REQUIRED_TABLES = {
    "articles",
    "customers",
    "transactions",
    "train_transactions",
    "validation_transactions",
    "test_transactions",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run recommendation notebooks 06–13 locally."
    )
    parser.add_argument("--start", type=int, default=6, choices=range(6, 14))
    parser.add_argument("--end", type=int, default=13, choices=range(6, 14))
    parser.add_argument(
        "--timeout",
        type=int,
        default=0,
        help="Per-cell timeout in seconds; 0 disables the timeout (default).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check data and list notebooks without executing them.",
    )
    return parser.parse_args()


def check_inputs() -> None:
    expected_raw = [
        RAW_DIR / "transactions_train.csv",
        RAW_DIR / "articles.csv",
        RAW_DIR / "customers.csv",
    ]
    missing_raw = [str(path.relative_to(ROOT)) for path in expected_raw if not path.is_file()]
    if missing_raw:
        raise FileNotFoundError(
            "Required raw dataset files are missing: " + ", ".join(missing_raw)
        )
    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"Processed DuckDB database not found: {DB_PATH.relative_to(ROOT)}"
        )

    with duckdb.connect(str(DB_PATH), read_only=True) as connection:
        available = {
            row[0]
            for row in connection.execute("SHOW TABLES").fetchall()
        }
        missing_tables = sorted(REQUIRED_TABLES - available)
        if missing_tables:
            raise RuntimeError(
                "DuckDB is missing required tables: " + ", ".join(missing_tables)
            )

        for table in ["train_transactions", "validation_transactions", "test_transactions"]:
            count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table}: {count:,} rows")


def run_notebook(number: int, filename: str, timeout: int) -> Path:
    notebook_path = NOTEBOOKS_DIR / filename
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Notebook not found: {notebook_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    executed_path = OUTPUT_DIR / filename.replace(".ipynb", ".executed.ipynb")
    failed_path = OUTPUT_DIR / filename.replace(".ipynb", ".FAILED.ipynb")

    notebook = nbformat.read(notebook_path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    client = NotebookClient(
        notebook,
        timeout=timeout,
        kernel_name="python3",
        allow_errors=False,
        resources={"metadata": {"path": str(NOTEBOOKS_DIR)}},
    )

    print(f"\n{'=' * 72}\n[{number:02d}/13] Running {filename}\n{'=' * 72}", flush=True)
    try:
        client.execute(cwd=str(NOTEBOOKS_DIR))
        nbformat.write(notebook, executed_path)
        if failed_path.exists():
            failed_path.unlink()
        print(f"COMPLETED: {filename}", flush=True)
        print(f"Saved executed notebook: {executed_path.relative_to(ROOT)}", flush=True)
        return executed_path
    except Exception:
        try:
            nbformat.write(notebook, failed_path)
            print(f"FAILED notebook saved for inspection: {failed_path}", flush=True)
        except Exception:
            pass
        traceback.print_exc()
        raise


def main() -> int:
    args = parse_args()
    if args.start > args.end:
        print("--start must be less than or equal to --end.", file=sys.stderr)
        return 2

    print("H&M recommendation pipeline — local execution")
    print(f"Repository: {ROOT}")
    print(f"Python: {sys.executable}")
    print(f"Notebook execution range: {args.start:02d}–{args.end:02d}")
    print("\nChecking local datasets and DuckDB tables...")
    check_inputs()

    selected = [
        (number, filename)
        for number, filename in PIPELINE
        if args.start <= number <= args.end
    ]

    if args.dry_run:
        print("\nDry run — the following notebooks would execute:")
        for number, filename in selected:
            print(f"  {number:02d}: {filename}")
        return 0

    print("\nExecution order:")
    for number, filename in selected:
        print(f"  {number:02d}: {filename}")

    try:
        for number, filename in selected:
            run_notebook(number, filename, args.timeout)
    except Exception:
        print(
            "\nPipeline stopped at the first error. Earlier completed notebooks "
            "and their local artifacts have been preserved.",
            file=sys.stderr,
        )
        return 1

    print("\nAll selected notebooks completed successfully.")
    print(f"Execution records: {OUTPUT_DIR.relative_to(ROOT)}")
    print(f"Recommendation artifacts: {(ROOT / 'data' / 'processed' / 'recommendation_artifacts').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
