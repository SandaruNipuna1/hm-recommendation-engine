#!/usr/bin/env python3
"""Print a compact summary of locally generated H&M experiment results.

Run from the repository root:
    .venv/bin/python scripts/summarize_results.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "data" / "processed" / "recommendation_artifacts"


def show_csv(filename: str, title: str, rows: int | None = None) -> None:
    path = ARTIFACT_DIR / filename
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    if not path.exists():
        print(f"NOT FOUND: {path.relative_to(ROOT)}")
        return
    frame = pd.read_csv(path)
    if rows is not None:
        frame = frame.head(rows)
    if frame.empty:
        print("(No rows)")
    else:
        print(frame.to_string(index=False))


def show_json(filename: str, title: str) -> None:
    path = ARTIFACT_DIR / filename
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    if not path.exists():
        print(f"NOT FOUND: {path.relative_to(ROOT)}")
        return
    print(json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=2))


def main() -> int:
    print("H&M recommendation experiment results")
    print(f"Artifacts directory: {ARTIFACT_DIR}")
    if not ARTIFACT_DIR.exists():
        print("No artifact directory found. Run notebooks 06–13 first.")
        return 1

    selected_model = ARTIFACT_DIR / "final_selected_model.txt"
    print("\nValidation-selected model (K=12):")
    print(
        selected_model.read_text(encoding="utf-8").strip()
        if selected_model.exists()
        else "NOT FOUND"
    )

    show_json("m4_selected_weights.json", "M4 selected component weights")
    show_json("m5_selected_weights.json", "M5 selected customer-segment weight")

    show_csv(
        "all_model_validation_summary.csv",
        "Validation ranking metrics — M0 to M5"
    )
    show_csv(
        "all_model_catalogue_coverage.csv",
        "Validation catalogue coverage"
    )
    show_csv(
        "all_model_metadata_diversity.csv",
        "Validation metadata intra-list diversity"
    )
    show_csv(
        "validation_cold_start_summary.csv",
        "Validation cold-start summary"
    )
    show_csv(
        "m4_ablation_results.csv",
        "M4 ablation results"
    )
    show_csv(
        "m5_vs_m4_ndcg_bootstrap.csv",
        "Paired bootstrap: M5 minus M4 NDCG@12"
    )
    show_csv(
        "activity_segment_summary.csv",
        "Customer activity-segment evaluation"
    )
    show_csv(
        "final_test_model_comparison.csv",
        "Final September test ranking metrics — M0 to M5"
    )
    show_csv(
        "final_test_catalogue_coverage.csv",
        "Final test catalogue coverage"
    )
    show_csv(
        "final_test_cold_start_summary.csv",
        "Final test cold-start summary"
    )
    show_csv(
        "final_test_metadata_diversity.csv",
        "Final test metadata intra-list diversity"
    )

    print("\n" + "=" * 78)
    print("END OF RESULTS SUMMARY")
    print("These are offline historical validation/test metrics, not online A/B-test results.")
    print("The final test period was not used to tune model weights.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
