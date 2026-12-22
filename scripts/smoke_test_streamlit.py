#!/usr/bin/env python3
"""Smoke-test the Streamlit app against local H&M data and generated artifacts.

Run from the repository root:
    .venv/bin/python scripts/smoke_test_streamlit.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app" / "streamlit_app.py"
DB_PATH = ROOT / "data" / "processed" / "hm_recommendations.duckdb"
RAW_DIR = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "models" / "m3_content_model.joblib"
ARTIFACT_DIR = ROOT / "data" / "processed" / "recommendation_artifacts"

REQUIRED_ARTIFACTS = [
    "m0_validation_recommendations.csv",
    "m1_validation_recommendations.csv",
    "m2_validation_recommendations.csv",
    "m3_validation_recommendations.csv",
    "m4_validation_recommendations.csv",
    "m5_validation_recommendations.csv",
    "all_model_validation_summary.csv",
    "final_test_model_comparison.csv",
    "validation_cold_start_summary.csv",
    "final_test_cold_start_summary.csv",
]


def main() -> int:
    print("H&M Streamlit application smoke test")
    required = [
        APP_PATH,
        RAW_DIR / "articles.csv",
        RAW_DIR / "customers.csv",
        DB_PATH,
        MODEL_PATH,
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    missing.extend(
        str((ARTIFACT_DIR / name).relative_to(ROOT))
        for name in REQUIRED_ARTIFACTS
        if not (ARTIFACT_DIR / name).is_file()
    )
    if missing:
        print("Missing required app inputs:")
        for item in missing:
            print(" -", item)
        print("Run notebooks 06–13 and verify the M3 model export first.")
        return 1

    os.environ.setdefault("STREAMLIT_SERVER_HEADLESS", "true")
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError as exc:
        print("Streamlit AppTest is unavailable. Reinstall requirements.txt.")
        print(exc)
        return 1

    print("Required local data/model/results files: present")
    print("Launching the app in Streamlit's headless testing harness...")
    app = AppTest.from_file(str(APP_PATH), default_timeout=240).run()

    if app.exception:
        print("APPLICATION SMOKE TEST FAILED")
        for error in app.exception:
            print(error.message)
            if error.stack_trace:
                print("\n".join(error.stack_trace))
        return 1

    titles = [element.value for element in app.title]
    tab_labels = [element.label for element in app.tabs]
    print("Application title:", titles)
    print("Application tabs:", tab_labels)

    expected_tabs = {
        "Customer recommendations",
        "Similar products",
        "Model performance",
        "About the project"
    }
    if not expected_tabs.issubset(set(tab_labels)):
        print("APPLICATION SMOKE TEST FAILED: one or more expected tabs are missing.")
        return 1

    print("APPLICATION SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
