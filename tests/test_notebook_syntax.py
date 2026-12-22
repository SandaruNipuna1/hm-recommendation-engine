import ast
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    ROOT / "notebooks" / f"{number:02d}_{name}.ipynb"
    for number, name in [
        (8, "item_item_cf_recommendation"),
        (9, "content_based_recommendation"),
        (10, "weighted_hybrid_recommendation"),
        (11, "customer_aware_hybrid_recommendation"),
        (12, "experimental_evaluation"),
        (13, "final_test_evaluation"),
    ]
]


@pytest.mark.parametrize("notebook_path", NOTEBOOKS)
def test_new_notebook_json_and_code_syntax(notebook_path):
    assert notebook_path.exists(), f"Missing notebook: {notebook_path}"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4

    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell.get("source", []))
        # Strip IPython line magics if they are present in a code cell.
        python_source = "\n".join(
            "" if line.lstrip().startswith(("%", "!")) else line
            for line in source.splitlines()
        )
        ast.parse(python_source, filename=f"{notebook_path.name}:cell-{index}")
