from __future__ import annotations

import re
import sys
from pathlib import Path

BINDINGS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BINDINGS_DIR.parents[1]
PYPROJECT_TOML = BINDINGS_DIR / "pyproject.toml"
PYTHON_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "python.yml"

EXPECTED_PYTHON_VERSIONS = ["3.10", "3.11", "3.12", "3.13", "3.14"]


def _extract_workflow_python_matrix(workflow_text: str) -> list[str]:
    match = re.search(r"^\s*python:\s*\[([^\]]+)\]", workflow_text, flags=re.MULTILINE)
    assert match is not None, "missing python matrix list in .github/workflows/python.yml"
    return [item.strip().strip("\"'") for item in match.group(1).split(",") if item.strip()]


def _extract_pyproject_classifiers(pyproject_text: str) -> list[str]:
    if sys.version_info >= (3, 11):
        import tomllib

        data = tomllib.loads(pyproject_text)
        classifiers = data.get("project", {}).get("classifiers", [])
        assert isinstance(classifiers, list)
        return [str(c) for c in classifiers]

    block_match = re.search(r"classifiers\s*=\s*\[(.*?)\]", pyproject_text, flags=re.DOTALL)
    assert block_match is not None, "missing classifiers list in bindings/python/pyproject.toml"
    return re.findall(r'"([^"]+)"', block_match.group(1))


def test_python_ci_matrix_and_classifiers_cover_supported_versions() -> None:
    assert PYTHON_WORKFLOW.is_file(), f"missing workflow file: {PYTHON_WORKFLOW}"
    assert PYPROJECT_TOML.is_file(), f"missing pyproject.toml: {PYPROJECT_TOML}"

    matrix_versions = _extract_workflow_python_matrix(PYTHON_WORKFLOW.read_text(encoding="utf-8"))
    assert matrix_versions == EXPECTED_PYTHON_VERSIONS

    classifiers = _extract_pyproject_classifiers(PYPROJECT_TOML.read_text(encoding="utf-8"))
    for version in matrix_versions:
        expected_classifier = f"Programming Language :: Python :: {version}"
        assert expected_classifier in classifiers, (
            f"missing classifier {expected_classifier!r} in bindings/python/pyproject.toml"
        )
