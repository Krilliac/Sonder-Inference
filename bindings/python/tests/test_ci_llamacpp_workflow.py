from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _extract_jobs(workflow_text: str) -> dict[str, str]:
    lines = workflow_text.splitlines()
    jobs_idx = next((i for i, line in enumerate(lines) if line.strip() == "jobs:"), None)
    assert jobs_idx is not None, "missing jobs: section in .github/workflows/ci.yml"

    jobs: dict[str, list[str]] = {}
    current_job: str | None = None
    for line in lines[jobs_idx + 1 :]:
        if re.match(r"^[^\s#]", line):
            break
        job_match = re.match(r"^  ([A-Za-z0-9_-]+):\s*(?:#.*)?$", line)
        if job_match:
            current_job = job_match.group(1)
            jobs[current_job] = []
        elif current_job is not None:
            jobs[current_job].append(line)
    return {name: "\n".join(body) for name, body in jobs.items()}


# Match the YAML key only, so comments that mention continue-on-error do not count.
_COE_KEY = re.compile(r"^\s*continue-on-error\s*:", re.MULTILINE)


def test_ci_llamacpp_windows_job_is_blocking() -> None:
    assert CI_WORKFLOW.is_file(), f"missing workflow file: {CI_WORKFLOW}"
    jobs = _extract_jobs(CI_WORKFLOW.read_text(encoding="utf-8"))
    assert "llamacpp-windows" in jobs, "missing llamacpp-windows job in ci.yml"
    win_body = jobs["llamacpp-windows"]
    assert not _COE_KEY.search(win_body), "llamacpp-windows must be blocking (no continue-on-error)"
    assert "-DSONDER_WITH_LLAMA_CPP=ON" in win_body
    assert "LLAMACPP_MIN_TESTS" in win_body


def test_ci_llamacpp_linux_job_builds_and_tests_cpu_llamacpp() -> None:
    assert CI_WORKFLOW.is_file(), f"missing workflow file: {CI_WORKFLOW}"
    jobs = _extract_jobs(CI_WORKFLOW.read_text(encoding="utf-8"))
    assert "llamacpp-linux" in jobs, "missing llamacpp-linux job in ci.yml"
    linux_body = jobs["llamacpp-linux"]
    # Non-blocking until the lane has been green a few times (see the comment above the job).
    assert re.search(r"^\s*continue-on-error:\s*true\s*$", linux_body, flags=re.MULTILINE), (
        "llamacpp-linux stays non-blocking (continue-on-error: true) until it has a green record"
    )
    assert re.search(r"^\s*runs-on:\s*ubuntu-latest\s*$", linux_body, flags=re.MULTILINE)
    assert "cmake/llamacpp-pin.json" in linux_body
    assert "llamacpp-tarball-${{ steps.pin.outputs.sha256 }}" in linux_body
    assert "cmake --preset ci-linux" in linux_body
    assert "-DSONDER_WITH_LLAMA_CPP=ON" in linux_body
    assert "-DGGML_NATIVE=OFF" in linux_body
    assert "LLAMACPP_MIN_TESTS" in linux_body
    assert "sonder\\.llamacpp\\." in linux_body
    assert "ctest --preset ci-linux" in linux_body
