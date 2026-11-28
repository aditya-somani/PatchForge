"""Unit and integration tests for Phase 1 repo ingest and baseline verification."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from task_factory.ingest import (
    BaselineVerificationError,
    ingest_and_verify,
    parse_pytest_summary,
)


def _create_local_git_repo(repo_dir: Path, failing_test: bool = False) -> str:
    """Create a minimal local Git repository with a Python module and pytest suite."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    assertion = "assert add(2, 3) == 999" if failing_test else "assert add(2, 3) == 5"
    (repo_dir / "test_calc.py").write_text(
        f"from calc import add\n\ndef test_add() -> None:\n    {assertion}\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout.strip()
    return sha


def test_parse_pytest_summary_variants() -> None:
    assert parse_pytest_summary("12 passed in 0.42s") == (12, 12)
    assert parse_pytest_summary("8 passed, 2 failed, 1 skipped in 1.1s") == (10, 8)
    assert parse_pytest_summary("3 passed, 1 error in 0.2s") == (4, 3)

    with pytest.raises(BaselineVerificationError, match="Could not parse"):
        parse_pytest_summary("no tests ran")


def test_ingest_and_verify_green_repo(tmp_path: Path) -> None:
    origin_repo = tmp_path / "origin_calc"
    expected_sha = _create_local_git_repo(origin_repo, failing_test=False)

    workspace_root = tmp_path / "workspaces"
    baseline = ingest_and_verify(
        repo_url=str(origin_repo),
        workspace_root=workspace_root,
        repo_name="calc-sample",
        commit_sha=expected_sha,
    )

    assert baseline.repo_name == "calc-sample"
    assert baseline.commit_sha == expected_sha
    assert baseline.total_tests == 1
    assert baseline.passed_tests == 1
    assert (workspace_root / "calc-sample" / ".git").exists()


def test_ingest_and_verify_rejects_failing_baseline(tmp_path: Path) -> None:
    origin_repo = tmp_path / "broken_calc"
    _create_local_git_repo(origin_repo, failing_test=True)

    with pytest.raises(BaselineVerificationError, match="Baseline tests failed"):
        ingest_and_verify(
            repo_url=str(origin_repo),
            workspace_root=tmp_path / "workspaces",
            repo_name="broken-sample",
        )
