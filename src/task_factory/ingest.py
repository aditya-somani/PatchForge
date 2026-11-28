"""Phase 1: Repository ingestion and baseline test verification.

Clones (or reuses) a target Git repository at a pinned commit SHA, runs its
test suite with strict timeouts, parses test counts, and returns a verified
``RepoBaseline`` contract.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from task_factory.schemas import RepoBaseline

_PYTEST_COUNT_RE = re.compile(
    r"(\d+)\s+(passed|failed|error|errors|skipped|xfailed|xpassed)\b"
)


class BaselineVerificationError(RuntimeError):
    """Raised when a target repository cannot be cloned or fails baseline tests."""


def _run_git(args: list[str], cwd: Path | None = None, timeout: int = 120) -> str:
    """Execute a git command and return stripped stdout, raising on failure."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BaselineVerificationError(
            f"Git command timed out after {timeout}s: git {' '.join(args)}"
        ) from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise BaselineVerificationError(
            f"Git command failed ({proc.returncode}): git {' '.join(args)}\n{detail}"
        )
    return proc.stdout.strip()


def parse_pytest_summary(output: str) -> tuple[int, int]:
    """Extract ``(total_tests, passed_tests)`` from pytest stdout/stderr.

    Counts passed, failed, and error outcomes toward ``total_tests`` (ignoring
    skipped/xfailed so a green suite with skips still reports 100% pass of
    executed tests, unless zero tests ran).
    """
    counts: dict[str, int] = {}
    for line in reversed(output.splitlines()):
        matches = _PYTEST_COUNT_RE.findall(line)
        if matches:
            for num_str, label in matches:
                counts[label] = counts.get(label, 0) + int(num_str)
            break

    passed = counts.get("passed", 0)
    failed = counts.get("failed", 0)
    errors = counts.get("error", 0) + counts.get("errors", 0)
    total = passed + failed + errors

    if total == 0:
        raise BaselineVerificationError(
            "Could not parse any executed tests from test output.\n"
            f"Output tail:\n{output[-800:]}"
        )
    return total, passed


def _normalize_test_command(test_command: list[str] | None) -> list[str]:
    """Default to the active Python interpreter's pytest module for reliability."""
    if not test_command:
        return [sys.executable, "-m", "pytest", "-q"]
    if test_command[0] == "pytest":
        return [sys.executable, "-m", "pytest", *test_command[1:]]
    return list(test_command)


def ingest_and_verify(
    repo_url: str,
    workspace_root: Path | str = "workspaces",
    repo_name: str | None = None,
    commit_sha: str | None = None,
    test_command: list[str] | None = None,
    timeout_seconds: int = 120,
) -> RepoBaseline:
    """Clone or update ``repo_url`` and verify that 100% of baseline tests pass.

    Args:
        repo_url: Git URL or local path to the target repository.
        workspace_root: Directory where target repositories are cloned.
        repo_name: Optional folder/identifier name; inferred from ``repo_url`` if omitted.
        commit_sha: Optional commit SHA or ref to pin for deterministic repeatability.
        test_command: Command to run tests (defaults to ``[sys.executable, "-m", "pytest", "-q"]``).
        timeout_seconds: Maximum seconds allowed for the test suite run.

    Returns:
        A validated ``RepoBaseline`` proving the repo is clean and 100% green.
    """
    inferred_name = repo_name or Path(repo_url.rstrip("/")).stem.removesuffix(".git")
    if not inferred_name:
        raise BaselineVerificationError(f"Cannot infer repo_name from {repo_url!r}")

    workspace_dir = Path(workspace_root).resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    local_path = workspace_dir / inferred_name

    is_local_dir = Path(repo_url).is_dir()

    if not (local_path / ".git").exists():
        if is_local_dir:
            shutil.copytree(repo_url, local_path)
        else:
            _run_git(["clone", repo_url, str(local_path)])
    elif not is_local_dir:
        _run_git(["fetch", "--all", "--tags"], cwd=local_path)

    if commit_sha:
        _run_git(["checkout", "--detach", commit_sha], cwd=local_path)

    resolved_sha = _run_git(["rev-parse", "HEAD"], cwd=local_path)
    cmd = _normalize_test_command(test_command)

    start = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(local_path),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BaselineVerificationError(
            f"Baseline test suite timed out after {timeout_seconds}s for {inferred_name}"
        ) from exc
    duration = round(time.perf_counter() - start, 3)

    combined_output = f"{proc.stdout}\n{proc.stderr}".strip()
    total_tests, passed_tests = parse_pytest_summary(combined_output)

    if proc.returncode != 0 or passed_tests != total_tests:
        raise BaselineVerificationError(
            f"Baseline tests failed for {inferred_name} ({passed_tests}/{total_tests} passed, "
            f"exit={proc.returncode}).\n{combined_output[-1000:]}"
        )

    return RepoBaseline(
        repo_name=inferred_name,
        repo_url=repo_url,
        commit_sha=resolved_sha,
        local_path=str(local_path),
        test_command=cmd,
        total_tests=total_tests,
        passed_tests=passed_tests,
        duration_seconds=duration,
    )
