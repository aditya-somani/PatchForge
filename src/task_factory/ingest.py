"""Phase 1: Repository ingestion and baseline test verification.

Clones (or reuses) a target Git repository at a pinned commit SHA, runs its
test suite with strict timeouts, parses test counts, and returns a verified
``RepoBaseline`` contract.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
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


def _venv_python_path(venv_dir: Path) -> Path:
    """Return the platform-appropriate Python executable inside a venv."""
    win_py = venv_dir / "Scripts" / "python.exe"
    if win_py.exists():
        return win_py
    posix_py = venv_dir / "bin" / "python"
    if posix_py.exists():
        return posix_py
    return win_py if sys.platform == "win32" else posix_py


def _install_packages(
    venv_python: Path,
    packages: list[str],
    cwd: Path,
    timeout_seconds: int = 180,
) -> None:
    """Install packages into ``venv_python`` using ``uv`` if available, else ``pip``."""
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", str(venv_python), *packages]
    else:
        cmd = [str(venv_python), "-m", "pip", "install", "-q", *packages]

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BaselineVerificationError(
            f"Dependency installation timed out after {timeout_seconds}s"
        ) from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise BaselineVerificationError(
            f"Failed to install repo dependencies ({proc.returncode}):\n{detail[-1000:]}"
        )


def provision_repo_venv(local_path: Path, timeout_seconds: int = 180) -> Path:
    """Create a dedicated ``.venv`` in ``local_path`` and install repo dependencies."""
    venv_dir = local_path / ".venv"
    venv_python = _venv_python_path(venv_dir)

    if not venv_python.exists():
        proc = subprocess.run(
            [sys.executable, "-m", "venv", str(venv_dir)],
            cwd=str(local_path),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise BaselineVerificationError(
                f"Failed to create per-repo venv at {venv_dir}: {proc.stderr.strip()}"
            )
        venv_python = _venv_python_path(venv_dir)

    install_targets: list[str] = ["pytest"]
    pyproject_path = local_path / "pyproject.toml"
    extras: list[str] = []

    if pyproject_path.is_file():
        try:
            data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            data = {}
        opt_deps = data.get("project", {}).get("optional-dependencies", {})
        for group_name in ("test", "tests", "testing"):
            if group_name in opt_deps:
                extras.append(group_name)
        dep_groups = data.get("dependency-groups", {})
        for group_name in ("test", "tests", "testing"):
            for item in dep_groups.get(group_name, []):
                if isinstance(item, str) and item not in install_targets:
                    install_targets.append(item)

    if pyproject_path.exists() or (local_path / "setup.py").exists():
        pkg_spec = f".[{','.join(extras)}]" if extras else "."
        install_targets.extend(["-e", pkg_spec])

    for req_name in (
        "requirements.txt",
        "requirements-dev.txt",
        "test-requirements.txt",
        "requirements/tests.txt",
        "requirements/test.txt",
    ):
        if (local_path / req_name).exists():
            install_targets.extend(["-r", req_name])

    _install_packages(venv_python, install_targets, cwd=local_path, timeout_seconds=timeout_seconds)
    return venv_python


def _normalize_test_command(
    test_command: list[str] | None,
    python_executable: str | None = None,
) -> list[str]:
    """Default to the target Python interpreter's pytest module for reliability."""
    py_exe = python_executable or sys.executable
    if not test_command:
        return [py_exe, "-m", "pytest", "-q"]
    if test_command[0] == "pytest":
        return [py_exe, "-m", "pytest", *test_command[1:]]
    return list(test_command)


def ingest_and_verify(
    repo_url: str,
    workspace_root: Path | str = "workspaces",
    repo_name: str | None = None,
    commit_sha: str | None = None,
    test_command: list[str] | None = None,
    timeout_seconds: int = 120,
    isolated_venv: bool = False,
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
    py_exe = str(provision_repo_venv(local_path)) if isolated_venv else None
    cmd = _normalize_test_command(test_command, python_executable=py_exe)

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    start = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(local_path),
            env=env,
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
