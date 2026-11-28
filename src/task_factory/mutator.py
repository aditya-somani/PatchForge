"""Phase 3: Surgical Mutator & Fail-to-Pass Proof Gate.

Creates an isolated Git worktree for a candidate ``ExcisionTarget``, surgically
replaces the target function/method body with ``NotImplementedError``, captures
the reverse unified diff (``gold_patch_diff``), and proves the Red->Green gate:
  1. Mutated repo FAILS at least one test (and records which tests failed).
  2. Applying ``gold_patch_diff`` restores 100% passing tests.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from task_factory.ingest import parse_pytest_summary
from task_factory.schemas import ExcisionTarget, RepoBaseline, ValidationProof

_PYTEST_FAILED_RE = re.compile(r"^(?:FAILED|ERROR)\s+([^\s]+)", re.MULTILINE)


class MutationError(RuntimeError):
    """Raised when a target symbol cannot be excised or worktree setup fails."""


def _run_git(args: list[str], cwd: Path, timeout: int = 60) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise MutationError(f"Git command failed: git {' '.join(args)}\n{detail}")
    return proc.stdout


@contextmanager
def isolated_worktree(baseline: RepoBaseline) -> Iterator[Path]:
    """Create a temporary detached Git worktree and always clean it up."""
    repo_root = Path(baseline.local_path).resolve()
    wt_root = repo_root.parent / ".worktrees"
    wt_root.mkdir(parents=True, exist_ok=True)
    wt_path = wt_root / f"{baseline.repo_name}-{uuid.uuid4().hex[:8]}"

    _run_git(["worktree", "add", "--detach", str(wt_path), baseline.commit_sha], cwd=repo_root)
    try:
        yield wt_path
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(wt_path)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if wt_path.exists():
            shutil.rmtree(wt_path, ignore_errors=True)
        subprocess.run(
            ["git", "worktree", "prune"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )


def _find_target_node(
    tree: ast.Module, symbol_name: str
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Locate a top-level function or ``Class.method`` AST node."""
    if "." in symbol_name:
        cls_name, method_name = symbol_name.split(".", 1)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for child in node.body:
                    if (
                        isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and child.name == method_name
                    ):
                        return child
    else:
        for node in tree.body:
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == symbol_name
            ):
                return node
    raise MutationError(f"Symbol {symbol_name!r} not found in AST.")


def _has_docstring(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if not fn_node.body:
        return False
    first = fn_node.body[0]
    return (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    )


def stub_target_in_file(
    file_path: Path,
    target: ExcisionTarget,
    preserve_docstring: bool = True,
) -> None:
    """Surgically replace the target function/method body with ``NotImplementedError``."""
    source = file_path.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source, filename=str(file_path))
    fn_node = _find_target_node(tree, target.symbol_name)

    if not fn_node.body or fn_node.end_lineno is None:
        raise MutationError(f"Target {target.symbol_name!r} has no replaceable body.")

    keep_doc = preserve_docstring and _has_docstring(fn_node) and len(fn_node.body) > 1
    body_start_stmt = fn_node.body[1] if keep_doc else fn_node.body[0]

    start_idx = body_start_stmt.lineno - 1
    end_idx = fn_node.end_lineno

    indent = " " * body_start_stmt.col_offset
    newline = "\r\n" if lines[start_idx].endswith("\r\n") else "\n"
    stub_line = f'{indent}raise NotImplementedError("TODO: implement {target.symbol_name}"){newline}'

    new_lines = [*lines[:start_idx], stub_line, *lines[end_idx:]]
    file_path.write_text("".join(new_lines), encoding="utf-8")


def _extract_failed_test_ids(output: str) -> list[str]:
    """Parse pytest ``FAILED`` / ``ERROR`` node IDs from test output."""
    found = _PYTEST_FAILED_RE.findall(output)
    return sorted(set(found))


def _run_worktree_tests(
    baseline: RepoBaseline,
    worktree_path: Path,
    timeout_seconds: int = 120,
) -> tuple[int, int, int, list[str], str]:
    """Run the repo's test command inside ``worktree_path`` with ``PYTHONPATH`` isolation."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    py_paths = [str(worktree_path)]
    src_dir = worktree_path / "src"
    if src_dir.is_dir():
        py_paths.insert(0, str(src_dir))
    existing_pp = env.get("PYTHONPATH")
    if existing_pp:
        py_paths.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    cmd = list(baseline.test_command)
    # Ensure pytest emits FAILED <nodeid> lines for deterministic failure tracking
    if "-q" in cmd and "-rA" not in cmd and "--tb=short" not in cmd:
        cmd.append("--tb=short")

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(worktree_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MutationError(
            f"Test run timed out after {timeout_seconds}s in worktree {worktree_path}"
        ) from exc

    combined = f"{proc.stdout}\n{proc.stderr}".strip()
    total, passed = parse_pytest_summary(combined)
    failed_ids = _extract_failed_test_ids(combined)
    return proc.returncode, total, passed, failed_ids, combined


def mutate_and_prove(
    baseline: RepoBaseline,
    target: ExcisionTarget,
    preserve_docstring: bool = True,
    timeout_seconds: int = 120,
) -> tuple[str, ValidationProof]:
    """Excise ``target`` in an isolated worktree and run the Red->Green proof gate.

    Returns:
        ``(gold_patch_diff, validation_proof)`` where ``gold_patch_diff`` is the
        unified diff that restores the stubbed implementation back to passing.
    """
    with isolated_worktree(baseline) as wt_path:
        target_file = wt_path / target.file_path
        if not target_file.exists():
            raise MutationError(f"Target file does not exist in worktree: {target.file_path}")

        stub_target_in_file(target_file, target, preserve_docstring=preserve_docstring)

        # Reverse diff: transforms the stubbed file back into the original implementation
        gold_patch_diff = _run_git(["diff", "-R"], cwd=wt_path)
        if not gold_patch_diff.strip():
            raise MutationError(f"Excising {target.symbol_name!r} produced an empty diff.")

        # Step 1 (Red): Verify mutated code breaks at least one test
        red_rc, red_total, red_passed, failed_ids, _ = _run_worktree_tests(
            baseline, wt_path, timeout_seconds=timeout_seconds
        )
        mutated_failed = (red_rc != 0) and (red_passed < red_total)
        if mutated_failed and not failed_ids:
            failed_ids = [f"{target.file_path}::{target.symbol_name} (exit={red_rc})"]

        # Step 2 (Green): Apply gold_patch_diff and prove all tests pass again
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".patch", delete=False, encoding="utf-8", newline="\n"
        ) as patch_file:
            patch_file.write(gold_patch_diff)
            patch_path = Path(patch_file.name)

        try:
            _run_git(["apply", "--whitespace=nowarn", str(patch_path)], cwd=wt_path)
        finally:
            patch_path.unlink(missing_ok=True)

        green_rc, green_total, green_passed, _, _ = _run_worktree_tests(
            baseline, wt_path, timeout_seconds=timeout_seconds
        )
        gold_restored_passed = (green_rc == 0) and (green_passed == green_total)

        proof = ValidationProof(
            baseline_passed=True,
            mutated_failed=mutated_failed,
            mutated_failed_tests=failed_ids,
            gold_restored_passed=gold_restored_passed,
        )
        return gold_patch_diff, proof
