"""Phase 5: Model Evaluation Harness & Failure Classifier.

Runs a candidate model solver against a validated ``GeneratedTask`` inside an
isolated Git worktree, executes the target repository's test suite, and
classifies any failure into a structured ``FailureCategory``.
"""

from __future__ import annotations

import subprocess
import time
from typing import Callable

from task_factory.ingest import BaselineVerificationError
from task_factory.mutator import (
    MutationError,
    _run_worktree_tests,
    isolated_worktree,
    stub_target_in_file,
)
from task_factory.schemas import FailureCategory, GeneratedTask, ModelEvalResult

SolverFn = Callable[[GeneratedTask, str], str]


def classify_failure(output: str, timed_out: bool = False) -> FailureCategory:
    """Classify pytest/runtime failure output into a diagnostic ``FailureCategory``."""
    if timed_out:
        return FailureCategory.TIMEOUT
    if any(tok in output for tok in ("SyntaxError", "IndentationError", "ImportError", "ModuleNotFoundError")):
        return FailureCategory.SYNTAX_OR_IMPORT
    if "TypeError:" in output and any(
        tok in output for tok in ("argument", "positional", "keyword", "missing", "unexpected")
    ):
        return FailureCategory.SIGNATURE_MISMATCH
    if any(tok in output for tok in ("AttributeError", "NameError")):
        return FailureCategory.HALLUCINATED_API
    if any(tok in output for tok in ("AssertionError", "ValueError", "KeyError", "IndexError", "FAILED")):
        return FailureCategory.LOGIC_OR_EDGE_CASE
    return FailureCategory.UNKNOWN


def evaluate_model_on_task(
    task: GeneratedTask,
    model_name: str,
    solver: SolverFn,
    timeout_seconds: int = 120,
) -> ModelEvalResult:
    """Evaluate ``solver`` on ``task`` in an isolated worktree and return diagnostics."""
    total_baseline = task.baseline.total_tests
    start = time.perf_counter()

    with isolated_worktree(task.baseline) as wt_path:
        target_file = wt_path / task.target.file_path
        stub_target_in_file(target_file, task.target, preserve_docstring=True)
        stubbed_source = target_file.read_text(encoding="utf-8")

        candidate_source = solver(task, stubbed_source)
        target_file.write_text(candidate_source, encoding="utf-8")

        diff_proc = subprocess.run(
            ["git", "diff"],
            cwd=str(wt_path),
            capture_output=True,
            text=True,
            check=False,
        )
        generated_patch = diff_proc.stdout

        try:
            rc, total, passed, _, combined = _run_worktree_tests(
                task.baseline, wt_path, timeout_seconds=timeout_seconds
            )
            duration = round(time.perf_counter() - start, 3)
            is_pass = (rc == 0) and (passed == total)
            category = FailureCategory.PASS if is_pass else classify_failure(combined)
            return ModelEvalResult(
                task_id=task.task_id,
                model_name=model_name,
                tier=task.target.tier,
                passed=is_pass,
                failure_category=category,
                tests_passed=passed,
                tests_total=total,
                duration_seconds=duration,
                error_excerpt="" if is_pass else combined[-800:],
                generated_patch_diff=generated_patch,
            )
        except MutationError as exc:
            duration = round(time.perf_counter() - start, 3)
            msg = str(exc)
            timed_out = "timed out" in msg.lower()
            return ModelEvalResult(
                task_id=task.task_id,
                model_name=model_name,
                tier=task.target.tier,
                passed=False,
                failure_category=classify_failure(msg, timed_out=timed_out),
                tests_passed=0,
                tests_total=total_baseline,
                duration_seconds=duration,
                error_excerpt=msg[-800:],
                generated_patch_diff=generated_patch,
            )
        except BaselineVerificationError as exc:
            # Happens when a model introduces a SyntaxError/ImportError and pytest collects 0 tests
            duration = round(time.perf_counter() - start, 3)
            msg = str(exc)
            return ModelEvalResult(
                task_id=task.task_id,
                model_name=model_name,
                tier=task.target.tier,
                passed=False,
                failure_category=classify_failure(msg),
                tests_passed=0,
                tests_total=total_baseline,
                duration_seconds=duration,
                error_excerpt=msg[-800:],
                generated_patch_diff=generated_patch,
            )
