"""Unit tests for core pipeline data contracts."""

import pytest
from pydantic import ValidationError

from task_factory.schemas import (
    DifficultyTier,
    ExcisionTarget,
    FailureCategory,
    GeneratedTask,
    ModelEvalResult,
    RepoBaseline,
    ValidationProof,
)


def _sample_baseline() -> RepoBaseline:
    return RepoBaseline(
        repo_name="sample-lib",
        repo_url="https://github.com/example/sample-lib.git",
        commit_sha="abcdef1234567",
        local_path="workspaces/sample-lib",
        test_command=["pytest", "-q"],
        total_tests=12,
        passed_tests=12,
        duration_seconds=1.42,
    )


def _sample_target() -> ExcisionTarget:
    return ExcisionTarget(
        target_id="sample-lib::math_utils.clamp",
        file_path="src/math_utils.py",
        symbol_name="clamp",
        symbol_kind="function",
        tier=DifficultyTier.TIER_1_ISOLATED,
        start_line=10,
        end_line=18,
        signature="def clamp(value: float, low: float, high: float) -> float:",
        related_test_files=["tests/test_math_utils.py"],
        dependency_count=0,
    )


def test_baseline_rejects_failing_tests() -> None:
    with pytest.raises(ValidationError, match="100% green"):
        RepoBaseline(
            repo_name="broken-lib",
            repo_url="https://github.com/example/broken-lib.git",
            commit_sha="abcdef1",
            local_path="workspaces/broken-lib",
            test_command=["pytest"],
            total_tests=10,
            passed_tests=9,
            duration_seconds=0.5,
        )


def test_excision_target_rejects_inverted_lines() -> None:
    with pytest.raises(ValidationError, match="end_line"):
        ExcisionTarget(
            target_id="bad-lines",
            file_path="src/a.py",
            symbol_name="foo",
            symbol_kind="function",
            tier=DifficultyTier.TIER_1_ISOLATED,
            start_line=20,
            end_line=10,
            signature="def foo() -> None:",
        )


def test_validation_proof_computes_and_enforces_validity() -> None:
    valid_proof = ValidationProof(
        baseline_passed=True,
        mutated_failed=True,
        mutated_failed_tests=["tests/test_math_utils.py::test_clamp_bounds"],
        gold_restored_passed=True,
    )
    assert valid_proof.is_valid is True

    invalid_proof = ValidationProof(
        baseline_passed=True,
        mutated_failed=False,
        mutated_failed_tests=[],
        gold_restored_passed=True,
    )
    assert invalid_proof.is_valid is False

    with pytest.raises(ValidationError, match="cannot be marked valid"):
        ValidationProof(
            baseline_passed=True,
            mutated_failed=True,
            mutated_failed_tests=[],
            gold_restored_passed=True,
            is_valid=True,
        )


def test_generated_task_json_round_trip() -> None:
    task = GeneratedTask(
        task_id="task-001",
        baseline=_sample_baseline(),
        target=_sample_target(),
        issue_title="Implement clamp(value, low, high) utility",
        issue_description="Clamp numeric values inclusively between low and high bounds.",
        gold_patch_diff="--- a/src/math_utils.py\n+++ b/src/math_utils.py\n",
        validation_proof=ValidationProof(
            baseline_passed=True,
            mutated_failed=True,
            mutated_failed_tests=["tests/test_math_utils.py::test_clamp"],
            gold_restored_passed=True,
        ),
        ambiguity_score=0.95,
        ambiguity_notes=[],
    )
    raw = task.model_dump_json()
    restored = GeneratedTask.model_validate_json(raw)
    assert restored.task_id == "task-001"
    assert restored.validation_proof.is_valid is True


def test_model_eval_result_schema() -> None:
    result = ModelEvalResult(
        task_id="task-001",
        model_name="frontier-model-x",
        tier=DifficultyTier.TIER_1_ISOLATED,
        passed=False,
        failure_category=FailureCategory.LOGIC_OR_EDGE_CASE,
        tests_passed=4,
        tests_total=5,
        duration_seconds=3.1,
        error_excerpt="AssertionError: expected 10.0, got 9.0",
    )
    assert result.failure_category == FailureCategory.LOGIC_OR_EDGE_CASE
