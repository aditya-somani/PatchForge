"""Unit and integration tests for Phase 4 Spec Synthesizer & Ambiguity Auditor."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from task_factory.ingest import ingest_and_verify
from task_factory.miner import mine_targets
from task_factory.mutator import mutate_and_prove
from task_factory.schemas import ValidationProof
from task_factory.spec_synth import (
    TaskContext,
    audit_spec_ambiguity,
    build_generated_task,
    extract_task_context,
)


def _create_repo_with_exception_test(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "divider.py").write_text(
        '''
def safe_divide(numerator: float, denominator: float) -> float:
    """Divide numerator by denominator, rejecting zero."""
    if denominator == 0:
        raise ValueError("denominator must not be zero")
    return numerator / denominator
'''.lstrip(),
        encoding="utf-8",
    )
    (repo_dir / "test_divider.py").write_text(
        """
import pytest
from divider import safe_divide

def test_safe_divide_ok() -> None:
    assert safe_divide(10, 2) == 5.0

def test_safe_divide_zero() -> None:
    with pytest.raises(ValueError):
        safe_divide(10, 0)
""".lstrip(),
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    return repo_dir


def test_build_generated_task_deterministic_and_unambiguous(tmp_path: Path) -> None:
    origin = _create_repo_with_exception_test(tmp_path / "origin_div")
    baseline = ingest_and_verify(
        repo_url=str(origin),
        workspace_root=tmp_path / "workspaces",
        repo_name="div-sample",
    )
    target = mine_targets(baseline)[0]
    gold_diff, proof = mutate_and_prove(baseline, target)

    task = build_generated_task(
        task_id="task-div-001",
        baseline=baseline,
        target=target,
        gold_patch_diff=gold_diff,
        validation_proof=proof,
    )

    assert task.ambiguity_score == 1.0
    assert task.ambiguity_notes == []
    assert "ValueError" in task.issue_description
    assert "numerator" in task.issue_description
    assert "denominator" in task.issue_description


def test_audit_spec_ambiguity_catches_missing_param_and_leak(tmp_path: Path) -> None:
    origin = _create_repo_with_exception_test(tmp_path / "origin_leak")
    baseline = ingest_and_verify(
        repo_url=str(origin),
        workspace_root=tmp_path / "workspaces",
        repo_name="leak-sample",
    )
    target = mine_targets(baseline)[0]
    gold_diff, proof = mutate_and_prove(baseline, target)
    ctx: TaskContext = extract_task_context(baseline, target, proof)

    bad_spec = (
        "Update divider.py safe_divide(numerator) and write:\n"
        'raise ValueError("denominator must not be zero")'
    )
    score, notes = audit_spec_ambiguity(ctx, bad_spec, gold_diff)

    assert score < 1.0
    assert any("Implementation leak detected" in n for n in notes)


def test_build_generated_task_rejects_invalid_proof(tmp_path: Path) -> None:
    origin = _create_repo_with_exception_test(tmp_path / "origin_invalid")
    baseline = ingest_and_verify(
        repo_url=str(origin),
        workspace_root=tmp_path / "workspaces",
        repo_name="invalid-sample",
    )
    target = mine_targets(baseline)[0]
    invalid_proof = ValidationProof(
        baseline_passed=True,
        mutated_failed=False,
        mutated_failed_tests=[],
        gold_restored_passed=True,
    )

    with pytest.raises(ValueError, match="not valid"):
        build_generated_task(
            task_id="task-bad",
            baseline=baseline,
            target=target,
            gold_patch_diff="diff",
            validation_proof=invalid_proof,
        )
