"""Unit and integration tests for Phase 3 Surgical Mutator & Proof Gate."""

from __future__ import annotations

import subprocess
from pathlib import Path

from task_factory.ingest import ingest_and_verify
from task_factory.miner import mine_targets
from task_factory.mutator import mutate_and_prove


def _create_committed_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "math_ops.py").write_text(
        '''
def clamp(value: float, low: float, high: float) -> float:
    """Clamp value inclusively between low and high."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def dead_code(x: int) -> int:
    y = x * 2
    return y + 1
'''.lstrip(),
        encoding="utf-8",
    )
    (repo_dir / "test_math_ops.py").write_text(
        """
from math_ops import clamp

def test_clamp_inside() -> None:
    assert clamp(5, 0, 10) == 5

def test_clamp_bounds() -> None:
    assert clamp(-1, 0, 10) == 0
    assert clamp(20, 0, 10) == 10
""".lstrip(),
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    return repo_dir


def test_mutate_and_prove_red_then_green(tmp_path: Path) -> None:
    origin = _create_committed_repo(tmp_path / "origin_math")
    baseline = ingest_and_verify(
        repo_url=str(origin),
        workspace_root=tmp_path / "workspaces",
        repo_name="math-sample",
    )

    targets = mine_targets(baseline)
    assert len(targets) == 1
    clamp_target = targets[0]
    assert clamp_target.symbol_name == "clamp"

    gold_diff, proof = mutate_and_prove(baseline, clamp_target)

    assert proof.baseline_passed is True
    assert proof.mutated_failed is True
    assert len(proof.mutated_failed_tests) == 2
    assert proof.gold_restored_passed is True
    assert proof.is_valid is True
    assert "+    if value < low:" in gold_diff

    # Baseline workspace must remain completely clean after worktree cleanup
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=baseline.local_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert status == ""


def test_mutate_and_prove_marks_untested_target_invalid(tmp_path: Path) -> None:
    origin = _create_committed_repo(tmp_path / "origin_dead")
    baseline = ingest_and_verify(
        repo_url=str(origin),
        workspace_root=tmp_path / "workspaces",
        repo_name="dead-sample",
    )

    targets = mine_targets(baseline, require_test_reference=False)
    dead_target = next(t for t in targets if t.symbol_name == "dead_code")

    _, proof = mutate_and_prove(baseline, dead_target)

    assert proof.mutated_failed is False
    assert proof.mutated_failed_tests == []
    assert proof.is_valid is False
