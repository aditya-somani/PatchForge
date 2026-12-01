"""Unit tests for the Harbor v0.25.x standardized task package exporter."""

from __future__ import annotations

import tomllib
from pathlib import Path

from task_factory.harbor import _invert_unified_diff, export_harbor_suite
from task_factory.schemas import (
    DifficultyTier,
    ExcisionTarget,
    GeneratedTask,
    RepoBaseline,
    ValidationProof,
)


def _sample_task() -> GeneratedTask:
    return GeneratedTask(
        task_id="click-001",
        baseline=RepoBaseline(
            repo_name="click",
            repo_url="https://github.com/pallets/click.git",
            commit_sha="1234567890abcdef1234567890abcdef12345678",
            local_path="workspaces/click",
            test_command=["pytest", "-q"],
            total_tests=100,
            passed_tests=100,
            duration_seconds=2.5,
        ),
        target=ExcisionTarget(
            target_id="click::src/click/utils.py::format_filename",
            file_path="src/click/utils.py",
            symbol_name="format_filename",
            symbol_kind="function",
            tier=DifficultyTier.TIER_1_ISOLATED,
            start_line=10,
            end_line=20,
            signature="def format_filename(filename: str) -> str:",
            related_test_files=["tests/test_utils.py"],
            dependency_count=1,
        ),
        issue_title="Implement format_filename in src/click/utils.py",
        issue_description="Implement `format_filename(filename)` to format paths cleanly.",
        gold_patch_diff=(
            "--- a/src/click/utils.py\n"
            "+++ b/src/click/utils.py\n"
            "@@ -10,3 +10,4 @@\n"
            " def format_filename(filename: str) -> str:\n"
            "-    raise NotImplementedError()\n"
            "+    return str(filename)\n"
        ),
        validation_proof=ValidationProof(
            baseline_passed=True,
            mutated_failed=True,
            mutated_failed_tests=["tests/test_utils.py::test_format_filename"],
            gold_restored_passed=True,
        ),
        ambiguity_score=1.0,
        ambiguity_notes=[],
    )


def test_invert_unified_diff_swaps_add_and_remove() -> None:
    gold = (
        "--- a/f.py\n"
        "+++ b/f.py\n"
        "@@ -10,3 +10,4 @@\n"
        " def f():\n"
        "-    raise NotImplementedError()\n"
        "+    return 42\n"
    )
    stub = _invert_unified_diff(gold)
    assert "@@ -10,4 +10,3 @@" in stub
    assert "+    raise NotImplementedError()" in stub
    assert "-    return 42" in stub


def test_export_harbor_suite_creates_standard_layout(tmp_path: Path) -> None:
    task = _sample_task()
    dirs = export_harbor_suite([task], tmp_path / "harbor_tasks")
    assert len(dirs) == 1
    root = dirs[0]

    assert (root / "task.toml").is_file()
    assert (root / "instruction.md").is_file()
    assert (root / "environment" / "Dockerfile").is_file()
    assert (root / "environment" / "stub.patch").is_file()
    assert (root / "solution" / "solve.sh").is_file()
    assert (root / "tests" / "test.sh").is_file()

    parsed_toml = tomllib.loads((root / "task.toml").read_text(encoding="utf-8"))
    assert parsed_toml["metadata"]["task_id"] == "click-001"
    assert parsed_toml["metadata"]["difficulty"] == "easy"
    assert parsed_toml["metadata"]["commit_sha"] == task.baseline.commit_sha

    # Ensure LF line endings for bash scripts
    assert b"\r\n" not in (root / "solution" / "solve.sh").read_bytes()
    assert b"\r\n" not in (root / "tests" / "test.sh").read_bytes()
    assert "/logs/verifier/reward.txt" in (root / "tests" / "test.sh").read_text(encoding="utf-8")
