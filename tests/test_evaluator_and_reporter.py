"""Unit and integration tests for Phase 5 Evaluator, Reporter, and CLI."""

from __future__ import annotations

import subprocess
from pathlib import Path

from task_factory.cli import run_factory
from task_factory.evaluator import classify_failure, evaluate_model_on_task
from task_factory.ingest import ingest_and_verify
from task_factory.miner import mine_targets
from task_factory.mutator import mutate_and_prove
from task_factory.reporter import render_markdown_report, summarize_results
from task_factory.schemas import FailureCategory
from task_factory.spec_synth import build_generated_task


def _create_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "ops.py").write_text(
        '''
def multiply(a: int, b: int) -> int:
    """Return product of a and b."""
    result = a * b
    return result
'''.lstrip(),
        encoding="utf-8",
    )
    (repo_dir / "test_ops.py").write_text(
        """
from ops import multiply

def test_multiply() -> None:
    assert multiply(3, 4) == 12
    assert multiply(0, 5) == 0
""".lstrip(),
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    return repo_dir


def test_classify_failure_taxonomy() -> None:
    assert classify_failure("anything", timed_out=True) == FailureCategory.TIMEOUT
    assert classify_failure("SyntaxError: invalid syntax") == FailureCategory.SYNTAX_OR_IMPORT
    assert (
        classify_failure("TypeError: multiply() takes 1 positional argument but 2 were given")
        == FailureCategory.SIGNATURE_MISMATCH
    )
    assert classify_failure("NameError: name 'foo' is not defined") == FailureCategory.HALLUCINATED_API
    assert classify_failure("AssertionError: assert 7 == 12") == FailureCategory.LOGIC_OR_EDGE_CASE


def test_evaluate_model_pass_syntax_and_logic_failures(tmp_path: Path) -> None:
    origin = _create_repo(tmp_path / "origin_ops")
    baseline = ingest_and_verify(
        repo_url=str(origin),
        workspace_root=tmp_path / "workspaces",
        repo_name="ops-sample",
    )
    target = mine_targets(baseline)[0]
    gold_diff, proof = mutate_and_prove(baseline, target)
    task = build_generated_task("ops-001", baseline, target, gold_diff, proof)

    res_pass = evaluate_model_on_task(
        task,
        model_name="good-model",
        solver=lambda _t, _s: "def multiply(a: int, b: int) -> int:\n    return a * b\n",
    )
    assert res_pass.passed is True
    assert res_pass.failure_category == FailureCategory.PASS

    res_syntax = evaluate_model_on_task(
        task,
        model_name="syntax-model",
        solver=lambda _t, _s: "def multiply(a: int, b: int) -> int:\n    return (\n",
    )
    assert res_syntax.passed is False
    assert res_syntax.failure_category == FailureCategory.SYNTAX_OR_IMPORT

    res_logic = evaluate_model_on_task(
        task,
        model_name="buggy-model",
        solver=lambda _t, _s: "def multiply(a: int, b: int) -> int:\n    return a + b\n",
    )
    assert res_logic.passed is False
    assert res_logic.failure_category == FailureCategory.LOGIC_OR_EDGE_CASE

    summary = summarize_results([task], [res_pass, res_syntax, res_logic])
    assert summary["tasks_valid"] == 1
    report = render_markdown_report([task], [res_pass, res_syntax, res_logic])
    assert "good-model" in report
    assert "syntax_or_import" in report
    assert "logic_or_edge_case" in report


def test_run_factory_end_to_end_offline(tmp_path: Path) -> None:
    origin = _create_repo(tmp_path / "origin_cli")
    out_dir = tmp_path / "artifacts"
    tasks, results = run_factory(
        repo_url=str(origin),
        max_tasks=2,
        workspace_root=tmp_path / "workspaces",
        output_dir=out_dir,
    )

    assert len(tasks) == 1
    assert len(results) == 1
    assert results[0].passed is False
    assert (out_dir / "tasks.json").exists()
    assert (out_dir / "results.json").exists()
    assert (out_dir / "report.md").exists()
