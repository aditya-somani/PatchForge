"""End-to-end CLI entrypoint for PatchForge (Coding Task Factory)."""

from __future__ import annotations

import argparse
from pathlib import Path

from task_factory.evaluator import evaluate_model_on_task
from task_factory.harbor import export_harbor_suite
from task_factory.ingest import ingest_and_verify
from task_factory.llm_client import (
    DEFAULT_GROQ_MODEL,
    GroqKeyPool,
    make_groq_patch_solver,
    make_groq_spec_generator,
)
from task_factory.miner import mine_targets
from task_factory.mutator import mutate_and_prove
from task_factory.reporter import render_markdown_report, write_artifacts
from task_factory.schemas import GeneratedTask, ModelEvalResult
from task_factory.spec_synth import build_generated_task


def run_factory(
    repo_url: str,
    max_tasks: int = 5,
    workspace_root: Path | str = "workspaces",
    output_dir: Path | str = "artifacts",
    isolated_venv: bool = False,
    use_groq: bool = False,
    groq_models: list[str] | None = None,
) -> tuple[list[GeneratedTask], list[ModelEvalResult]]:
    """Run the full 5-phase PatchForge pipeline on ``repo_url``."""
    models = groq_models or [DEFAULT_GROQ_MODEL]
    baseline = ingest_and_verify(
        repo_url=repo_url,
        workspace_root=workspace_root,
        isolated_venv=isolated_venv,
    )
    candidates = mine_targets(baseline)

    spec_gen = None
    pool: GroqKeyPool | None = None
    if use_groq:
        pool = GroqKeyPool()
        spec_gen = make_groq_spec_generator(pool, model=models[-1])

    tasks: list[GeneratedTask] = []
    for idx, target in enumerate(candidates):
        if len(tasks) >= max_tasks:
            break
        gold_diff, proof = mutate_and_prove(baseline, target)
        if not proof.is_valid:
            continue
        task = build_generated_task(
            task_id=f"{baseline.repo_name}-{idx + 1:03d}",
            baseline=baseline,
            target=target,
            gold_patch_diff=gold_diff,
            validation_proof=proof,
            spec_generator=spec_gen,
        )
        tasks.append(task)

    results: list[ModelEvalResult] = []
    if use_groq and pool is not None:
        for model_id in models:
            solver = make_groq_patch_solver(pool, model=model_id)
            for task in tasks:
                results.append(evaluate_model_on_task(task, model_name=model_id, solver=solver))
    else:
        # Offline sanity check: evaluate the untouched stub (proves failure detection works)
        for task in tasks:
            results.append(
                evaluate_model_on_task(
                    task,
                    model_name="stub-baseline",
                    solver=lambda _t, stubbed: stubbed,
                )
            )

    write_artifacts(output_dir, tasks, results)
    export_harbor_suite(tasks, Path(output_dir) / "harbor_tasks")
    return tasks, results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="patchforge",
        description="PatchForge: Reverse-Mutation Coding Task Factory",
    )
    parser.add_argument("--repo", required=True, help="Git URL or local path to target Python repo")
    parser.add_argument("--max-tasks", type=int, default=5, help="Max validated tasks to generate")
    parser.add_argument("--workspace", default="workspaces", help="Directory for cloned repos")
    parser.add_argument("--output", default="artifacts", help="Directory for JSON & Markdown outputs")
    parser.add_argument("--isolated-venv", action="store_true", help="Provision per-repo .venv")
    parser.add_argument("--use-groq", action="store_true", help="Use GroqKeyPool from .env / env")
    parser.add_argument(
        "--models",
        default=DEFAULT_GROQ_MODEL,
        help="Comma-separated Groq model IDs to benchmark",
    )
    args = parser.parse_args(argv)

    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    tasks, results = run_factory(
        repo_url=args.repo,
        max_tasks=args.max_tasks,
        workspace_root=args.workspace,
        output_dir=args.output,
        isolated_venv=args.isolated_venv,
        use_groq=args.use_groq,
        groq_models=model_list,
    )
    print(render_markdown_report(tasks, results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
