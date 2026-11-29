"""Phase 5: Diagnostic Scorecard & Artifact Reporter.

Aggregates ``GeneratedTask`` validation evidence and ``ModelEvalResult`` runs
into structured JSON artifacts and a clear Markdown evaluation report.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from task_factory.schemas import (
    DifficultyTier,
    FailureCategory,
    GeneratedTask,
    ModelEvalResult,
)


def summarize_results(
    tasks: list[GeneratedTask],
    results: list[ModelEvalResult],
) -> dict[str, Any]:
    """Compute aggregate validity, tier pass rates, and failure taxonomy counts."""
    valid_tasks = sum(1 for t in tasks if t.validation_proof.is_valid)
    avg_ambiguity = (
        round(sum(t.ambiguity_score for t in tasks) / len(tasks), 3) if tasks else 0.0
    )

    by_model_tier: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"passed": 0, "total": 0})
    )
    failure_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for res in results:
        bucket = by_model_tier[res.model_name][res.tier.value]
        bucket["total"] += 1
        if res.passed:
            bucket["passed"] += 1
        else:
            failure_counts[res.model_name][res.failure_category.value] += 1

    return {
        "tasks_total": len(tasks),
        "tasks_valid": valid_tasks,
        "avg_ambiguity_score": avg_ambiguity,
        "by_model_tier": {m: dict(tiers) for m, tiers in by_model_tier.items()},
        "failure_taxonomy": {m: dict(cnt) for m, cnt in failure_counts.items()},
    }


def render_markdown_report(
    tasks: list[GeneratedTask],
    results: list[ModelEvalResult],
) -> str:
    """Render a judge-ready Markdown diagnostic report."""
    summary = summarize_results(tasks, results)
    lines = [
        "# PatchForge Evaluation Report",
        "",
        "## 1. Task Factory Validity Evidence",
        f"- **Generated Tasks:** {summary['tasks_total']}",
        f"- **Red→Green Proven Valid:** {summary['tasks_valid']} / {summary['tasks_total']}",
        f"- **Average Ambiguity Score:** {summary['avg_ambiguity_score']} / 1.0",
        "",
        "## 2. Model Pass Rate by Difficulty Tier",
        "| Model | Tier 1 (Isolated) | Tier 2 (Stateful) | Tier 3 (Multi-File) | Overall |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for model_name, tiers in sorted(summary["by_model_tier"].items()):
        cells: list[str] = []
        overall_p = 0
        overall_t = 0
        for tier in (
            DifficultyTier.TIER_1_ISOLATED.value,
            DifficultyTier.TIER_2_STATEFUL.value,
            DifficultyTier.TIER_3_MULTI_FILE.value,
        ):
            stat = tiers.get(tier, {"passed": 0, "total": 0})
            p, t = stat["passed"], stat["total"]
            overall_p += p
            overall_t += t
            pct = f"{(100 * p / t):.0f}%" if t else "—"
            cells.append(f"{p}/{t} ({pct})" if t else "—")
        overall_pct = f"{(100 * overall_p / overall_t):.0f}%" if overall_t else "—"
        lines.append(
            f"| `{model_name}` | {cells[0]} | {cells[1]} | {cells[2]} | **{overall_p}/{overall_t} ({overall_pct})** |"
        )

    lines.extend(["", "## 3. Failure Taxonomy Breakdown"])
    if not any(summary["failure_taxonomy"].values()):
        lines.append("No failures recorded across evaluated models.")
    else:
        lines.append("| Model | Category | Count |")
        lines.append("| :--- | :--- | :---: |")
        for model_name, counts in sorted(summary["failure_taxonomy"].items()):
            for cat in FailureCategory:
                if counts.get(cat.value, 0) > 0:
                    lines.append(f"| `{model_name}` | `{cat.value}` | {counts[cat.value]} |")

    return "\n".join(lines) + "\n"


def write_artifacts(
    output_dir: Path | str,
    tasks: list[GeneratedTask],
    results: list[ModelEvalResult],
) -> tuple[Path, Path, Path]:
    """Persist ``tasks.json``, ``results.json``, and ``report.md`` to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tasks_path = out / "tasks.json"
    results_path = out / "results.json"
    report_path = out / "report.md"

    tasks_path.write_text(
        json.dumps([t.model_dump(mode="json") for t in tasks], indent=2),
        encoding="utf-8",
    )
    results_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in results], indent=2),
        encoding="utf-8",
    )
    report_path.write_text(render_markdown_report(tasks, results), encoding="utf-8")
    return tasks_path, results_path, report_path
