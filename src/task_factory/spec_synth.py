"""Phase 4: Spec Synthesizer & Ambiguity Auditor.

Converts a proven ``(RepoBaseline, ExcisionTarget, gold_patch_diff, ValidationProof)``
into a realistic GitHub-style issue ticket (``GeneratedTask``) and audits the
prompt for completeness (parameters, exceptions, file/symbol grounding) and
implementation leakage.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from task_factory.schemas import (
    ExcisionTarget,
    GeneratedTask,
    RepoBaseline,
    ValidationProof,
)

SpecGeneratorFn = Callable[["TaskContext"], tuple[str, str]]

_EXCEPTION_RE = re.compile(r"\b([A-Z][A-Za-z0-9]+(?:Error|Exception))\b")


@dataclass(frozen=True)
class TaskContext:
    """Extracted non-leaking context used to synthesize and audit an issue spec."""

    baseline: RepoBaseline
    target: ExcisionTarget
    parameters: list[str]
    docstring: str
    failing_test_snippets: list[str]
    expected_exceptions: list[str]


def _extract_parameters(signature: str) -> list[str]:
    """Parse parameter names (excluding ``self`` / ``cls``) from a signature string."""
    try:
        mod = ast.parse(f"{signature}\n    pass")
        fn = mod.body[0]
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return []
        all_args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
        params = [a.arg for a in all_args if a.arg not in ("self", "cls")]
        if fn.args.vararg:
            params.append(fn.args.vararg.arg)
        if fn.args.kwarg:
            params.append(fn.args.kwarg.arg)
        return params
    except SyntaxError:
        return []


def _extract_target_docstring(repo_root: Path, target: ExcisionTarget) -> str:
    """Read the target symbol's docstring from the baseline repo if present."""
    src_path = repo_root / target.file_path
    if not src_path.exists():
        return ""
    try:
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    except (SyntaxError, UnicodeDecodeError):
        return ""

    symbol = target.symbol_name
    if "." in symbol:
        cls_name, method_name = symbol.split(".", 1)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == method_name:
                        return ast.get_docstring(child) or ""
    else:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == symbol:
                return ast.get_docstring(node) or ""
    return ""


def _extract_failing_test_snippets(
    repo_root: Path, failed_test_ids: list[str]
) -> tuple[list[str], list[str]]:
    """Extract source code of failing test functions and any expected exception types."""
    snippets: list[str] = []
    exceptions: set[str] = set()
    seen_keys: set[tuple[str, str]] = set()

    for node_id in failed_test_ids:
        parts = node_id.split("::")
        rel_file = parts[0]
        test_fn_name = parts[-1].split("[", 1)[0] if len(parts) > 1 else ""
        key = (rel_file, test_fn_name)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        test_path = repo_root / rel_file
        if not test_path.exists():
            continue
        try:
            source = test_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(test_path))
        except (SyntaxError, UnicodeDecodeError):
            continue

        lines = source.splitlines()
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == test_fn_name
                and node.end_lineno is not None
            ):
                snippet = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                snippets.append(f"# {node_id}\n{snippet}")
                exceptions.update(_EXCEPTION_RE.findall(snippet))
                break

    return snippets, sorted(exceptions)


def extract_task_context(
    baseline: RepoBaseline,
    target: ExcisionTarget,
    validation_proof: ValidationProof,
) -> TaskContext:
    """Gather signature, docstring, and failing test expectations for spec generation."""
    repo_root = Path(baseline.local_path).resolve()
    params = _extract_parameters(target.signature)
    docstring = _extract_target_docstring(repo_root, target)
    snippets, exceptions = _extract_failing_test_snippets(
        repo_root, validation_proof.mutated_failed_tests
    )
    return TaskContext(
        baseline=baseline,
        target=target,
        parameters=params,
        docstring=docstring,
        failing_test_snippets=snippets,
        expected_exceptions=exceptions,
    )


def _deterministic_spec(ctx: TaskContext) -> tuple[str, str]:
    """Build a structured, unambiguous GitHub-issue spec without requiring an LLM."""
    t = ctx.target
    title = f"Implement `{t.symbol_name}` in `{t.file_path}`"

    sections = [
        f"## Feature Request: `{t.symbol_name}`",
        f"**Target File:** `{t.file_path}`  ",
        f"**Difficulty Tier:** `{t.tier.value}`",
        "",
        "### Required Signature",
        f"```python\n{t.signature}\n```",
    ]

    if ctx.docstring:
        sections.extend(["", "### Specification", ctx.docstring])

    if ctx.parameters:
        param_list = ", ".join(f"`{p}`" for p in ctx.parameters)
        sections.extend(["", "### Parameters", f"Must accept and handle: {param_list}."])

    if ctx.expected_exceptions:
        exc_list = ", ".join(f"`{e}`" for e in ctx.expected_exceptions)
        sections.extend(
            ["", "### Error Handling", f"Ensure invalid inputs raise {exc_list} where expected."]
        )

    if ctx.failing_test_snippets:
        sections.extend(
            [
                "",
                "### Acceptance Criteria (Observed Behavior)",
                "The implementation must satisfy the following test expectations:",
                "```python",
                *ctx.failing_test_snippets[:3],
                "```",
            ]
        )

    return title, "\n".join(sections)


def audit_spec_ambiguity(
    ctx: TaskContext,
    issue_description: str,
    gold_patch_diff: str,
) -> tuple[float, list[str]]:
    """Score prompt clarity in ``[0.0, 1.0]`` and flag missing details or code leaks."""
    notes: list[str] = []
    score = 0.0
    desc_lower = issue_description.lower()

    # 1. File & symbol grounding (0.25)
    short_symbol = ctx.target.symbol_name.split(".")[-1].lower()
    if ctx.target.file_path.lower() in desc_lower and short_symbol in desc_lower:
        score += 0.25
    else:
        notes.append("Missing explicit target file path or symbol name.")

    # 2. Parameter coverage (0.25)
    missing_params = [p for p in ctx.parameters if p.lower() not in desc_lower]
    if not missing_params:
        score += 0.25
    else:
        notes.append(f"Parameters not mentioned in spec: {', '.join(missing_params)}")

    # 3. Exception / edge-case coverage (0.25)
    missing_excs = [e for e in ctx.expected_exceptions if e not in issue_description]
    if not missing_excs:
        score += 0.25
    else:
        notes.append(f"Expected exceptions not mentioned in spec: {', '.join(missing_excs)}")

    # 4. No verbatim implementation leak from gold_patch_diff (0.25)
    leaked_lines: list[str] = []
    for line in gold_patch_diff.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        code = line[1:].strip()
        if len(code) < 16 or code.startswith(("def ", "async def ", '"""', "'''", "#")):
            continue
        if code in issue_description:
            leaked_lines.append(code)

    if not leaked_lines:
        score += 0.25
    else:
        notes.append(f"Implementation leak detected ({len(leaked_lines)} gold line(s) in spec).")

    return round(score, 2), notes


def build_generated_task(
    task_id: str,
    baseline: RepoBaseline,
    target: ExcisionTarget,
    gold_patch_diff: str,
    validation_proof: ValidationProof,
    spec_generator: SpecGeneratorFn | None = None,
) -> GeneratedTask:
    """Synthesize and audit a complete ``GeneratedTask`` from a validated mutation."""
    if not validation_proof.is_valid:
        raise ValueError(
            f"Cannot build GeneratedTask for {target.target_id!r}: ValidationProof is not valid."
        )

    ctx = extract_task_context(baseline, target, validation_proof)
    generator = spec_generator or _deterministic_spec
    issue_title, issue_description = generator(ctx)
    ambiguity_score, ambiguity_notes = audit_spec_ambiguity(
        ctx, issue_description, gold_patch_diff
    )

    return GeneratedTask(
        task_id=task_id,
        baseline=baseline,
        target=target,
        issue_title=issue_title,
        issue_description=issue_description,
        gold_patch_diff=gold_patch_diff,
        validation_proof=validation_proof,
        ambiguity_score=ambiguity_score,
        ambiguity_notes=ambiguity_notes,
    )
