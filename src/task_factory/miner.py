"""Phase 2: AST Target Miner & Difficulty Tiering.

Parses a verified Python repository using the standard-library ``ast`` module,
maps candidate functions and methods to the test files that reference them,
and classifies each candidate into Difficulty Tiers (Tier 1–3).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable

from task_factory.schemas import DifficultyTier, ExcisionTarget, RepoBaseline

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "build",
    "dist",
    "node_modules",
}


def _is_test_file(rel_path: Path) -> bool:
    name = rel_path.name
    return (
        "tests" in rel_path.parts
        or "test" in rel_path.parts
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def _iter_python_files(repo_root: Path) -> tuple[list[Path], list[Path]]:
    """Split repository Python files into ``(source_files, test_files)``."""
    sources: list[Path] = []
    tests: list[Path] = []

    for path in sorted(repo_root.rglob("*.py")):
        rel = path.relative_to(repo_root)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        if _is_test_file(rel):
            tests.append(path)
        elif path.name != "setup.py":
            sources.append(path)

    return sources, tests


def _collect_test_references(repo_root: Path, test_files: Iterable[Path]) -> dict[str, list[str]]:
    """Map symbol names (functions/classes/methods) to test files that reference them."""
    refs: dict[str, set[str]] = {}
    for test_path in test_files:
        rel_str = test_path.relative_to(repo_root).as_posix()
        try:
            tree = ast.parse(test_path.read_text(encoding="utf-8"), filename=str(test_path))
        except (SyntaxError, UnicodeDecodeError):
            continue

        names_in_file: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names_in_file.add(node.id)
            elif isinstance(node, ast.Attribute):
                names_in_file.add(node.attr)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    names_in_file.add(alias.name)

        for name in names_in_file:
            refs.setdefault(name, set()).add(rel_str)

    return {name: sorted(paths) for name, paths in refs.items()}


def _extract_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Build a clean, single-line function/method signature without its body."""
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args_str = ast.unparse(node.args)
    ret_str = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({args_str}){ret_str}:"


def _count_body_dependencies(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """Estimate internal complexity by counting distinct non-local calls/attributes."""
    local_params = {arg.arg for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
    if node.args.vararg:
        local_params.add(node.args.vararg.arg)
    if node.args.kwarg:
        local_params.add(node.args.kwarg.arg)

    deps: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Name) and child.func.id not in local_params:
                deps.add(child.func.id)
            elif isinstance(child.func, ast.Attribute):
                deps.add(child.func.attr)
        elif isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name):
            if child.value.id == "self":
                deps.add(f"self.{child.attr}")
    return len(deps)


def _classify_tier(
    symbol_kind: str,
    dependency_count: int,
    related_test_count: int,
) -> DifficultyTier:
    """Classify a target into Tier 1 (isolated), Tier 2 (stateful), or Tier 3 (multi-file)."""
    if dependency_count >= 7 or related_test_count >= 2:
        return DifficultyTier.TIER_3_MULTI_FILE
    if symbol_kind == "method" or dependency_count >= 3:
        return DifficultyTier.TIER_2_STATEFUL
    return DifficultyTier.TIER_1_ISOLATED


def mine_targets(
    baseline: RepoBaseline,
    min_body_lines: int = 2,
    require_test_reference: bool = True,
) -> list[ExcisionTarget]:
    """Scan a verified ``RepoBaseline`` and return ranked ``ExcisionTarget`` candidates.

    Args:
        baseline: Verified baseline repository metadata.
        min_body_lines: Minimum line span (``end_lineno - lineno``) to skip 1-line trivial stubs.
        require_test_reference: If True, only keep symbols referenced in at least one test file.

    Returns:
        Deterministically sorted list of ``ExcisionTarget`` candidates.
    """
    repo_root = Path(baseline.local_path).resolve()
    source_files, test_files = _iter_python_files(repo_root)
    test_refs = _collect_test_references(repo_root, test_files)

    targets: list[ExcisionTarget] = []

    for src_path in source_files:
        rel_path = src_path.relative_to(repo_root).as_posix()
        try:
            tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        except (SyntaxError, UnicodeDecodeError):
            continue

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                candidates = [(node, "function", node.name)]
            elif isinstance(node, ast.ClassDef):
                candidates = [
                    (child, "method", f"{node.name}.{child.name}")
                    for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and not (child.name.startswith("__") and child.name.endswith("__"))
                ]
            else:
                continue

            for fn_node, kind, qual_name in candidates:
                if fn_node.end_lineno is None:
                    continue
                if (fn_node.end_lineno - fn_node.lineno) < min_body_lines:
                    continue

                lookup_name = fn_node.name
                related_tests = test_refs.get(lookup_name, [])
                if kind == "method":
                    class_name = qual_name.split(".", 1)[0]
                    related_tests = sorted(set(related_tests) | set(test_refs.get(class_name, [])))

                if require_test_reference and not related_tests:
                    continue

                dep_count = _count_body_dependencies(fn_node)
                tier = _classify_tier(kind, dep_count, len(related_tests))
                target_id = f"{baseline.repo_name}::{rel_path}::{qual_name}"

                targets.append(
                    ExcisionTarget(
                        target_id=target_id,
                        file_path=rel_path,
                        symbol_name=qual_name,
                        symbol_kind=kind,
                        tier=tier,
                        start_line=fn_node.lineno,
                        end_line=fn_node.end_lineno,
                        signature=_extract_signature(fn_node),
                        related_test_files=related_tests,
                        dependency_count=dep_count,
                    )
                )

    tier_order = {
        DifficultyTier.TIER_1_ISOLATED: 0,
        DifficultyTier.TIER_2_STATEFUL: 1,
        DifficultyTier.TIER_3_MULTI_FILE: 2,
    }
    targets.sort(key=lambda t: (tier_order[t.tier], -len(t.related_test_files), t.target_id))
    return targets
