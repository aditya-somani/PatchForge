"""Unit tests for Phase 2 AST Target Miner & Difficulty Tiering."""

from __future__ import annotations

from pathlib import Path

from task_factory.miner import mine_targets
from task_factory.schemas import DifficultyTier, RepoBaseline


def _make_sample_repo(root: Path) -> RepoBaseline:
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)

    (root / "src" / "math_ops.py").write_text(
        '''
def clamp(value: float, low: float, high: float) -> float:
    """Clamp value between low and high."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def untested_helper(x: int) -> int:
    y = x + 1
    return y * 2


class Counter:
    def __init__(self, start: int = 0) -> None:
        self.value = start

    def increment(self, step: int = 1) -> int:
        self.value += step
        return self.value
'''.lstrip(),
        encoding="utf-8",
    )

    (root / "tests" / "test_math.py").write_text(
        """
from src.math_ops import Counter, clamp

def test_clamp() -> None:
    assert clamp(15, 0, 10) == 10

def test_counter() -> None:
    c = Counter(1)
    assert c.increment(2) == 3
""".lstrip(),
        encoding="utf-8",
    )

    (root / "tests" / "test_integration.py").write_text(
        """
from src.math_ops import clamp

def test_clamp_negative() -> None:
    assert clamp(-5, 0, 10) == 0
""".lstrip(),
        encoding="utf-8",
    )

    return RepoBaseline(
        repo_name="sample-repo",
        repo_url="https://example.com/sample-repo.git",
        commit_sha="1234567890abcdef",
        local_path=str(root),
        test_command=["pytest"],
        total_tests=3,
        passed_tests=3,
        duration_seconds=0.1,
    )


def test_mine_targets_extracts_tiers_and_filters_untested(tmp_path: Path) -> None:
    baseline = _make_sample_repo(tmp_path / "repo")
    targets = mine_targets(baseline)

    names = [t.symbol_name for t in targets]
    assert "untested_helper" not in names
    assert "clamp" in names
    assert "Counter.increment" in names

    by_name = {t.symbol_name: t for t in targets}

    # Counter.increment is a class method referenced in 1 test file -> Tier 2
    assert by_name["Counter.increment"].tier == DifficultyTier.TIER_2_STATEFUL
    assert by_name["Counter.increment"].signature == "def increment(self, step: int=1) -> int:"

    # clamp is referenced across 2 test files -> Tier 3
    assert by_name["clamp"].tier == DifficultyTier.TIER_3_MULTI_FILE
    assert by_name["clamp"].related_test_files == [
        "tests/test_integration.py",
        "tests/test_math.py",
    ]


def test_mine_targets_can_include_isolated_tier_1(tmp_path: Path) -> None:
    repo = tmp_path / "repo_t1"
    (repo / "app.py").parent.mkdir(parents=True, exist_ok=True)
    (repo / "app.py").write_text(
        "def square(n: int) -> int:\n    result = n * n\n    return result\n",
        encoding="utf-8",
    )
    (repo / "test_app.py").write_text(
        "from app import square\n\ndef test_square() -> None:\n    assert square(4) == 16\n",
        encoding="utf-8",
    )
    baseline = RepoBaseline(
        repo_name="t1-repo",
        repo_url="https://example.com/t1.git",
        commit_sha="abcdef1234567",
        local_path=str(repo),
        test_command=["pytest"],
        total_tests=1,
        passed_tests=1,
        duration_seconds=0.1,
    )

    targets = mine_targets(baseline)
    assert len(targets) == 1
    assert targets[0].tier == DifficultyTier.TIER_1_ISOLATED
    assert targets[0].signature == "def square(n: int) -> int:"
