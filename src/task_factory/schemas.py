"""Core Pydantic data contracts for the Reverse-Mutation Coding Task Factory.

Every pipeline stage communicates exclusively through these typed schemas so
outputs are deterministic, JSON-serializable, and strictly validated.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class DifficultyTier(str, Enum):
    """Controllable task complexity tiers for benchmarking model degradation."""

    TIER_1_ISOLATED = "tier_1_isolated"
    TIER_2_STATEFUL = "tier_2_stateful"
    TIER_3_MULTI_FILE = "tier_3_multi_file"


class FailureCategory(str, Enum):
    """Diagnostic taxonomy explaining *why* a model's patch failed."""

    PASS = "pass"
    SYNTAX_OR_IMPORT = "syntax_or_import"
    SIGNATURE_MISMATCH = "signature_mismatch"
    LOGIC_OR_EDGE_CASE = "logic_or_edge_case"
    HALLUCINATED_API = "hallucinated_api"
    TIMEOUT = "timeout"
    UNKNOWN = "unknown"


class RepoBaseline(BaseModel):
    """Verified baseline state of a target open-source repository."""

    repo_name: str = Field(..., min_length=1)
    repo_url: str = Field(..., min_length=1)
    commit_sha: str = Field(..., min_length=7, max_length=40)
    local_path: str = Field(..., min_length=1)
    test_command: list[str] = Field(..., min_length=1)
    total_tests: int = Field(..., ge=1)
    passed_tests: int = Field(..., ge=1)
    duration_seconds: float = Field(..., ge=0.0)
    verified_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def _baseline_must_be_green(self) -> RepoBaseline:
        if self.passed_tests != self.total_tests:
            raise ValueError(
                f"Baseline repo must be 100% green ({self.passed_tests}/{self.total_tests} passed)"
            )
        return self


class ExcisionTarget(BaseModel):
    """A candidate symbol or multi-file unit selected for surgical removal."""

    target_id: str = Field(..., min_length=1)
    file_path: str = Field(..., min_length=1)
    symbol_name: str = Field(..., min_length=1)
    symbol_kind: Literal["function", "method", "class", "multi_file"]
    tier: DifficultyTier
    start_line: int = Field(..., ge=1)
    end_line: int = Field(..., ge=1)
    signature: str = Field(..., min_length=1)
    related_test_files: list[str] = Field(default_factory=list)
    dependency_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _valid_line_range(self) -> ExcisionTarget:
        if self.end_line < self.start_line:
            raise ValueError(
                f"end_line ({self.end_line}) cannot be less than start_line ({self.start_line})"
            )
        return self


class ValidationProof(BaseModel):
    """Automated Red->Green proof that a mutated task is real and solvable."""

    baseline_passed: bool
    mutated_failed: bool
    mutated_failed_tests: list[str] = Field(default_factory=list)
    gold_restored_passed: bool
    is_valid: bool = False
    proof_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def _enforce_validity_invariant(self) -> ValidationProof:
        computed_valid = (
            self.baseline_passed
            and self.mutated_failed
            and len(self.mutated_failed_tests) > 0
            and self.gold_restored_passed
        )
        if self.is_valid and not computed_valid:
            raise ValueError(
                "ValidationProof cannot be marked valid unless baseline passed, "
                "mutated repo failed >=1 test, and restoring gold patch passed."
            )
        self.is_valid = computed_valid
        return self


class GeneratedTask(BaseModel):
    """Complete, self-contained benchmark task ready for model evaluation."""

    task_id: str = Field(..., min_length=1)
    baseline: RepoBaseline
    target: ExcisionTarget
    issue_title: str = Field(..., min_length=5)
    issue_description: str = Field(..., min_length=20)
    gold_patch_diff: str = Field(..., min_length=1)
    validation_proof: ValidationProof
    ambiguity_score: float = Field(..., ge=0.0, le=1.0)
    ambiguity_notes: list[str] = Field(default_factory=list)


class ModelEvalResult(BaseModel):
    """Structured evaluation outcome for a single model run on a GeneratedTask."""

    task_id: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    tier: DifficultyTier
    passed: bool
    failure_category: FailureCategory
    tests_passed: int = Field(..., ge=0)
    tests_total: int = Field(..., ge=1)
    duration_seconds: float = Field(..., ge=0.0)
    error_excerpt: str = ""
    generated_patch_diff: str = ""
