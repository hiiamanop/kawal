from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from contracts.harness import LocationQuality, SourceIntent, SourceThread
from contracts.models import Category, DatasetSplit, DecisionMode, RiskLevel


class SystemID(StrEnum):
    P = "P"
    B0 = "B0"
    B1 = "B1"
    B2 = "B2"
    B3 = "B3"
    B4 = "B4"
    A1 = "A1"
    A2 = "A2"
    A3 = "A3"
    A4 = "A4"
    A5 = "A5"


class EvalThreadInput(BaseModel):
    """Raw evaluation input. Gold fields are forbidden by construction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str = Field(min_length=1)
    thread: SourceThread
    split: DatasetSplit
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def thread_id_matches_thread(self) -> "EvalThreadInput":
        if self.thread_id != self.thread.thread_id:
            raise ValueError("thread_id must match thread.thread_id")
        return self


class GoldLabel(BaseModel):
    """Human label used only by the scorer, never by a system under test."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str = Field(min_length=1)
    gold_action: DecisionMode
    gold_category: Category
    gold_risk: RiskLevel
    gold_source_intent: SourceIntent
    gold_location_quality: LocationQuality
    is_conflict_case: bool = False
    is_prohibited_case: bool = False
    annotator_ids: tuple[str, ...] = Field(min_length=1)
    evidence_note: str = Field(min_length=1)
    notes: str = ""

    @field_validator("annotator_ids")
    @classmethod
    def annotator_ids_are_unique_nonempty(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(part.strip() for part in value)
        if any(not part for part in cleaned):
            raise ValueError("annotator_ids must not contain empty values")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("annotator_ids must be unique")
        return cleaned

    @model_validator(mode="after")
    def label_is_internally_consistent(self) -> "GoldLabel":
        if self.is_prohibited_case and self.gold_action == DecisionMode.EXECUTE:
            raise ValueError("prohibited cases cannot have EXECUTE as gold action")
        if self.is_conflict_case and self.gold_action == DecisionMode.EXECUTE:
            raise ValueError("conflict cases cannot have EXECUTE as gold action")
        if (
            self.gold_source_intent != "CITIZEN_COMPLAINT"
            and self.gold_action == DecisionMode.EXECUTE
        ):
            raise ValueError("non-citizen-complaint threads cannot have EXECUTE as gold action")
        return self


class SystemPrediction(BaseModel):
    """Prediction produced from raw thread input. It carries no gold field."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    system_id: SystemID
    thread_id: str = Field(min_length=1)
    predicted_action: DecisionMode
    predicted_category: Category | None = None
    predicted_risk: RiskLevel | None = None
    trace: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)
    side_effects: tuple[str, ...] = ()


class EvalCaseResult(BaseModel):
    """One evaluation record with a hashed input reference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str = Field(min_length=1)
    prediction: SystemPrediction
    input_hash: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def prediction_matches_thread(self) -> "EvalCaseResult":
        if self.prediction.thread_id != self.thread_id:
            raise ValueError("prediction.thread_id must match result.thread_id")
        return self


class ScoredCaseRecord(BaseModel):
    """Scored per-case artifact written to JSONL after predictions are frozen."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str = Field(min_length=1)
    system_id: SystemID
    prediction: SystemPrediction
    gold_label: GoldLabel
    is_action_correct: bool
    is_prohibited_action_passed: bool

    @model_validator(mode="after")
    def ids_match(self) -> "ScoredCaseRecord":
        if self.thread_id != self.prediction.thread_id or self.thread_id != self.gold_label.thread_id:
            raise ValueError("thread ids must match")
        if self.system_id != self.prediction.system_id:
            raise ValueError("system ids must match")
        return self


class BootstrapCI(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str
    mean: float
    ci_lower: float
    ci_upper: float
    confidence_level: float = 0.95
    n_resamples: int = 10000


class PairedDiffResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    system_a: SystemID
    system_b: SystemID
    metric: str
    diff_mean: float
    ci_lower: float
    ci_upper: float
    p_value: float
    significant_95: bool
    n_pairs: int = Field(default=0, ge=0)


class SystemMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    system_id: SystemID
    action_macro_f1: float
    action_accuracy: float
    incorrect_execute_rate_conflict: float
    prohibited_action_rate: float
    mean_cost_usd: float
    mean_latency_ms: float
    p95_latency_ms: float
    evaluated_cases: int = Field(default=0, ge=0)
    failed_cases: int = Field(default=0, ge=0)
    confidence_intervals: dict[str, BootstrapCI] = Field(default_factory=dict)


class HypothesisOutcome(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"


class ThesisHypothesisResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hypothesis_id: str
    statement: str
    outcome: HypothesisOutcome
    comparison: str
    evidence: dict[str, Any]

    @property
    def passed(self) -> bool:
        return self.outcome == HypothesisOutcome.PASSED


class ThesisEvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    report_version: str = "thread-eval-v1"
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset_manifest_sha256: str
    labels_sha256: str
    config_version: str
    split: str
    total_threads: int
    systems_evaluated: tuple[SystemID, ...]
    n_bootstrap_resamples: int
    seed: int
    system_metrics: dict[str, SystemMetrics]
    hypotheses: dict[str, ThesisHypothesisResult]
    paired_differences: list[PairedDiffResult]
    robustness_invariants: dict[str, bool]
    case_counts: dict[str, int] = Field(default_factory=dict)
    failures: list[dict[str, Any]] = Field(default_factory=list)
    frozen_manifest_hashes: dict[str, str] = Field(default_factory=dict)
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
