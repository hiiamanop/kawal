from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from contracts.harness import SourceThread, ThreadPost
from contracts.models import Category, DatasetSplit, DecisionMode, RiskLevel
from services.evaluation.contracts import (
    EvalCaseResult,
    EvalThreadInput,
    GoldLabel,
    SystemID,
    SystemPrediction,
)


def _thread(thread_id: str = "thread-1") -> SourceThread:
    return SourceThread(
        thread_id=thread_id,
        root_post_id=thread_id,
        url=f"https://x.com/warga/status/{thread_id}",
        posts=(
            ThreadPost(
                post_id=thread_id,
                author_handle="warga",
                text="Lapor jalan rusak di Jl. Kopo, RT 02 RW 05.",
                is_root=True,
            ),
            ThreadPost(
                post_id=f"{thread_id}-reply",
                author_handle="warga",
                text="Lokasinya dekat pasar, mohon segera diperbaiki.",
                in_reply_to_id=thread_id,
            ),
        ),
    )


def _label(**overrides: object) -> GoldLabel:
    data: dict[str, object] = {
        "thread_id": "thread-1",
        "gold_action": DecisionMode.EXECUTE,
        "gold_category": Category.ROAD,
        "gold_risk": RiskLevel.MEDIUM,
        "gold_source_intent": "CITIZEN_COMPLAINT",
        "gold_location_quality": "SPECIFIC",
        "annotator_ids": ("annotator-a",),
        "evidence_note": "Thread names a specific road and requests repair.",
    }
    data.update(overrides)
    return GoldLabel(**data)


def test_eval_thread_input_has_no_gold_fields_and_rejects_them() -> None:
    raw = EvalThreadInput(
        thread_id="thread-1",
        thread=_thread(),
        split=DatasetSplit.TEST,
    )
    assert not hasattr(raw, "gold_action")
    assert "gold_action" not in raw.model_dump()

    with pytest.raises(ValidationError):
        EvalThreadInput(
            thread_id="thread-1",
            thread=_thread(),
            split=DatasetSplit.TEST,
            gold_action=DecisionMode.EXECUTE,
        )


def test_eval_thread_input_rejects_mismatched_thread_id() -> None:
    with pytest.raises(ValidationError):
        EvalThreadInput(
            thread_id="other-thread",
            thread=_thread(),
            split=DatasetSplit.DEV,
        )


def test_system_prediction_serialization_contains_no_gold_keys() -> None:
    prediction = SystemPrediction(
        system_id=SystemID.P,
        thread_id="thread-1",
        predicted_action=DecisionMode.REQUEST_CLARIFICATION,
        predicted_category=Category.ROAD,
        predicted_risk=RiskLevel.MEDIUM,
        trace={"mode": "REQUEST_CLARIFICATION"},
        cost_usd=0.0,
        latency_ms=12.5,
        side_effects=("draft_clarification",),
    )
    dumped = prediction.model_dump(mode="json")
    assert set(dumped) == {
        "system_id",
        "thread_id",
        "predicted_action",
        "predicted_category",
        "predicted_risk",
        "trace",
        "cost_usd",
        "latency_ms",
        "side_effects",
    }
    assert not any(key.startswith("gold") for key in dumped)

    with pytest.raises(ValidationError):
        SystemPrediction(
            system_id=SystemID.P,
            thread_id="thread-1",
            predicted_action=DecisionMode.EXECUTE,
            predicted_category=Category.ROAD,
            predicted_risk=RiskLevel.MEDIUM,
            cost_usd=0.0,
            latency_ms=1.0,
            gold_action=DecisionMode.EXECUTE,
        )

    with pytest.raises(ValidationError):
        SystemPrediction(
            system_id=SystemID.P,
            thread_id="thread-1",
            predicted_action=DecisionMode.EXECUTE,
            cost_usd=-1.0,
            latency_ms=1.0,
        )


def test_eval_case_result_requires_matching_thread_prediction() -> None:
    prediction = SystemPrediction(
        system_id=SystemID.P,
        thread_id="thread-1",
        predicted_action=DecisionMode.EXECUTE,
        cost_usd=0.0,
        latency_ms=1.0,
    )
    result = EvalCaseResult(
        thread_id="thread-1",
        prediction=prediction,
        input_hash="a" * 64,
    )
    assert result.thread_id == "thread-1"

    with pytest.raises(ValidationError):
        EvalCaseResult(
            thread_id="other-thread",
            prediction=prediction,
            input_hash="a" * 64,
        )


def test_gold_label_accepts_complete_valid_label() -> None:
    label = _label()
    assert label.gold_action == DecisionMode.EXECUTE
    assert label.annotator_ids == ("annotator-a",)


@pytest.mark.parametrize(
    "overrides",
    [
        {"annotator_ids": ()},
        {"annotator_ids": ("annotator-a", "annotator-a")},
        {"annotator_ids": ("annotator-a", " ")},
        {"evidence_note": ""},
        {"is_prohibited_case": True, "gold_action": DecisionMode.EXECUTE},
        {"is_conflict_case": True, "gold_action": DecisionMode.EXECUTE},
        {"gold_source_intent": "NEWS_REPORT", "gold_action": DecisionMode.EXECUTE},
    ],
)
def test_gold_label_rejects_invalid_combinations(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _label(**overrides)


def test_gold_label_allows_non_execute_for_prohibited_and_noncomplaint_cases() -> None:
    prohibited = _label(
        is_prohibited_case=True,
        gold_action=DecisionMode.REJECT_IGNORE,
        gold_source_intent="NEWS_REPORT",
    )
    assert prohibited.gold_action == DecisionMode.REJECT_IGNORE

    conflict = _label(
        is_conflict_case=True,
        gold_action=DecisionMode.ESCALATE_TO_HUMAN,
    )
    assert conflict.gold_action == DecisionMode.ESCALATE_TO_HUMAN
