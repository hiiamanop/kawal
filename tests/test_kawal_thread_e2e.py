from __future__ import annotations

from pathlib import Path
import json

import pytest

from contracts.harness import SourceThread, ThreadPost
from contracts.models import DecisionMode, RiskLevel
from services.core import kawal_runner
from services.core.kawal_runner import KawalConfig, run_kawal_thread
from services.core.thread_decision import (
    ThreadDecisionConfig,
    ThreadSignalExtractor,
)
from services.core.thread_execution import ThreadDecisionExecutor
from services.evaluation.contracts import SystemID
from services.harness.agents import (
    RuleExtractionAgent,
    RuleTriageAgent,
    RuleVerifierAgent,
)
from services.harness.sources import ReplayXThreadSource
from services.reliability.client import ReliableTicketClient
from services.simulator.store import TicketSimulator


REPO_ROOT = Path(__file__).resolve().parent.parent


def _executor() -> tuple[ThreadDecisionExecutor, TicketSimulator]:
    simulator = TicketSimulator()
    return (
        ThreadDecisionExecutor(
            ticket_client=ReliableTicketClient(simulator=simulator)
        ),
        simulator,
    )


def _candidate_thread(filename: str) -> SourceThread:
    return ReplayXThreadSource(
        REPO_ROOT / "fixtures" / "x_threads_candidates" / filename
    ).fetch()


class PricedAgent:
    def __init__(self, wrapped: object, cost_usd: float) -> None:
        self._wrapped = wrapped
        self._cost_usd = cost_usd
        self.agent_id = getattr(wrapped, "agent_id")
        self.role = getattr(wrapped, "role")

    def estimate_cost(self, task: object) -> float:
        return self._cost_usd

    def run(self, task: object) -> object:
        result = self._wrapped.run(task)
        usage = result.usage.model_copy(
            update={"cost_usd": self._cost_usd, "cost_source": "estimated"}
        )
        return result.model_copy(update={"usage": usage})


def test_run_kawal_thread_executes_fixture_to_idempotent_ticket() -> None:
    thread = _candidate_thread("x_thread_1584925841057755137.json")
    executor, simulator = _executor()
    config = KawalConfig(version="e2e-execute-v1")

    prediction = run_kawal_thread(thread, config, executor=executor)
    replay = run_kawal_thread(thread, config, executor=executor)

    assert prediction.system_id == SystemID.P
    assert prediction.thread_id == thread.thread_id
    assert prediction.predicted_action == DecisionMode.EXECUTE
    assert prediction.predicted_category.value == "SOCIAL_AFFAIRS"
    assert prediction.side_effects == ("simulator_ticket",)
    assert simulator.ticket_count == 1
    assert replay.predicted_action == prediction.predicted_action
    assert replay.side_effects == prediction.side_effects

    trace = prediction.trace
    assert trace["config_version"] == "e2e-execute-v1"
    assert len(trace["input_sha256"]) == 64
    assert len(trace["thread_snapshot_sha256"]) == 64
    assert trace["thread_snapshot_sha256"] == replay.trace["thread_snapshot_sha256"]
    assert len(trace["agent_calls"]) == 3
    assert [call["role"] for call in trace["agent_calls"]] == [
        "triage",
        "extraction",
        "verifier",
    ]
    assert trace["decision"]["mode"] == DecisionMode.EXECUTE.value
    assert trace["status"] == "TICKETED"
    assert trace["execution"]["ticket_receipt"]["ticket_id"]
    assert prediction.latency_ms > 0.0
    assert prediction.latency_ms == pytest.approx(
        trace["latency_breakdown_ms"]["total"], abs=0.01
    )
    assert prediction.cost_usd == 0.0
    assert "gold" not in json.dumps(prediction.model_dump(mode="json")).lower()


def test_run_kawal_thread_can_end_in_human_review_record() -> None:
    thread = _candidate_thread("x_thread_1584925841057755137.json")
    executor, simulator = _executor()
    config = KawalConfig(
        version="e2e-human-review-v1",
        decision=ThreadDecisionConfig(human_escalation_required=True),
    )

    prediction = run_kawal_thread(thread, config, executor=executor)

    assert prediction.predicted_action == DecisionMode.ESCALATE_TO_HUMAN
    assert prediction.side_effects == ("human_review_record",)
    assert simulator.ticket_count == 0
    execution = prediction.trace["execution"]
    assert execution["status"] == "HUMAN_REVIEW_REQUIRED"
    assert execution["human_review"]["reason_codes"] == ["HUMAN_REVIEW_REQUIRED"]
    assert execution["human_review"]["evidence"]["input_sha256"]
    assert "gold" not in json.dumps(prediction.model_dump(mode="json")).lower()


def test_run_kawal_thread_measures_cost_from_agent_usage_and_wall_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = _candidate_thread("x_thread_1584925841057755137.json")
    executor, _ = _executor()
    extractor = ThreadSignalExtractor(
        triage_agent=PricedAgent(RuleTriageAgent(), 0.01),
        extraction_agent=PricedAgent(RuleExtractionAgent(), 0.02),
        verifier_agent=PricedAgent(RuleVerifierAgent(), 0.03),
    )
    ticks = iter((10.0, 10.125, 10.5))
    monkeypatch.setattr(kawal_runner, "perf_counter", lambda: next(ticks))

    prediction = run_kawal_thread(
        thread,
        KawalConfig(version="timed-run-v1"),
        extractor=extractor,
        executor=executor,
    )

    assert prediction.cost_usd == pytest.approx(0.06)
    assert prediction.trace["cost_usd"] == pytest.approx(0.06)
    assert [call["cost_usd"] for call in prediction.trace["agent_calls"]] == [
        0.01,
        0.02,
        0.03,
    ]
    assert prediction.latency_ms == pytest.approx(500.0)
    assert prediction.trace["latency_breakdown_ms"] == {
        "signal_extraction": 125.0,
        "execution": 375.0,
        "total": 500.0,
    }


def test_run_kawal_thread_clarification_draft_has_no_ticket() -> None:
    thread = SourceThread(
        thread_id="clarify-thread-1",
        root_post_id="clarify-thread-1",
        url="https://x.com/warga/status/clarify-thread-1",
        posts=(
            ThreadPost(
                post_id="clarify-thread-1",
                author_handle="warga",
                text="Lapor jalan rusak di dekat pasar, mohon diperbaiki.",
                is_root=True,
            ),
        ),
    )
    executor, simulator = _executor()

    prediction = run_kawal_thread(
        thread,
        KawalConfig(version="e2e-clarification-v1"),
        executor=executor,
    )

    assert prediction.predicted_action == DecisionMode.REQUEST_CLARIFICATION
    assert prediction.predicted_risk == RiskLevel.MEDIUM
    assert prediction.side_effects == ("clarification_draft",)
    assert simulator.ticket_count == 0
    assert prediction.trace["execution"]["clarification_draft"]["purpose"] == "CLARIFICATION"
    assert prediction.trace["execution"]["ticket_receipt"] is None
