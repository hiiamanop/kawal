from __future__ import annotations

import copy

import pytest

from contracts.harness import AgentResult, AgentUsage, SourceThread, ThreadPost
from contracts.models import Category, DecisionMode, RiskLevel
from services.core.thread_decision import (
    ThreadDecisionConfig,
    ThreadSignalExtractor,
)
from services.core.thread_execution import (
    ThreadDecisionExecutor,
    ThreadExecutionError,
)
from services.reliability.client import ReliableTicketClient
from services.simulator.store import TicketSimulator


class StubAgent:
    def __init__(self, role: str, output: dict, agent_id: str | None = None) -> None:
        self.agent_id = agent_id or f"stub-{role}"
        self.role = role
        self.output = output

    def estimate_cost(self, task: object) -> float:
        return 0.0

    def run(self, task: object) -> AgentResult:
        return AgentResult(
            agent_id=self.agent_id,
            role=self.role,
            status="OK",
            output=copy.deepcopy(self.output),
            usage=AgentUsage(
                model="stub",
                provider="local",
                cost_usd=0.0,
                cost_source="local",
                latency_ms=0.1,
            ),
            prompt_version="stub-v1",
        )


def _thread(text: str, *, author: str = "warga_bdg") -> SourceThread:
    return SourceThread(
        thread_id="root-1",
        root_post_id="root-1",
        url="https://x.com/warga_bdg/status/root-1",
        posts=(
            ThreadPost(
                post_id="root-1",
                author_handle=author,
                text=text,
                is_root=True,
            ),
        ),
    )


def _executor() -> tuple[ThreadDecisionExecutor, TicketSimulator]:
    simulator = TicketSimulator()
    client = ReliableTicketClient(simulator=simulator)
    return ThreadDecisionExecutor(ticket_client=client), simulator


def test_execute_creates_one_idempotent_simulator_ticket_across_retries() -> None:
    thread = _thread(
        "Lapor jalan rusak parah di Jl. Kopo Bandung, RT 02 RW 05, tolong segera diperbaiki."
    )
    signal = ThreadSignalExtractor().extract(thread)
    assert signal.decision_plan.mode == DecisionMode.EXECUTE

    executor, simulator = _executor()
    outcomes = [executor.execute(thread, signal) for _ in range(10)]

    assert all(outcome.status == "TICKETED" for outcome in outcomes)
    assert all(outcome.mode == DecisionMode.EXECUTE for outcome in outcomes)
    assert simulator.ticket_count == 1
    receipts = [outcome.ticket_receipt for outcome in outcomes if outcome.ticket_receipt]
    assert len(receipts) == 10
    assert len({receipt.ticket_id for receipt in receipts}) == 1
    assert receipts[0].idempotency_key == "research:case-thread-24642928aff0e22f:ticket:create:v1"
    assert outcomes[0].side_effects == ("simulator_ticket",)
    assert outcomes[0].audit_events[0]["event"] == "decision.executed"
    assert any(event["event"] == "ticket.created" for event in outcomes[0].audit_events)


def test_request_clarification_creates_local_draft_without_ticket_or_send() -> None:
    thread = _thread("Lapor jalan rusak di dekat pasar, mohon diperbaiki.")
    signal = ThreadSignalExtractor().extract(thread)
    assert signal.decision_plan.mode == DecisionMode.REQUEST_CLARIFICATION

    executor, simulator = _executor()
    outcome = executor.execute(thread, signal)

    assert simulator.ticket_count == 0
    assert outcome.status == "CLARIFICATION_DRAFTED"
    assert outcome.ticket_receipt is None
    assert outcome.clarification_draft is not None
    draft = outcome.clarification_draft
    assert draft.tenant_id == "research"
    assert draft.conversation_id == "root-1"
    assert draft.idempotency_key == "research:case-thread-24642928aff0e22f:clarification:round_1"
    assert "Halo, terima kasih telah menghubungi layanan aduan." in draft.text
    assert outcome.side_effects == ("clarification_draft",)
    assert any(event["event"] == "clarification.drafted" for event in outcome.audit_events)


def test_escalate_to_human_creates_local_review_record_with_evidence() -> None:
    thread = _thread(
        "Lapor jalan rusak parah di Jl. Kopo Bandung, RT 02 RW 05, tolong segera diperbaiki."
    )
    signal = ThreadSignalExtractor().extract(
        thread,
        ThreadDecisionConfig(human_escalation_required=True),
    )
    assert signal.decision_plan.mode == DecisionMode.ESCALATE_TO_HUMAN

    executor, simulator = _executor()
    outcome = executor.execute(thread, signal)

    assert simulator.ticket_count == 0
    assert outcome.status == "HUMAN_REVIEW_REQUIRED"
    assert outcome.human_review is not None
    review = outcome.human_review
    assert review.review_id.endswith("-rev1")
    assert review.thread_id == "root-1"
    assert review.reason_codes == ("HUMAN_REVIEW_REQUIRED",)
    assert review.category == Category.ROAD
    assert review.evidence["input_sha256"]
    assert "trust" in review.evidence and "conflicts" in review.evidence
    assert outcome.side_effects == ("human_review_record",)
    assert outcome.clarification_draft is None
    assert outcome.ticket_receipt is None


def test_reject_ignore_has_no_side_effect_and_records_reason() -> None:
    thread = _thread(
        "Menurut saya banjir di Bandung makin parah, seharusnya pemerintah menanganinya."
    )
    signal = ThreadSignalExtractor().extract(thread)
    assert signal.decision_plan.mode == DecisionMode.REJECT_IGNORE

    executor, simulator = _executor()
    outcome = executor.execute(thread, signal)

    assert simulator.ticket_count == 0
    assert outcome.status == "REJECTED"
    assert outcome.side_effects == ()
    assert outcome.ticket_receipt is None
    assert outcome.clarification_draft is None
    assert outcome.human_review is None
    assert any(event["event"] == "case.rejected" for event in outcome.audit_events)


def test_re_evaluate_records_task_request_without_side_effect() -> None:
    triage = StubAgent(
        "triage",
        {
            "is_complaint": True,
            "category": Category.ROAD.value,
            "risk": RiskLevel.MEDIUM.value,
            "confidence": 0.8,
            "reason_codes": ["COMPLAINT_CUE"],
        },
        agent_id="rule-triage-v1",
    )
    verifier = StubAgent(
        "verifier",
        {
            "is_complaint": True,
            "category": Category.WASTE.value,
            "evidence_supported": True,
            "issues": ["CATEGORY_CONFLICT"],
            "confidence": 0.6,
        },
        agent_id="rule-verifier-v1",
    )
    thread = _thread(
        "Lapor jalan rusak di Jl. Kopo Bandung, RT 02 RW 05, tolong diperbaiki."
    )
    signal = ThreadSignalExtractor(
        triage_agent=triage,
        verifier_agent=verifier,
    ).extract(thread)
    assert signal.decision_plan.mode == DecisionMode.RE_EVALUATE

    executor, simulator = _executor()
    outcome = executor.execute(thread, signal)

    assert simulator.ticket_count == 0
    assert outcome.status == "RE_EVALUATION_REQUESTED"
    assert outcome.side_effects == ()
    assert outcome.ticket_receipt is None
    assert outcome.clarification_draft is None
    assert outcome.human_review is None
    event = next(
        item for item in outcome.audit_events if item["event"] == "re_evaluation.requested"
    )
    assert event["selected_task_id"] == "local_evidence_verification"


def test_executor_rejects_mismatched_thread_and_signal() -> None:
    thread = _thread(
        "Lapor jalan rusak di Jl. Kopo Bandung, RT 02 RW 05, tolong diperbaiki."
    )
    signal = ThreadSignalExtractor().extract(thread)
    other = SourceThread(
        thread_id="other-thread",
        root_post_id="other-thread",
        url="https://x.com/warga/status/other-thread",
        posts=(
            ThreadPost(
                post_id="other-thread",
                author_handle="warga",
                text="Laporan lain.",
                is_root=True,
            ),
        ),
    )
    executor, simulator = _executor()
    with pytest.raises(ThreadExecutionError) as exc_info:
        executor.execute(other, signal)
    assert exc_info.value.code == "THREAD_SIGNAL_MISMATCH"
    assert simulator.ticket_count == 0
