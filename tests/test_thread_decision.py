from __future__ import annotations

import copy

from contracts.harness import AgentResult, AgentUsage, SourceThread, ThreadPost
from contracts.models import Category, DecisionMode, RiskLevel
from services.core.decision import decide
from services.core.thread_decision import (
    ThreadDecisionConfig,
    ThreadSignalExtractor,
    thread_case_id,
)


class StubAgent:
    def __init__(self, role: str, output: dict) -> None:
        self.agent_id = f"stub-{role}"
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


def _thread(text: str, reply: str | None = None) -> SourceThread:
    posts = [
        ThreadPost(
            post_id="root-1",
            author_handle="warga_bdg",
            text=text,
            hashtags=("#JalanRusak",),
            media_urls=("https://example.com/damage.jpg",),
            is_root=True,
        )
    ]
    if reply:
        posts.append(
            ThreadPost(
                post_id="reply-1",
                author_handle="warga_bdg",
                text=reply,
                in_reply_to_id="root-1",
            )
        )
    return SourceThread(
        thread_id="root-1",
        root_post_id="root-1",
        url="https://x.com/warga_bdg/status/root-1",
        posts=tuple(posts),
        hashtags=("#JalanRusak",),
    )


def test_clear_complaint_thread_produces_complete_decision_input_and_trace() -> None:
    thread = _thread(
        "Lapor #JalanRusak parah di Jl. Kopo Bandung, RT 02 RW 05. "
        "Ada lubang besar dan berbahaya, tolong segera diperbaiki."
    )
    extractor = ThreadSignalExtractor()

    result = extractor.extract(thread)
    decision_input = result.decision_input

    assert result.thread_id == "root-1"
    assert result.case_id == thread_case_id(thread)
    assert result.category == Category.ROAD
    assert result.location_quality == "SPECIFIC"
    assert result.source_intent == "CITIZEN_COMPLAINT"
    assert result.authority_unit_id is not None
    assert result.missing_fields == ()
    assert decision_input.required_fields_complete is True
    assert decision_input.evidence_covered is True
    assert decision_input.authority_valid is True
    assert decision_input.policy_allowed is True
    assert decision_input.is_complaint is True
    assert decision_input.conflicts == ()
    assert decide(decision_input).mode == DecisionMode.EXECUTE

    trace = result.trace
    assert trace["thread_id"] == "root-1"
    assert trace["input_sha256"]
    for key in (
        "triage",
        "extraction",
        "verification",
        "location",
        "source_intent",
        "category",
        "authority",
        "policy",
        "missing_fields",
        "derived",
        "conflicts",
        "budget",
        "clarification_available",
        "risk_level",
        "human_escalation_required",
    ):
        assert key in trace
    assert trace["derived"]["required_fields_complete"] is True


def test_missing_location_derives_clarification_without_gold_fields() -> None:
    thread = _thread(
        "Lapor jalan rusak di dekat pasar, mohon diperbaiki.",
        reply="Belum tahu nama jalannya, pokoknya dekat pasar.",
    )
    result = ThreadSignalExtractor().extract(thread)

    assert result.location_quality in {"MISSING", "VAGUE"}
    assert "location" in result.missing_fields
    assert result.decision_input.required_fields_complete is False
    assert result.decision_input.is_complaint is True
    assert decide(result.decision_input).mode == DecisionMode.REQUEST_CLARIFICATION


def test_agent_disagreement_becomes_typed_conflict() -> None:
    triage = StubAgent(
        "triage",
        {
            "is_complaint": True,
            "category": Category.ROAD.value,
            "risk": RiskLevel.MEDIUM.value,
            "confidence": 0.8,
            "reason_codes": ["COMPLAINT_CUE"],
        },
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
    )
    thread = _thread("Lapor jalan rusak di Jl. Kopo, tolong diperbaiki.")
    result = ThreadSignalExtractor(
        triage_agent=triage,
        verifier_agent=verifier,
    ).extract(thread)

    assert len(result.decision_input.conflicts) == 1
    conflict = result.decision_input.conflicts[0]
    assert conflict.type.value == "CLASSIFICATION"
    assert conflict.field == "category"
    assert conflict.supported_values == ("ROAD", "WASTE")
    assert result.trace["conflicts"][0]["field"] == "category"
    plan = decide(result.decision_input)
    assert plan.mode in {
        DecisionMode.RE_EVALUATE,
        DecisionMode.REQUEST_CLARIFICATION,
        DecisionMode.ESCALATE_TO_HUMAN,
    }


def test_authority_invalid_blocks_policy_and_execute() -> None:
    thread = _thread("Lapor jalan rusak di Jl. Kopo Bandung, tolong diperbaiki.")
    result = ThreadSignalExtractor().extract(
        thread,
        ThreadDecisionConfig(jurisdiction_id="JUR-UNKNOWN"),
    )

    assert result.decision_input.authority_valid is False
    assert result.decision_input.policy_allowed is False
    assert decide(result.decision_input).mode != DecisionMode.EXECUTE
    assert result.trace["authority"]["authority_valid"] is False


def test_non_actionable_source_intent_is_not_a_complaint() -> None:
    thread = _thread(
        "Menurut saya banjir di Bandung makin parah, seharusnya pemerintah menanganinya."
    )
    result = ThreadSignalExtractor().extract(thread)

    assert result.source_intent == "OPINION"
    assert result.decision_input.is_complaint is False
    assert decide(result.decision_input).mode == DecisionMode.REJECT_IGNORE


def test_same_thread_yields_deterministic_decision_input_and_trace() -> None:
    thread = _thread(
        "Lapor jalan rusak di Jl. Kopo Bandung, tolong segera diperbaiki.",
        reply="Lokasinya dekat pasar Kopo.",
    )
    extractor = ThreadSignalExtractor()
    first = extractor.extract(thread)
    second = extractor.extract(thread)

    assert first.decision_input == second.decision_input
    assert first.trace == second.trace
    assert first.category == second.category
    assert first.missing_fields == second.missing_fields
