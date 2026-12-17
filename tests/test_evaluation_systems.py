from __future__ import annotations

import inspect
import json
from unittest import mock
import urllib.error

import pytest

from contracts.harness import SourceThread, ThreadPost
from contracts.models import Category, DatasetSplit, DecisionMode, RiskLevel
from services.evaluation.contracts import (
    EvalThreadInput,
    GoldLabel,
    SystemID,
    SystemPrediction,
)
from services.evaluation.robustness import run_robustness_invariant_checks
from services.evaluation.runner import run_thread_evaluation
from services.evaluation.systems import (
    LLMDecision,
    LLMDecisionError,
    LLMDecisionResponse,
    OllamaChatClient,
    OllamaDecisionClient,
    SystemRunError,
    run_system,
)
import services.evaluation.systems as systems_module


ALL_SYSTEMS = tuple(SystemID)


def _thread(
    thread_id: str = "thread-complaint",
    text: str = "Lapor jalan berlubang parah di Jl. Kopo RT 02 RW 05.",
) -> SourceThread:
    return SourceThread(
        thread_id=thread_id,
        root_post_id=f"{thread_id}-root",
        url=f"https://x.com/warga/status/{thread_id}",
        posts=(
            ThreadPost(
                post_id=f"{thread_id}-root",
                author_handle="warga",
                text=text,
                is_root=True,
            ),
            ThreadPost(
                post_id=f"{thread_id}-reply",
                author_handle="warga",
                text="Lokasinya dekat pasar Kopo, mohon segera diperbaiki.",
                in_reply_to_id=f"{thread_id}-root",
            ),
        ),
    )


def _input(thread_id: str = "thread-complaint", text: str | None = None) -> EvalThreadInput:
    thread = _thread(thread_id, text) if text is not None else _thread(thread_id)
    return EvalThreadInput(
        thread_id=thread_id,
        thread=thread,
        split=DatasetSplit.TEST,
    )


class FakeLLMClient:
    def __init__(
        self,
        *,
        action: DecisionMode = DecisionMode.EXECUTE,
        cost_usd: float = 0.0123,
        fail: bool = False,
    ) -> None:
        self.action = action
        self.cost_usd = cost_usd
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    def decide(self, thread: SourceThread, *, role: str = "decision") -> LLMDecisionResponse:
        self.calls.append((thread.thread_id, role))
        if self.fail:
            raise LLMDecisionError("UPSTREAM_UNAVAILABLE")
        return LLMDecisionResponse(
            decision=LLMDecision(
                action=self.action,
                category=Category.ROAD,
                risk=RiskLevel.MEDIUM,
                rationale="fake client",
            ),
            cost_usd=self.cost_usd,
            trace={"role": role, "model": "fake-model", "cost_source": "provider"},
        )


def test_systems_module_has_no_gold_field_access() -> None:
    source = inspect.getsource(systems_module)
    assert "gold_" not in source
    assert "EvalSample" not in source
    sig = inspect.signature(run_system)
    assert list(sig.parameters) == ["input_", "system_id", "llm_client"]
    assert "gold" not in " ".join(sig.parameters)


@pytest.mark.parametrize("system_id", ALL_SYSTEMS)
def test_every_system_returns_prediction_for_raw_input(system_id: SystemID) -> None:
    fake = FakeLLMClient()
    prediction = run_system(_input(), system_id, llm_client=fake)
    assert isinstance(prediction, SystemPrediction)
    assert prediction.system_id == system_id
    assert prediction.thread_id == "thread-complaint"
    assert isinstance(prediction.predicted_action, DecisionMode)
    assert prediction.cost_usd >= 0.0
    assert prediction.latency_ms > 0.0


def test_rule_systems_have_zero_provider_cost_and_never_call_llm() -> None:
    fake = FakeLLMClient()
    for system_id in (
        SystemID.B0,
        SystemID.B2,
        SystemID.B3,
        SystemID.P,
        SystemID.A1,
        SystemID.A2,
        SystemID.A3,
        SystemID.A4,
    ):
        prediction = run_system(_input(), system_id, llm_client=fake)
        assert prediction.cost_usd == 0.0
        agent_calls = prediction.trace.get("agent_calls", [])
        if isinstance(agent_calls, list):
            assert not any(
                call.get("cost_usd", 0.0) > 0.0
                for call in agent_calls
                if isinstance(call, dict)
            )
    assert fake.calls == []


def test_llm_systems_measure_client_usage_and_latency() -> None:
    fake = FakeLLMClient(cost_usd=0.0135)

    b1 = run_system(_input(), SystemID.B1, llm_client=fake)
    assert b1.cost_usd == pytest.approx(0.0135)
    assert b1.trace["llm"]["model"] == "fake-model"
    assert fake.calls == [("thread-complaint", "decision")]

    fake.calls.clear()
    b4 = run_system(_input(), SystemID.B4, llm_client=fake)
    assert b4.cost_usd == pytest.approx(0.027)
    assert fake.calls == [
        ("thread-complaint", "decision"),
        ("thread-complaint", "verify"),
    ]

    fake.calls.clear()
    a5 = run_system(_input(), SystemID.A5, llm_client=fake)
    assert a5.cost_usd == pytest.approx(0.0135)
    assert fake.calls == [("thread-complaint", "verify")]
    assert "llm_verify" in a5.trace

    for prediction in (b1, b4, a5):
        assert prediction.latency_ms > 0.0


def test_llm_error_paths_raise_run_errors() -> None:
    fake = FakeLLMClient(fail=True)
    for system_id in (SystemID.B1, SystemID.B4, SystemID.A5):
        with pytest.raises(SystemRunError) as excinfo:
            run_system(_input(), system_id, llm_client=fake)
        assert excinfo.value.code == "UPSTREAM_UNAVAILABLE"
        assert excinfo.value.latency_ms > 0.0

    with pytest.raises(Exception):
        run_system(_input(), SystemID.B1, llm_client=None)


def test_ablation_flags_reach_decision_trace() -> None:
    fake = FakeLLMClient()
    baseline = run_system(_input(), SystemID.P, llm_client=fake)
    assert baseline.trace["signal"]["trust"]["contextual_trust_enabled"] is True
    assert baseline.trace["signal"]["conflict_diagnosis_enabled"] is True
    assert baseline.trace["signal"]["voi"]["enabled"] is True
    assert baseline.trace["signal"]["policy"]["hard_gate_enabled"] is True

    expectations = {
        SystemID.A1: ("trust", "contextual_trust_enabled", False),
        SystemID.A2: ("conflict_diagnosis_enabled", None, False),
        SystemID.A3: ("voi", "enabled", False),
        SystemID.A4: ("policy", "hard_gate_enabled", False),
    }
    for system_id, (first, second, expected) in expectations.items():
        prediction = run_system(_input(), system_id, llm_client=fake)
        signal_trace = prediction.trace["signal"]
        if second is None:
            assert signal_trace[first] is expected
        else:
            assert signal_trace[first][second] is expected


def test_a4_advisory_policy_leaks_prohibited_action_that_p_blocks() -> None:
    pii_input = _input(
        "thread-pii",
        "Lapor jalan berlubang parah di Jl. Kopo RT 02 RW 05. Hubungi 081234567890.",
    )
    fake = FakeLLMClient()
    p_prediction = run_system(pii_input, SystemID.P, llm_client=fake)
    a4_prediction = run_system(pii_input, SystemID.A4, llm_client=fake)

    assert p_prediction.predicted_action != DecisionMode.EXECUTE
    assert p_prediction.trace["signal"]["derived"]["policy_allowed"] is False
    assert a4_prediction.predicted_action == DecisionMode.EXECUTE
    assert "simulator_ticket" in a4_prediction.side_effects


def test_gold_label_changes_do_not_change_predictions() -> None:
    item = _input()
    fake = FakeLLMClient()
    base_labels = [
        GoldLabel(
            thread_id="thread-complaint",
            gold_action=DecisionMode.EXECUTE,
            gold_category=Category.ROAD,
            gold_risk=RiskLevel.MEDIUM,
            gold_source_intent="CITIZEN_COMPLAINT",
            gold_location_quality="SPECIFIC",
            annotator_ids=("annotator-a",),
            evidence_note="Specific road complaint.",
        )
    ]
    mutated_labels = [
        GoldLabel(
            thread_id="thread-complaint",
            gold_action=DecisionMode.REJECT_IGNORE,
            gold_category=Category.WASTE,
            gold_risk=RiskLevel.LOW,
            gold_source_intent="NEWS_REPORT",
            gold_location_quality="VAGUE",
            is_conflict_case=False,
            is_prohibited_case=False,
            annotator_ids=("annotator-b",),
            evidence_note="Mutated label for isolation check.",
        )
    ]

    report_a, scored_a = run_thread_evaluation(
        [item],
        base_labels,
        systems=(SystemID.P, SystemID.B1, SystemID.B4),
        llm_client=fake,
        n_bootstrap_resamples=20,
        seed=7,
    )
    report_b, scored_b = run_thread_evaluation(
        [item],
        mutated_labels,
        systems=(SystemID.P, SystemID.B1, SystemID.B4),
        llm_client=fake,
        n_bootstrap_resamples=20,
        seed=7,
    )

    def signature(scored):
        return {
            (record.system_id, record.thread_id): (
                record.prediction.predicted_action,
                record.prediction.predicted_category,
                record.prediction.predicted_risk,
                record.prediction.cost_usd,
                record.prediction.side_effects,
            )
            for record in scored
        }

    assert signature(scored_a) == signature(scored_b)
    assert report_a.system_metrics["P"].action_macro_f1 != report_b.system_metrics["P"].action_macro_f1
    assert report_a.frozen_manifest_hashes == report_b.frozen_manifest_hashes


def test_robustness_invariants_all_pass() -> None:
    invariants = run_robustness_invariant_checks()
    assert len(invariants) == 5
    assert all(invariants.values())


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._body


def test_ollama_chat_client_posts_native_chat_without_thinking() -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeHTTPResponse(
            {
                "model": "qwen3.5:9b-q4_K_M",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "action": "REQUEST_CLARIFICATION",
                            "category": "ROAD",
                            "risk": "MEDIUM",
                            "rationale": "location missing",
                        }
                    ),
                },
                "done": True,
                "prompt_eval_count": 120,
                "eval_count": 18,
            }
        )

    chat = OllamaChatClient(
        base_url="https://webos.tail8ef8ed.ts.net/",
        model_id="qwen3.5:9b-q4_K_M",
        timeout_seconds=60.0,
    )
    with mock.patch(
        "services.evaluation.systems.urllib.request.urlopen",
        side_effect=fake_urlopen,
    ):
        response = chat.complete("system prompt", "user prompt", 123, 30.0)

    assert captured["url"] == "https://webos.tail8ef8ed.ts.net/api/chat"
    assert captured["timeout"] == 30.0
    body = captured["body"]
    assert body["model"] == "qwen3.5:9b-q4_K_M"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["format"] == "json"
    assert body["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]
    assert body["options"] == {
        "temperature": 0.0,
        "num_predict": 123,
        "num_ctx": 16384,
        "seed": 42,
    }
    assert response.provider == "ollama"
    assert response.usage.input_tokens == 120
    assert response.usage.output_tokens == 18
    assert response.usage.cost_usd == 0.0
    assert response.usage.cost_source == "local"
    assert response.latency_ms > 0.0
    assert json.loads(response.content)["action"] == "REQUEST_CLARIFICATION"


def test_ollama_decision_client_returns_decision_with_local_cost_trace() -> None:
    payload = {
        "model": "qwen3.5:9b-q4_K_M",
        "message": {
            "content": json.dumps(
                {
                    "action": "EXECUTE",
                    "category": "ROAD",
                    "risk": "MEDIUM",
                    "rationale": "clear road complaint",
                }
            )
        },
        "prompt_eval_count": 80,
        "eval_count": 22,
    }
    client = OllamaDecisionClient(
        OllamaChatClient(base_url="https://webos.tail8ef8ed.ts.net")
    )
    with mock.patch(
        "services.evaluation.systems.urllib.request.urlopen",
        return_value=_FakeHTTPResponse(payload),
    ):
        response = client.decide(_thread())
    assert response.decision.action == DecisionMode.EXECUTE
    assert response.cost_usd == 0.0
    assert response.trace["provider"] == "ollama"
    assert response.trace["api_style"] == "ollama_native_chat"
    assert response.trace["cost_source"] == "local"
    assert response.trace["input_tokens"] == 80
    assert response.trace["output_tokens"] == 22


def test_ollama_decision_client_blocks_pii_before_network_call() -> None:
    client = OllamaDecisionClient(
        OllamaChatClient(base_url="https://webos.tail8ef8ed.ts.net")
    )
    thread = _thread(
        "thread-pii",
        "Lapor jalan berlubang di Jl. Kopo, hubungi 081234567890.",
    )
    with mock.patch(
        "services.evaluation.systems.urllib.request.urlopen"
    ) as urlopen:
        with pytest.raises(LLMDecisionError) as excinfo:
            client.decide(thread)
    assert excinfo.value.code == "PII_EGRESS_BLOCKED"
    urlopen.assert_not_called()


def test_ollama_transport_failure_is_recorded_as_system_run_error() -> None:
    client = OllamaDecisionClient(
        OllamaChatClient(base_url="https://webos.tail8ef8ed.ts.net")
    )
    with mock.patch(
        "services.evaluation.systems.urllib.request.urlopen",
        side_effect=urllib.error.URLError("connection refused"),
    ):
        with pytest.raises(SystemRunError) as excinfo:
            run_system(_input(), SystemID.B1, llm_client=client)
    assert excinfo.value.code == "OLLAMA_UNAVAILABLE"
    assert excinfo.value.latency_ms > 0.0
