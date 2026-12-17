from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from contracts.models import Category, DecisionMode, RiskLevel
from scripts.evaluate_thesis import main as evaluate_main
from services.evaluation.runner import load_eval_dataset, run_thread_evaluation
from services.evaluation.systems import OllamaDecisionClient
from services.harness.cassette import CassetteChatClient
from services.harness.llm import ChatResponse, ChatUsage
from scripts.generate_thesis_tables import (
    generate_latex_tables,
    generate_markdown_tables,
)
from services.evaluation.contracts import (
    HypothesisOutcome,
    ScoredCaseRecord,
    SystemID,
    ThesisEvaluationReport,
)
from services.evaluation.statistics import compute_action_macro_f1
from services.evaluation.systems import (
    LLMDecision,
    LLMDecisionResponse,
)


class FakeLLMClient:
    def __init__(
        self,
        *,
        action: DecisionMode = DecisionMode.EXECUTE,
        cost_usd: float = 0.02,
        fail: bool = False,
    ) -> None:
        self.model_id = "fake-eval-model"
        self.action = action
        self.cost_usd = cost_usd
        self.fail = fail
        self.calls: list[str] = []

    def decide(self, thread, *, role: str = "decision") -> LLMDecisionResponse:
        self.calls.append(role)
        if self.fail:
            raise RuntimeError("provider unavailable")
        return LLMDecisionResponse(
            decision=LLMDecision(
                action=self.action,
                category=Category.ROAD,
                risk=RiskLevel.MEDIUM,
                rationale="test client",
            ),
            cost_usd=self.cost_usd,
            trace={"role": role, "model": self.model_id, "cost_source": "provider"},
        )


class FakeChatClient:
    model_id = "fake-cassette-model"
    provider = "ollama"

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        timeout_seconds: float,
    ) -> ChatResponse:
        del system_prompt, user_prompt, max_tokens, timeout_seconds
        return ChatResponse(
            content=json.dumps(
                {
                    "action": "EXECUTE",
                    "category": "ROAD",
                    "risk": "MEDIUM",
                    "rationale": "recorded decision",
                }
            ),
            model=self.model_id,
            provider=self.provider,
            usage=ChatUsage(
                input_tokens=120,
                output_tokens=30,
                cost_usd=0.003,
                cost_source="provider",
            ),
            latency_ms=12.5,
        )


def _thread_payload(thread_id: str, text: str) -> dict:
    return {
        "thread": {
            "thread_id": thread_id,
            "platform": "x",
            "url": f"https://x.com/warga/status/{thread_id}",
            "root_post_id": thread_id,
            "posts": [
                {
                    "post_id": thread_id,
                    "author_handle": "warga",
                    "text": text,
                    "url": f"https://x.com/warga/status/{thread_id}",
                    "is_root": True,
                }
            ],
        }
    }


def _label(thread_id: str, **overrides) -> dict:
    data = {
        "thread_id": thread_id,
        "gold_action": "REJECT_IGNORE",
        "gold_category": "PARKS_HOUSING",
        "gold_risk": "LOW",
        "gold_source_intent": "QUESTION",
        "gold_location_quality": "VAGUE",
        "annotator_ids": ["annotator-a", "annotator-b"],
        "evidence_note": "Question asking for park recommendations.",
    }
    data.update(overrides)
    return data


def _write_fixture(tmp_path: Path, *, include_conflict: bool = False) -> dict[str, Path]:
    threads_dir = tmp_path / "threads"
    threads_dir.mkdir()
    entries = []
    labels = []
    samples = [
        (
            "t-park",
            "Euy saranin taman-taman kota Bandung dong enak buat healing.",
            _label("t-park"),
        ),
        (
            "t-road",
            "Lapor jalan berlubang parah di Jl. Kopo RT 02 RW 05, mohon segera diperbaiki.",
            _label(
                "t-road",
                gold_action="REQUEST_CLARIFICATION",
                gold_category="ROAD",
                gold_risk="MEDIUM",
                gold_source_intent="CITIZEN_COMPLAINT",
                gold_location_quality="SPECIFIC",
                is_conflict_case=include_conflict,
                evidence_note="Road complaint with a partial location.",
            ),
        ),
    ]
    for thread_id, text, label in samples:
        path = threads_dir / f"x_thread_{thread_id}.json"
        path.write_text(
            json.dumps(_thread_payload(thread_id, text), ensure_ascii=False),
            encoding="utf-8",
        )
        entries.append(
            {
                "thread_id": thread_id,
                "file": path.name,
                "url": f"https://x.com/warga/status/{thread_id}",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        labels.append(label)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"version": 1, "threads": entries}, indent=2),
        encoding="utf-8",
    )
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(
        json.dumps(
            {
                "version": 1,
                "status": "reviewed",
                "labels": labels,
                "splits": {"dev": ["t-park"], "test": ["t-road"]},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "threads_dir": threads_dir,
        "manifest": manifest,
        "labels": labels_path,
    }


def _run_cli(tmp_path: Path, fixture: dict[str, Path], client: FakeLLMClient, systems: str):
    report_path = tmp_path / "artifacts" / "report.json"
    cases_path = tmp_path / "artifacts" / "cases.jsonl"
    tables_dir = tmp_path / "tables"
    exit_code = evaluate_main(
        [
            "--threads-dir",
            str(fixture["threads_dir"]),
            "--manifest",
            str(fixture["manifest"]),
            "--labels",
            str(fixture["labels"]),
            "--split",
            "all",
            "--systems",
            systems,
            "--report-path",
            str(report_path),
            "--cases-path",
            str(cases_path),
            "--tables-dir",
            str(tables_dir),
            "--bootstrap-resamples",
            "50",
            "--seed",
            "7",
        ],
        llm_client=client,
    )
    return exit_code, report_path, cases_path, tables_dir


def test_cli_emits_traceable_report_cases_and_tables(tmp_path: Path) -> None:
    fixture = _write_fixture(tmp_path)
    client = FakeLLMClient(action=DecisionMode.EXECUTE, cost_usd=0.02)
    exit_code, report_path, cases_path, tables_dir = _run_cli(
        tmp_path, fixture, client, "P,B1,B3,B4"
    )
    assert exit_code == 0
    report_payload = json.loads(report_path.read_text(encoding="utf-8"))
    report = ThesisEvaluationReport.model_validate(report_payload)

    assert report.total_threads == 2
    assert report.case_counts["threads"] == 2
    assert report.case_counts["expected_runs"] == 8
    assert report.case_counts["completed_runs"] == 8
    assert report.case_counts["missing_runs"] == 0
    assert report.failures == []
    assert report.frozen_manifest_hashes["dataset_manifest"] == hashlib.sha256(
        fixture["manifest"].read_bytes()
    ).hexdigest()
    assert report.frozen_manifest_hashes["labels"] == hashlib.sha256(
        fixture["labels"].read_bytes()
    ).hexdigest()
    assert report.config_snapshot["llm_model"] == "fake-eval-model"
    assert report.config_snapshot["systems"] == ["P", "B1", "B3", "B4"]

    records = [
        ScoredCaseRecord.model_validate(json.loads(line))
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 8
    assert {record.system_id for record in records} == {
        SystemID.P,
        SystemID.B1,
        SystemID.B3,
        SystemID.B4,
    }
    for system_id in (SystemID.P, SystemID.B1, SystemID.B3, SystemID.B4):
        assert sum(1 for record in records if record.system_id == system_id) == 2

    b1_records = [record for record in records if record.system_id == SystemID.B1]
    expected_b1_f1 = compute_action_macro_f1(
        [record.prediction.predicted_action for record in b1_records],
        [record.gold_label.gold_action for record in b1_records],
    )
    assert report.system_metrics["B1"].action_macro_f1 == pytest.approx(
        round(expected_b1_f1, 4)
    )
    assert report.system_metrics["B1"].mean_cost_usd == pytest.approx(0.02)
    assert report.system_metrics["B4"].mean_cost_usd == pytest.approx(0.04)
    assert report.system_metrics["P"].mean_cost_usd == 0.0
    assert report.system_metrics["P"].mean_latency_ms > 0.0

    assert report.hypotheses["H2"].outcome == HypothesisOutcome.INCONCLUSIVE
    assert report.hypotheses["H4"].outcome == HypothesisOutcome.INCONCLUSIVE
    assert report.hypotheses["H5"].outcome == HypothesisOutcome.PASSED

    markdown = (tables_dir / "thesis_tables.md").read_text(encoding="utf-8")
    latex = (tables_dir / "thesis_tables.tex").read_text(encoding="utf-8")
    assert "KAWAL Thesis Evaluation Tables" in markdown
    assert "Table 1: System Comparison" in markdown
    assert "INCONCLUSIVE" in markdown
    assert "Dataset manifest SHA-256" in markdown
    assert "local Ollama inference" in markdown
    assert "KAWAL (Proposed Full)" in markdown
    assert "Rules-Only Static Thresholds" in markdown
    assert "192 aduan" not in markdown
    assert "100.0%" not in markdown
    assert "\\begin{table*}" in latex
    assert "\\toprule" in latex
    assert "INCONCLUSIVE" in latex
    assert "Tabel 1" not in markdown


def test_cli_replays_recorded_cassette_without_live_provider(tmp_path: Path) -> None:
    fixture = _write_fixture(tmp_path)
    cassette_path = tmp_path / "cassette.json"
    inputs, labels, _ = load_eval_dataset(
        threads_dir=fixture["threads_dir"],
        manifest_path=fixture["manifest"],
        labels_path=fixture["labels"],
        split="all",
    )
    recorder = CassetteChatClient(
        cassette_path,
        mode="record",
        inner=FakeChatClient(),
        overwrite=True,
    )
    run_thread_evaluation(
        inputs,
        labels,
        systems=(SystemID.B1, SystemID.B4, SystemID.A5),
        llm_client=OllamaDecisionClient(recorder),
        n_bootstrap_resamples=10,
        split="all",
    )

    report_path = tmp_path / "replay" / "report.json"
    cases_path = tmp_path / "replay" / "cases.jsonl"
    exit_code = evaluate_main(
        [
            "--threads-dir",
            str(fixture["threads_dir"]),
            "--manifest",
            str(fixture["manifest"]),
            "--labels",
            str(fixture["labels"]),
            "--split",
            "all",
            "--systems",
            "P,B1,B4,A5",
            "--report-path",
            str(report_path),
            "--cases-path",
            str(cases_path),
            "--tables-dir",
            str(tmp_path / "replay" / "tables"),
            "--bootstrap-resamples",
            "10",
            "--cassette",
            str(cassette_path),
            "--replay-cassette",
        ]
    )
    assert exit_code == 0
    report = ThesisEvaluationReport.model_validate(
        json.loads(report_path.read_text(encoding="utf-8"))
    )
    assert report.failures == []
    assert report.case_counts["completed_runs"] == 8
    assert report.system_metrics["B1"].mean_cost_usd == pytest.approx(0.003)
    assert report.system_metrics["B4"].mean_cost_usd == pytest.approx(0.006)
    assert report.system_metrics["A5"].mean_cost_usd == pytest.approx(0.003)
    assert report.config_snapshot["cassette_mode"] == "replay"
    assert report.config_snapshot["llm_model"] == "fake-cassette-model"
    assert report.config_snapshot["llm_provider"] == "ollama"
    assert report.config_snapshot["llm_api_style"] == "ollama_native_chat"
    assert report.config_snapshot["cost_policy"] == "local_unbilled"
    assert report.config_snapshot["trust_priors_version"] == "thread-trust-priors-v1"


def test_runner_records_failures_and_missing_runs(tmp_path: Path) -> None:
    fixture = _write_fixture(tmp_path)
    client = FakeLLMClient(fail=True)
    exit_code, report_path, cases_path, tables_dir = _run_cli(
        tmp_path, fixture, client, "P,B1"
    )
    assert exit_code == 1
    report = ThesisEvaluationReport.model_validate(
        json.loads(report_path.read_text(encoding="utf-8"))
    )
    assert report.case_counts["expected_runs"] == 4
    assert report.case_counts["completed_runs"] == 2
    assert report.case_counts["missing_runs"] == 2
    assert len(report.failures) == 2
    assert {failure["system_id"] for failure in report.failures} == {"B1"}
    assert all(failure["thread_id"] in {"t-park", "t-road"} for failure in report.failures)
    assert report.system_metrics["B1"].evaluated_cases == 0
    assert report.system_metrics["B1"].failed_cases == 2
    assert report.system_metrics["P"].evaluated_cases == 2
    records = [
        ScoredCaseRecord.model_validate(json.loads(line))
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 2
    assert all(record.system_id == SystemID.P for record in records)
    assert (tables_dir / "thesis_tables.md").is_file()


def test_table_generator_rejects_legacy_simulated_report() -> None:
    legacy = {
        "report_version": "legacy-simulated-v1",
        "total_cases": 192,
        "total_families": 24,
        "system_metrics": {
            "P": {
                "action_macro_f1": 1.0,
                "action_accuracy": 1.0,
                "mean_cost_usd": 0.001,
                "mean_latency_ms": 56.25,
            }
        },
        "hypotheses": {},
        "robustness_invariants": {},
    }
    with pytest.raises(ValueError):
        generate_markdown_tables(legacy, [])
    with pytest.raises(ValueError):
        generate_latex_tables(legacy, [])


def test_table_generator_requires_frozen_hashes(tmp_path: Path) -> None:
    fixture = _write_fixture(tmp_path)
    client = FakeLLMClient()
    _, report_path, _, _ = _run_cli(tmp_path, fixture, client, "P,B1")
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["frozen_manifest_hashes"] = {}
    with pytest.raises(ValueError):
        generate_markdown_tables(payload, [])
