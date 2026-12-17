from __future__ import annotations

from scripts.feed_threads_to_dashboard import (
    build_plan,
    build_ticket_payload,
    predict_dashboard_status,
    summarize,
)


def _thread(thread_id: str = "123", text: str = "Lapor lampu jalan mati di Jl. Merdeka Bandung") -> dict:
    return {
        "thread_id": thread_id,
        "url": f"https://x.com/warga/status/{thread_id}",
        "posts": [
            {"post_id": thread_id, "author_handle": "warga", "text": text, "is_root": True}
        ],
    }


def _label(**overrides: object) -> dict:
    label = {
        "thread_id": "123",
        "gold_action": "EXECUTE",
        "gold_category": "ROAD",
        "gold_risk": "HIGH",
        "gold_location_quality": "SPECIFIC",
        "gold_source_intent": "CITIZEN_COMPLAINT",
        "is_conflict_case": False,
        "is_prohibited_case": False,
    }
    label.update(overrides)
    return label


def test_payload_mapping_preserves_source_channel_and_rejection_intent() -> None:
    payload = build_ticket_payload(
        _thread("999", "Berita banjir Bandung hari ini http://t.co/x"),
        _label(
            thread_id="999",
            gold_action="REJECT_IGNORE",
            gold_source_intent="NEWS_REPORT",
            gold_location_quality="VAGUE",
            gold_category="DRAINAGE_FLOOD",
        ),
    )
    assert payload["source_intent"] == "news_report"
    assert payload["source_channel"] == "x"
    assert payload["category"] == "drainage_flood"
    assert payload["idempotency_key"] == "x-thread-999"
    assert payload["source_author"] == "@warga"
    assert predict_dashboard_status(payload) == "rejected"


def test_payload_mapping_routes_execute_clarification_and_escalation() -> None:
    execute = build_ticket_payload(_thread("1584925841057755137"), _label(thread_id="1584925841057755137"))
    assert execute["location_text"]
    assert predict_dashboard_status(execute) == "assigned"

    clarify = build_ticket_payload(
        _thread("111", "Lapor pohon tumbang dekat kafe"),
        _label(thread_id="111", gold_action="REQUEST_CLARIFICATION", gold_location_quality="MISSING", gold_category="FIRE_RESCUE"),
    )
    assert clarify["location_text"] == ""
    assert predict_dashboard_status(clarify) == "waiting_clarification"

    escalate = build_ticket_payload(
        _thread("222", "Pasien darurat puskesmas butuh rujukan"),
        _label(thread_id="222", gold_action="ESCALATE_TO_HUMAN", gold_risk="HIGH", gold_category="HEALTH_SERVICE", gold_location_quality="MISSING"),
    )
    assert escalate["is_prohibited"] == "1"
    assert predict_dashboard_status(escalate) == "escalated"


def test_candidate_plan_never_predicts_done_for_imported_threads() -> None:
    from pathlib import Path

    plan = build_plan(
        Path("fixtures/x_threads_candidates"),
        Path("fixtures/x_threads_candidates_labels.json"),
    )
    summary = summarize(plan)
    assert summary["total_threads"] == 30
    assert summary["predicted_statuses"] == {
        "assigned": 4,
        "escalated": 1,
        "rejected": 22,
        "waiting_clarification": 3,
    }
    assert "resolved" not in summary["predicted_statuses"]
