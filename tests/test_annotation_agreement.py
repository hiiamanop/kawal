from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.annotation_agreement import (
    agreement_markdown,
    cohen_kappa,
    compute_annotation_agreement,
    load_annotation_file,
    main as agreement_main,
)
from services.evaluation.contracts import GoldLabel


def _label(thread_id: str, **overrides: object) -> GoldLabel:
    data: dict[str, object] = {
        "thread_id": thread_id,
        "gold_action": "EXECUTE",
        "gold_category": "ROAD",
        "gold_risk": "MEDIUM",
        "gold_source_intent": "CITIZEN_COMPLAINT",
        "gold_location_quality": "SPECIFIC",
        "is_conflict_case": False,
        "is_prohibited_case": False,
        "annotator_ids": ("annotator-a",),
        "evidence_note": "Thread names a specific road problem.",
    }
    data.update(overrides)
    return GoldLabel.model_validate(data)


def test_cohen_kappa_known_small_example() -> None:
    a = ["A", "A", "B", "B"]
    b = ["A", "B", "B", "B"]
    assert cohen_kappa(a, b) == pytest.approx(0.5)
    assert cohen_kappa(a, a) == 1.0
    assert cohen_kappa([], []) == 0.0


def test_compute_annotation_agreement_reports_fields_and_disagreements() -> None:
    labels_a = {
        "t1": _label("t1"),
        "t2": _label("t2", gold_action="REJECT_IGNORE", gold_source_intent="NEWS_REPORT"),
        "t3": _label("t3", gold_action="REJECT_IGNORE", gold_source_intent="NEWS_REPORT"),
        "t4": _label("t4", gold_action="REJECT_IGNORE", gold_source_intent="NEWS_REPORT"),
    }
    labels_b = {
        "t1": _label("t1", annotator_ids=("annotator-b",)),
        "t2": _label(
            "t2",
            gold_action="REJECT_IGNORE",
            gold_source_intent="NEWS_REPORT",
            annotator_ids=("annotator-b",),
        ),
        "t3": _label(
            "t3",
            gold_action="REQUEST_CLARIFICATION",
            gold_source_intent="NEWS_REPORT",
            annotator_ids=("annotator-b",),
        ),
        "t4": _label("t4", gold_action="REJECT_IGNORE", gold_source_intent="NEWS_REPORT"),
    }
    report = compute_annotation_agreement(labels_a, labels_b)
    assert report["threads_compared"] == 4
    assert report["full_agreement_threads"] == 3
    assert report["full_agreement_rate"] == 0.75
    assert report["fields"]["gold_action"]["agreements"] == 3
    assert report["fields"]["gold_action"]["agreement_rate"] == 0.75
    assert len(report["disagreements"]) == 1
    assert report["disagreements"][0]["thread_id"] == "t3"
    assert report["disagreements"][0]["field"] == "gold_action"
    assert "t3" in agreement_markdown(report)


def test_compute_annotation_agreement_reports_missing_threads() -> None:
    report = compute_annotation_agreement(
        {"t1": _label("t1"), "t2": _label("t2")},
        {"t1": _label("t1", annotator_ids=("annotator-b",)), "t3": _label("t3")},
    )
    assert report["only_in_a"] == ["t2"]
    assert report["only_in_b"] == ["t3"]
    assert report["threads_compared"] == 1


def test_annotation_file_rejects_duplicate_thread_ids(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    payload = {
        "labels": [
            _label("t1").model_dump(mode="json"),
            _label("t1").model_dump(mode="json"),
        ]
    }
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="DUPLICATE_THREAD_LABEL"):
        load_annotation_file(path)


def test_annotation_agreement_cli_writes_json_and_markdown(tmp_path: Path) -> None:
    path_a = tmp_path / "a.json"
    path_b = tmp_path / "b.json"
    path_a.write_text(
        json.dumps({"labels": [_label("t1").model_dump(mode="json")]})
    )
    path_b.write_text(
        json.dumps(
            {
                "labels": [
                    _label("t1", annotator_ids=("annotator-b",)).model_dump(
                        mode="json"
                    )
                ]
            }
        )
    )
    out_json = tmp_path / "out" / "agreement.json"
    out_md = tmp_path / "out" / "agreement.md"
    assert (
        agreement_main(
            [
                "--annotator-a",
                str(path_a),
                "--annotator-b",
                str(path_b),
                "--name-a",
                "owner",
                "--name-b",
                "second-reviewer",
                "--output-json",
                str(out_json),
                "--output-md",
                str(out_md),
            ]
        )
        == 0
    )
    report = json.loads(out_json.read_text())
    assert report["annotator_a"] == "owner"
    assert report["threads_compared"] == 1
    assert report["full_agreement_rate"] == 1.0
    assert "Field agreement" in out_md.read_text()
