from __future__ import annotations

import json
from pathlib import Path

from services.evaluation.contracts import GoldLabel
from services.harness.sources import ReplayXThreadSource


def test_candidate_labels_validate_and_cover_manifest() -> None:
    manifest = json.loads(
        Path("fixtures/x_threads_candidates_manifest.json").read_text()
    )
    payload = json.loads(
        Path("fixtures/x_threads_candidates_labels.json").read_text()
    )
    labels = [GoldLabel.model_validate(item) for item in payload["labels"]]
    manifest_ids = {entry["thread_id"] for entry in manifest["threads"]}

    assert len(labels) == 30
    assert {label.thread_id for label in labels} == manifest_ids
    assert len({label.thread_id for label in labels}) == 30
    assert payload["status"] in {"draft_pending_owner_review", "reviewed"}
    assert len({label.gold_category for label in labels}) == 12
    assert all(label.evidence_note.strip() for label in labels)

    for entry in manifest["threads"]:
        thread = ReplayXThreadSource(Path("fixtures") / entry["file"]).fetch()
        assert thread.thread_id in manifest_ids
        assert thread.context_text().strip()
