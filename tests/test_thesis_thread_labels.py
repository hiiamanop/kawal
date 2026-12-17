from __future__ import annotations

import hashlib
import json
from pathlib import Path

from services.evaluation.contracts import GoldLabel
from services.harness.sources import ReplayXThreadSource


def test_thesis_thread_labels_validate_and_cover_manifest() -> None:
    manifest = json.loads(
        Path("fixtures/x_threads_thesis_manifest.json").read_text()
    )
    payload = json.loads(
        Path("fixtures/x_threads_thesis_labels.json").read_text()
    )
    labels = [GoldLabel.model_validate(item) for item in payload["labels"]]
    manifest_ids = {entry["thread_id"] for entry in manifest["threads"]}

    assert payload["status"] == "reviewed"
    assert len(labels) == len(manifest_ids)
    assert {label.thread_id for label in labels} == manifest_ids
    assert len({label.thread_id for label in labels}) == len(labels)
    assert all(label.annotator_ids == ("assistant-draft", "owner-review") for label in labels)

    for entry in manifest["threads"]:
        path = Path("fixtures") / entry["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
        thread = ReplayXThreadSource(path).fetch()
        matching = [label for label in labels if label.thread_id == thread.thread_id]
        assert len(matching) == 1
        assert matching[0].evidence_note.strip()
