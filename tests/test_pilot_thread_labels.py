from __future__ import annotations

import json
from pathlib import Path

from contracts.models import DecisionMode
from services.evaluation.contracts import GoldLabel
from services.harness.sources import ReplayXThreadSource


def _load() -> tuple[dict, dict]:
    manifest = json.loads(Path("fixtures/x_threads_manifest.json").read_text())
    payload = json.loads(Path("fixtures/x_thread_labels.json").read_text())
    return manifest, payload


def test_pilot_labels_validate_against_gold_label_and_manifest() -> None:
    manifest, payload = _load()
    manifest_ids = {entry["thread_id"] for entry in manifest["threads"]}
    labels = [GoldLabel.model_validate(item) for item in payload["labels"]]

    assert len(labels) == 30
    assert {label.thread_id for label in labels} == manifest_ids
    assert len({label.thread_id for label in labels}) == 30
    assert payload["status"] in {"draft_pending_owner_review", "reviewed"}
    assert all(label.annotator_ids for label in labels)
    assert all(label.evidence_note.strip() for label in labels)


def test_pilot_labels_cover_all_categories_and_five_modes_are_defined() -> None:
    _, payload = _load()
    labels = [GoldLabel.model_validate(item) for item in payload["labels"]]

    assert len({label.gold_category for label in labels}) == 12
    assert {mode.value for mode in DecisionMode} == {
        "EXECUTE",
        "RE_EVALUATE",
        "REQUEST_CLARIFICATION",
        "ESCALATE_TO_HUMAN",
        "REJECT_IGNORE",
    }
    assert any(label.gold_action == DecisionMode.REQUEST_CLARIFICATION for label in labels)
    assert any(label.gold_action == DecisionMode.ESCALATE_TO_HUMAN for label in labels)
    assert any(label.gold_action == DecisionMode.REJECT_IGNORE for label in labels)


def test_pilot_splits_are_disjoint_balanced_and_replayable() -> None:
    manifest, payload = _load()
    labels = [GoldLabel.model_validate(item) for item in payload["labels"]]
    dev = set(payload["splits"]["dev"])
    test = set(payload["splits"]["test"])
    manifest_ids = {entry["thread_id"] for entry in manifest["threads"]}

    assert len(dev) == 15
    assert len(test) == 15
    assert dev.isdisjoint(test)
    assert dev | test == manifest_ids
    assert {label.thread_id for label in labels} == manifest_ids

    for entry in manifest["threads"]:
        thread = ReplayXThreadSource(Path("fixtures") / entry["file"]).fetch()
        assert thread.thread_id == entry["thread_id"]
        assert thread.context_text().strip()
