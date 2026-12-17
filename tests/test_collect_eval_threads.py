from __future__ import annotations

import json
from pathlib import Path

import pytest

from contracts.harness import SourceThread, ThreadPost
from services.harness.sources import AgentReachXThreadSource, ReplayXThreadSource, SourceError
from scripts.collect_eval_threads import QuerySpec, ThreadCollector


class FakeSearchSource:
    def __init__(self, posts_by_query: dict[str, list[object]], failing: set[str] | None = None) -> None:
        self.posts_by_query = posts_by_query
        self.failing = failing or set()
        self.calls: list[tuple[str, int]] = []

    def fetch(self, query: str, limit: int = 5) -> list[object]:
        self.calls.append((query, limit))
        if query in self.failing:
            raise SourceError("UPSTREAM_ERROR", "search failed")
        return self.posts_by_query.get(query, [])[:limit]


class FakeThreadSource:
    def __init__(self, threads_by_target: dict[str, SourceThread], failing: set[str] | None = None) -> None:
        self.threads_by_target = threads_by_target
        self.failing = failing or set()
        self.calls: list[str] = []

    def fetch(self, target: str) -> SourceThread:
        self.calls.append(target)
        if target in self.failing:
            raise SourceError("NEED_LOGIN", "login required")
        return self.threads_by_target[target]


class FakePost:
    def __init__(self, post_id: str, url: str) -> None:
        self.post_id = post_id
        self.url = url


def _thread(thread_id: str, text: str = "Lapor jalan rusak di Jl. Kopo.") -> SourceThread:
    return SourceThread(
        thread_id=thread_id,
        root_post_id=thread_id,
        url=f"https://x.com/warga/status/{thread_id}",
        posts=(
            ThreadPost(
                post_id=thread_id,
                author_handle="warga",
                text=text,
                hashtags=("#JalanRusak",),
                is_root=True,
            ),
            ThreadPost(
                post_id=f"{thread_id}-reply",
                author_handle="warga",
                text="Lokasinya dekat pasar.",
                in_reply_to_id=thread_id,
            ),
        ),
    )


def test_collector_saves_thread_snapshots_manifest_and_replays(tmp_path: Path) -> None:
    threads = {
        "https://x.com/warga/status/t1": _thread("t1"),
        "https://x.com/warga/status/t2": _thread("t2", "Lapor banjir di Jl. Kopo."),
    }
    search = FakeSearchSource(
        {
            "jalan rusak": [FakePost("t1", "https://x.com/warga/status/t1")],
            "banjir": [FakePost("t2", "https://x.com/warga/status/t2")],
        }
    )
    thread_source = FakeThreadSource(threads)
    sleep_calls: list[float] = []
    collector = ThreadCollector(
        tmp_path / "threads",
        tmp_path / "manifest.json",
        search_source=search,
        thread_source=thread_source,
        search_delay_seconds=10.0,
        thread_delay_seconds=2.0,
        sleep_fn=sleep_calls.append,
    )

    summary = collector.collect(
        (
            QuerySpec("jalan rusak", None),
            QuerySpec("banjir", None),
        ),
        max_threads=2,
        search_limit=5,
        threads_per_query=1,
    )

    assert summary["total_threads"] == 2
    assert summary["new_threads"] == 2
    assert summary["errors"] == []
    assert len(search.calls) == 2
    assert len(thread_source.calls) == 2
    assert sleep_calls == [2.0, 10.0, 2.0]

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert {entry["thread_id"] for entry in manifest["threads"]} == {"t1", "t2"}
    assert all(len(entry["sha256"]) == 64 for entry in manifest["threads"])
    for entry in manifest["threads"]:
        path = tmp_path / entry["file"]
        assert path.is_file()
        replayed = ReplayXThreadSource(path).fetch()
        assert replayed.thread_id == entry["thread_id"]
        assert len(replayed.posts) == 2


def test_collector_deduplicates_existing_thread_ids(tmp_path: Path) -> None:
    post = FakePost("t1", "https://x.com/warga/status/t1")
    thread = _thread("t1")
    collector = ThreadCollector(
        tmp_path / "threads",
        tmp_path / "manifest.json",
        search_source=FakeSearchSource({"jalan rusak": [post, post]}),
        thread_source=FakeThreadSource({post.url: thread}),
        search_delay_seconds=0.0,
        thread_delay_seconds=0.0,
        sleep_fn=lambda _: None,
    )

    first = collector.collect((QuerySpec("jalan rusak"),), max_threads=2, threads_per_query=2)
    assert first["total_threads"] == 1
    second = collector.collect((QuerySpec("jalan rusak"),), max_threads=2, threads_per_query=2)
    assert second["total_threads"] == 1
    assert second["new_threads"] == 0
    assert len(list((tmp_path / "threads").glob("*.json"))) == 1


def test_collector_records_search_and_thread_errors_without_crashing(tmp_path: Path) -> None:
    bad_post = FakePost("t2", "https://x.com/warga/status/t2")
    good_post = FakePost("t1", "https://x.com/warga/status/t1")
    collector = ThreadCollector(
        tmp_path / "threads",
        tmp_path / "manifest.json",
        search_source=FakeSearchSource(
            {
                "failing search": [],
                "jalan rusak": [bad_post, good_post],
            },
            failing={"failing search"},
        ),
        thread_source=FakeThreadSource(
            {good_post.url: _thread("t1")},
            failing={bad_post.url},
        ),
        search_delay_seconds=0.0,
        thread_delay_seconds=0.0,
        sleep_fn=lambda _: None,
    )

    summary = collector.collect(
        (QuerySpec("failing search"), QuerySpec("jalan rusak")),
        max_threads=2,
        threads_per_query=2,
    )

    assert summary["total_threads"] == 1
    assert {error["stage"] for error in summary["errors"]} == {"search", "thread"}
    assert (tmp_path / "manifest.json").is_file()


def test_replay_thread_source_rejects_missing_fixture(tmp_path: Path) -> None:
    try:
        ReplayXThreadSource(tmp_path / "missing.json").fetch()
    except SourceError as exc:
        assert exc.code == "FIXTURE_NOT_FOUND"
    else:
        raise AssertionError("expected SourceError")


def test_default_queries_cover_all_categories_and_include_citizen_queries() -> None:
    from contracts.models import Category
    from scripts.collect_eval_threads import DEFAULT_QUERIES

    assert {spec.category_hint for spec in DEFAULT_QUERIES} == set(Category)
    assert len({spec.query for spec in DEFAULT_QUERIES}) == len(DEFAULT_QUERIES)
    assert all(spec.category_hint is not None for spec in DEFAULT_QUERIES)
    assert sum("lapor" in spec.query for spec in DEFAULT_QUERIES) >= 12


def test_thesis_query_bank_is_expanded_balanced_and_unique() -> None:
    from collections import Counter
    from contracts.models import Category
    from scripts.collect_eval_threads import THESIS_QUERIES

    assert len(THESIS_QUERIES) == 72
    counts = Counter(spec.category_hint for spec in THESIS_QUERIES)
    assert set(counts) == set(Category)
    assert all(count == 6 for count in counts.values())
    assert len({spec.query for spec in THESIS_QUERIES}) == len(THESIS_QUERIES)
    # Round-robin ordering keeps category coverage if collection stops early.
    assert [spec.category_hint for spec in THESIS_QUERIES[:12]] == list(Category)


def test_collector_excludes_thread_ids_from_existing_manifest(tmp_path: Path) -> None:
    post = FakePost("t1", "https://x.com/warga/status/t1")
    thread = _thread("t1")
    existing = tmp_path / "existing.json"
    existing.write_text(json.dumps({"threads": [{"thread_id": "t1"}]}))
    collector = ThreadCollector(
        tmp_path / "threads",
        tmp_path / "manifest.json",
        search_source=FakeSearchSource({"jalan rusak": [post]}),
        thread_source=FakeThreadSource({post.url: thread}),
        search_delay_seconds=0.0,
        thread_delay_seconds=0.0,
        sleep_fn=lambda _: None,
        exclude_manifest_path=existing,
    )

    summary = collector.collect((QuerySpec("jalan rusak"),), max_threads=1)
    assert summary["total_threads"] == 0
    assert summary["new_threads"] == 0


def test_collector_persists_manifest_and_reports_progress_after_each_thread(
    tmp_path: Path,
) -> None:
    post = FakePost("t1", "https://x.com/warga/status/t1")
    thread = _thread("t1")

    class ExplodingSearch:
        def fetch(self, query: str, limit: int = 5) -> list[object]:
            if query == "boom":
                raise RuntimeError("interrupted")
            return [post]

    progress: list[dict[str, object]] = []
    collector = ThreadCollector(
        tmp_path / "threads",
        tmp_path / "manifest.json",
        search_source=ExplodingSearch(),
        thread_source=FakeThreadSource({post.url: thread}),
        search_delay_seconds=0.0,
        thread_delay_seconds=0.0,
        sleep_fn=lambda _: None,
        progress_fn=progress.append,
    )

    with pytest.raises(RuntimeError):
        collector.collect(
            (QuerySpec("jalan rusak"), QuerySpec("boom")),
            max_threads=2,
            threads_per_query=1,
        )

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert [entry["thread_id"] for entry in manifest["threads"]] == ["t1"]
    assert progress == [
        {
            "collected": 1,
            "max_threads": 2,
            "thread_id": "t1",
            "category_hint": None,
            "query": "jalan rusak",
        }
    ]


def test_collector_excludes_thread_ids_from_multiple_manifests(tmp_path: Path) -> None:
    first = FakePost("t1", "https://x.com/warga/status/t1")
    second = FakePost("t2", "https://x.com/warga/status/t2")
    fresh = FakePost("t3", "https://x.com/warga/status/t3")
    manifests = []
    for index, thread_id in enumerate(("t1", "t2")):
        path = tmp_path / f"existing-{index}.json"
        path.write_text(json.dumps({"threads": [{"thread_id": thread_id}]}))
        manifests.append(path)
    collector = ThreadCollector(
        tmp_path / "threads",
        tmp_path / "manifest.json",
        search_source=FakeSearchSource({"jalan rusak": [first, second, fresh]}),
        thread_source=FakeThreadSource(
            {
                first.url: _thread("t1"),
                second.url: _thread("t2"),
                fresh.url: _thread("t3"),
            }
        ),
        search_delay_seconds=0.0,
        thread_delay_seconds=0.0,
        sleep_fn=lambda _: None,
        exclude_manifest_path=manifests,
    )
    summary = collector.collect((QuerySpec("jalan rusak"),), max_threads=3)
    assert summary["total_threads"] == 1
    assert [entry["thread_id"] for entry in summary and json.loads((tmp_path / "manifest.json").read_text())["threads"]] == ["t3"]


def test_collector_skips_filtered_and_duplicate_content_before_thread_fetch(
    tmp_path: Path,
) -> None:
    from datetime import datetime, timezone

    class RichPost:
        def __init__(self, post_id: str, text: str, author: str = "warga") -> None:
            self.post_id = post_id
            self.url = f"https://x.com/{author}/status/{post_id}"
            self.text = text
            self.author_handle = author
            self.posted_at = datetime(2026, 12, 10, tzinfo=timezone.utc)

    rejected = RichPost("reject-1", "tidak relevan")
    first = RichPost("dup-1", "Lapor jalan rusak parah di Bandung")
    duplicate = RichPost("dup-2", "Lapor jalan rusak parah di Bandung")
    good = RichPost("good-1", "Lapor jalan rusak di Jl. Kopo Bandung")
    threads = {
        first.url: _thread("dup-1", first.text),
        duplicate.url: _thread("dup-2", duplicate.text),
        good.url: _thread("good-1", good.text),
    }
    thread_source = FakeThreadSource(threads)
    collector = ThreadCollector(
        tmp_path / "threads",
        tmp_path / "manifest.json",
        search_source=FakeSearchSource(
            {"jalan rusak": [rejected, first, duplicate, good]}
        ),
        thread_source=thread_source,
        search_delay_seconds=0.0,
        thread_delay_seconds=0.0,
        sleep_fn=lambda _: None,
        result_filter=lambda post, spec: post.text != "tidak relevan",
    )
    summary = collector.collect(
        (QuerySpec("jalan rusak", None),),
        max_threads=2,
        threads_per_query=5,
    )
    assert summary["new_threads"] == 2
    assert summary["filtered_out"] == 1
    assert summary["skipped_duplicate_content"] == 1
    assert len(thread_source.calls) == 2
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert all(len(entry["content_sha256"]) == 64 for entry in manifest["threads"])


def test_collector_stops_immediately_on_rate_limited_search(tmp_path: Path) -> None:
    search = FakeSearchSource(
        {"q1": [], "q2": [], "q3": []},
        failing={"q1"},
    )
    collector = ThreadCollector(
        tmp_path / "threads",
        tmp_path / "manifest.json",
        search_source=search,
        thread_source=FakeThreadSource({}),
        search_delay_seconds=0.0,
        thread_delay_seconds=0.0,
        sleep_fn=lambda _: None,
    )
    failing_search = search
    original_fetch = failing_search.fetch

    def rate_limited_fetch(query: str, limit: int = 5):
        raise SourceError("RATE_LIMITED", "platform limit")

    failing_search.fetch = rate_limited_fetch  # type: ignore[method-assign]
    summary = collector.collect(
        (
            QuerySpec("q1"),
            QuerySpec("q2"),
            QuerySpec("q3"),
        ),
        max_threads=3,
        threads_per_query=1,
    )
    del original_fetch
    assert summary["rate_limited"] is True
    assert len(summary["errors"]) == 1
    assert summary["errors"][0]["code"] == "RATE_LIMITED"
    assert len(search.calls) == 0


def test_recency_operators_and_thesis_result_filter() -> None:
    from datetime import datetime, timezone

    from scripts.collect_eval_threads import (
        QuerySpec,
        thesis_result_matches,
        with_recency_operators,
    )

    class Post:
        def __init__(self, text: str, posted_at=None) -> None:
            self.text = text
            self.posted_at = posted_at

    spec = QuerySpec("jalan rusak bandung", __import__("contracts.models", fromlist=["Category"]).Category.ROAD)
    recent = datetime(2026, 12, 10, tzinfo=timezone.utc)
    old = datetime(2025, 1, 1, tzinfo=timezone.utc)
    since_date = datetime(2026, 11, 17, tzinfo=timezone.utc).date()
    assert thesis_result_matches(
        Post("Lapor jalan rusak di Bandung", recent), spec, since_date
    )
    assert not thesis_result_matches(
        Post("Lapor jalan rusak di Bandung", old), spec, since_date
    )
    assert not thesis_result_matches(
        Post("Lapor jalan rusak di Jakarta", recent), spec, since_date
    )
    assert not thesis_result_matches(
        Post("Lapor sampah menumpuk di Bandung", recent), spec, since_date
    )
    assert not thesis_result_matches(
        Post("Lapor jalan rusak di Bandung", None), spec, since_date
    )
    assert not thesis_result_matches(
        Post("BANDUNG LAUTAN BANJIR di jalan Bandung", recent), spec, since_date
    )
    assert not thesis_result_matches(
        Post("Kalo ada yang nanya kenapa bandung sering banjir", recent),
        spec,
        since_date,
    )
    assert not thesis_result_matches(
        Post("Ngga hujan aja trotoar di bandung udah extreme", recent),
        spec,
        since_date,
    )
    assert thesis_result_matches(
        Post("min tolong jalan sukarno hatta bandung gelap banget", recent),
        spec,
        since_date,
    )
    transformed = with_recency_operators((spec,), "2026-11-17")
    assert transformed[0].query.endswith(
        "since:2026-11-17 lang:id -filter:retweets"
    )
    assert with_recency_operators(transformed, "2026-11-17") == transformed
