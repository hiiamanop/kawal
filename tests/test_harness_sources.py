from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from services.harness.sources import (
    AgentReachSourceError,
    AgentReachXSource,
    AgentReachXThreadSource,
    ReplayXSource,
    ReplayXThreadSource,
    SourceError,
)


FIXTURE = (
    Path(__file__).parent / "fixtures" / "x_posts" / "synthetic_road_bandung_001.json"
)


def test_replay_source_reads_fixture() -> None:
    posts = ReplayXSource(FIXTURE).fetch()
    assert len(posts) == 1
    assert posts[0].platform == "x"
    assert posts[0].post_id == "synthetic-road-bandung-001"
    assert "Jl. Kopo" in posts[0].text
    assert posts[0].collected_at is not None


def test_replay_source_reports_missing_fixture(tmp_path: Path) -> None:
    with pytest.raises(SourceError) as exc:
        ReplayXSource(tmp_path / "missing.json").fetch()
    assert exc.value.code == "FIXTURE_NOT_FOUND"


def test_agent_reach_source_parses_items() -> None:
    payload = {
        "ok": True,
        "items": [
            {
                "id": "123",
                "text": "Jalan rusak di Jl. Kopo Bandung",
                "url": "https://x.com/warga/status/123",
                "author": "warga",
                "created_at": "2026-11-20T08:00:00Z",
            }
        ],
    }

    def runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=json.dumps(payload),
            stderr="",
        )

    source = AgentReachXSource(binary="agent-reach", runner=runner)
    posts = source.fetch("jalan rusak bandung", limit=5)
    assert len(posts) == 1
    assert posts[0].post_id == "123"
    assert posts[0].author_handle == "warga"
    assert posts[0].posted_at is not None


def test_replay_source_reads_directory(tmp_path: Path) -> None:
    for index in (1, 2):
        (tmp_path / f"post-{index}.json").write_text(
            json.dumps(
                {
                    "post": {
                        "post_id": f"directory-post-{index}",
                        "platform": "x",
                        "url": f"https://x.com/example/status/{index}",
                        "text": f"Jalan rusak nomor {index}",
                        "collected_at": "2026-11-25T00:00:00+00:00",
                    }
                }
            ),
            encoding="utf-8",
        )

    posts = ReplayXSource(tmp_path).fetch(limit=10)
    assert [post.post_id for post in posts] == ["directory-post-1", "directory-post-2"]


def test_agent_reach_source_extracts_status_id_from_url() -> None:
    payload = {
        "ok": True,
        "items": [
            {
                "text": "Jalan rusak di Bandung",
                "url": "https://x.com/warga/status/987654321",
                "author": "warga",
            }
        ],
    }

    def runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=json.dumps(payload),
            stderr="",
        )

    posts = AgentReachXSource(binary="agent-reach", runner=runner).fetch(
        "jalan rusak bandung"
    )
    assert posts[0].post_id == "987654321"


def test_agent_reach_source_reports_need_setup() -> None:
    def runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("agent-reach")

    source = AgentReachXSource(binary="agent-reach", runner=runner)
    with pytest.raises(AgentReachSourceError) as exc:
        source.fetch("jalan rusak bandung")
    assert exc.value.code == "NEED_SETUP"


def test_agent_reach_source_reports_upstream_error() -> None:
    def runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout=json.dumps(
                {"ok": False, "error": {"code": "NEED_LOGIN", "message": "login X"}}
            ),
            stderr="",
        )

    source = AgentReachXSource(binary="agent-reach", runner=runner)
    with pytest.raises(AgentReachSourceError) as exc:
        source.fetch("jalan rusak bandung")
    assert exc.value.code == "NEED_LOGIN"


def test_agent_reach_thread_source_builds_full_context_with_hashtags() -> None:
    payload = {
        "ok": True,
        "items": [
            {
                "id": "100",
                "username": "warga_bdg",
                "url": "https://x.com/warga_bdg/status/100",
                "text": "Lapor #JalanRusak parah di Bandung. #Bandung",
                "created_at": "2026-11-20T08:00:00Z",
            },
            {
                "id": "101",
                "username": "warga_bdg",
                "in_reply_to_id": "100",
                "text": "Lokasinya di Jl. Kopo dekat pasar, ada foto.",
                "media_urls": ["https://example.com/damage.jpg"],
                "created_at": "2026-11-20T08:02:00Z",
            },
            {
                "id": "102",
                "username": "petugas",
                "in_reply_to_id": "100",
                "quoted_post_id": "90",
                "text": "Catatan petugas #TindakLanjut",
                "created_at": "2026-11-20T09:00:00Z",
            },
        ],
    }
    captured: list[list[str]] = []

    def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured.append(list(command))
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=json.dumps(payload),
            stderr="",
        )

    thread = AgentReachXThreadSource(binary="agent-reach", runner=runner).fetch(
        "https://x.com/warga_bdg/status/100"
    )

    assert captured[0] == [
        "agent-reach",
        "twitter",
        "thread",
        "https://x.com/warga_bdg/status/100",
    ]
    assert thread.thread_id == "100"
    assert thread.root_post_id == "100"
    assert len(thread.posts) == 3
    assert thread.posts[0].is_root is True
    assert thread.posts[1].in_reply_to_id == "100"
    assert thread.posts[2].quoted_post_id == "90"
    assert set(thread.all_hashtags()) == {"#JalanRusak", "#Bandung", "#TindakLanjut"}
    assert "Lapor #JalanRusak" in thread.context_text()
    assert "Jl. Kopo" in thread.context_text()
    social_post = thread.to_social_post()
    assert social_post.post_id == "100"
    assert social_post.text == thread.context_text()
    assert social_post.media_urls == ("https://example.com/damage.jpg",)
    assert social_post.raw["hashtags"] == ["#JalanRusak", "#Bandung", "#TindakLanjut"]


def test_replay_thread_source_reads_thread_fixture(tmp_path: Path) -> None:
    fixture = tmp_path / "thread.json"
    fixture.write_text(
        json.dumps(
            {
                "thread": {
                    "thread_id": "root-1",
                    "root_post_id": "root-1",
                    "url": "https://x.com/warga/status/root-1",
                    "posts": [
                        {
                            "post_id": "root-1",
                            "author_handle": "warga",
                            "text": "Lapor #BanjirBandung di Jl. Kopo",
                            "hashtags": ["#BanjirBandung"],
                            "is_root": True,
                        },
                        {
                            "post_id": "reply-1",
                            "author_handle": "warga",
                            "text": "Ketinggian air setengah meter.",
                            "in_reply_to_id": "root-1",
                        },
                    ],
                    "hashtags": ["#BanjirBandung"],
                }
            }
        ),
        encoding="utf-8",
    )
    thread = ReplayXThreadSource(fixture).fetch()
    assert thread.thread_id == "root-1"
    assert len(thread.posts) == 2
    assert "setengah meter" in thread.to_social_post().text


def test_agent_reach_parses_nested_raw_fields_and_twitter_dates() -> None:
    payload = {
        "ok": True,
        "items": [
            {
                "title": None,
                "url": "https://x.com/i/status/555",
                "author": "warga",
                "published_at": "Thu Dec 17 02:10:43 +0000 2026",
                "text": "Wilujeng enjing #BanjirBandung",
                "raw": {
                    "id": "555",
                    "author": "warga",
                    "text": "Wilujeng enjing #BanjirBandung",
                    "created_at": "Thu Dec 17 02:10:43 +0000 2026",
                    "url": "https://x.com/i/status/555",
                    "hashtags": ["#BanjirBandung"],
                    "media_urls": ["https://video.twimg.com/example.mp4"],
                },
            },
            {
                "title": None,
                "url": "https://x.com/i/status/556",
                "author": "warga",
                "published_at": "Thu Dec 17 02:20:00 +0000 2026",
                "text": "Lokasinya di Jl. Kopo",
                "raw": {
                    "id": "556",
                    "in_reply_to": "555",
                    "quoted_tweet": {"id": "444"},
                    "created_at": "Thu Dec 17 02:20:00 +0000 2026",
                },
            },
        ],
    }

    def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=json.dumps(payload),
            stderr="",
        )

    thread = AgentReachXThreadSource(binary="agent-reach", runner=runner).fetch(
        "https://x.com/i/status/555"
    )
    root = thread.root_post()
    assert root.post_id == "555"
    assert root.posted_at is not None and root.posted_at.year == 2026
    assert root.media_urls == ("https://video.twimg.com/example.mp4",)
    assert "#BanjirBandung" in root.hashtags
    reply = thread.posts[1]
    assert reply.in_reply_to_id == "555"
    assert reply.quoted_post_id == "444"
    assert reply.posted_at is not None

    post = AgentReachXSource(binary="agent-reach", runner=runner).fetch("banjir", limit=2)[0]
    assert post.media_urls == ("https://video.twimg.com/example.mp4",)
    assert post.posted_at is not None and post.posted_at.year == 2026
