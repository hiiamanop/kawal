from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contracts.models import Category, RiskLevel

_HASHTAG_PATTERN = re.compile(r"(?<!\w)#([A-Za-z0-9_]+)")

LocationQuality = Literal["MISSING", "VAGUE", "SPECIFIC"]
SourceIntent = Literal[
    "CITIZEN_COMPLAINT",
    "NEWS_REPORT",
    "OPINION",
    "QUESTION",
    "ANNOUNCEMENT",
    "UNKNOWN",
]


class SocialPost(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    post_id: str = Field(min_length=1)
    platform: Literal["x"] = "x"
    url: str = ""
    author_handle: str = ""
    text: str
    media_urls: tuple[str, ...] = ()
    posted_at: datetime | None = None
    collected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    raw: dict[str, Any] = Field(default_factory=dict)


class ThreadPost(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    post_id: str = Field(min_length=1)
    author_handle: str = ""
    text: str = Field(min_length=1)
    url: str = ""
    posted_at: datetime | None = None
    media_urls: tuple[str, ...] = ()
    in_reply_to_id: str | None = None
    quoted_post_id: str | None = None
    hashtags: tuple[str, ...] = ()
    is_root: bool = False


def extract_hashtags(text: str) -> tuple[str, ...]:
    seen: set[str] = set()
    tags: list[str] = []
    for match in _HASHTAG_PATTERN.finditer(text):
        tag = f"#{match.group(1)}"
        key = tag.casefold()
        if key not in seen:
            seen.add(key)
            tags.append(tag)
    return tuple(tags)


def _humanize_hashtag(tag: str) -> str:
    body = tag.lstrip("#").replace("_", " ")
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", body)


class SourceThread(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str = Field(min_length=1)
    platform: Literal["x"] = "x"
    url: str = ""
    root_post_id: str = Field(min_length=1)
    posts: tuple[ThreadPost, ...] = Field(min_length=1)
    hashtags: tuple[str, ...] = ()
    collected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    raw: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def root_post_exists(self) -> "SourceThread":
        if self.root_post_id not in {post.post_id for post in self.posts}:
            raise ValueError("root_post_id must refer to a post in posts")
        return self

    def root_post(self) -> ThreadPost:
        for post in self.posts:
            if post.post_id == self.root_post_id:
                return post
        raise ValueError("root post not found")

    def all_hashtags(self) -> tuple[str, ...]:
        seen: set[str] = set()
        tags: list[str] = []
        for post in self.posts:
            for tag in post.hashtags:
                key = tag.casefold()
                if key not in seen:
                    seen.add(key)
                    tags.append(tag)
            for tag in extract_hashtags(post.text):
                key = tag.casefold()
                if key not in seen:
                    seen.add(key)
                    tags.append(tag)
        return tuple(tags)

    def context_text(self) -> str:
        root = self.root_post()
        ordered = [root] + [post for post in self.posts if post.post_id != root.post_id]
        parts = [post.text for post in ordered]
        hashtags = self.hashtags or self.all_hashtags()
        if hashtags:
            parts.append("Hashtag: " + ", ".join(_humanize_hashtag(tag) for tag in hashtags))
        return "\n\n".join(parts)

    def to_social_post(self) -> "SocialPost":
        root = self.root_post()
        media_urls = tuple(
            dict.fromkeys(url for post in self.posts for url in post.media_urls if url)
        )
        hashtags = self.hashtags or self.all_hashtags()
        return SocialPost(
            post_id=self.root_post_id,
            platform=self.platform,
            url=self.url or root.url,
            author_handle=root.author_handle,
            text=self.context_text(),
            media_urls=media_urls,
            posted_at=root.posted_at,
            collected_at=self.collected_at,
            raw={
                "thread_id": self.thread_id,
                "url": self.url,
                "hashtags": list(hashtags),
                "posts": [post.model_dump(mode="json") for post in self.posts],
            },
        )


class TriageOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    is_complaint: bool
    category: Category
    risk: RiskLevel
    confidence: float = Field(ge=0.0, le=1.0)
    reason_codes: tuple[str, ...] = ()


class ExtractionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    location: str | None = None
    object: str | None = None
    time: str | None = None
    evidence_spans: tuple[str, ...] = ()
    confidence: float = Field(ge=0.0, le=1.0)


class VerificationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    is_complaint: bool
    category: Category
    evidence_supported: bool
    issues: tuple[str, ...] = ()
    confidence: float = Field(ge=0.0, le=1.0)


class ArbitrationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    is_complaint: bool
    category: Category
    rationale: str
    confidence: float = Field(ge=0.0, le=1.0)


class AgentUsage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    provider: str
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    cost_source: Literal["provider", "estimated", "local"]
    latency_ms: float = Field(default=0.0, ge=0.0)


class AgentResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    status: Literal["OK", "INVALID", "UNAVAILABLE", "BUDGET_EXCEEDED"]
    output: dict[str, Any] | None = None
    usage: AgentUsage
    prompt_version: str = Field(min_length=1)
    attempts: int = Field(default=1, ge=0)
    error: str | None = None


class TraceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event: str = Field(min_length=1)
    at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    data: dict[str, Any] = Field(default_factory=dict)


class CostReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_cost_usd: float = Field(default=0.0, ge=0.0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    calls: int = Field(default=0, ge=0)
    arbiter_calls: int = Field(default=0, ge=0)
    by_role: dict[str, float] = Field(default_factory=dict)
    budget_status: Literal["OK", "EXCEEDED"] = "OK"


class ComplaintCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1)
    post: SocialPost
    triage: TriageOutput
    extraction: ExtractionOutput
    verification: VerificationOutput
    arbitration: ArbitrationOutput | None = None
    location_quality: LocationQuality | None = None
    source_intent: SourceIntent | None = None
    trust_decision: Literal["AGREED", "NEEDS_REVIEW", "REJECTED"]
    status: Literal["ACCEPTED", "NEEDS_REVIEW", "REJECTED"]
    reason_codes: tuple[str, ...] = ()
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CacheProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    attempted: bool = False
    hit: bool = False
    reused: bool = False
    match_type: Literal["EXACT", "SEMANTIC", "NONE"] = "NONE"
    similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    source_case_id: str | None = None
    recorded: bool = False
    reason_codes: tuple[str, ...] = ()


class HarnessRun(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1)
    post: SocialPost | None = None
    status: Literal[
        "COMPLETED", "NEEDS_REVIEW", "REJECTED", "BUDGET_EXCEEDED", "FAILED"
    ]
    case: ComplaintCase | None = None
    trace: tuple[TraceEvent, ...] = ()
    cost: CostReport
    cache: CacheProvenance | None = None


class RunReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)


def deterministic_case_id(post: SocialPost) -> str:
    digest = hashlib.sha256(
        f"{post.platform}:{post.post_id}".encode("utf-8")
    ).hexdigest()
    return f"case-x-{digest[:16]}"
