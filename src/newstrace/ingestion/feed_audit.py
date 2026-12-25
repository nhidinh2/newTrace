"""Versioned RSS attempt diagnostics, without private feed URLs or error text."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, computed_field


class FeedOutcome(BaseModel):
    topic: str | None = None
    feed_number: int = Field(ge=1)
    status: Literal["parsed", "empty", "parse_warning", "fetch_failed", "parse_failed"]
    article_count: int = Field(default=0, ge=0)
    issue: (
        Literal[
            "http_error",
            "fetch_error",
            "invalid_feed",
            "parser_warning",
            "parse_error",
            "unusable_entries",
        ]
        | None
    ) = None
    http_status: int | None = None
    skipped_entry_count: int = Field(default=0, ge=0)


class RssFeedAudit(BaseModel):
    schema_version: Literal[1] = 1
    configured_feed_count: int = Field(default=0, ge=0)
    collection_complete: bool = False
    outcomes: list[FeedOutcome] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def attempted_feed_count(self) -> int:
        return len(self.outcomes)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def successful_feed_count(self) -> int:
        return sum(row.status in {"parsed", "empty"} for row in self.outcomes)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def warning_feed_count(self) -> int:
        return sum(row.status == "parse_warning" for row in self.outcomes)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def failed_feed_count(self) -> int:
        return sum(row.status in {"fetch_failed", "parse_failed"} for row in self.outcomes)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def returned_article_count(self) -> int:
        return sum(row.article_count for row in self.outcomes)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def coverage_status(
        self,
    ) -> Literal["complete", "partial", "failed", "not_configured", "incomplete"]:
        if not self.collection_complete or self.attempted_feed_count != self.configured_feed_count:
            return "incomplete"
        if not self.configured_feed_count:
            return "not_configured"
        if self.failed_feed_count == self.attempted_feed_count:
            return "failed"
        if self.failed_feed_count or self.warning_feed_count:
            return "partial"
        return "complete"

    def messages(self) -> list[str]:
        messages = [
            f"rss topic={row.topic!r} feed #{row.feed_number}: {row.status} ({row.issue})"
            for row in self.outcomes
            if row.issue
        ]
        if self.coverage_status == "not_configured":
            messages.append("rss: no feeds configured for the selected topics")
        return messages


def saved_rss_feed_audit(config: dict[str, Any] | None) -> RssFeedAudit | None:
    """Historical, non-RSS and caller-supplied raw runs have no measured audit."""
    value = (config or {}).get("rss_feed_audit")
    required = {"schema_version", "configured_feed_count", "collection_complete", "outcomes"}
    if not isinstance(value, dict) or not required.issubset(value):
        return None
    try:
        return RssFeedAudit.model_validate(value)
    except ValidationError:
        return None
