"""Bounded-work diagnostics; these measure search limits, not duplicate recall."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

MAX_UNMATCHED_EXAMPLES = 10


@dataclass(frozen=True)
class CandidateDiagnostics:
    strategy: Literal["not_run", "indexed", "window_scan"] = "not_run"
    candidates_scored: int = 0
    truncated: bool = False


@dataclass
class DuplicateDetectionStats:
    """Completed checks, including checks whose subsequent persistence fails."""

    checked_articles: int = 0
    exact_matches: int = 0
    near_checks: int = 0
    window_scan_checks: int = 0
    candidates_scored: int = 0
    truncated_checks: int = 0
    truncated_unmatched_checks: int = 0
    truncated_unmatched_urls: list[str] = field(default_factory=list)

    def record(
        self,
        diagnostics: CandidateDiagnostics,
        *,
        is_duplicate: bool,
        canonical_url: str | None = None,
    ) -> None:
        self.checked_articles += 1
        if diagnostics.strategy == "not_run":
            self.exact_matches += 1
            return
        self.near_checks += 1
        self.window_scan_checks += int(diagnostics.strategy == "window_scan")
        self.candidates_scored += diagnostics.candidates_scored
        self.truncated_checks += int(diagnostics.truncated)
        self.truncated_unmatched_checks += int(diagnostics.truncated and not is_duplicate)
        if (
            diagnostics.truncated
            and not is_duplicate
            and canonical_url
            and len(self.truncated_unmatched_urls) < MAX_UNMATCHED_EXAMPLES
        ):
            self.truncated_unmatched_urls.append(canonical_url)

    def merge(self, other: DuplicateDetectionStats) -> None:
        for item in fields(self):
            if item.name != "truncated_unmatched_urls":
                setattr(self, item.name, getattr(self, item.name) + getattr(other, item.name))
        self.truncated_unmatched_urls = (
            self.truncated_unmatched_urls + other.truncated_unmatched_urls
        )[:MAX_UNMATCHED_EXAMPLES]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
