"""Exact, incremental sentence novelty without scanning every prior sentence."""

from __future__ import annotations

from newstrace.utils import jaccard, token_set


class SentenceNoveltyIndex:
    """Index accepted sentences for one timeline, using the existing Jaccard rule.

    A match at threshold t must overlap at least t * len(query) query tokens,
    since the union is at least as large as the query. Probe the least frequent
    query tokens until the unprobed fraction is strictly below t. Every possible
    match must occur in those postings; exact Jaccard decides the survivors.

    Only accepted sentences enter the index. Short/repeated sentences cannot
    suppress later reports, preserving the original greedy novelty semantics.
    State is local to a build, with memory proportional to accepted token
    occurrences. Common-heavy inputs can still require quadratic work.
    """

    def __init__(self, *, threshold: float) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("novelty threshold must be in (0, 1]")
        self.threshold = threshold
        self._sentences: list[set[str]] = []
        self._postings: dict[str, list[int]] = {}

    def accept(self, sentence: str) -> bool:
        """Return whether a sentence is new, remembering it only when accepted."""
        tokens = token_set(sentence)
        size = len(tokens)
        if size < 4:
            return False

        candidates: set[int] = set()
        # Frequency is evaluated against the current accepted corpus. The tie
        # break keeps probing deterministic without requiring a fixed vocabulary.
        probe_order = sorted(tokens, key=lambda token: (len(self._postings.get(token, ())), token))
        for probed, token in enumerate(probe_order, start=1):
            candidates.update(self._postings.get(token, ()))
            # Use division, as in Jaccard, and a strict inequality: equality at
            # the threshold is repeated, including the exact 3/5 boundary.
            if (size - probed) / size < self.threshold:
                break

        for candidate in sorted(candidates):
            prior = self._sentences[candidate]
            if (
                len(prior) != size
                and min(size, len(prior)) / max(size, len(prior)) < self.threshold
            ):
                continue
            if jaccard(tokens, prior) >= self.threshold:
                return False

        sentence_id = len(self._sentences)
        self._sentences.append(tokens)
        for token in tokens:
            self._postings.setdefault(token, []).append(sentence_id)
        return True
