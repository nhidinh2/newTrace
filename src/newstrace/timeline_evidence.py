"""Inspectable lexical comparisons, without inferring claim truth or provenance."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from newstrace.clustering.labeling import split_sentences
from newstrace.models import Article
from newstrace.utils import ensure_utc, jaccard, normalize_whitespace, token_set, truncate

NOVELTY_THRESHOLD = 0.6
MIN_SENTENCE_TOKENS = 4
PASSAGE_PREVIEW_LIMIT = 320
TIMELINE_COMPARISON_NOTE = (
    "Token-set Jaccard compares each eligible sentence with all eligible sentences in "
    "preceding non-duplicate reports in dataset publication order. Same-report sentences "
    "never compare with each other. Equal timestamps use article ID order; undated reports "
    "come last, without establishing chronology. Below-threshold overlap means potentially "
    "new wording, not a new fact. Overlap does not establish copying, agreement, contradiction, "
    "truth or source independence. Previews are bounded; scores use complete sentences."
)


class TimelinePassageMatch(BaseModel):
    article_id: int
    sentence_index: int
    text: str
    text_truncated: bool
    source_domain: str
    url: str
    published_at: datetime | None
    similarity: float
    temporal_relation: Literal["earlier_publication", "equal_publication", "unknown_publication"]


class TimelineSentenceAssessment(BaseModel):
    sentence_index: int
    text: str
    text_truncated: bool
    token_count: int
    status: Literal["potentially_new", "lexical_overlap", "insufficient_tokens"]
    compared_sentence_count: int
    best_match: TimelinePassageMatch | None = None


@dataclass
class PriorTimelineSentence:
    article: Article
    sentence_index: int
    text: str
    tokens: set[str]


@dataclass
class TimelineComparisonPool:
    """Exact positive-overlap candidates, with earliest ties and full populations."""

    sentences: list[PriorTimelineSentence] = field(default_factory=list)
    postings: dict[str, set[int]] = field(default_factory=dict)
    token_sets: set[frozenset[str]] = field(default_factory=set)
    sentence_count: int = 0

    def candidates(self, tokens: set[str]) -> list[PriorTimelineSentence]:
        indices: set[int] = set()
        for token in tokens:
            indices.update(self.postings.get(token, ()))
        return [self.sentences[i] for i in sorted(indices)]

    def extend(self, sentences: list[PriorTimelineSentence]) -> None:
        for sentence in sentences:
            self.sentence_count += 1
            key = frozenset(sentence.tokens)
            if key in self.token_sets:
                continue
            self.token_sets.add(key)
            index = len(self.sentences)
            self.sentences.append(sentence)
            for token in sentence.tokens:
                self.postings.setdefault(token, set()).add(index)


def assess_report_sentences(
    article: Article, prior: TimelineComparisonPool
) -> list[TimelineSentenceAssessment]:
    """Compare full token sets, then append this report's eligible sentences.

    The pool represents all earlier eligible sentences, including overlaps.
    Zero-overlap candidates and later identical token sets cannot improve the
    positive maximum or earliest tie, so need no scoring. No ORM writes/fetches.
    """
    assessments: list[TimelineSentenceAssessment] = []
    pending: list[PriorTimelineSentence] = []
    for index, text in enumerate(split_sentences(article.body_text)):
        tokens = token_set(text)
        eligible = len(tokens) >= MIN_SENTENCE_TOKENS
        best: PriorTimelineSentence | None = None
        score = 0.0
        if eligible:
            for candidate in prior.candidates(tokens):
                similarity = jaccard(tokens, candidate.tokens)
                if similarity > score:
                    best, score = candidate, similarity
        match = None
        if best is not None:
            current_time = ensure_utc(article.published_at)
            prior_time = ensure_utc(best.article.published_at)
            relation: Literal["earlier_publication", "equal_publication", "unknown_publication"] = (
                "unknown_publication"
            )
            if current_time is not None and prior_time is not None:
                relation = (
                    "equal_publication" if current_time == prior_time else "earlier_publication"
                )
            match = TimelinePassageMatch(
                article_id=best.article.id,
                sentence_index=best.sentence_index,
                text=truncate(best.text, PASSAGE_PREVIEW_LIMIT),
                text_truncated=len(normalize_whitespace(best.text)) > PASSAGE_PREVIEW_LIMIT,
                source_domain=best.article.source_domain,
                url=best.article.url,
                published_at=prior_time,
                similarity=score,
                temporal_relation=relation,
            )
        assessments.append(
            TimelineSentenceAssessment(
                sentence_index=index,
                text=truncate(text, PASSAGE_PREVIEW_LIMIT),
                text_truncated=len(normalize_whitespace(text)) > PASSAGE_PREVIEW_LIMIT,
                token_count=len(tokens),
                status=(
                    "insufficient_tokens"
                    if not eligible
                    else "lexical_overlap"
                    if score >= NOVELTY_THRESHOLD
                    else "potentially_new"
                ),
                compared_sentence_count=prior.sentence_count if eligible else 0,
                best_match=match,
            )
        )
        if eligible:
            pending.append(PriorTimelineSentence(article, index, text, tokens))
    prior.extend(pending)
    return assessments
