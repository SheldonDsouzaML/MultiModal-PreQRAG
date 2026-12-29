"""Question classification and query preprocessing inspired by PreQRAG."""

from collections.abc import Callable
from dataclasses import dataclass
import re

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "compare",
    "describe", "did", "do", "does", "explain", "for", "from", "how", "in",
    "into", "is", "it", "of", "on", "or", "the", "their", "them", "these",
    "this", "to", "use", "used", "using", "was", "what", "when", "where",
    "which", "who", "why", "with",
}
_MULTI_SCOPE_MARKERS = (
    "compare", "comparison", "contrast", "contrasting", "difference between",
    "differences between", "similarities between", "across the papers",
    "across studies", "across documents", "multiple documents",
    "each paper", "both papers", "these papers", "two papers",
    "according to each", "respectively",
)
_SINGLE_SCOPE_MARKERS = (
    "this paper", "the paper", "this document", "the document",
    "this study", "the study", "according to the paper", "in this study",
)
QueryRewriter = Callable[[str, str], list[str]]
ScopeClassifier = Callable[[str], str]


@dataclass(frozen=True)
class QueryPlan:
    """A retrieval plan with channel-specific single-doc rewrites or subquestions."""

    scope: str
    complexity: str
    strategy: str
    queries: list[str]
    reason: str
    sparse_query: str
    dense_query: str
    sub_questions: list[str]

    @property
    def retrieval_pairs(self) -> list[tuple[str, str]]:
        if self.scope == "single_document":
            return [(self.sparse_query, self.dense_query)]
        return [(query, query) for query in self.sub_questions]

    def as_trace(self) -> dict[str, str | int | list[str]]:
        return {
            "query_scope": self.scope,
            "query_complexity": self.complexity,
            "retrieval_strategy": self.strategy,
            "planned_query_count": len(self.retrieval_pairs),
            "planning_reason": self.reason,
            "sparse_query": self.sparse_query,
            "dense_query": self.dense_query,
            "sub_questions": self.sub_questions,
        }


class AdaptiveQueryPlanner:
    """Implements PreQRAG's single-vs-multi routing and targeted preprocessing."""

    def __init__(
        self,
        rewriter: QueryRewriter | None = None,
        classifier: ScopeClassifier | None = None,
        max_queries: int = 2,
    ):
        self.rewriter = rewriter
        self.classifier = classifier
        self.max_queries = max(1, min(max_queries, 2))

    @staticmethod
    def classify_rule_based(question: str) -> str:
        """Conservative rule-based scope classifier; corpus size is not a label."""
        lowered = " ".join(question.lower().split())
        if any(marker in lowered for marker in _MULTI_SCOPE_MARKERS):
            return "multi_document"
        # Questions asking for several explicitly named aspects can require
        # decomposition, but a generic conjunction is not sufficient by itself.
        if re.search(r"\b(compare|contrast|evaluate)\b", lowered):
            return "multi_document"
        if any(marker in lowered for marker in _SINGLE_SCOPE_MARKERS):
            return "single_document"
        return "single_document"

    def _fallback_single_rewrites(self, question: str) -> tuple[str, str]:
        terms = [
            token for token in _TOKEN.findall(question.lower())
            if token not in _STOPWORDS and len(token) > 2
        ]
        sparse = " ".join(dict.fromkeys(terms)) or question
        # Keep a fluent semantic query for dense retrieval; BM25 receives a
        # compact, keyword-oriented version as in the paper.
        return sparse, question

    @staticmethod
    def _fallback_subquestions(question: str) -> list[str]:
        """Split explicit comparison clauses without inventing missing facts."""
        normalized = " ".join(question.split())
        patterns = (
            r"\bwhereas\b", r"\bwhile\b", r"\bversus\b", r"\bvs\.?\b",
            r"\band\s+how\b", r"\band\s+what\b",
        )
        for pattern in patterns:
            parts = re.split(pattern, normalized, maxsplit=1, flags=re.IGNORECASE)
            if len(parts) == 2 and all(len(part.strip()) >= 8 for part in parts):
                return [part.strip(" ,?") + "?" for part in parts]
        # A comparison between two named subjects can often be separated at
        # "and"; only use this fallback when both sides have substantive text.
        parts = re.split(r"\s+and\s+", normalized, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2 and all(len(part.strip()) >= 10 for part in parts):
            return [part.strip(" ,?") + "?" for part in parts]
        return [normalized]

    @staticmethod
    def _clean(values: list[str]) -> list[str]:
        return list(dict.fromkeys(
            " ".join(value.split())
            for value in values
            if isinstance(value, str) and value.strip()
        ))[:2]

    def plan(self, question: str, document_count: int = 0) -> QueryPlan:
        normalized = " ".join(question.split())
        if not normalized:
            raise ValueError("Question cannot be empty.")

        scope = self.classify_rule_based(normalized)
        strategy = "rule_based_classification"
        if self.classifier is not None:
            try:
                classified = self.classifier(normalized)
                if classified in {"single_document", "multi_document"}:
                    scope = classified
                    strategy = "provider_classification"
            except Exception:
                strategy = "rule_based_after_classifier_error"

        if scope == "single_document":
            sparse_query, dense_query = self._fallback_single_rewrites(normalized)
            if self.rewriter is not None:
                try:
                    rewrites = self._clean(self.rewriter(normalized, scope))
                    if len(rewrites) >= 2:
                        sparse_query, dense_query = rewrites[0], rewrites[1]
                        strategy = "preqrag_dual_rewrite"
                    elif len(rewrites) == 1:
                        # A single provider rewrite is safer than fabricating a
                        # second semantic variant; preserve original dense query.
                        sparse_query = rewrites[0]
                        strategy = "preqrag_partial_rewrite_fallback"
                except Exception:
                    strategy = "rule_based_after_rewrite_error"
            queries = list(dict.fromkeys([sparse_query, dense_query]))
            complexity = "single_hop"
            sub_questions: list[str] = []
        else:
            sub_questions = self._fallback_subquestions(normalized)
            if self.rewriter is not None:
                try:
                    rewritten = self._clean(self.rewriter(normalized, scope))
                    if len(rewritten) == 2:
                        sub_questions = rewritten
                        strategy = "preqrag_decomposition"
                    elif len(rewritten) == 1:
                        strategy = "partial_decomposition_fallback"
                except Exception:
                    strategy = "rule_based_after_decomposition_error"
            queries = sub_questions
            sparse_query = dense_query = normalized
            complexity = "multi_hop"

        reason = (
            f"{scope} question classified before retrieval; "
            f"{'two channel-specific rewrites' if scope == 'single_document' else 'bounded sub-question decomposition'}"
        )
        return QueryPlan(
            scope=scope,
            complexity=complexity,
            strategy=strategy,
            queries=queries,
            reason=reason,
            sparse_query=sparse_query,
            dense_query=dense_query,
            sub_questions=sub_questions,
        )
