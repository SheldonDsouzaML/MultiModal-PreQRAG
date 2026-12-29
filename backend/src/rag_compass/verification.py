"""Claim-level citation checks, NLI verification, conflict detection and abstention."""
import re
from typing import Protocol


_CITATION = re.compile(r"\[([0-9a-fA-F-]{8,})\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class EntailmentScorer(Protocol):
    def score(self, premise: str, hypothesis: str) -> dict[str, float]: ...


class CrossEncoderNLIScorer:
    """Lazy NLI cross-encoder; label mapping is read from the loaded model config."""

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base"):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    'Install verification support with: pip install -e ".[verify]"'
                ) from exc
            self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, premise: str, hypothesis: str) -> dict[str, float]:
        model = self._load()
        values = model.predict([[premise, hypothesis]], apply_softmax=True)[0]
        labels = model.model.config.id2label
        scores = {
            str(labels[index]).lower(): float(value)
            for index, value in enumerate(values)
        }
        return {
            "entailment": next((v for k, v in scores.items() if "entail" in k), 0.0),
            "contradiction": next((v for k, v in scores.items() if "contrad" in k), 0.0),
            "neutral": next((v for k, v in scores.items() if "neutral" in k), 0.0),
        }


def split_claims(answer: str) -> list[str]:
    return [part.strip() for part in _SENTENCE.split(answer) if len(part.strip()) >= 12]


class ClaimVerifier:
    def __init__(self, scorer: EntailmentScorer | None = None, threshold: float = 0.55):
        self.scorer = scorer
        self.threshold = threshold

    def verify(self, answer: str, evidence: list[dict]) -> dict:
        by_id = {item["chunk_id"]: item for item in evidence}
        claims = []
        for sentence in split_claims(answer):
            cited_ids = _CITATION.findall(sentence)
            cited = [by_id[value] for value in cited_ids if value in by_id]
            if self.scorer is None:
                status = "citation_linked_unverified" if cited else "uncited"
                claims.append({
                    "claim": sentence, "status": status,
                    "citation_ids": cited_ids, "entailment": None, "contradiction": None,
                    "conflicting_chunk_ids": [],
                })
                continue

            # Score all retrieved passages, not only cited ones, so contradictory
            # evidence elsewhere in the result set is surfaced to the reviewer.
            all_scores = [
                (item, self.scorer.score(item["text"], sentence))
                for item in evidence
            ]
            cited_set = set(cited_ids)
            cited_scores = [
                score for item, score in all_scores
                if item["chunk_id"] in cited_set
            ]
            other_scores = [
                (item, score) for item, score in all_scores
                if item["chunk_id"] not in cited_set
            ]
            best_entailment = max(
                (score["entailment"] for score in cited_scores), default=0.0
            )
            cited_contradiction = max(
                (score["contradiction"] for score in cited_scores), default=0.0
            )
            conflicting_ids = [
                item["chunk_id"] for item, score in other_scores
                if score["contradiction"] >= self.threshold
            ]
            strongest_contradiction = max(
                [cited_contradiction] + [
                    score["contradiction"] for _, score in other_scores
                ],
                default=0.0,
            )
            if cited_contradiction >= self.threshold:
                status = "contradicted"
            elif conflicting_ids:
                status = "conflicting_evidence"
            elif not cited:
                status = "uncited"
            elif best_entailment >= self.threshold:
                status = "supported"
            else:
                status = "unsupported"
            claims.append({
                "claim": sentence,
                "status": status,
                "citation_ids": cited_ids,
                "entailment": round(best_entailment, 4),
                "contradiction": round(strongest_contradiction, 4),
                "conflicting_chunk_ids": conflicting_ids,
            })

        unsupported_statuses = {
            "uncited", "unsupported", "contradicted", "conflicting_evidence"
        }
        unsupported = sum(
            item["status"] in unsupported_statuses for item in claims
        )
        abstain = bool(claims) and unsupported == len(claims)
        return {
            "claims": claims,
            "claim_count": len(claims),
            "supported_claims": sum(item["status"] == "supported" for item in claims),
            "unverified_claims": sum(
                item["status"] == "citation_linked_unverified" for item in claims
            ),
            "unsupported_claims": unsupported,
            "contradicted_claims": sum(
                item["status"] in {"contradicted", "conflicting_evidence"}
                for item in claims
            ),
            "abstained": abstain,
            "verification_mode": "nli_cross_encoder" if self.scorer else "citation_integrity_only",
        }
