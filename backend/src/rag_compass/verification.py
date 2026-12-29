"""Claim-level citation checks, optional NLI verification, contradiction flags and abstention."""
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
        scores = {str(labels[index]).lower(): float(value) for index, value in enumerate(values)}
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
            if not cited:
                claims.append({
                    "claim": sentence, "status": "uncited",
                    "citation_ids": cited_ids, "entailment": None, "contradiction": None,
                })
                continue
            if self.scorer is None:
                claims.append({
                    "claim": sentence, "status": "citation_linked_unverified",
                    "citation_ids": cited_ids, "entailment": None, "contradiction": None,
                })
                continue
            scores = [self.scorer.score(item["text"], sentence) for item in cited]
            best_entailment = max(score["entailment"] for score in scores)
            strongest_contradiction = max(score["contradiction"] for score in scores)
            status = (
                "contradicted" if strongest_contradiction >= self.threshold
                else "supported" if best_entailment >= self.threshold
                else "unsupported"
            )
            claims.append({
                "claim": sentence, "status": status, "citation_ids": cited_ids,
                "entailment": round(best_entailment, 4),
                "contradiction": round(strongest_contradiction, 4),
            })
        unsupported = sum(
            item["status"] in {"uncited", "unsupported", "contradicted"}
            for item in claims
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
            "abstained": abstain,
            "verification_mode": "nli_cross_encoder" if self.scorer else "citation_integrity_only",
        }
