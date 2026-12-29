from rag_compass.verification import ClaimVerifier


class FakeNLI:
    def score(self, premise, hypothesis):
        if "supports" in premise:
            return {"entailment": 0.91, "contradiction": 0.02, "neutral": 0.07}
        return {"entailment": 0.01, "contradiction": 0.94, "neutral": 0.05}


def _evidence(text):
    return [{"chunk_id": "12345678-abcd-1234-abcd-123456789012", "text": text}]


def test_claim_verifier_marks_entailment():
    answer = "The model improves recall substantially [12345678-abcd-1234-abcd-123456789012]."
    result = ClaimVerifier(FakeNLI()).verify(
        answer, _evidence("This passage supports the stated improvement.")
    )
    assert result["claims"][0]["status"] == "supported"
    assert result["supported_claims"] == 1
    assert result["abstained"] is False


def test_claim_verifier_detects_contradiction_and_abstains():
    answer = "The model improves recall substantially [12345678-abcd-1234-abcd-123456789012]."
    result = ClaimVerifier(FakeNLI()).verify(
        answer, _evidence("This passage contradicts the claim.")
    )
    assert result["claims"][0]["status"] == "contradicted"
    assert result["abstained"] is True


def test_claim_verifier_flags_uncited_claims_without_nli():
    result = ClaimVerifier().verify(
        "This result is significant and robust.", _evidence("A passage.")
    )
    assert result["claims"][0]["status"] == "uncited"
    assert result["verification_mode"] == "citation_integrity_only"
    assert result["abstained"] is True


def test_claim_verifier_surfaces_conflict_in_uncited_retrieved_passage():
    cited_id = "12345678-abcd-1234-abcd-123456789012"
    evidence = [
        {"chunk_id": cited_id, "text": "This passage supports the stated improvement."},
        {"chunk_id": "87654321-abcd-1234-abcd-123456789012",
         "text": "This passage contradicts the claim."},
    ]
    answer = f"The model improves recall substantially [{cited_id}]."
    result = ClaimVerifier(FakeNLI()).verify(answer, evidence)
    assert result["claims"][0]["status"] == "conflicting_evidence"
    assert result["claims"][0]["conflicting_chunk_ids"] == [
        "87654321-abcd-1234-abcd-123456789012"
    ]
    assert result["abstained"] is True
