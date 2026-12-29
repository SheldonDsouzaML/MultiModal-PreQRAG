import json

import pytest

from rag_compass.generation import (
    _parse_query_list,
    _parse_scope,
    _query_prompt,
    _scope_prompt,
)


def test_single_document_prompt_requests_sparse_and_dense_rewrites():
    prompt = _query_prompt("What is PCA?", "single_document")
    assert "sparse_query" in prompt
    assert "dense_query" in prompt
    assert "BM25" in prompt
    assert "embedding retrieval" in prompt


def test_multi_document_prompt_requests_exactly_two_subquestions():
    prompt = _query_prompt("Compare two methods", "multi_document")
    assert "sub_questions" in prompt
    assert "exactly two" in prompt


def test_query_parser_reads_channel_specific_rewrites():
    payload = '{"sparse_query":"PCA dimensionality reduction","dense_query":"What is PCA?"}'
    assert _parse_query_list(payload, "single_document") == [
        "PCA dimensionality reduction", "What is PCA?"
    ]


def test_query_parser_reads_and_bounds_subquestions():
    payload = '{"sub_questions":["Question one?","Question two?","Question three?"]}'
    assert _parse_query_list(payload, "multi_document") == [
        "Question one?", "Question two?"
    ]
    assert _parse_query_list('{"sub_questions":"not a list"}', "multi_document") == []
    with pytest.raises(json.JSONDecodeError):
        _parse_query_list("not json", "single_document")


def test_scope_prompt_classifies_information_need_not_library_size():
    prompt = _scope_prompt("According to this paper, what is the result?")
    assert "single_document" in prompt
    assert "multi_document" in prompt
    assert "not the number of files" in prompt


def test_scope_parser_accepts_only_supported_labels():
    assert _parse_scope('{"scope":"single_document"}') == "single_document"
    assert _parse_scope('{"scope":"multi_document"}') == "multi_document"
    with pytest.raises(ValueError):
        _parse_scope('{"scope":"unknown"}')


def test_ollama_classifier_and_rewriter_use_structured_responses(monkeypatch):
    from rag_compass.generation import OllamaGenerator

    responses = iter([
        {"response": '{"scope":"multi_document"}'},
        {"response": '{"sub_questions":["What does paper A report?",'
                     '"What does paper B report?"]}'},
    ])

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    monkeypatch.setattr(
        "rag_compass.generation.httpx.post",
        lambda *args, **kwargs: FakeResponse(next(responses)),
    )
    generator = OllamaGenerator("http://localhost:11434", "test-model")
    assert generator.classify_scope("Compare these papers") == "multi_document"
    assert generator.rewrite_queries("Compare these papers", "multi_document") == [
        "What does paper A report?", "What does paper B report?"
    ]
