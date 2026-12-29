from rag_compass.query_planning import AdaptiveQueryPlanner


def test_single_document_plan_has_distinct_sparse_and_dense_queries():
    plan = AdaptiveQueryPlanner().plan("What is gradient descent?", document_count=4)
    assert plan.scope == "single_document"
    assert plan.complexity == "single_hop"
    assert plan.sparse_query == "gradient descent"
    assert plan.dense_query == "What is gradient descent?"
    assert len(plan.retrieval_pairs) == 1
    assert plan.strategy == "rule_based_classification"


def test_multi_document_question_is_decomposed_into_two_subquestions():
    plan = AdaptiveQueryPlanner().plan(
        "Compare model size and training data impact on accuracy",
        document_count=3,
    )
    assert plan.scope == "multi_document"
    assert plan.complexity == "multi_hop"
    assert len(plan.sub_questions) == 2
    assert len(plan.retrieval_pairs) == 2
    assert plan.queries[0].startswith("Compare")


def test_corpus_size_does_not_determine_question_scope():
    plan = AdaptiveQueryPlanner().plan("What is gradient descent?", document_count=20)
    assert plan.scope == "single_document"


def test_single_document_uses_two_channel_specific_rewrites():
    planner = AdaptiveQueryPlanner(
        rewriter=lambda question, scope: [
            "gradient descent optimization algorithm",
            "How does gradient descent update model parameters?",
        ]
    )
    plan = planner.plan("How does it work?", document_count=1)
    assert plan.strategy == "preqrag_dual_rewrite"
    assert plan.sparse_query == "gradient descent optimization algorithm"
    assert plan.dense_query == "How does gradient descent update model parameters?"


def test_multi_document_uses_two_decomposed_subquestions():
    planner = AdaptiveQueryPlanner(
        rewriter=lambda question, scope: [
            "How does model size affect accuracy?",
            "How does training data affect accuracy?",
        ]
    )
    plan = planner.plan("Compare model size and training data", document_count=2)
    assert plan.strategy == "preqrag_decomposition"
    assert plan.complexity == "multi_hop"
    assert len(plan.sub_questions) == 2


def test_rewriter_failure_falls_back_without_breaking_query():
    def fail(question, scope):
        raise RuntimeError("provider unavailable")

    plan = AdaptiveQueryPlanner(rewriter=fail).plan("What is PCA?", document_count=1)
    assert plan.strategy == "rule_based_after_rewrite_error"
    assert plan.dense_query == "What is PCA?"


def test_model_classifier_overrides_rule_based_scope():
    planner = AdaptiveQueryPlanner(
        classifier=lambda question: "multi_document",
        rewriter=lambda question, scope: [
            "What does paper A report?",
            "What does paper B report?",
        ],
    )
    plan = planner.plan("What does this study conclude?", document_count=1)
    assert plan.scope == "multi_document"
    assert plan.strategy == "preqrag_decomposition"
