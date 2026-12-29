# Experiment Protocol

This protocol governs empirical claims made by MultiModal PreQRAG.

## Register every experiment
Specify the research question and hypothesis; dataset/version/licence; source-document split; question and relevance/evidence annotations; Git commit SHA; model identifiers and revisions; prompts; retrieval and context budgets; retry budget; hardware; software versions; seeds; and runtime configuration.

## Baselines
- **E0 — Text baseline:** original question with text-only hybrid retrieval.
- **E1 — Adaptive text:** PreQRAG-inspired classification, rewrite/decomposition, and fusion.
- **E2 — Fixed multimodal:** supported modalities retrieved with a fixed plan.
- **E3 — Adaptive multimodal:** query-conditioned modality plan without evidence retry/verification.
- **E4 — Full system:** adaptive multimodal retrieval plus bounded evidence checks and claim-level provenance.

Document unavoidable baseline differences. Do not claim direct comparability where corpus, generator, context budget, or retrieval budget differs materially.

## Metrics
- Retrieval: Recall@K, Precision@K, MRR, nDCG@K, required-evidence recall, modality coverage.
- Planning: scope macro-F1, modality-routing precision/recall/F1, decomposition coverage, unnecessary retrieval rate.
- Generation: correctness, completeness, faithfulness, claim-support rate, citation precision/recall, citation resolution accuracy.
- Abstention: abstention precision/recall and unsupported-answer rate on insufficient-evidence queries.
- Systems: p50/p95 retrieval and end-to-end latency, throughput, peak RAM/VRAM, index size, tokens, and cost where applicable.

## Annotation and statistical practice
- Split by source document to reduce leakage and freeze the test split before tuning.
- Human reviewers verify relevant evidence IDs and answer rubrics.
- Double-annotate ambiguous cases and adjudicate disagreements.
- Use paired per-query comparisons where possible.
- Report uncertainty or repeated-run variability where appropriate.
- LLM judges may assist but are not ground truth; calibrate against human ratings.

## Required artifacts
Save the configuration/environment manifest, split IDs, raw ranked evidence per query, answers and citation mappings, per-query and aggregate metrics, latency/resource measurements, and error cases. Never publish performance numbers unless scripts and traceable experiment artifacts can reproduce them.
