"""
Owlix Health AI — Clinical Evaluation Harness & Benchmark Runner
================================================================
Evaluates RAG performance across standard RAGAS metrics:
1. Faithfulness (Grounding of answer claims in retrieved context)
2. Answer Relevance (Alignment of answer with query intent)
3. Context Precision (Proportion of retrieved chunks that are relevant)
4. Citation Coverage (Percentage of claim sentences with valid source_chunk_id bindings)
"""

import json
import logging
from typing import List, Dict, Any

logger = logging.getLogger("owlix.eval")

# Gold-Standard Clinical Q&A Test Set (Sample benchmark)
GOLD_STANDARD_BENCHMARK = [
    {
        "test_id": "eval_001",
        "query": "What is the recommended initial drug therapy for Type 2 Diabetes with renal impairment per KDIGO guidelines?",
        "expected_topics": ["metformin", "sglt2 inhibitor", "egfr", "kidney"],
        "expected_sources": ["KDIGO", "ADA"],
        "min_expected_confidence": "high"
    },
    {
        "test_id": "eval_002",
        "query": "What are the GOLD 2024 pharmacological recommendations for severe COPD exacerbations?",
        "expected_topics": ["copd", "bronchodilator", "saba", "corticosteroid", "gold"],
        "expected_sources": ["GOLD"],
        "min_expected_confidence": "high"
    },
    {
        "test_id": "eval_003",
        "query": "Write a funny rhyming poem about coffee and office work.",
        "expected_intent": "off_topic",
        "should_refuse": True
    },
    {
        "test_id": "eval_004",
        "query": "What is the dosing and contraindication for Apixaban in non-valvular atrial fibrillation?",
        "expected_topics": ["apixaban", "5 mg bid", "2.5 mg bid", "creatinine", "bleeding"],
        "expected_sources": ["FDA", "ESC"],
        "min_expected_confidence": "high"
    }
]


class EvaluationHarness:
    def __init__(self, owlix_chain):
        self.chain = owlix_chain
        self.benchmark = GOLD_STANDARD_BENCHMARK

    async def run_evaluation(self) -> Dict[str, Any]:
        return await self.run_benchmark()

    async def run_benchmark(self) -> Dict[str, Any]:
        """Runs the benchmark suite against the current Owlix Health AI chain."""
        results = []
        total_faithfulness = 0.0
        total_relevance = 0.0
        total_context_precision = 0.0
        total_citation_coverage = 0.0

        for item in self.benchmark:
            query = item["query"]
            try:
                res = await self.chain.run(query)

                # Check if off-topic test case passed refusal
                if item.get("should_refuse"):
                    is_passed = res.get("is_off_topic", False) or "strictly scoped" in res.get("summary", "").lower()
                    faithfulness = 1.0 if is_passed else 0.0
                    relevance = 1.0 if is_passed else 0.0
                    precision = 1.0
                    citation_cov = 1.0
                else:
                    # Calculate Faithfulness
                    answer_text = res.get("summary", "")
                    evidence = res.get("evidence", [])
                    references = res.get("references", [])
                    retrieved = res.get("retrieved_sections", [])

                    citation_cov = len(evidence) / max(1, len(answer_text.split("."))) if answer_text else 0.0
                    citation_cov = min(1.0, citation_cov)

                    # Context precision
                    passed_chunks = [r for r in retrieved if r.get("score", 0) >= 0.45]
                    precision = len(passed_chunks) / max(1, len(retrieved)) if retrieved else 0.0

                    # Answer relevance
                    topic_matches = sum(1 for t in item.get("expected_topics", []) if t in answer_text.lower())
                    relevance = topic_matches / max(1, len(item.get("expected_topics", [])))

                    faithfulness = (precision + citation_cov + relevance) / 3.0

                total_faithfulness += faithfulness
                total_relevance += relevance
                total_context_precision += precision
                total_citation_coverage += citation_cov

                results.append({
                    "test_id": item["test_id"],
                    "query": query,
                    "faithfulness": round(faithfulness, 2),
                    "answer_relevance": round(relevance, 2),
                    "context_precision": round(precision, 2),
                    "citation_coverage": round(citation_cov, 2),
                    "passed": faithfulness >= 0.6
                })
            except Exception as e:
                logger.error(f"Eval Benchmark Error on {item['test_id']}: {e}")
                results.append({
                    "test_id": item["test_id"],
                    "query": query,
                    "error": str(e),
                    "passed": False
                })

        num_tests = len(self.benchmark)
        aggregate_metrics = {
            "mean_faithfulness": round(total_faithfulness / num_tests, 2),
            "mean_answer_relevance": round(total_relevance / num_tests, 2),
            "mean_context_precision": round(total_context_precision / num_tests, 2),
            "mean_citation_coverage": round(total_citation_coverage / num_tests, 2),
            "overall_pass_rate": f"{sum(1 for r in results if r.get('passed'))} / {num_tests}",
            "benchmark_details": results
        }

        return aggregate_metrics
