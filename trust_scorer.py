"""
Owlix Health AI — Module 13: Evidence Explorer & Trust Scoring Layer
=====================================================================
Computes multi-component clinical trust signals:
1. Source Authority Star Rating (5★ WHO/NICE/ADA/GOLD, 4★ RCT, 3★ Cohort)
2. Vector / Reranker Similarity Score (0.00 - 1.00)
3. Supporting Chunk Density Count
4. Evidence Certainty (GRADE High/Moderate, NICE Strong)
5. Aggregate Confidence Classification (High, Medium, Low)
"""

import logging
from typing import Dict, Any, List

logger = logging.getLogger("owlix.trust_scorer")

# Source Authority Star Rating Configuration Table
AUTHORITY_RATING_TABLE: Dict[str, Dict[str, Any]] = {
    "who": {"stars": 5, "badge": "5★ Global Authority", "org": "World Health Organization"},
    "nice": {"stars": 5, "badge": "5★ National Clinical Institute", "org": "NICE UK"},
    "gold": {"stars": 5, "badge": "5★ International Specialty Consensus", "org": "GOLD COPD"},
    "kdigo": {"stars": 5, "badge": "5★ Specialty Consensus", "org": "KDIGO Nephrology"},
    "ada": {"stars": 5, "badge": "5★ Diabetes Association", "org": "American Diabetes Association"},
    "cdc": {"stars": 5, "badge": "5★ Public Health Authority", "org": "CDC / NIH"},
    "pubmed_meta": {"stars": 5, "badge": "5★ Systematic Review", "org": "PubMed Meta-Analysis"},
    "pubmed_rct": {"stars": 4, "badge": "4★ Randomized Controlled Trial", "org": "PubMed RCT"},
    "pubmed_cohort": {"stars": 3, "badge": "3★ Observational Cohort", "org": "PubMed Cohort"},
    "hospital_sop": {"stars": 5, "badge": "5★ Institutional SOP", "org": "Hospital SOP"},
    "case_report": {"stars": 2, "badge": "2★ Case Observation", "org": "Case Report"}
}


class TrustScorer:
    def __init__(self):
        self.authority_table = AUTHORITY_RATING_TABLE

    def compute_source_authority(self, source_org: str) -> Dict[str, Any]:
        """Calculates star rating and authority badge based on source type."""
        s_clean = source_org.lower()
        for key, record in self.authority_table.items():
            if key in s_clean:
                return record

        if "guideline" in s_clean or "consensus" in s_clean:
            return {"stars": 5, "badge": "5★ Clinical Guideline", "org": source_org}

        return {"stars": 4, "badge": "4★ Trusted Medical Source", "org": source_org}

    def compute_trust_report(
        self,
        retrieved_chunks: List[Dict[str, Any]],
        formulary_used: bool = False
    ) -> Dict[str, Any]:
        """
        Computes comprehensive trust signals for a clinical answer.
        Returns:
          - source_authority_stars (e.g. 5)
          - max_similarity_score (e.g. 0.94)
          - supporting_chunks_count (e.g. 4)
          - evidence_certainty (e.g. 'GRADE: High Certainty')
          - aggregate_confidence ('High', 'Medium', 'Low')
        """
        if formulary_used:
            return {
                "source_authority_stars": 5,
                "authority_badge": "5★ Verified Structured Formulary",
                "max_similarity_score": 0.99,
                "supporting_chunks_count": 1,
                "evidence_certainty": "Ground-Truth FDA / NICE Formulary Record",
                "aggregate_confidence": "High",
                "is_grounded": True
            }

        if not retrieved_chunks:
            return {
                "source_authority_stars": 1,
                "authority_badge": "1★ Insufficient Evidence",
                "max_similarity_score": 0.0,
                "supporting_chunks_count": 0,
                "evidence_certainty": "None",
                "aggregate_confidence": "Low",
                "is_grounded": False
            }

        top_chunk = retrieved_chunks[0]
        max_score = top_chunk.get("score", 0.0)
        chunk_count = len(retrieved_chunks)

        auth_info = self.compute_source_authority(top_chunk.get("source_org", ""))
        certainty = top_chunk.get("recommendation_strength", "Strong (GRADE High)")

        # Aggregate Confidence Rule
        if (max_score >= 0.70 and chunk_count >= 2 and auth_info["stars"] >= 4) or (max_score >= 0.85 and auth_info["stars"] == 5):
            aggregate_conf = "High"
        elif max_score >= 0.45:
            aggregate_conf = "Medium"
        else:
            aggregate_conf = "Low"

        return {
            "source_authority_stars": auth_info["stars"],
            "authority_badge": auth_info["badge"],
            "max_similarity_score": max_score,
            "supporting_chunks_count": chunk_count,
            "evidence_certainty": certainty,
            "aggregate_confidence": aggregate_conf,
            "is_grounded": True
        }
