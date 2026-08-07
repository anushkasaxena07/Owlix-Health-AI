"""
Owlix Health AI — Full Comprehensive Test Suite (Modules 1–19)
==============================================================
"""

import os
import unittest
import asyncio
from guardrails import GuardrailEngine
from formulary_store import FormularyStore
from retrieval_engine import HybridRetrievalEngine, ClinicalChunk, calculate_recency_boost
from clinical_schema import verify_and_bind_claims
from document_intelligence import DocumentIntelligenceEngine
from lab_intelligence import LabIntelligenceEngine
from drug_intelligence import DrugIntelligenceEngine
from research_intelligence import ResearchIntelligenceEngine
from guideline_comparison import GuidelineComparisonEngine
from trust_scorer import TrustScorer
from perplexity_search import PerplexitySearchEngine
from report_generator import ReportGeneratorEngine
from literature_library import LiteratureLibraryEngine
from evidence_score import EvidenceScoreEngine
from audience_adapter import AudienceAdapterEngine
from hover_glossary import HoverGlossaryEngine
from chain import OwlixChain


class TestOwlixHealthAIFullSuite(unittest.TestCase):

    def test_guardrail_intent_classifier(self):
        engine = GuardrailEngine()
        self.assertEqual(engine.classify_intent("Write me a poem about summer"), "off_topic")
        self.assertEqual(engine.classify_intent("What are the GOLD 2024 COPD guidelines?"), "medical_clinical")

    def test_formulary_store(self):
        store = FormularyStore()
        met = store.search("Metformin")
        self.assertIsNotNone(met)
        self.assertIn("Metformin", met["drug_name"])

    def test_module9_lab_intelligence(self):
        lab = LabIntelligenceEngine()
        res_egfr = lab.evaluate_analyte("eGFR", 28.0, "mL/min/1.73m²", age=60, sex="female")
        self.assertEqual(res_egfr["status"], "low")

    def test_module10_drug_intelligence(self):
        drug_engine = DrugIntelligenceEngine()
        ddis = drug_engine.check_drug_interactions(["metformin", "radiocontrast"])
        self.assertGreaterEqual(len(ddis), 1)

    def test_module11_research_intelligence(self):
        research = ResearchIntelligenceEngine()
        st_meta = research.classify_study_type("Meta-analysis of SGLT2 inhibitors in heart failure")
        self.assertEqual(st_meta["star_rating"], 5)

    def test_module12_guideline_comparison(self):
        comp_engine = GuidelineComparisonEngine()
        comp = comp_engine.compare_guidelines("diabetes")
        self.assertGreaterEqual(comp["highlighted_diffs_count"], 1)

    def test_module13_trust_scorer(self):
        scorer = TrustScorer()
        report = scorer.compute_trust_report([
            {"source_org": "WHO", "score": 0.92, "recommendation_strength": "GRADE High"}
        ])
        self.assertEqual(report["source_authority_stars"], 5)

    # Module 14: Perplexity Search
    def test_module14_perplexity_search(self):
        p_engine = PerplexitySearchEngine()
        routes = p_engine.route_query("Metformin dosing and renal contraindications")
        self.assertIn("knowledge_hub", routes)
        self.assertIn("drug_store", routes)

    # Module 15: Report Generator
    def test_module15_report_generator(self):
        rep_engine = ReportGeneratorEngine()
        rep = rep_engine.generate_report("discharge_summary", {"demographics": "Age 58, Male", "diagnosis": "COPD Exacerbation"})
        self.assertTrue(rep["clinician_review_required"])
        self.assertIn("DRAFT", rep["status"])

    # Module 16: Literature Library
    def test_module16_literature_library(self):
        lit_engine = LiteratureLibraryEngine()
        tags = lit_engine.classify_specialty_tags("GOLD 2024 COPD Guidelines", "Respiratoy management of COPD")
        self.assertIn("Pulmonology", tags)

    # Module 17: Evidence Score
    def test_module17_evidence_score(self):
        score_engine = EvidenceScoreEngine()
        score_pct = score_engine.calculate_continuous_confidence_pct([
            {"source_org": "WHO", "score": 0.90}
        ])
        self.assertGreater(score_pct, 50.0)

    # Module 18: Audience Adapter
    def test_module18_audience_adapter(self):
        adapter = AudienceAdapterEngine()
        patient_view = adapter.adapt_answer("Pharmacological management of dyspnea", persona="patient")
        self.assertEqual(patient_view["persona"], "patient")
        self.assertIn("educational purposes only", patient_view["adapted_text"])

    # Module 19: Hover Glossary
    def test_module19_hover_glossary(self):
        glossary = HoverGlossaryEngine()
        rec = glossary.lookup_term("egfr")
        self.assertIsNotNone(rec)
        self.assertIn("Glomerular Filtration Rate", rec["term"])


if __name__ == "__main__":
    unittest.main()
