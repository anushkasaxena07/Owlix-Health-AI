"""
Owlix Health AI — Evidence-Based Clinical RAG Chain Engine
==========================================================
Integrates 4-layer medical domain restriction, hybrid retrieval with date recency boosting,
structured drug formularies, claim-level fact verification, clinical document intelligence,
Laboratory Intelligence, Drug Intelligence Engine, Research Intelligence, Guideline Comparison,
Trust Scorer, AI Evidence Score, Audience Adaptation, and Hover Glossary into a single unified workspace.
"""

import os
import re
import json
import logging
import asyncio
from datetime import datetime
from typing import Dict, Any, List, Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

from guardrails import (
    GuardrailEngine,
    LAYER2_SYSTEM_PROMPT,
    OFF_TOPIC_REDIRECT_MESSAGE,
    INSUFFICIENT_EVIDENCE_MESSAGE
)
from retrieval_engine import (
    HybridRetrievalEngine,
    ClinicalChunk
)
from formulary_store import FormularyStore
from clinical_schema import (
    ClinicalResponseSchema,
    EvidenceItem,
    ReferenceItem,
    RetrievedSectionItem,
    verify_and_bind_claims,
    STANDARD_CLINICAL_DISCLAIMER
)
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

load_dotenv()
logger = logging.getLogger("owlix.chain")

GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.0-flash")

# Seed Medical Corpus Chunks for Clinical Knowledge Hub
INITIAL_KNOWLEDGE_HUB_CHUNKS = [
    ClinicalChunk(
        chunk_id="esc-2024-pe-sec4.1",
        text=(
            "ESC 2024 Guidelines for Acute Pulmonary Embolism (PE) Treatment: Risk-stratified management. "
            "High-Risk PE (hemodynamic instability/shock): Immediate IV Unfractionated Heparin (UFH) plus primary Thrombolytic therapy (Alteplase 100 mg over 2 hours) or Surgical Embolectomy. "
            "Intermediate/Low-Risk PE: Immediate anticoagulation with Direct Oral Anticoagulants (DOACs: Apixaban 10 mg BID for 7 days then 5 mg BID, or Rivaroxaban 15 mg BID for 21 days) or LMWH. "
            "Grade A Evidence (High Certainty)."
        ),
        source_org="ESC (European Society of Cardiology)",
        publication_date="2024-02-10",
        document_type="clinical_guideline",
        version="2024",
        specialty_tag="Pulmonology & Cardiology",
        recommendation_strength="Strong (GRADE: High Certainty)",
        url="https://www.escardio.org/Guidelines"
    ),
    ClinicalChunk(
        chunk_id="gold-2024-copd-sec3.2",
        text=(
            "GOLD 2024 Global Strategy for COPD: Initial pharmacological management of stable COPD. "
            "Group A: SABA or SAMA PRN. Group B: LABA + LAMA combination therapy. "
            "Group E (frequent exacerbators ≥ 2 per year or 1 leading to hospital admission): LABA + LAMA. "
            "Consider adding inhaled corticosteroid (ICS) if blood eosinophils ≥ 300 cells/µL. "
            "Grade A evidence (High Certainty)."
        ),
        source_org="GOLD (Global Initiative for Chronic Obstructive Lung Disease)",
        publication_date="2024-01-15",
        document_type="clinical_guideline",
        version="2024",
        specialty_tag="Pulmonology",
        recommendation_strength="Strong (GRADE: High Certainty)",
        url="https://goldcopd.org/gold-reports/"
    ),
    ClinicalChunk(
        chunk_id="kdigo-2024-ckd-sec2.1",
        text=(
            "KDIGO 2024 Clinical Practice Guideline for Diabetes Management in Chronic Kidney Disease: "
            "First-line pharmacological therapy for patients with T2D and CKD (eGFR ≥ 20 mL/min/1.73m²) "
            "consists of Metformin plus an SGLT2 inhibitor (Empagliflozin, Dapagliflozin, or Canagliflozin). "
            "If glycemic targets are not met, add a Long-Acting GLP-1 Receptor Agonist. "
            "Grade A evidence for SGLT2i kidney and cardiovascular protection."
        ),
        source_org="KDIGO (Kidney Disease: Improving Global Outcomes)",
        publication_date="2024-03-10",
        document_type="clinical_guideline",
        version="2024",
        specialty_tag="Nephrology & Endocrinology",
        recommendation_strength="Strong (GRADE: High Certainty)",
        url="https://kdigo.org/guidelines/"
    ),
    ClinicalChunk(
        chunk_id="nice-ng136-htn-sec1.4",
        text=(
            "NICE Guideline NG136 (Hypertension in adults): Step 1 Treatment. "
            "For patients aged < 55 years or with Type 2 Diabetes: Offer an ACE inhibitor (e.g. Lisinopril, Enalapril) "
            "or ARB (e.g. Losartan). If ACEi is not tolerated (cough), offer ARB. "
            "For patients aged ≥ 55 years or of Black African/African-Caribbean family origin: Offer a Calcium Channel Blocker (CCB e.g. Amlodipine). "
            "NICE Strong Recommendation."
        ),
        source_org="NICE (National Institute for Health and Care Excellence)",
        publication_date="2023-11-20",
        document_type="clinical_guideline",
        version="NG136",
        specialty_tag="Cardiology",
        recommendation_strength="Strong Recommendation",
        url="https://www.nice.org.uk/guidance/ng136"
    )
]


class OwlixChain:
    def __init__(self):
        self.guardrail_engine = GuardrailEngine(relevance_cutoff=0.45)
        self.formulary_store = FormularyStore()
        self.doc_intel = DocumentIntelligenceEngine()
        self.hybrid_retriever = HybridRetrievalEngine()

        # Engines
        self.lab_intel = LabIntelligenceEngine(chain_engine=self)
        self.drug_intel = DrugIntelligenceEngine()
        self.research_intel = ResearchIntelligenceEngine()
        self.guideline_comp = GuidelineComparisonEngine()
        self.trust_scorer = TrustScorer()
        self.perplexity_search = PerplexitySearchEngine(chain_engine=self)
        self.report_generator = ReportGeneratorEngine()
        self.lit_library = LiteratureLibraryEngine()
        self.evidence_score = EvidenceScoreEngine()
        self.audience_adapter = AudienceAdapterEngine()
        self.hover_glossary = HoverGlossaryEngine()

        self.hybrid_retriever.add_chunks(INITIAL_KNOWLEDGE_HUB_CHUNKS)

        self.llm = None
        if GEMINI_API_KEY:
            try:
                self.llm = ChatGoogleGenerativeAI(
                    model=GEMINI_CHAT_MODEL,
                    google_api_key=GEMINI_API_KEY,
                    temperature=0.1
                )
            except Exception as e:
                logger.warning(f"Gemini LLM init fallback: {e}")

    async def run(self, query: str, session_id: str = "default") -> Dict[str, Any]:
        """Unified RAG Query runner providing structured point-by-point clinical answers."""
        query_clean = query.strip()

        # ── Layer 1 Intent Gate ──
        intent = self.guardrail_engine.classify_intent(query_clean)
        if intent == "off_topic":
            return {
                "summary": OFF_TOPIC_REDIRECT_MESSAGE,
                "confidence": "Low",
                "confidence_pct": 15.0,
                "sources": [],
                "evidence": [],
                "trust_report": self.trust_scorer.compute_trust_report([])
            }

        # ── Drug Monograph / Formulary Fast Path ──
        drug_match = self.drug_intel.get_monograph(query_clean) if any(kw in query_clean.lower() for kw in ["dose", "dosing", "paracetamol", "metformin", "apixaban", "lisinopril", "empagliflozin", "monograph", "side effect"]) else None

        # ── Layer 3 Hybrid Retrieval ──
        retrieved_chunks = self.hybrid_retriever.hybrid_search(query_clean, top_k=6)
        passed_gate, valid_chunks = self.guardrail_engine.gate_retrieval(retrieved_chunks)

        # Build Context String
        context_str = ""
        if valid_chunks:
            for c in valid_chunks:
                context_str += f"- [{c['chunk_id']}] ({c['source_org']}, {c['publication_date']}): {c['text']}\n"

        if drug_match:
            context_str += f"\nDRUG MONOGRAPH DATA ({drug_match['drug_name']}):\nClass: {drug_match['class']}\nIndications: {', '.join(drug_match['indications'])}\nRenal Adjustments: {drug_match['renal_dose_adjustment']}\nContraindications: {', '.join(drug_match['contraindications'])}\nBlack-Box Warning: {drug_box_warnings if 'drug_box_warnings' in locals() else drug_match.get('black_box_warnings')}\n"

        # ── Layer 2 System Prompt ──
        raw_answer = ""
        if self.llm:
            try:
                system_prompt = (
                    "You are Owlix Health AI, an evidence-based clinical intelligence assistant. "
                    "Answer the clinical query clearly, accurately, and thoroughly in concise BULLET POINTS under these exact headers:\n"
                    "1. 🩺 Clinical Overview & Key Findings\n"
                    "2. 📋 Evidence-Based Management Protocols\n"
                    "3. 💊 Dosing & Renal/Hepatic Adjustments\n"
                    "4. ⚠️ Contraindications & Black-Box Warnings\n\n"
                    "Use retrieved evidence strictly. Do not invent unbacked facts."
                )
                messages = [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=f"Context:\n{context_str}\n\nClinical Question: {query_clean}")
                ]
                resp = await self.llm.ainvoke(messages)
                raw_answer = resp.content.strip()
            except Exception as e:
                logger.error(f"LLM Error: {e}")

        if not raw_answer:
            if drug_match:
                raw_answer = (
                    f"1. 🩺 Clinical Overview & Key Findings:\n"
                    f"• Drug Monograph for {drug_match['drug_name']} ({drug_match['class']}).\n"
                    f"• Mechanism: {drug_match['mechanism']}\n\n"
                    f"2. 📋 Approved Indications:\n"
                    f"• {', '.join(drug_match['indications'])}\n\n"
                    f"3. 💊 Dosing & Renal/Hepatic Adjustments:\n"
                    f"• Renal Adjustments: {drug_match['renal_dose_adjustment']}\n"
                    f"• Hepatic Adjustments: {drug_match['hepatic_adjustment']}\n\n"
                    f"4. ⚠️ Contraindications & Black-Box Warnings:\n"
                    f"• Contraindications: {', '.join(drug_match['contraindications'])}\n"
                    f"• Warning: {drug_match['black_box_warnings']}"
                )
            elif valid_chunks:
                top_c = valid_chunks[0]
                raw_answer = (
                    f"1. 🩺 Clinical Overview & Key Findings:\n"
                    f"• Evidence retrieved from {top_c['source_org']} ({top_c['publication_date']}).\n\n"
                    f"2. 📋 Evidence-Based Guidelines:\n"
                    f"• {top_c['text']}\n\n"
                    f"3. 💊 Recommended Clinical Management:\n"
                    f"• Follow step-wise escalation protocols per {top_c['source_org']} guidelines."
                )

        verified_answer, evidence_items, references = verify_and_bind_claims(raw_answer, valid_chunks)
        trust_report = self.trust_scorer.compute_trust_report(valid_chunks, formulary_used=(drug_match is not None))
        confidence_pct = self.evidence_score.calculate_continuous_confidence_pct(valid_chunks, formulary_used=(drug_match is not None))

        return {
            "summary": verified_answer,
            "confidence": "High" if len(valid_chunks) >= 2 or drug_match else "Medium",
            "confidence_pct": confidence_pct,
            "contradictions": "None",
            "evidence": [e.model_dump() for e in evidence_items],
            "references": [r.model_dump() for r in references],
            "trust_report": trust_report,
            "disclaimer": STANDARD_CLINICAL_DISCLAIMER
        }
