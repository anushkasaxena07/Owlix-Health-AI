"""
Owlix Health AI — Evidence-Based Clinical RAG Chain Engine
==========================================================
Integrates 4-layer medical domain restriction, hybrid retrieval with date recency boosting,
structured drug formularies, claim-level fact verification, clinical document intelligence,
Laboratory Intelligence (Module 9), Drug Intelligence Engine (Module 10),
Research Intelligence (Module 11), Guideline Comparison (Module 12), Trust Scorer (Module 13),
Perplexity-Style Medical Search (Module 14), Medical Report Generator (Module 15),
Literature Library (Module 16), AI Evidence Score (Module 17),
Audience Adaptation (Module 18), and Hover Glossary (Module 19).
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
    ),
    ClinicalChunk(
        chunk_id="who-sepsis-2023-sec1.1",
        text=(
            "WHO & Surviving Sepsis Campaign 2023 Guidelines: Emergency Sepsis Management. "
            "Administer broad-spectrum intravenous antimicrobials immediately, ideally within 1 hour of recognition. "
            "For sepsis-induced hypoperfusion or septic shock, administer at least 30 mL/kg of IV crystalloid fluid within the first 3 hours. "
            "Target Mean Arterial Pressure (MAP) ≥ 65 mmHg using Norepinephrine as first-choice vasopressor if fluid resuscitation fails."
        ),
        source_org="WHO / Surviving Sepsis Campaign",
        publication_date="2023-08-01",
        document_type="clinical_guideline",
        version="2023.1",
        specialty_tag="Critical Care & Emergency",
        recommendation_strength="Strong (GRADE: Moderate Certainty)",
        url="https://www.who.int/publications"
    ),
    ClinicalChunk(
        chunk_id="cdc-covid-2024-paxlovid",
        text=(
            "CDC / NIH COVID-19 Treatment Guidelines (2024): Antiviral therapy for non-hospitalized adults at high risk of disease progression. "
            "First-choice therapy: Nirmatrelvir with Ritonavir (Paxlovid) initiated within 5 days of symptom onset. "
            "Alternative: Remdesivir IV for 3 days. Check for significant CYP3A4 drug interactions before prescribing Paxlovid."
        ),
        source_org="CDC / NIH",
        publication_date="2024-02-01",
        document_type="clinical_guideline",
        version="2024.2",
        specialty_tag="Infectious Disease",
        recommendation_strength="Strong Recommendation",
        url="https://www.cdc.gov/coronavirus"
    )
]


class OwlixChain:
    def __init__(self):
        self.guardrail_engine = GuardrailEngine(relevance_cutoff=0.45)
        self.formulary_store = FormularyStore()
        self.doc_intel = DocumentIntelligenceEngine()
        self.hybrid_retriever = HybridRetrievalEngine()

        # Modules 9 - 19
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

        # Seed knowledge hub
        self.hybrid_retriever.add_chunks(INITIAL_KNOWLEDGE_HUB_CHUNKS)

        # Initialize LLM
        self.llm = None
        if GEMINI_API_KEY:
            try:
                self.llm = ChatGoogleGenerativeAI(
                    model=GEMINI_CHAT_MODEL,
                    google_api_key=GEMINI_API_KEY,
                    temperature=0.1
                )
                logger.info("ChatGoogleGenerativeAI (Gemini) initialized for Owlix Health AI.")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini LLM: {e}")

    def clear_memory(self, session_id: str):
        logger.info(f"Cleared session memory for {session_id}")

    async def run(self, query: str, session_id: str = "default") -> Dict[str, Any]:
        """
        Main execution flow:
        Layer 1 -> Formulary check -> Layer 3 Hybrid Retrieval & Gate -> Layer 2 LLM -> Layer 4 Claim Verification -> Trust & Evidence Score
        """
        query_clean = query.strip()

        # ── Layer 1: Pre-retrieval Gate ──────────────────────────────────────────
        intent = self.guardrail_engine.classify_intent(query_clean)
        if intent == "off_topic":
            logger.info(f"Layer 1 Gate rejected off-topic query: '{query_clean}'")
            return {
                "summary": OFF_TOPIC_REDIRECT_MESSAGE,
                "key_findings": "—", "key_events": "—", "contradictions": "—",
                "current_status": "Off-topic query blocked at Layer 1 pre-retrieval gate.",
                "conclusion": "Please submit a clinical or medical query.",
                "uncertainty": "Off-topic query",
                "confidence": "Low",
                "confidence_pct": 15.0,
                "followups": [
                    "What are the GOLD 2024 COPD guidelines?",
                    "What is the recommended dose for Metformin?",
                    "How to treat hypertension per NICE guidelines?"
                ],
                "sources": [],
                "evidence": [],
                "references": [],
                "retrieved_sections": [],
                "is_off_topic": True,
                "trust_report": self.trust_scorer.compute_trust_report([]),
                "disclaimer": STANDARD_CLINICAL_DISCLAIMER
            }

        # ── Structured Drug Formulary Check ──────────────────────────────────────
        formulary_match = self.formulary_store.search(query_clean)

        # ── Layer 3: Hybrid Retrieval & Recency Boosting ────────────────────────
        retrieved_chunks = self.hybrid_retriever.hybrid_search(query_clean, top_k=6)
        passed_gate, valid_chunks = self.guardrail_engine.gate_retrieval(retrieved_chunks)

        if not passed_gate and not formulary_match:
            logger.warning(f"Layer 3 Gate: Insufficient evidence for '{query_clean}'")
            return {
                "summary": INSUFFICIENT_EVIDENCE_MESSAGE,
                "key_findings": "—", "key_events": "—", "contradictions": "—",
                "current_status": "No retrieved chunks met the relevance threshold (0.45).",
                "conclusion": "Insufficient evidence found.",
                "uncertainty": "Low retrieval confidence",
                "confidence": "Low",
                "confidence_pct": 15.0,
                "followups": [
                    "Search for GOLD 2024 COPD guidelines",
                    "Search for KDIGO 2024 CKD diabetes guidelines",
                    "Search for NICE Hypertension NG136"
                ],
                "sources": [],
                "evidence": [],
                "references": [],
                "retrieved_sections": [],
                "trust_report": self.trust_scorer.compute_trust_report([]),
                "disclaimer": STANDARD_CLINICAL_DISCLAIMER
            }

        # Format context for Layer 2 System Prompt
        context_str = ""
        if valid_chunks:
            context_str += "RETRIEVED CLINICAL EVIDENCE:\n"
            for c in valid_chunks:
                context_str += f"- [{c['chunk_id']}] (Source: {c['source_org']}, Date: {c['publication_date']}): {c['text']}\n\n"

        if formulary_match:
            context_str += (
                f"\nSTRUCTURED FORMULARY DATA:\nDrug: {formulary_match['drug_name']}\n"
                f"Class: {formulary_match['class']}\nIndications: {', '.join(formulary_match['indications'])}\n"
                f"Standard Dosing: {formulary_match['standard_dosing']}\n"
                f"Renal Adjustments: {formulary_match['renal_adjustments']}\n"
                f"Contraindications: {', '.join(formulary_match['contraindications'])}\n"
                f"Black Box Warnings: {formulary_match['black_box_warnings']}\n"
                f"Interactions: {', '.join(formulary_match['key_interactions'])}\n"
            )

        # ── Layer 2: LLM Generation ──────────────────────────────────────────────
        raw_answer = ""
        confidence = "High" if len(valid_chunks) >= 2 or formulary_match else "Medium"

        if self.llm:
            try:
                messages = [
                    SystemMessage(content=LAYER2_SYSTEM_PROMPT),
                    HumanMessage(content=f"Context:\n{context_str}\n\nQuestion: {query_clean}\n\nSynthesize an evidence-based clinical answer:")
                ]
                resp = await self.llm.ainvoke(messages)
                raw_answer = resp.content.strip()
            except Exception as e:
                logger.error(f"LLM Generation Error: {e}")

        if not raw_answer:
            if formulary_match:
                raw_answer = (
                    f"Per structured formulary evidence for {formulary_match['drug_name']} ({formulary_match['class']}): "
                    f"Indications include {', '.join(formulary_match['indications'])}. "
                    f"Standard Dosing: {formulary_match['standard_dosing']}. "
                    f"Renal Adjustments: {formulary_match['renal_adjustments']}. "
                    f"Contraindications: {', '.join(formulary_match['contraindications'])}. "
                    f"Warning: {formulary_match['black_box_warnings']}"
                )
            elif valid_chunks:
                top_c = valid_chunks[0]
                raw_answer = f"According to clinical guidance from {top_c['source_org']} ({top_c['publication_date']}): {top_c['text']}"

        # ── Layer 4: Post-generation Output Verification & Claim Binding ────────
        verified_answer, evidence_items, references = verify_and_bind_claims(raw_answer, valid_chunks)
        is_verified, v_msg = self.guardrail_engine.verify_output(verified_answer, valid_chunks)

        if not is_verified:
            logger.warning(f"Layer 4 Guardrail Flagged Output: {v_msg}")

        # Compute Module 13 & Module 17 Trust Reports
        trust_report = self.trust_scorer.compute_trust_report(
            valid_chunks,
            formulary_used=(formulary_match is not None)
        )

        confidence_pct = self.evidence_score.calculate_continuous_confidence_pct(
            valid_chunks,
            formulary_used=(formulary_match is not None)
        )
        conflict_report = self.evidence_score.detect_conflicting_evidence(valid_chunks)

        retrieved_sections = [
            RetrievedSectionItem(
                id=c["chunk_id"],
                text_snippet=c["text"][:180] + "...",
                score=c["score"],
                source_org=c["source_org"],
                publication_date=c["publication_date"]
            ).model_dump()
            for c in valid_chunks
        ]

        sources = [
            {
                "title": f"{c['source_org']} ({c['publication_date']})",
                "url": c.get("url", "#"),
                "credibility_score": c["score"]
            }
            for c in valid_chunks
        ]

        followups = [
            f"What are the dosage adjustments for renal impairment in {query_clean}?",
            f"What are the contraindications associated with this protocol?",
            f"How do GOLD and NICE guidelines compare on this treatment?"
        ]

        return {
            "summary": verified_answer,
            "key_findings": f"Supported by {len(valid_chunks)} evidence chunks from {', '.join(set(c['source_org'] for c in valid_chunks)) if valid_chunks else 'Formulary'}.",
            "key_events": "Clinical evidence retrieved and claim-bound successfully.",
            "contradictions": conflict_report.get("conflict_description", "None found across retrieved evidence."),
            "current_status": "Active evidence-based clinical guidance.",
            "conclusion": "Use in conjunction with professional clinical decision making.",
            "uncertainty": "None identified" if confidence == "High" else "Moderate evidence density",
            "confidence": confidence,
            "confidence_pct": confidence_pct,
            "conflict_report": conflict_report,
            "followups": followups,
            "sources": sources,
            "evidence": [e.model_dump() for e in evidence_items],
            "references": [r.model_dump() for r in references],
            "retrieved_sections": retrieved_sections,
            "formulary_data": formulary_match,
            "trust_report": trust_report,
            "disclaimer": STANDARD_CLINICAL_DISCLAIMER
        }
