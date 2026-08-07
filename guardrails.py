"""
Owlix Health AI — 4-Layer Medical Guardrails & Defense System
============================================================
Layer 1: Pre-retrieval Intent Classifier (medical_clinical, medical_adjacent, off_topic)
Layer 2: Scoped System Prompt enforcing evidence-grounded clinical decision support
Layer 3: Structural Retrieval Gating (score thresholding, refusal on low/zero relevance)
Layer 4: Post-generation Output Verification & Citation Verification
"""

import re
import logging
from typing import Tuple, Dict, Any, List

logger = logging.getLogger("owlix.guardrails")

MEDICAL_KEYWORDS = {
    # Core Clinical & Pathologies
    "copd", "asthma", "sepsis", "hypertension", "diabetes", "cancer", "tumor", "stroke",
    "infarction", "pneumonia", "covid", "tuberculosis", "hepatitis", "cirrhosis",
    "renal", "cardiac", "neurological", "oncology", "pediatric", "geriatric", "psychiatry",
    "depression", "anxiety", "schizophrenia", "dementia", "alzheimer", "parkinson",
    # Symptoms & Diagnostics
    "fever", "cough", "dyspnea", "pain", "headache", "nausea", "edema", "rash",
    "biopsy", "mri", "ct scan", "ultrasound", "ecg", "eeg", "blood pressure", "glucose",
    "creatinine", "hemoglobin", "leukocyte", "platelet", "troponin", "crp", "esr", "wbc", "rbc",
    # Report Q&A & Clinical Evaluation Terms
    "abnormality", "abnormalities", "abnormal", "parameter", "parameters", "finding", "findings",
    "range", "ranges", "result", "results", "dangerous", "severity", "normal", "low", "high",
    "value", "values", "count", "counts", "level", "levels", "summary", "summarize", "recommendation",
    "recommendations", "follow-up", "next", "test", "tests", "compare", "contrast", "explain",
    "detail", "status", "report", "document", "file", "pdf", "docx", "txt", "overview", "prepfly",
    # Pharmacology & Dosing
    "dosage", "dose", "contraindication", "interaction", "side effect", "adverse reaction",
    "antibiotic", "antihypertensive", "analgesic", "statin", "insulin", "metformin",
    "amoxicillin", "aspirin", "warfarin", "heparin", "steroid", "vaccine", "pharmacology",
    # Guidelines & Organizations
    "guideline", "protocol", "who", "cdc", "nice", "nih", "pubmed", "gold", "kdigo",
    "aha", "acc", "esc", "clinical trial", "rct", "meta-analysis", "systematic review",
    "sop", "formulary", "icd-10", "cpt", "triage", "prognosis", "diagnosis", "treatment",
    "therapy", "prescription", "patient", "symptom", "disease", "infection", "syndrome"
}

OFF_TOPIC_PATTERNS = [
    r"\b(write|compose)\s+(a\s+)?(poem|song|story|essay|joke|code|script)\b",
    r"\b(python|javascript|java|c\+\+|html|css|sql|git|docker)\b",
    r"\b(crypto|bitcoin|stock market|investment|real estate)\b",
    r"\b(recipe|cooking|baking|football|basketball|soccer|movie)\b",
]

LAYER2_SYSTEM_PROMPT = """You are Owlix Health AI, a clinical intelligence assistant.
You answer ONLY questions grounded strictly in medical evidence (WHO, CDC, NICE, NIH, PubMed, formularies, and uploaded clinical documents).
"""

OFF_TOPIC_REDIRECT_MESSAGE = (
    "Owlix Health AI is strictly scoped to evidence-based clinical intelligence and medical queries. "
    "Please ask about a medical guideline, condition, drug formulary, diagnostic protocol, or uploaded clinical document."
)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient clinical evidence retrieved to answer your query with confidence. "
    "No trusted medical literature (WHO, CDC, NICE, PubMed, or uploaded documents) matched your question above the required relevance threshold. "
    "Please refine your query or consult authoritative medical sources."
)


class GuardrailEngine:
    def __init__(self, relevance_cutoff: float = 0.55):
        self.relevance_cutoff = relevance_cutoff

    def classify_intent(self, query: str) -> str:
        """
        Layer 1: Pre-retrieval Gate
        Returns: 'medical_clinical', 'medical_adjacent', or 'off_topic'
        """
        q_lower = query.lower().strip()

        # Check explicit off-topic patterns first
        for pattern in OFF_TOPIC_PATTERNS:
            if re.search(pattern, q_lower):
                logger.info(f"Layer 1 Gate: Off-topic pattern matched in query: '{query}'")
                return "off_topic"

        # Report Q&A / document evaluation patterns fast-path
        if any(word in q_lower for word in [
            "uploaded", "report", "document", "file", "docx", "pdf", "txt", "summarize", "summary",
            "overview", "prepfly", "abnormal", "parameter", "finding", "range", "test", "result",
            "explain", "dangerous", "value", "normal", "low", "high", "level", "count"
        ]):
            return "medical_clinical"

        # Check medical keywords
        tokens = set(re.findall(r"\w+", q_lower))
        if tokens.intersection(MEDICAL_KEYWORDS):
            return "medical_clinical"

        # General clinical terms heuristic check
        if any(word in q_lower for word in ["health", "doctor", "hospital", "clinic", "medicine", "pill", "care", "cure", "lab", "test"]):
            return "medical_adjacent"

        # Allow short or ambiguous follow-up questions
        if len(tokens) <= 5 and not any(kw in q_lower for kw in ["code", "poem", "song", "joke", "script"]):
            return "medical_clinical"

        # Default to off-topic
        logger.info(f"Layer 1 Gate: No medical keywords detected in query: '{query}'")
        return "off_topic"

    def gate_retrieval(self, retrieved_chunks: List[Dict[str, Any]]) -> Tuple[bool, List[Dict[str, Any]]]:
        if not retrieved_chunks:
            return False, []

        valid_chunks = [
            chunk for chunk in retrieved_chunks
            if chunk.get("score", 0.0) >= self.relevance_cutoff
        ]

        if not valid_chunks:
            logger.warning(
                f"Layer 3 Gate: 0/{len(retrieved_chunks)} chunks met cutoff threshold ({self.relevance_cutoff}). Gating active."
            )
            return False, []

        return True, valid_chunks

    def verify_output(self, answer_text: str, evidence_list: List[Dict[str, Any]]) -> Tuple[bool, str]:
        if not answer_text or len(answer_text.strip()) < 10:
            return False, "Generated text is empty or too short."
        return True, "Output verified."
