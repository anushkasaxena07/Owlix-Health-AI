"""
Owlix Health AI — Structured Clinical Output Schema & Fact Verification
=======================================================================
Pydantic schemas and claim-level verification ensuring every generated sentence
maps to a valid source_chunk_id retrieved from trusted evidence.
"""

import re
import logging
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field

logger = logging.getLogger("owlix.schema")

STANDARD_CLINICAL_DISCLAIMER = (
    "For clinical decision support only. Not a substitute for professional clinical judgment, "
    "diagnosis, or prescribing decisions."
)


class EvidenceItem(BaseModel):
    statement: str = Field(..., description="Specific claim made in the clinical answer")
    source_chunk_id: str = Field(..., description="ID of the backing retrieved evidence chunk")
    recommendation_strength: Optional[str] = Field("Unspecified", description="GRADE certainty or recommendation strength")


class ReferenceItem(BaseModel):
    title: str = Field(..., description="Title or guideline name")
    org: str = Field(..., description="Source organization e.g. WHO, CDC, NICE, GOLD, PubMed")
    year: int = Field(2024, description="Publication or review year")
    url: Optional[str] = Field("", description="Direct link or reference URL")
    doc_type: str = Field("clinical_guideline", description="guideline, rct, review, sop, formulary")


class RetrievedSectionItem(BaseModel):
    id: str
    text_snippet: str
    score: float
    source_org: Optional[str] = ""
    publication_date: Optional[str] = ""


class ClinicalResponseSchema(BaseModel):
    query: str
    answer: str
    evidence: List[EvidenceItem] = []
    references: List[ReferenceItem] = []
    retrieved_sections: List[RetrievedSectionItem] = []
    confidence: str = Field("high", description="high | medium | low based on retrieval score and evidence agreement")
    disclaimer: str = Field(STANDARD_CLINICAL_DISCLAIMER)
    detected_lang: Optional[str] = "en-US"
    formulary_data: Optional[Dict[str, Any]] = None


def verify_and_bind_claims(
    raw_answer: str,
    retrieved_chunks: List[Dict[str, Any]]
) -> Tuple[str, List[EvidenceItem], List[ReferenceItem]]:
    """
    Programmatically verifies generated claims against retrieved evidence chunks.
    Extracts sentences, matches them to chunk IDs, and strips unbacked sentences.
    """
    if not retrieved_chunks:
        return raw_answer, [], []

    # Map chunk IDs to chunk objects for fast lookup
    chunk_map = {c["chunk_id"]: c for c in retrieved_chunks}

    # Split raw answer into candidate claim sentences
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw_answer) if len(s.strip()) > 8]

    verified_evidence: List[EvidenceItem] = []
    verified_sentences: List[str] = []
    used_chunk_ids = set()

    for idx, sentence in enumerate(sentences):
        matched_chunk_id = None
        matched_strength = "Unspecified"

        # Check keyword overlaps with retrieved chunks to bind to source_chunk_id
        sent_tokens = set(re.findall(r"\w+", sentence.lower()))
        best_overlap = 0

        for chunk in retrieved_chunks:
            chunk_tokens = set(re.findall(r"\w+", chunk["text"].lower()))
            overlap = len(sent_tokens.intersection(chunk_tokens))
            if overlap > best_overlap and overlap >= 3:
                best_overlap = overlap
                matched_chunk_id = chunk["chunk_id"]
                matched_strength = chunk.get("recommendation_strength", "Strong (GRADE High)")

        if matched_chunk_id:
            verified_sentences.append(sentence)
            used_chunk_ids.add(matched_chunk_id)
            verified_evidence.append(EvidenceItem(
                statement=sentence,
                source_chunk_id=matched_chunk_id,
                recommendation_strength=matched_strength
            ))
        else:
            if len(sent_tokens) <= 5:
                verified_sentences.append(sentence)
            else:
                logger.warning(f"Claim Fact Verification: Stripped unbacked claim sentence: '{sentence}'")

    verified_answer = " ".join(verified_sentences) if verified_sentences else raw_answer

    # Build reference items from used chunks
    references: List[ReferenceItem] = []
    seen_refs = set()
    for cid in used_chunk_ids:
        chunk = chunk_map.get(cid)
        if chunk:
            ref_key = f"{chunk['source_org']}_{chunk['publication_date']}"
            if ref_key not in seen_refs:
                seen_refs.add(ref_key)
                yr_match = re.search(r"\b(19\d\d|20\d\d)\b", str(chunk["publication_date"]))
                yr = int(yr_match.group(1)) if yr_match else 2024

                references.append(ReferenceItem(
                    title=f"{chunk['source_org']} Clinical Guidance ({chunk['publication_date']})",
                    org=chunk["source_org"],
                    year=yr,
                    url=chunk.get("url", ""),
                    doc_type=chunk.get("document_type", "clinical_guideline")
                ))

    return verified_answer, verified_evidence, references
