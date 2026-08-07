"""
Owlix Health AI — Clinical Retrieval Engine & Knowledge Hub
===========================================================
- Parent-Child Chunking with Evidence Metadata (GRADE, NICE, WHO)
- Hybrid BM25 (sparse exact matching for drugs/codes) + Dense Vector Search
- Reciprocal Rank Fusion (RRF)
- Date-Aware Recency Boosting (prioritizes 2024 over 2019 guidelines)
- In-memory BM25 index synchronization
"""

import os
import re
import math
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

logger = logging.getLogger("owlix.retrieval")


class ClinicalChunk:
    def __init__(
        self,
        chunk_id: str,
        text: str,
        source_org: str,
        publication_date: str,
        document_type: str,
        version: str = "1.0",
        specialty_tag: str = "General Medicine",
        recommendation_strength: str = "Unspecified",
        url: str = "",
        parent_id: Optional[str] = None
    ):
        self.chunk_id = chunk_id
        self.text = text
        self.source_org = source_org
        self.publication_date = publication_date
        self.document_type = document_type
        self.version = version
        self.specialty_tag = specialty_tag
        self.recommendation_strength = recommendation_strength
        self.url = url
        self.parent_id = parent_id

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_org": self.source_org,
            "publication_date": self.publication_date,
            "document_type": self.document_type,
            "version": self.version,
            "specialty_tag": self.specialty_tag,
            "recommendation_strength": self.recommendation_strength,
            "url": self.url,
            "parent_id": self.parent_id or ""
        }


def extract_year(date_str: str) -> int:
    """Extract 4-digit year from date string or return current year default."""
    match = re.search(r"\b(19\d\d|20\d\d)\b", str(date_str))
    if match:
        return int(match.group(1))
    return 2024


def calculate_recency_boost(publication_date: str, reference_year: int = 2026) -> float:
    """
    Calculates a multiplier boost based on document recency.
    Newer guidelines (e.g. 2024+) get higher boost than older ones (e.g. 2015).
    """
    doc_year = extract_year(publication_date)
    age = max(0, reference_year - doc_year)
    boost = math.exp(-0.08 * age)
    return round(boost, 4)


def tokenize(text: str) -> List[str]:
    """Tokenize query and documents for BM25 keyword matching."""
    return re.findall(r"\w+", text.lower())


class HybridRetrievalEngine:
    def __init__(self, vector_store=None):
        self.vector_store = vector_store
        self.chunks_registry: Dict[str, ClinicalChunk] = {}
        self.bm25_corpus: List[List[str]] = []
        self.bm25_chunk_ids: List[str] = []
        self.bm25_engine: Optional[Any] = None

    def add_chunks(self, chunks: List[ClinicalChunk]):
        """Register chunks in local index and update BM25 index."""
        new_tokens = []
        new_ids = []
        for chunk in chunks:
            self.chunks_registry[chunk.chunk_id] = chunk
            tokens = tokenize(chunk.text)
            new_tokens.append(tokens)
            new_ids.append(chunk.chunk_id)

        self.bm25_corpus.extend(new_tokens)
        self.bm25_chunk_ids.extend(new_ids)
        if self.bm25_corpus and BM25Okapi:
            self.bm25_engine = BM25Okapi(self.bm25_corpus)
        logger.info(f"Registered {len(chunks)} chunks in HybridRetrievalEngine.")

    def bm25_search(self, query: str, top_k: int = 15) -> List[Tuple[str, float]]:
        """Perform sparse BM25 search for exact medical terms/codes."""
        if not self.bm25_chunk_ids:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        if self.bm25_engine:
            scores = self.bm25_engine.get_scores(tokens)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
            results = []
            max_score = max(scores) if len(scores) > 0 and max(scores) > 0 else 1.0
            for idx in top_indices:
                score = scores[idx]
                if score > 0:
                    normalized_score = float(score / max_score)
                    results.append((self.bm25_chunk_ids[idx], normalized_score))
            return results
        else:
            # Token overlap fallback if rank_bm25 is not installed
            q_set = set(tokens)
            results = []
            for cid, chunk in self.chunks_registry.items():
                c_set = set(tokenize(chunk.text))
                overlap = len(q_set.intersection(c_set))
                if overlap > 0:
                    results.append((cid, float(overlap / max(1, len(q_set)))))
            results.sort(key=lambda x: x[1], reverse=True)
            return results[:top_k]

    def vector_search(self, query: str, top_k: int = 15) -> List[Tuple[str, float]]:
        """Perform dense vector search if vector_store is available."""
        if not self.vector_store:
            return []

        try:
            results = self.vector_store.similarity_search_with_relevance_scores(query, k=top_k)
            formatted = []
            for doc, score in results:
                chunk_id = doc.metadata.get("chunk_id")
                if chunk_id and chunk_id in self.chunks_registry:
                    formatted.append((chunk_id, max(0.0, float(score))))
                elif doc.page_content:
                    synthetic_id = f"vec_{hash(doc.page_content)}"
                    if synthetic_id not in self.chunks_registry:
                        self.chunks_registry[synthetic_id] = ClinicalChunk(
                            chunk_id=synthetic_id,
                            text=doc.page_content,
                            source_org=doc.metadata.get("source_org", "Trusted Medical Source"),
                            publication_date=doc.metadata.get("publication_date", "2024"),
                            document_type=doc.metadata.get("document_type", "guideline"),
                            url=doc.metadata.get("url", "")
                        )
                    formatted.append((synthetic_id, max(0.0, float(score))))
            return formatted
        except Exception as e:
            logger.warning(f"Vector search warning: {e}")
            return []

    def hybrid_search(self, query: str, top_k: int = 8, rr_k: int = 60) -> List[Dict[str, Any]]:
        """
        Executes Hybrid Retrieval combining BM25 + Vector Search + RRF + Recency Boosting.
        """
        bm25_results = self.bm25_search(query, top_k=top_k * 2)
        vector_results = self.vector_search(query, top_k=top_k * 2)

        rrf_scores: Dict[str, float] = {}

        for rank, (chunk_id, score) in enumerate(bm25_results):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (rr_k + rank + 1))

        for rank, (chunk_id, score) in enumerate(vector_results):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (rr_k + rank + 1))

        if not rrf_scores and self.chunks_registry:
            all_chunks = list(self.chunks_registry.values())
            for chunk in all_chunks[:top_k]:
                rrf_scores[chunk.chunk_id] = 0.01

        final_ranked = []
        for chunk_id, base_rrf in rrf_scores.items():
            chunk = self.chunks_registry.get(chunk_id)
            if not chunk:
                continue

            recency_boost = calculate_recency_boost(chunk.publication_date)
            composite_score = round(base_rrf * recency_boost * 100.0, 4)
            normalized_score = min(0.99, composite_score / 3.0)

            final_ranked.append({
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "source_org": chunk.source_org,
                "publication_date": chunk.publication_date,
                "document_type": chunk.document_type,
                "version": chunk.version,
                "specialty_tag": chunk.specialty_tag,
                "recommendation_strength": chunk.recommendation_strength,
                "url": chunk.url,
                "score": round(normalized_score, 4),
                "recency_boost": recency_boost
            })

        final_ranked.sort(key=lambda x: x["score"], reverse=True)
        return final_ranked[:top_k]
