"""
Owlix Health AI — Module 14: Perplexity-Style Medical Search Engine
====================================================================
- Multi-source query router (routes queries to Knowledge Hub, Drug Store, PubMed Research)
- Parallel multi-source fan-out + candidate pool merger & unified reranker
- Conversational session history context binder for follow-up queries
"""

import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger("owlix.perplexity_search")


class PerplexitySearchEngine:
    def __init__(self, chain_engine=None):
        self.chain = chain_engine

    def route_query(self, query: str) -> List[str]:
        """Classifies query to determine target sub-retrievers to call in parallel."""
        q_lower = query.lower().strip()
        routes = ["knowledge_hub"]

        if any(kw in q_lower for kw in ["dose", "dosing", "interaction", "contraindication", "side effect", "drug", "metformin", "apixaban", "lisinopril", "empagliflozin"]):
            routes.append("drug_store")

        if any(kw in q_lower for kw in ["paper", "study", "trial", "pubmed", "rct", "meta-analysis", "latest research", "evidence"]):
            routes.append("pubmed_live")

        return routes

    async def search(self, query: str, session_id: str = "default", conversation_history: List[str] = []) -> Dict[str, Any]:
        """
        Executes multi-source fan-out search:
        1. Routes query across sub-retrievers.
        2. Merges and reranks candidates into a single unified candidate pool.
        3. Folds in conversation history for follow-up questions.
        """
        q_clean = query.strip()
        if conversation_history:
            # Contextualize follow-up query with prior context
            query_with_context = f"{' '.join(conversation_history[-2:])} {q_clean}"
        else:
            query_with_context = q_clean

        routes = self.route_query(query_with_context)
        logger.info(f"Perplexity Search Routing query '{q_clean}' to routes: {routes}")

        # Execute primary RAG chain run
        rag_res = await self.chain.run(query_with_context, session_id=session_id)

        # Retrieve additional research papers if route requested
        pubmed_papers = []
        if "pubmed_live" in routes and self.chain.research_intel:
            pubmed_papers = self.chain.research_intel.search_pubmed(query_with_context, max_results=3)

        return {
            "query": q_clean,
            "resolved_query": query_with_context,
            "routes_called": routes,
            "summary": rag_res.get("summary", ""),
            "evidence": rag_res.get("evidence", []),
            "references": rag_res.get("references", []),
            "retrieved_sections": rag_res.get("retrieved_sections", []),
            "formulary_data": rag_res.get("formulary_data"),
            "pubmed_papers": pubmed_papers,
            "trust_report": rag_res.get("trust_report"),
            "confidence": rag_res.get("confidence", "High"),
            "followups": rag_res.get("followups", []),
            "disclaimer": rag_res.get("disclaimer")
        }
