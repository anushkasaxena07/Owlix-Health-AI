"""
Owlix Health AI — Module 16: Medical Literature Library
========================================================
- Multi-label specialty tagging classifier (Cardiology, Pulmonology, Nephrology, Endocrinology, Infectious Disease)
- Saved collection metadata filters
- User-pinned custom reading lists
"""

import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger("owlix.lit_library")

SPECIALTY_TAG_MAP = {
    "pulmonology": ["copd", "asthma", "lung", "respiratory", "bronchitis", "pneumonia", "saba", "lama"],
    "nephrology": ["ckd", "egfr", "creatinine", "kidney", "renal", "dialysis", "kdigo"],
    "cardiology": ["hypertension", "heart failure", "hfref", "mi", "infarction", "stent", "acc", "aha", "esc", "lisinopril"],
    "endocrinology": ["diabetes", "hba1c", "glucose", "metformin", "sglt2", "insulin", "ada"],
    "infectious_disease": ["septic", "sepsis", "antibiotic", "amoxicillin", "paxlovid", "covid", "who"]
}


class LiteratureLibraryEngine:
    def __init__(self):
        self.user_pinned_lists: Dict[str, List[Dict[str, Any]]] = {}

    def classify_specialty_tags(self, title: str, text: str) -> List[str]:
        """Assigns multi-label specialty tags based on document text content."""
        combined = (title + " " + text).lower()
        tags = set()

        for specialty, keywords in SPECIALTY_TAG_MAP.items():
            if any(kw in combined for kw in keywords):
                tags.add(specialty.capitalize())

        if not tags:
            tags.add("General Medicine")

        return list(tags)

    def filter_by_specialty(self, documents: List[Dict[str, Any]], specialty_tag: str) -> List[Dict[str, Any]]:
        """Filters literature corpus by specialty tag metadata."""
        s_clean = specialty_tag.lower().strip()
        matched = []

        for doc in documents:
            tags = [t.lower() for t in doc.get("specialty_tags", [doc.get("specialty_tag", "")])]
            if any(s_clean in t for t in tags):
                matched.append(doc)

        return matched

    def pin_to_custom_list(self, user_id: str, document_item: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Pins a document into user's custom reading list."""
        if user_id not in self.user_pinned_lists:
            self.user_pinned_lists[user_id] = []

        # Avoid duplicates
        doc_id = document_item.get("chunk_id") or document_item.get("pmid") or document_item.get("title")
        existing_ids = [
            d.get("chunk_id") or d.get("pmid") or d.get("title")
            for d in self.user_pinned_lists[user_id]
        ]

        if doc_id not in existing_ids:
            self.user_pinned_lists[user_id].append(document_item)

        return self.user_pinned_lists[user_id]
