"""
Owlix Health AI — Module 16 (Section 14): Medical Literature Library
=====================================================================
Organizes documents into 7 specialty collections:
1. Cardiology
2. Neurology
3. Pulmonology
4. Radiology
5. Oncology
6. Pediatrics
7. Emergency Medicine
"""

import logging
from typing import List, Dict, Any

logger = logging.getLogger("owlix.lit_library")

SPECIALTY_COLLECTIONS = {
    "cardiology": ["hypertension", "heart failure", "mi", "infarction", "stent", "acc", "aha", "esc", "lisinopril", "spironolactone"],
    "neurology": ["stroke", "seizure", "epilepsy", "parkinson", "alzheimer", "neuropathy", "eeg", "mri brain"],
    "pulmonology": ["copd", "asthma", "pulmonary embolism", "lung", "respiratory", "bronchitis", "pneumonia", "saba", "lama", "gold"],
    "radiology": ["ct scan", "mri", "x-ray", "ultrasound", "contrast", "radiocontrast", "mammogram", "radiology"],
    "oncology": ["carcinoma", "tumor", "chemotherapy", "radiation", "biopsy", "metastasis", "lymphoma", "leukemia"],
    "pediatrics": ["pediatric", "infant", "neonatal", "childhood", "growth chart", "vaccination", "pediatric dosage"],
    "emergency_medicine": ["sepsis", "shock", "cardiac arrest", "anaphylaxis", "trauma", "intubation", "abg", "resuscitation"]
}

# Seeded Document Collections
SEED_LIBRARY_DOCUMENTS = [
    {
        "doc_id": "doc_gold_2024",
        "title": "GOLD 2024 Global Strategy for Diagnosis, Management, and Prevention of COPD",
        "specialty_tags": ["Pulmonology", "Emergency Medicine"],
        "year": "2024",
        "source_org": "GOLD Committee",
        "summary": "Evidence-based guidelines for pharmacological management of stable COPD and acute exacerbations."
    },
    {
        "doc_id": "doc_pe_treatment_2024",
        "title": "ESC 2024 Guidelines for Diagnosis and Management of Acute Pulmonary Embolism",
        "specialty_tags": ["Pulmonology", "Cardiology", "Emergency Medicine"],
        "year": "2024",
        "source_org": "European Society of Cardiology (ESC)",
        "summary": "Risk stratification and anticoagulation protocols (DOACs vs LMWH vs Thrombolysis) for Acute PE."
    },
    {
        "doc_id": "doc_kdigo_2024",
        "title": "KDIGO 2024 Clinical Practice Guideline for Diabetes Management in CKD",
        "specialty_tags": ["Cardiology", "Emergency Medicine"],
        "year": "2024",
        "source_org": "KDIGO",
        "summary": "First-line SGLT2i and Metformin combination protocols in diabetic kidney disease."
    },
    {
        "doc_id": "doc_pediatric_sepsis",
        "title": "Surviving Sepsis Campaign International Guidelines for Management of Septic Shock in Children",
        "specialty_tags": ["Pediatrics", "Emergency Medicine"],
        "year": "2023",
        "source_org": "SCCM / European Society of Intensive Care Medicine",
        "summary": "Fluid resuscitation, antimicrobial timing, and vasoactive support targets in pediatric sepsis."
    },
    {
        "doc_id": "doc_stroke_thrombolysis",
        "title": "AHA/ASA 2023 Guidelines for Early Management of Patients with Acute Ischemic Stroke",
        "specialty_tags": ["Neurology", "Radiology", "Emergency Medicine"],
        "year": "2023",
        "source_org": "American Heart Association / American Stroke Association",
        "summary": "Window for IV Tenecteplase/Alteplase and mechanical thrombectomy based on NCCT/CTA neuroimaging."
    },
    {
        "doc_id": "doc_nccn_oncology",
        "title": "NCCN Clinical Practice Guidelines in Oncology: Non-Small Cell Lung Cancer",
        "specialty_tags": ["Oncology", "Pulmonology", "Radiology"],
        "year": "2024",
        "source_org": "National Comprehensive Cancer Network (NCCN)",
        "summary": "Targeted EGFR/ALK therapies, immune checkpoint inhibitors, and surgical staging criteria."
    }
]


class LiteratureLibraryEngine:
    def __init__(self):
        self.documents = SEED_LIBRARY_DOCUMENTS

    def classify_specialty_tags(self, title: str, text: str) -> List[str]:
        """Assigns multi-label specialty tags based on document text content."""
        combined = (title + " " + text).lower()
        tags = set()

        for specialty, keywords in SPECIALTY_COLLECTIONS.items():
            if any(kw in combined for kw in keywords):
                clean_name = specialty.replace("_", " ").title()
                tags.add(clean_name)

        if not tags:
            tags.add("General Medicine")

        return list(tags)

    def filter_by_specialty(self, specialty_tag: str) -> List[Dict[str, Any]]:
        """Filters literature library collections by specialty tag."""
        s_clean = specialty_tag.lower().strip().replace("_", " ")
        matched = []

        for doc in self.documents:
            tags = [t.lower() for t in doc.get("specialty_tags", [])]
            if any(s_clean in t for t in tags):
                matched.append(doc)

        return matched if matched else self.documents
