"""
Owlix Health AI — Module 19: Explain Any Medical Term (Hover Glossary)
=======================================================================
- Pre-computed 5-field medical terminology dictionary (UMLS/SNOMED CT subset)
  1. Definition
  2. Normal Range (where applicable)
  3. Causes
  4. Clinical Significance
  5. Related Diseases
- Near-instant lookup engine for interactive term popovers
"""

import re
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger("owlix.glossary")

# Ground-Truth Pre-Computed 5-Field Terminology Dictionary
GLOSSARY_DICTIONARY: Dict[str, Dict[str, Any]] = {
    "egfr": {
        "term": "Estimated Glomerular Filtration Rate (eGFR)",
        "definition": "A calculated estimate of blood volume filtered by kidney glomeruli per minute.",
        "normal_range": "≥ 90 mL/min/1.73m² (Normal kidney function)",
        "causes": "Decreased in Chronic Kidney Disease, Acute Kidney Injury, Sepsis, Dehydration, NSAIDs.",
        "clinical_significance": "Primary metric for CKD staging (Stages 1-5) and medication dosage adjustment.",
        "related_diseases": ["Chronic Kidney Disease", "Diabetic Nephropathy", "Hypertensive Nephrosclerosis"]
    },
    "hba1c": {
        "term": "Glycated Hemoglobin (HbA1c)",
        "definition": "Proportion of hemoglobin molecules bound to glucose, reflecting average glycemic control over 2-3 months.",
        "normal_range": "< 5.7% (Normal), 5.7 - 6.4% (Prediabetes), ≥ 6.5% (Diabetes)",
        "causes": "Elevated in poorly controlled Type 1 and Type 2 Diabetes Mellitus.",
        "clinical_significance": "Gold-standard biomarker for diagnosing diabetes and monitoring long-term glycemic therapy.",
        "related_diseases": ["Type 2 Diabetes Mellitus", "Type 1 Diabetes Mellitus", "Gestational Diabetes"]
    },
    "copd": {
        "term": "Chronic Obstructive Pulmonary Disease (COPD)",
        "definition": "Heterogeneous lung condition characterized by chronic respiratory symptoms and persistent airflow limitation.",
        "normal_range": "FEV1/FVC ratio ≥ 0.70 post-bronchodilator",
        "causes": "Tobacco smoking, occupational dust exposure, biomass fuel exposure, Alpha-1 Antitrypsin deficiency.",
        "clinical_significance": "Third leading cause of mortality globally; managed via bronchodilators (SABA, LABA, LAMA) and exacerbation prevention.",
        "related_diseases": ["Chronic Bronchitis", "Emphysema", "Cor Pulmonale"]
    },
    "metformin": {
        "term": "Metformin Hydrochloride",
        "definition": "First-line biguanide oral antihyperglycemic medication that decreases hepatic glucose production and increases insulin sensitivity.",
        "normal_range": "Therapeutic dosage 500 mg - 2550 mg/day max",
        "causes": "Indicated for glycemic control in Type 2 Diabetes Mellitus.",
        "clinical_significance": "Demonstrates cardiovascular safety and weight neutrality; requires eGFR monitoring due to Lactic Acidosis risk.",
        "related_diseases": ["Type 2 Diabetes Mellitus", "Metabolic Syndrome", "PCOS"]
    },
    "dyspnea": {
        "term": "Dyspnea (Shortness of Breath)",
        "definition": "Subjective experience of breathing discomfort consisting of qualitatively distinct sensations.",
        "normal_range": "Normal resting respiratory rate 12-20 breaths/min",
        "causes": "COPD, Asthma, Heart Failure, Pulmonary Embolism, Pneumonia, Anemia, Anxiety.",
        "clinical_significance": "Cardinal symptom requiring rapid clinical differentiation between pulmonary and cardiac etiologies.",
        "related_diseases": ["Heart Failure", "COPD Exacerbation", "Asthma Attack", "Pneumonia"]
    },
    "anemia": {
        "term": "Anemia",
        "definition": "Decrease in the total amount of red blood cells or hemoglobin in the blood, leading to reduced oxygen delivery.",
        "normal_range": "Hb ≥ 13.5 g/dL (Adult Male), Hb ≥ 12.0 g/dL (Adult Female)",
        "causes": "Iron deficiency, Chronic Kidney Disease, GI bleeding, Vitamin B12/Folate deficiency, Hemolysis.",
        "clinical_significance": "Causes fatigue, pallor, and compensatory tachycardia; requires diagnostic workup for underlying etiology.",
        "related_diseases": ["Iron Deficiency Anemia", "Anemia of Chronic Disease", "Aplastic Anemia"]
    }
}


class HoverGlossaryEngine:
    def __init__(self):
        self.db = GLOSSARY_DICTIONARY

    def lookup_term(self, term: str) -> Optional[Dict[str, Any]]:
        """
        Instant lookup for a medical term returning pre-computed 5 fields.
        """
        t_clean = term.lower().strip()
        for key, record in self.db.items():
            if key == t_clean or t_clean in record["term"].lower():
                return record

        return None

    def annotate_text_terms(self, text: str) -> List[Dict[str, Any]]:
        """
        Detects medical terms in clinical text spans to generate hover popover bindings.
        """
        found = []
        t_lower = text.lower()
        for key, record in self.db.items():
            if re.search(r"\b" + re.escape(key) + r"\b", t_lower):
                found.append({
                    "matched_term": key,
                    "canonical_name": record["term"],
                    "short_definition": record["definition"]
                })
        return found
