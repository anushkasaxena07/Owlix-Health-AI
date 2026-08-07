"""
Owlix Health AI — Structured Drug Formulary Store
=================================================
Treats drug formulary data (dosing, indications, contraindications, interactions, warnings)
as verified structured records rather than allowing LLM prose generation/paraphrasing.
"""

import logging
from typing import Dict, Any, Optional, List
import difflib

try:
    from rapidfuzz import process, fuzz
except ImportError:
    process = None
    fuzz = None

logger = logging.getLogger("owlix.formulary")

# Ground-truth clinical drug database
FORMULARY_DATABASE: Dict[str, Dict[str, Any]] = {
    "metformin": {
        "drug_name": "Metformin Hydrochloride",
        "class": "Biguanide Antidiabetic",
        "indications": ["Type 2 Diabetes Mellitus", "Polycystic Ovary Syndrome (off-label)"],
        "standard_dosing": "Initial: 500 mg PO BID or 850 mg PO QD with meals. Titrate up to 2000-2550 mg/day max.",
        "renal_adjustments": "eGFR 30-45 mL/min/1.73m²: Max 1000 mg/day. eGFR < 30: Contraindicated.",
        "contraindications": ["eGFR < 30 mL/min/1.73m²", "Severe Metabolic Acidosis / Lactic Acidosis", "Acute Heart Failure"],
        "black_box_warnings": "Risk of Lactic Acidosis — heightened in renal impairment, sepsis, contrast dye exposure, and alcoholism.",
        "key_interactions": ["Iodinated Radiocontrast Media (hold 48h)", "Topiramate", "Alcohol", "Cimetidine"],
        "monitoring": "eGFR, Serum Creatinine, Vitamin B12 levels annually.",
        "source": "FDA Formulary & NICE Type 2 Diabetes Guidelines (2024)"
    },
    "amoxicillin": {
        "drug_name": "Amoxicillin",
        "class": "Aminopenicillin Antibiotic",
        "indications": ["Acute Otitis Media", "Streptococcal Pharyngitis", "CAP (Community-Acquired Pneumonia)", "H. pylori eradication"],
        "standard_dosing": "Adults: 500 mg PO Q8H or 875 mg PO Q12H for 7-10 days. High-dose AOM (pediatric): 80-90 mg/kg/day.",
        "renal_adjustments": "CrCl 10-30 mL/min: 250-500 mg Q12H. CrCl < 10: 250-500 mg Q24H.",
        "contraindications": ["Severe Penicillin / Beta-lactam Hypersensitivity / Anaphylaxis"],
        "black_box_warnings": "None",
        "key_interactions": ["Warfarin (increased INR)", "Allopurinol (increased rash risk)", "Oral Contraceptives"],
        "monitoring": "Anaphylaxis signs on 1st dose, renal function in prolonged therapy.",
        "source": "WHO Essential Medicines & IDSA Clinical Guidelines"
    },
    "lisinopril": {
        "drug_name": "Lisinopril",
        "class": "ACE Inhibitor (Antihypertensive)",
        "indications": ["Hypertension", "Heart Failure with Reduced Ejection Fraction (HFrEF)", "Post-Myocardial Infarction"],
        "standard_dosing": "HTN: Initial 10 mg PO QD (5 mg if on diuretic), titrate to 20-40 mg QD. HFrEF: Initial 2.5-5 mg QD, target 20-40 mg QD.",
        "renal_adjustments": "CrCl 10-30 mL/min: Initial 5 mg QD. CrCl < 10: Initial 2.5 mg QD.",
        "contraindications": ["History of ACEi-induced Angioedema", "Pregnancy (Category D / Black Box)", "Concomitant Aliskiren in Diabetes"],
        "black_box_warnings": "Fetal Toxicity — Discontinue immediately upon pregnancy confirmation.",
        "key_interactions": ["K+ Sparing Diuretics / K+ Supplements (Hyperkalemia)", "NSAIDs (Renal failure)", "Lithium toxicity"],
        "monitoring": "Serum Potassium, Serum Creatinine / eGFR within 1-2 weeks of initiation.",
        "source": "ACC/AHA Hypertension Guidelines & NICE Clinical Guidance"
    },
    "empagliflozin": {
        "drug_name": "Empagliflozin (Jardiance)",
        "class": "SGLT2 Inhibitor",
        "indications": ["Type 2 Diabetes Mellitus", "Heart Failure (HFrEF / HFpEF)", "Chronic Kidney Disease (CKD)"],
        "standard_dosing": "10 mg PO QD once daily in the morning; may increase to 25 mg PO QD for glycemic control.",
        "renal_adjustments": "eGFR < 20 mL/min/1.73m²: Not recommended to initiate. If already on therapy, can continue 10 mg QD for HF/CKD risk reduction.",
        "contraindications": ["Dialysis", "History of serious hypersensitivity to SGLT2i"],
        "black_box_warnings": "None (Monitor for Euglycemic DKA & Necrotizing Fasciitis of the Perineum / Fournier Gangrene)",
        "key_interactions": ["Diuretics (Risk of volume depletion/hypotension)", "Insulin / Sulfonylureas (Hypoglycemia risk)"],
        "monitoring": "Renal function, volume status, urine ketones if symptomatic.",
        "source": "ADA Standards of Care 2024 & KDIGO CKD Guidelines"
    },
    "salbutamol": {
        "drug_name": "Salbutamol / Albuterol",
        "class": "Short-Acting Beta-2 Agonist (SABA)",
        "indications": ["Acute Bronchospasm in Asthma & COPD", "Exercise-Induced Bronchospasm"],
        "standard_dosing": "MDI: 1-2 puffs (90-100 mcg/puff) Q4-6H PRN acute dyspnea. Nebulizer: 2.5 mg Q6-8H PRN.",
        "renal_adjustments": "No dosage adjustment required.",
        "contraindications": ["Hypersensitivity to Albuterol"],
        "black_box_warnings": "None",
        "key_interactions": ["Non-selective Beta Blockers (Propranolol — antagonism)", "Loop/Thiazide Diuretics (Hypokalemia escalation)"],
        "monitoring": "Heart rate, tremor, serum potassium with high doses.",
        "source": "GINA Asthma Strategy 2024 & GOLD COPD Guidelines 2024"
    },
    "apixaban": {
        "drug_name": "Apixaban (Eliquis)",
        "class": "Direct Factor Xa Inhibitor (DOAC)",
        "indications": ["Non-valvular Atrial Fibrillation (Stroke Prevention)", "DVT/PE Treatment & Secondary Prevention"],
        "standard_dosing": "NVAF: 5 mg PO BID. Reduce to 2.5 mg PO BID if patient meets ≥ 2 criteria: Age ≥ 80, Weight ≤ 60 kg, Serum Creatinine ≥ 1.5 mg/dL.",
        "renal_adjustments": "Severe renal impairment (CrCl 15-29 mL/min): Use with caution or dose reduce per AF criteria.",
        "contraindications": ["Active Pathological Bleeding", "Prosthetic Heart Valves", "Severe Hepatic Impairment (Child-Pugh C)"],
        "black_box_warnings": "Premature discontinuation increases thrombotic risk; epidural/spinal hematoma risk during neuraxial anesthesia.",
        "key_interactions": ["Strong Dual CYP3A4 & P-gp Inhibitors (Ketoconazole, Ritonavir)", "NSAIDs / Antiplatelets (Bleeding risk)"],
        "monitoring": "CBC (Hemoglobin/Hematocrit), renal function, signs of acute bleeding.",
        "source": "ESC AF Guidelines & FDA Formulary"
    }
}


class FormularyStore:
    def __init__(self):
        self.db = FORMULARY_DATABASE

    def search(self, query: str) -> Optional[Dict[str, Any]]:
        """
        Searches the structured formulary store by exact match or fuzzy/difflib matching.
        """
        q_clean = query.lower().strip()

        # Direct exact match check
        for key, record in self.db.items():
            if key in q_clean or record["drug_name"].lower() in q_clean:
                logger.info(f"Formulary Store: Exact drug match found for '{key}'")
                return record

        # Rapidfuzz or difflib fallback
        drug_keys = list(self.db.keys())
        if process and fuzz:
            match = process.extractOne(q_clean, drug_keys, scorer=fuzz.partial_ratio)
            if match and match[1] >= 75:
                matched_key = match[0]
                logger.info(f"Formulary Store: Rapidfuzz match found '{matched_key}' (score: {match[1]})")
                return self.db[matched_key]
        else:
            matches = difflib.get_close_matches(q_clean, drug_keys, n=1, cutoff=0.5)
            if matches:
                matched_key = matches[0]
                logger.info(f"Formulary Store: Difflib match found '{matched_key}'")
                return self.db[matched_key]

        return None
