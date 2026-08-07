"""
Owlix Health AI — Module 10: Drug Intelligence Engine
=====================================================
- Comprehensive drug database schema (indications, contraindications, pregnancy category, eGFR/Child-Pugh dose adjustments)
- Pairwise Drug-Drug Interaction (DDI) checker matrix (Severe, Moderate, Minor)
- Verbatim numerical fields display + LLM mechanism explanation
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
import difflib

logger = logging.getLogger("owlix.drug_intel")

# Pairwise Drug-Drug Interaction Matrix
DDI_MATRIX: List[Dict[str, Any]] = [
    {
        "drug_a": "metformin",
        "drug_b": "radiocontrast",
        "severity": "Severe / Contraindicated",
        "mechanism": "Iodinated radiocontrast agents can cause acute renal failure, leading to severe metformin accumulation and Lactic Acidosis.",
        "action": "Discontinue Metformin prior to or at time of procedure; withhold for 48 hours post-contrast until renal function re-evaluated."
    },
    {
        "drug_a": "lisinopril",
        "drug_b": "spironolactone",
        "severity": "Moderate / High Risk",
        "mechanism": "Synergistic potassium retention leading to severe Hyperkalemia.",
        "action": "Monitor serum potassium within 1 week of co-initiation and periodically thereafter."
    },
    {
        "drug_a": "apixaban",
        "drug_b": "ketoconazole",
        "severity": "Severe / Dose Adjustment Required",
        "mechanism": "Strong dual CYP3A4 and P-gp inhibition increases systemic apixaban exposure and major bleeding risk.",
        "action": "Reduce Apixaban dose to 2.5 mg BID if taking 5 mg BID; avoid co-administration if already on 2.5 mg BID."
    },
    {
        "drug_a": "apixaban",
        "drug_b": "aspirin",
        "severity": "Moderate / Increased Bleed Risk",
        "mechanism": "Additive pharmacodynamic antiplatelet and anticoagulant bleeding risk.",
        "action": "Limit dual therapy duration unless acute coronary syndrome or stent placement indicated."
    },
    {
        "drug_a": "empagliflozin",
        "drug_b": "furosemide",
        "severity": "Moderate",
        "mechanism": "Additive osmotic diuresis increases risk of intravascular volume depletion, hypotension, and acute kidney injury.",
        "action": "Consider loop diuretic dose reduction and monitor hydration status."
    },
    {
        "drug_a": "salbutamol",
        "drug_b": "propranolol",
        "severity": "Severe / Pharmacodynamic Antagonism",
        "mechanism": "Non-selective beta blocker antagonizes beta-2 bronchodilatory effects of Albuterol/Salbutamol, inducing severe bronchospasm.",
        "action": "Contraindicated in asthma/COPD. Use cardioselective beta blocker (e.g. Metoprolol, Bisoprolol) if essential."
    }
]

# Extended Drug Database with Renal/Hepatic Dosing
COMPREHENSIVE_DRUG_DB: Dict[str, Dict[str, Any]] = {
    "metformin": {
        "drug_name": "Metformin Hydrochloride",
        "generic_name": "metformin",
        "brand_names": ["Glucophage", "Fortamet"],
        "class": "Biguanide Antidiabetic",
        "pregnancy_category": "B (Generally safe in gestational diabetes)",
        "renal_adjustments": [
            {"egfr_band": "≥ 60 mL/min/1.73m²", "dose": "Standard dosing (up to 2000-2550 mg/day max)"},
            {"egfr_band": "45 - 59 mL/min/1.73m²", "dose": "Monitor renal function Q3-6M. Max 2000 mg/day."},
            {"egfr_band": "30 - 44 mL/min/1.73m²", "dose": "Do not initiate. If already taking, reduce dose by 50% (Max 1000 mg/day)."},
            {"egfr_band": "< 30 mL/min/1.73m²", "dose": "CONTRAINDICATED. Stop immediately due to Lactic Acidosis risk."}
        ],
        "hepatic_adjustments": "Avoid use in severe hepatic impairment due to impaired lactate clearance.",
        "indications": ["Type 2 Diabetes Mellitus", "PCOS (Off-label)"],
        "contraindications": ["eGFR < 30 mL/min", "Acute Lactic Acidosis", "Severe Hypoxemia / Sepsis"],
        "black_box_warnings": "Risk of Lactic Acidosis — fatal in up to 50% of severe cases. Risk factors include renal impairment, radiocontrast, excessive alcohol.",
        "monitoring": "Serum Creatinine / eGFR, Vitamin B12 annually."
    },
    "apixaban": {
        "drug_name": "Apixaban",
        "generic_name": "apixaban",
        "brand_names": ["Eliquis"],
        "class": "Direct Factor Xa Inhibitor (DOAC)",
        "pregnancy_category": "B (Avoid — increased maternal/fetal bleeding risk)",
        "renal_adjustments": [
            {"egfr_band": "Standard NVAF", "dose": "5 mg PO BID"},
            {"egfr_band": "NVAF Dose Reduction Criteria", "dose": "2.5 mg PO BID if patient meets ≥ 2: Age ≥ 80, Weight ≤ 60 kg, Serum Cr ≥ 1.5 mg/dL"},
            {"egfr_band": "CrCl 15 - 29 mL/min", "dose": "Use with caution. Follow dose reduction criteria."},
            {"egfr_band": "< 15 mL/min / Dialysis", "dose": "Not recommended per European guidance; FDA approved 5 mg BID (or 2.5 mg BID if criteria met)."}
        ],
        "hepatic_adjustments": "Child-Pugh A: No adjustment. Child-Pugh B: Use with caution. Child-Pugh C: Contraindicated.",
        "indications": ["Non-valvular Atrial Fibrillation Stroke Prevention", "DVT / PE Treatment & Secondary Prevention"],
        "contraindications": ["Active pathological bleeding", "Prosthetic heart valves", "Severe hepatic impairment"],
        "black_box_warnings": "Premature discontinuation increases thrombotic stroke risk. Epidural/spinal hematoma risk during neuraxial procedures.",
        "monitoring": "Hemoglobin, Hematocrit, Liver function tests, Renal function annually."
    },
    "lisinopril": {
        "drug_name": "Lisinopril",
        "generic_name": "lisinopril",
        "brand_names": ["Zestril", "Prinivil"],
        "class": "ACE Inhibitor",
        "pregnancy_category": "D (CONTRAINDICATED in 2nd & 3rd Trimester — Fetal Toxicity)",
        "renal_adjustments": [
            {"egfr_band": "CrCl > 30 mL/min", "dose": "Initial 10 mg PO QD. Titrate to 20-40 mg QD."},
            {"egfr_band": "CrCl 10 - 30 mL/min", "dose": "Initial 5 mg PO QD. Max 40 mg QD."},
            {"egfr_band": "CrCl < 10 mL/min / Hemodialysis", "dose": "Initial 2.5 mg PO QD. Dose post-dialysis."}
        ],
        "hepatic_adjustments": "No dosage adjustment required (lisinopril is not a prodrug).",
        "indications": ["Hypertension", "Heart Failure (HFrEF)", "Post-Myocardial Infarction"],
        "contraindications": ["History of Angioedema", "Pregnancy", "Concomitant Aliskiren in Diabetes"],
        "black_box_warnings": "FETAL TOXICITY: Discontinue immediately when pregnancy is detected. ACE inhibitors cause fetal injury and death.",
        "monitoring": "Serum Potassium, Serum Creatinine / eGFR within 1-2 weeks of initiation."
    }
}


class DrugIntelligenceEngine:
    def __init__(self):
        self.db = COMPREHENSIVE_DRUG_DB
        self.ddi_matrix = DDI_MATRIX

    def get_monograph(self, drug_name: str) -> Optional[Dict[str, Any]]:
        """Retrieves structured drug monograph by generic or brand name."""
        d_clean = drug_name.lower().strip()
        for key, record in self.db.items():
            if key in d_clean or record["drug_name"].lower() in d_clean or d_clean in [b.lower() for b in record.get("brand_names", [])]:
                return record

        matches = difflib.get_close_matches(d_clean, list(self.db.keys()), n=1, cutoff=0.5)
        if matches:
            return self.db[matches[0]]

        return None

    def check_drug_interactions(self, drug_list: List[str]) -> List[Dict[str, Any]]:
        """
        Deterministically evaluates pairwise Drug-Drug Interactions (DDI) for a list of drugs.
        """
        clean_drugs = [d.lower().strip() for d in drug_list]
        found_interactions = []

        for i in range(len(clean_drugs)):
            for j in range(i + 1, len(clean_drugs)):
                d1 = clean_drugs[i]
                d2 = clean_drugs[j]

                for ddi in self.ddi_matrix:
                    da = ddi["drug_a"]
                    db = ddi["drug_b"]

                    if (da in d1 and db in d2) or (db in d1 and da in d2):
                        found_interactions.append({
                            "drug_1": d1,
                            "drug_2": d2,
                            "severity": ddi["severity"],
                            "mechanism": ddi["mechanism"],
                            "clinical_action": ddi["action"]
                        })

        return found_interactions
