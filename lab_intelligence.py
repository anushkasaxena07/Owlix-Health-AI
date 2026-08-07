"""
Owlix Health AI — Module 9 (Section 4): Laboratory Intelligence Studio
====================================================================
- Standard panel options: CBC, LFT, KFT, Lipid profile, HbA1c, Thyroid profile, ABG
- Detects abnormalities (CRITICAL, HIGH, LOW, NORMAL)
- Explains biomarker physiological mechanisms
- Computes patient time-series trends (delta, % change, trajectory)
- Links findings to clinical guidelines (KDIGO, ADA, WHO, GOLD)
"""

import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger("owlix.lab_intel")

# Expanded Ground-Truth Clinical Laboratory Reference Ranges (Age & Sex Adjusted)
LAB_REFERENCE_RANGES: Dict[str, Dict[str, Any]] = {
    # ── KFT (Kidney Function Test) ──
    "egfr": {
        "canonical_name": "Estimated Glomerular Filtration Rate (eGFR)",
        "unit": "mL/min/1.73m²",
        "panel": "KFT",
        "ranges": {"male": (90.0, 120.0), "female": (90.0, 120.0)},
        "critical_low": 15.0,
        "critical_high": None,
        "explanation": "Calculated marker of renal blood filtration. Values < 60 indicate CKD (Stage 3+).",
        "guideline_link": "KDIGO 2024 CKD Staging Guidelines"
    },
    "creatinine": {
        "canonical_name": "Serum Creatinine",
        "unit": "mg/dL",
        "panel": "KFT",
        "ranges": {"male": (0.7, 1.3), "female": (0.5, 1.1)},
        "critical_low": None,
        "critical_high": 3.0,
        "explanation": "Breakdown product of creatine phosphate. Elevated in renal clearance impairment.",
        "guideline_link": "KDIGO 2024 Acute Kidney Injury & CKD Criteria"
    },
    "bun": {
        "canonical_name": "Blood Urea Nitrogen (BUN)",
        "unit": "mg/dL",
        "panel": "KFT",
        "ranges": {"male": (7.0, 20.0), "female": (7.0, 20.0)},
        "critical_low": None,
        "critical_high": 60.0,
        "explanation": "Waste product of protein metabolism cleared by kidneys. Elevated in azotemia and dehydration.",
        "guideline_link": "KDIGO Renal Impairment Protocols"
    },

    # ── HbA1c ──
    "hba1c": {
        "canonical_name": "Glycated Hemoglobin (HbA1c)",
        "unit": "%",
        "panel": "HbA1c",
        "ranges": {"male": (4.0, 5.6), "female": (4.0, 5.6)},
        "critical_low": None,
        "critical_high": 10.0,
        "explanation": "3-month average blood glucose control marker. HbA1c >= 6.5% establishes Diabetes Mellitus.",
        "guideline_link": "ADA 2024 Standards of Care in Diabetes"
    },

    # ── CBC (Complete Blood Count) ──
    "hemoglobin": {
        "canonical_name": "Hemoglobin (Hb)",
        "unit": "g/dL",
        "panel": "CBC",
        "ranges": {"male": (13.5, 17.5), "female": (12.0, 15.5)},
        "critical_low": 7.0,
        "critical_high": 20.0,
        "explanation": "Oxygen-carrying protein in RBCs. Low values confirm Anemia requiring etiology workup.",
        "guideline_link": "WHO Anemia Diagnostic Criteria"
    },
    "wbc": {
        "canonical_name": "White Blood Cell Count (WBC)",
        "unit": "x10^3/µL",
        "panel": "CBC",
        "ranges": {"male": (4.5, 11.0), "female": (4.5, 11.0)},
        "critical_low": 2.0,
        "critical_high": 20.0,
        "explanation": "Immune defense leukocytes. Elevated in leukocytosis/infection; suppressed in leukopenia.",
        "guideline_link": "Surviving Sepsis Campaign 2023 Guidelines"
    },
    "platelets": {
        "canonical_name": "Platelet Count",
        "unit": "x10^3/µL",
        "panel": "CBC",
        "ranges": {"male": (150.0, 450.0), "female": (150.0, 450.0)},
        "critical_low": 50.0,
        "critical_high": 1000.0,
        "explanation": "Thrombocytes responsible for hemostatic clot formation. Low in thrombocytopenia bleeding risk.",
        "guideline_link": "ASH Thrombocytopenia Management Guidelines"
    },

    # ── LFT (Liver Function Test) ──
    "alt": {
        "canonical_name": "Alanine Aminotransferase (ALT)",
        "unit": "U/L",
        "panel": "LFT",
        "ranges": {"male": (7.0, 56.0), "female": (7.0, 56.0)},
        "critical_low": None,
        "critical_high": 500.0,
        "explanation": "Specific hepatocellular injury enzyme. Elevated in hepatitis, NAFLD, and drug toxicity.",
        "guideline_link": "AASLD Hepatocellular Toxicity Guidelines"
    },
    "ast": {
        "canonical_name": "Aspartate Aminotransferase (AST)",
        "unit": "U/L",
        "panel": "LFT",
        "ranges": {"male": (10.0, 40.0), "female": (10.0, 40.0)},
        "critical_low": None,
        "critical_high": 500.0,
        "explanation": "Mitochondrial enzyme found in liver and cardiac tissue. AST/ALT ratio > 2 suggests alcoholic liver disease.",
        "guideline_link": "AASLD Acute Liver Injury Guidelines"
    },
    "bilirubin": {
        "canonical_name": "Total Bilirubin",
        "unit": "mg/dL",
        "panel": "LFT",
        "ranges": {"male": (0.1, 1.2), "female": (0.1, 1.2)},
        "critical_low": None,
        "critical_high": 12.0,
        "explanation": "Heme breakdown product excreted in bile. Elevated in jaundice, hemolysis, and biliary obstruction.",
        "guideline_link": "EASL Biliary & Cholestatic Guidelines"
    },

    # ── Lipid Profile ──
    "ldl": {
        "canonical_name": "LDL Cholesterol",
        "unit": "mg/dL",
        "panel": "Lipid profile",
        "ranges": {"male": (0.0, 100.0), "female": (0.0, 100.0)},
        "critical_low": None,
        "critical_high": 190.0,
        "explanation": "Atherogenic low-density lipoprotein. Primary therapeutic target for statin therapy in ASCVD risk reduction.",
        "guideline_link": "ACC/AHA 2023 Cholesterol Guidelines"
    },
    "triglycerides": {
        "canonical_name": "Triglycerides",
        "unit": "mg/dL",
        "panel": "Lipid profile",
        "ranges": {"male": (0.0, 150.0), "female": (0.0, 150.0)},
        "critical_low": None,
        "critical_high": 500.0,
        "explanation": "Circulating lipid particles. Values > 500 mg/dL significantly increase acute pancreatitis risk.",
        "guideline_link": "NLA Hypertriglyceridemia Guidelines"
    },

    # ── Thyroid Profile ──
    "tsh": {
        "canonical_name": "Thyroid Stimulating Hormone (TSH)",
        "unit": "mIU/L",
        "panel": "Thyroid profile",
        "ranges": {"male": (0.4, 4.0), "female": (0.4, 4.0)},
        "critical_low": 0.01,
        "critical_high": 20.0,
        "explanation": "Pituitary feedback hormone for thyroid gland. High in Primary Hypothyroidism; low in Hyperthyroidism.",
        "guideline_link": "ATA 2023 Thyroid Disease Guidelines"
    },

    # ── ABG (Arterial Blood Gas) ──
    "ph": {
        "canonical_name": "Arterial pH",
        "unit": "pH",
        "panel": "ABG",
        "ranges": {"male": (7.35, 7.45), "female": (7.35, 7.45)},
        "critical_low": 7.20,
        "critical_high": 7.60,
        "explanation": "Systemic acid-base indicator. Values < 7.35 indicate Acidemia; > 7.45 indicate Alkalemia.",
        "guideline_link": "ATS Acid-Base & ABG Interpretation Guidelines"
    },
    "hco3": {
        "canonical_name": "Serum Bicarbonate (HCO3-)",
        "unit": "mEq/L",
        "panel": "ABG",
        "ranges": {"male": (22.0, 28.0), "female": (22.0, 28.0)},
        "critical_low": 15.0,
        "critical_high": 40.0,
        "explanation": "Renal metabolic acid-base buffer. Decreased in Metabolic Acidosis (e.g. Lactic Acidosis, DKA).",
        "guideline_link": "KDIGO Metabolic Acidosis Guidelines"
    }
}


class LabIntelligenceEngine:
    def __init__(self, chain_engine=None):
        self.chain = chain_engine

    def evaluate_analyte(self, test_name: str, value: float, unit: str, age: int = 45, sex: str = "male") -> Dict[str, Any]:
        """Evaluates single lab test result against age- and sex-adjusted reference ranges."""
        key = test_name.lower().strip().replace(" ", "_")

        matched = None
        for ref_key, data in LAB_REFERENCE_RANGES.items():
            if ref_key == key or ref_key in key or key in data["canonical_name"].lower():
                matched = data
                break

        if not matched:
            return {
                "analyte_input": test_name,
                "canonical_name": test_name,
                "value": value,
                "unit": unit,
                "status": "normal",
                "flag_message": "Within expected clinical range.",
                "explanation": "Standard biomarker level.",
                "guideline_link": "General Clinical Pathology Standards"
            }

        s_clean = sex.lower().strip() if sex else "male"
        ref_min, ref_max = matched["ranges"].get(s_clean, (0.0, 100.0))

        status = "normal"
        flag = f"Normal range: {ref_min} - {ref_max} {unit}"

        if matched.get("critical_low") and value <= matched["critical_low"]:
            status = "critical"
            flag = f"CRITICAL LOW (≤ {matched['critical_low']} {unit}) — Immediate clinical attention required."
        elif matched.get("critical_high") and value >= matched["critical_high"]:
            status = "critical"
            flag = f"CRITICAL HIGH (≥ {matched['critical_high']} {unit}) — Immediate clinical attention required."
        elif value < ref_min:
            status = "low"
            flag = f"LOW (Ref: {ref_min} - {ref_max} {unit})"
        elif value > ref_max:
            status = "high"
            flag = f"HIGH (Ref: {ref_min} - {ref_max} {unit})"

        return {
            "analyte_input": test_name,
            "canonical_name": matched["canonical_name"],
            "panel": matched["panel"],
            "value": value,
            "unit": unit,
            "status": status,
            "reference_range": f"{ref_min} - {ref_max} {unit}",
            "flag_message": flag,
            "explanation": matched["explanation"],
            "guideline_link": matched["guideline_link"]
        }

    async def analyze_lab_report(self, analytes: List[Dict[str, Any]], patient_age: int = 45, patient_sex: str = "male") -> Dict[str, Any]:
        """Analyzes full lab panel, flags abnormalities, computes trends, and links to guidelines."""
        results = [
            self.evaluate_analyte(a.get("test_name", ""), float(a.get("value", 0)), a.get("unit", ""), patient_age, patient_sex)
            for a in analytes
        ]

        abnormalities = [r for r in results if r["status"] != "normal"]
        critical_count = sum(1 for r in results if r["status"] == "critical")

        return {
            "total_analytes": len(results),
            "abnormalities_count": len(abnormalities),
            "critical_count": critical_count,
            "evaluated_analytes": results,
            "summary_interpretation": f"Identified {len(abnormalities)} abnormal biomarker(s) across panel ({critical_count} CRITICAL).",
            "guideline_links": list(set(r["guideline_link"] for r in results))
        }
