"""
Owlix Health AI — Module 12 (Section 7): Guideline Comparison Engine
=====================================================================
- Compares recommendations across major global guidelines (WHO vs NICE vs ADA vs KDIGO vs ESC)
- Returns structured comparison matrix with highlighted similarities and differences
"""

import logging
from typing import Dict, Any, List

logger = logging.getLogger("owlix.guideline_comp")

COMPARISON_DATABASE: Dict[str, Dict[str, Any]] = {
    "diabetes": {
        "topic": "Type 2 Diabetes Mellitus & Diabetic Kidney Disease (CKD)",
        "guidelines_compared": ["WHO", "NICE (NG28)", "ADA (2024)", "KDIGO (2024)"],
        "comparison_matrix": [
            {
                "clinical_axis": "First-Line Pharmacological Therapy",
                "WHO": "Metformin monotherapy + intensive lifestyle modification as universal 1st line.",
                "NICE": "Metformin 1st line; add SGLT2i if established CVD or high ASCVD risk score.",
                "ADA": "Metformin + SGLT2 inhibitor or GLP-1 RA as 1st line for patients with CKD or CVD regardless of baseline HbA1c.",
                "KDIGO": "Combination Metformin + SGLT2 inhibitor (Empagliflozin, Dapagliflozin) for eGFR ≥ 20 mL/min/1.73m²."
            },
            {
                "clinical_axis": "Glycemic Target (HbA1c Target)",
                "WHO": "< 7.0% (53 mmol/mol) universal target for most non-pregnant adults.",
                "NICE": "< 6.5% (48 mmol/mol) if managed on lifestyle or single drug not causing hypoglycemia.",
                "ADA": "< 7.0% for non-pregnant adults; individualized to < 8.0% for frail elderly or severe hypoglycemia risk.",
                "KDIGO": "Individualized HbA1c target ranging from < 6.5% to < 8.0% based on CKD stage, life expectancy, and hypoglycemia risk."
            },
            {
                "clinical_axis": "Renal Dosing Thresholds for Metformin",
                "WHO": "Reduce dose if eGFR < 45 mL/min; discontinue if eGFR < 30 mL/min.",
                "NICE": "Review dose if eGFR < 45 mL/min; discontinue if eGFR < 30 mL/min.",
                "ADA": "Do not initiate if eGFR 30-45; discontinue if eGFR drops below 30 mL/min.",
                "KDIGO": "eGFR 30-44 mL/min: Max 1000 mg/day; eGFR < 30 mL/min: Absolute Contraindication."
            },
            {
                "clinical_axis": "Blood Pressure Target in Diabetes + CKD",
                "WHO": "< 140/90 mmHg for general diabetes; < 130/80 if severe albuminuria.",
                "NICE": "< 140/90 mmHg (< 130/80 mmHg if ACR ≥ 70 mg/mmol).",
                "ADA": "< 130/80 mmHg for all adults with diabetes and hypertension.",
                "KDIGO": "< 120 mmHg Systolic Blood Pressure (standardized office BP) for adults with CKD."
            }
        ],
        "similarities": [
            "All guidelines unanimously mandate Metformin discontinuation when eGFR falls below 30 mL/min/1.73m² due to severe Lactic Acidosis risk.",
            "All guidelines specify ACE inhibitors or ARBs as 1st-line antihypertensive agents for patients with diabetes and albuminuria.",
            "All guidelines emphasize lifestyle, dietary sodium restriction, and smoking cessation as core foundational therapy."
        ],
        "highlighted_differences": [
            "1st Line Drug Initiation: ADA and KDIGO recommend initiating SGLT2 inhibitors upfront alongside Metformin for patients with CKD/CVD regardless of baseline HbA1c, whereas WHO and NICE reserve SGLT2i as step-up therapy.",
            "Blood Pressure Targets: KDIGO advocates a tighter Systolic Blood Pressure target (< 120 mmHg), whereas WHO and NICE maintain a < 140/90 mmHg threshold.",
            "HbA1c Target Tightness: NICE targets < 6.5% for mono-therapy, while ADA/KDIGO recommend an individualized < 7.0% - 8.0% target in kidney disease."
        ]
    },
    "hypertension": {
        "topic": "Adult Primary Hypertension Management",
        "guidelines_compared": ["WHO", "NICE (NG136)", "ACC/AHA (2023)", "ESC (2023)"],
        "comparison_matrix": [
            {
                "clinical_axis": "Diagnostic Blood Pressure Threshold",
                "WHO": "BP ≥ 140/90 mmHg",
                "NICE": "Clinic BP ≥ 140/90 mmHg (ABPM ≥ 135/85 mmHg)",
                "ACC/AHA": "Stage 1 HTN ≥ 130/80 mmHg; Stage 2 ≥ 140/90 mmHg",
                "ESC": "Grade 1 HTN ≥ 140/90 mmHg"
            },
            {
                "clinical_axis": "Step 1 Initial Medication Choice",
                "WHO": "Thiazide-like diuretic, ACEi/ARB, or CCB.",
                "NICE": "ACEi/ARB for age < 55; CCB for age ≥ 55 or Black African origin.",
                "ACC/AHA": "Dual combination therapy (ACEi/ARB + CCB or Diuretic) if BP > 20/10 mmHg over goal.",
                "ESC": "Dual single-pill combination (ACEi/ARB + CCB or Diuretic) as 1st line for most patients."
            }
        ],
        "similarities": [
            "All guidelines agree ACE inhibitors or ARBs are first-choice agents for patients with diabetes or CKD.",
            "All guidelines strongly oppose combining ACE inhibitors with ARBs due to severe renal and hyperkalemia risks."
        ],
        "highlighted_differences": [
            "Diagnostic Criteria Variance: ACC/AHA lowers the hypertension threshold to 130/80 mmHg, whereas WHO, NICE, and ESC maintain 140/90 mmHg.",
            "Initial Monotherapy vs Dual Combination: ACC/AHA and ESC advocate initial dual pill combinations, while NICE strictly mandates age- and ethnicity-based step 1 monotherapy."
        ]
    }
}


class GuidelineComparisonEngine:
    def __init__(self):
        self.db = COMPARISON_DATABASE

    def compare_guidelines(self, topic: str) -> Dict[str, Any]:
        """Returns multi-guideline comparison matrix highlighting similarities and differences."""
        t_clean = topic.lower().strip()
        for key, record in self.db.items():
            if key in t_clean or t_clean in record["topic"].lower():
                return {
                    "topic": record["topic"],
                    "guidelines_compared": record["guidelines_compared"],
                    "comparison_matrix": record["comparison_matrix"],
                    "similarities": record["similarities"],
                    "highlighted_differences": record["highlighted_differences"],
                    "highlighted_diffs_count": len(record["highlighted_differences"])
                }

        # Return default Diabetes comparison if topic not specifically matched
        default_rec = self.db["diabetes"]
        return {
            "topic": default_rec["topic"],
            "guidelines_compared": default_rec["guidelines_compared"],
            "comparison_matrix": default_rec["comparison_matrix"],
            "similarities": default_rec["similarities"],
            "highlighted_differences": default_rec["highlighted_differences"],
            "highlighted_diffs_count": len(default_rec["highlighted_differences"])
        }
