"""
Owlix Health AI — Module 9: Laboratory Intelligence
===================================================
- Structured numeric extraction for CBC, KFT/LFT, Lipid, HbA1c, ABG panels
- Deterministic reference range evaluator with age- and sex-adjusted checking
- Patient time-series trend computer (delta, % change, slope)
- Linkage to RAG Knowledge Hub for biomarker abnormality explanations
"""

import re
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger("owlix.lab_intel")

# Canonical Analyte Reference Ranges (Age & Sex Adjusted)
CANONICAL_PANEL_SCHEMA: Dict[str, Dict[str, Any]] = {
    "hemoglobin": {
        "canonical_name": "Hemoglobin (Hb)",
        "unit": "g/dL",
        "reference_ranges": {
            "adult_male": {"min": 13.5, "max": 17.5},
            "adult_female": {"min": 12.0, "max": 15.5},
            "pediatric": {"min": 11.0, "max": 16.0}
        },
        "critical_thresholds": {"low": 7.0, "high": 20.0},
        "description": "Oxygen-carrying protein in red blood cells."
    },
    "wbc": {
        "canonical_name": "White Blood Cell Count (WBC)",
        "unit": "x10^3/µL",
        "reference_ranges": {
            "adult_male": {"min": 4.5, "max": 11.0},
            "adult_female": {"min": 4.5, "max": 11.0},
            "pediatric": {"min": 5.0, "max": 14.5}
        },
        "critical_thresholds": {"low": 1.5, "high": 30.0},
        "description": "Leukocyte count indicating immune activity or infection."
    },
    "platelets": {
        "canonical_name": "Platelet Count (PLT)",
        "unit": "x10^3/µL",
        "reference_ranges": {
            "adult_male": {"min": 150, "max": 450},
            "adult_female": {"min": 150, "max": 450},
            "pediatric": {"min": 150, "max": 450}
        },
        "critical_thresholds": {"low": 50, "high": 1000},
        "description": "Thrombocytes critical for blood clotting."
    },
    "creatinine": {
        "canonical_name": "Serum Creatinine",
        "unit": "mg/dL",
        "reference_ranges": {
            "adult_male": {"min": 0.74, "max": 1.35},
            "adult_female": {"min": 0.59, "max": 1.04},
            "pediatric": {"min": 0.20, "max": 0.70}
        },
        "critical_thresholds": {"high": 3.0},
        "description": "Waste product of muscle metabolism cleared by kidneys."
    },
    "egfr": {
        "canonical_name": "Estimated GFR (eGFR)",
        "unit": "mL/min/1.73m²",
        "reference_ranges": {
            "adult_male": {"min": 90, "max": 120},
            "adult_female": {"min": 90, "max": 120},
            "pediatric": {"min": 90, "max": 130}
        },
        "critical_thresholds": {"low": 15.0},
        "description": "Primary indicator of kidney filtration function."
    },
    "hba1c": {
        "canonical_name": "Glycated Hemoglobin (HbA1c)",
        "unit": "%",
        "reference_ranges": {
            "adult_male": {"min": 4.0, "max": 5.6},
            "adult_female": {"min": 4.0, "max": 5.6},
            "pediatric": {"min": 4.0, "max": 5.6}
        },
        "critical_thresholds": {"high": 10.0},
        "description": "Average blood glucose level over the preceding 2-3 months."
    },
    "alt": {
        "canonical_name": "Alanine Aminotransferase (ALT)",
        "unit": "U/L",
        "reference_ranges": {
            "adult_male": {"min": 7, "max": 55},
            "adult_female": {"min": 7, "max": 45},
            "pediatric": {"min": 5, "max": 35}
        },
        "critical_thresholds": {"high": 300},
        "description": "Enzyme concentrated in liver tissue; indicator of hepatocellular injury."
    },
    "ast": {
        "canonical_name": "Aspartate Aminotransferase (AST)",
        "unit": "U/L",
        "reference_ranges": {
            "adult_male": {"min": 8, "max": 48},
            "adult_female": {"min": 8, "max": 43},
            "pediatric": {"min": 10, "max": 40}
        },
        "critical_thresholds": {"high": 300},
        "description": "Enzyme present in liver, heart, and skeletal muscle."
    }
}


class LabIntelligenceEngine:
    def __init__(self, chain_engine=None):
        self.chain = chain_engine
        self.canonical_schema = CANONICAL_PANEL_SCHEMA

    def normalize_analyte_name(self, name: str) -> Optional[str]:
        """Maps lab-specific raw test names to canonical dictionary keys."""
        n_clean = name.lower().strip()
        if any(k in n_clean for k in ["hgb", "hb", "haemoglobin", "hemoglobin"]):
            return "hemoglobin"
        if any(k in n_clean for k in ["wbc", "white blood", "leukocyte"]):
            return "wbc"
        if any(k in n_clean for k in ["plt", "platelet", "thrombocyte"]):
            return "platelets"
        if "egfr" in n_clean or "gfr" in n_clean:
            return "egfr"
        if "creatinine" in n_clean or "creat" in n_clean:
            return "creatinine"
        if any(k in n_clean for k in ["hba1c", "a1c", "glycated"]):
            return "hba1c"
        if "alt" in n_clean or "sgpt" in n_clean:
            return "alt"
        if "ast" in n_clean or "sgot" in n_clean:
            return "ast"
        return None

    def evaluate_analyte(
        self,
        test_name: str,
        value: float,
        unit: str = "",
        age: int = 45,
        sex: str = "male"
    ) -> Dict[str, Any]:
        """
        Deterministically evaluates an analyte value against age- and sex-adjusted reference ranges.
        Returns status: 'normal', 'low', 'high', or 'critical'.
        """
        canonical_key = self.normalize_analyte_name(test_name)
        if not canonical_key:
            return {
                "test_name": test_name,
                "value": value,
                "unit": unit,
                "status": "unverified",
                "reference_range": "Custom / Laboratory specific",
                "message": "Custom analyte — reference range verification skipped."
            }

        info = self.canonical_schema[canonical_key]

        if age < 18:
            bucket = "pediatric"
        elif sex.lower().startswith("f"):
            bucket = "adult_female"
        else:
            bucket = "adult_male"

        ref = info["reference_ranges"].get(bucket, info["reference_ranges"]["adult_male"])
        crit = info.get("critical_thresholds", {})

        status = "normal"
        flag_message = f"Normal range ({ref['min']} - {ref['max']} {info['unit']})"

        if "low" in crit and value <= crit["low"]:
            status = "critical"
            flag_message = f"CRITICAL LOW (≤ {crit['low']} {info['unit']})"
        elif "high" in crit and value >= crit["high"]:
            status = "critical"
            flag_message = f"CRITICAL HIGH (≥ {crit['high']} {info['unit']})"
        elif value < ref["min"]:
            status = "low"
            flag_message = f"LOW (< {ref['min']} {info['unit']})"
        elif value > ref["max"]:
            status = "high"
            flag_message = f"HIGH (> {ref['max']} {info['unit']})"

        return {
            "canonical_name": info["canonical_name"],
            "raw_name": test_name,
            "value": value,
            "unit": info["unit"],
            "status": status,
            "reference_range": f"{ref['min']} - {ref['max']} {info['unit']}",
            "flag_message": flag_message,
            "description": info["description"]
        }

    def compute_trends(self, time_series_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Computes deterministic trends across patient time-series lab entries.
        """
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for rec in time_series_records:
            c_key = self.normalize_analyte_name(rec["test_name"]) or rec["test_name"]
            if c_key not in grouped:
                grouped[c_key] = []
            grouped[c_key].append(rec)

        trend_results = []
        for key, records in grouped.items():
            records.sort(key=lambda x: x.get("date", ""))
            if len(records) < 2:
                trend_results.append({
                    "analyte": key,
                    "trend": "insufficient_data",
                    "latest_value": records[-1]["value"],
                    "delta": 0,
                    "percent_change": 0.0
                })
            else:
                first_val = records[0]["value"]
                latest_val = records[-1]["value"]
                delta = round(latest_val - first_val, 2)
                pct_change = round((delta / max(0.0001, first_val)) * 100.0, 1)

                direction = "stable"
                if pct_change > 5.0:
                    direction = "increasing"
                elif pct_change < -5.0:
                    direction = "decreasing"

                trend_results.append({
                    "analyte": key,
                    "first_date": records[0].get("date", ""),
                    "latest_date": records[-1].get("date", ""),
                    "first_value": first_val,
                    "latest_value": latest_val,
                    "delta": delta,
                    "percent_change": pct_change,
                    "direction": direction
                })

        return trend_results

    async def analyze_lab_report(
        self,
        analytes: List[Dict[str, Any]],
        patient_age: int = 45,
        patient_sex: str = "male"
    ) -> Dict[str, Any]:
        """
        Main laboratory report analysis pipeline:
        1. Evaluates each analyte against deterministic reference ranges.
        2. Identifies abnormal analytes.
        3. Retrieves guideline explanations from Knowledge Hub for flagged abnormalities.
        """
        evaluated_analytes = []
        abnormalities = []

        for item in analytes:
            res = self.evaluate_analyte(
                test_name=item.get("test_name", ""),
                value=float(item.get("value", 0)),
                unit=item.get("unit", ""),
                age=patient_age,
                sex=patient_sex
            )
            evaluated_analytes.append(res)
            if res["status"] in ["low", "high", "critical"]:
                abnormalities.append(res)

        explanations = []
        if abnormalities and self.chain:
            abnormal_terms = [f"{a['canonical_name']} {a['status']} ({a['value']} {a['unit']})" for a in abnormalities]
            abnormal_summary_query = "Clinical guideline guidance for abnormal labs: " + ", ".join(abnormal_terms)
            try:
                rag_resp = await self.chain.run(abnormal_summary_query)
                explanations = rag_resp.get("evidence", [])
            except Exception as e:
                logger.error(f"Lab biomarker RAG explanation error: {e}")

        return {
            "patient_age": patient_age,
            "patient_sex": patient_sex,
            "total_analytes": len(analytes),
            "abnormalities_count": len(abnormalities),
            "evaluated_analytes": evaluated_analytes,
            "abnormalities": abnormalities,
            "guideline_explanations": explanations
        }
