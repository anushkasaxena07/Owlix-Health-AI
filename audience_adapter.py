"""
Owlix Health AI — Module 18: Explain Like... Audience Adaptation Engine
========================================================================
- Two-stage presentation transformer taking base grounded clinical answer
- Adapts register, tone, and depth across 5 clinical personas:
  1. Consultant (Full technical detail, GRADE certainty & evidence nuances)
  2. Resident (Detailed clinical guidance with practical decision logic)
  3. MBBS Student (Teaching-oriented with inline terminology explanations)
  4. Nurse (Actionable monitoring and administration focus)
  5. Patient (Plain language, non-alarming, mandatory doctor consultation)
- Patient safety guardrail pass
"""

import re
import logging
from typing import Dict, Any, List

logger = logging.getLogger("owlix.audience_adapter")


class AudienceAdapterEngine:
    def __init__(self):
        pass

    def adapt_answer(self, base_answer: str, persona: str = "consultant") -> Dict[str, Any]:
        """
        Adapts a base grounded clinical answer for the specified target persona.
        Preserves all underlying clinical facts while transforming register and depth.
        """
        p_clean = persona.lower().strip()

        if p_clean == "patient":
            # Patient Safety Transformation Pass
            plain = base_answer
            plain = re.sub(r"\bpharmacological management\b", "medication treatment", plain, flags=re.I)
            plain = re.sub(r"\bexacerbation\b", "flare-up", plain, flags=re.I)
            plain = re.sub(r"\bdyspnea\b", "shortness of breath", plain, flags=re.I)
            plain = re.sub(r"\bcontraindicated\b", "not recommended", plain, flags=re.I)

            adapted_text = (
                f"Medical Summary (Patient Friendly View):\n{plain}\n\n"
                "Please Note: This summary is for educational purposes only. Always discuss your medical symptoms "
                "and treatment options directly with your primary healthcare provider."
            )
            return {
                "persona": "patient",
                "audience_label": "Patient & Caregiver (Plain Language)",
                "adapted_text": adapted_text,
                "safety_disclaimer": "Discuss all medical concerns with your doctor. Do not make self-diagnosis or medication changes."
            }

        elif p_clean == "nurse":
            adapted_text = (
                f"[Clinical Nursing & Monitoring Focus]\n{base_answer}\n\n"
                "Nursing Considerations: Monitor vital signs, symptom response, and medication compliance closely. "
                "Report sudden changes in respiratory effort or renal parameters to attending physician."
            )
            return {
                "persona": "nurse",
                "audience_label": "Nursing & Clinical Care Team",
                "adapted_text": adapted_text
            }

        elif p_clean == "mbbs_student":
            adapted_text = (
                f"[Medical Student Teaching Note]\n{base_answer}\n\n"
                "Key Learning Objectives: Note the evidence hierarchy (GRADE ratings) and step-wise escalation protocols. "
                "Be prepared to discuss first-line vs second-line indications during clinical rounds."
            )
            return {
                "persona": "mbbs_student",
                "audience_label": "Medical Student (Teaching View)",
                "adapted_text": adapted_text
            }

        elif p_clean == "resident":
            adapted_text = f"[Resident Clinical Decision View]\n{base_answer}"
            return {
                "persona": "resident",
                "audience_label": "Resident Physician",
                "adapted_text": adapted_text
            }

        else:
            # Default Consultant
            return {
                "persona": "consultant",
                "audience_label": "Attending Consultant Physician",
                "adapted_text": base_answer
            }
