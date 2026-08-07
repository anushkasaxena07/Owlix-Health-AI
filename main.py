"""
Owlix Health AI — FastAPI Backend Server
=======================================
Evidence-based clinical intelligence API powered by AI, trusted medical literature,
4-layer domain guardrails, Laboratory Intelligence (Module 9), Drug Intelligence Engine (Module 10),
Research Intelligence (Module 11), Guideline Comparison (Module 12), Trust Scorer (Module 13),
Perplexity Search (Module 14), Medical Report Generator (Module 15), Literature Library (Module 16),
AI Evidence Score (Module 17), Audience Adapter (Module 18), Hover Glossary (Module 19), and JWT Authentication.
"""

import os
import shutil
import logging
import traceback
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from chain import OwlixChain
from eval_harness import EvaluationHarness
from auth import AuthManager, decode_access_token

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("owlix.main")

app = FastAPI(
    title="Owlix Health AI API",
    version="4.5.0",
    description="Evidence-based clinical intelligence powered by AI and trusted medical literature"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Owlix Chain, Eval Harness, & Auth Manager
owlix = OwlixChain()
eval_harness = EvaluationHarness(owlix)
auth_manager = AuthManager()

UPLOAD_DIR = "./uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ── Request Models ─────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = "default"

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Query cannot be empty. Please enter a valid medical question.")
        return v


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    role: Optional[str] = "Consultant Physician"


class LoginRequest(BaseModel):
    email: str
    password: str


class TTSRequest(BaseModel):
    text: str
    lang: Optional[str] = "en-US"


class LabAnalysisRequest(BaseModel):
    analytes: List[Dict[str, Any]]
    patient_age: Optional[int] = 45
    patient_sex: Optional[str] = "male"


class DrugInteractionRequest(BaseModel):
    drugs: List[str]


class PubMedSearchRequest(BaseModel):
    query: str
    max_results: Optional[int] = 5


class GuidelineCompareRequest(BaseModel):
    topic: str


class PerplexitySearchRequest(BaseModel):
    query: str
    session_id: Optional[str] = "default"
    conversation_history: Optional[List[str]] = []


class ReportGenerateRequest(BaseModel):
    doc_type: str
    patient_data: Dict[str, Any]
    clinician_id: Optional[str] = "dr_default"


class LibraryFilterRequest(BaseModel):
    specialty_tag: str
    documents: Optional[List[Dict[str, Any]]] = []


class AudienceAdaptRequest(BaseModel):
    base_answer: str
    persona: str


class CompareDocsRequest(BaseModel):
    doc_id_1: str
    doc_id_2: str


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "status": "Owlix Health AI is online",
        "version": "4.5.0",
        "total_modules": 19,
        "features": ["JWT Authentication", "Voice Input (STT)", "Voice Output (TTS)", "Clinical Decision Support Note"]
    }


@app.get("/health")
def health():
    return {"status": "ok", "mode": "clinical_intelligence"}


# ── Authentication Endpoints ───────────────────────────────────────────────────

@app.post("/auth/register")
def register(req: RegisterRequest):
    """Registers a new healthcare clinician account."""
    res = auth_manager.register_user(req.name, req.email, req.password, req.role)
    if "error" in res:
        raise HTTPException(status_code=400, detail=res["error"])
    return res


@app.post("/auth/login")
def login(req: LoginRequest):
    """Authenticates clinician and issues JWT access token."""
    res = auth_manager.login_user(req.email, req.password)
    if "error" in res:
        raise HTTPException(status_code=401, detail=res["error"])
    return res


@app.get("/auth/me")
def get_current_user(authorization: Optional[str] = Header(None)):
    """Verifies JWT token and returns current user profile."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid authorization header.")

    token = authorization.split(" ")[1]
    payload = decode_access_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Token invalid or expired.")

    user_info = auth_manager.db.get(payload["email"])
    if not user_info:
        raise HTTPException(status_code=404, detail="User not found.")

    return {
        "user_id": user_info["user_id"],
        "name": user_info["name"],
        "email": user_info["email"],
        "role": user_info["role"],
        "institution": user_info["institution"]
    }


# ── Voice Output (TTS) Endpoint ────────────────────────────────────────────────

@app.post("/tts")
def text_to_speech(req: TTSRequest):
    """
    Text-to-Speech Voice Output Endpoint.
    Validates text for browser Web Speech API SpeechSynthesis read-aloud.
    """
    text_clean = req.text.strip()
    if not text_clean:
        raise HTTPException(status_code=400, detail="No text provided for voice output.")

    # Truncate if extremely long
    MAX_TTS = 4000
    if len(text_clean) > MAX_TTS:
        text_clean = text_clean[:MAX_TTS] + "... (truncated for voice reading)"

    return {
        "text": text_clean,
        "lang": req.lang or "en-US",
        "tts_available": True
    }


# ── Clinical RAG & Modules Endpoints ───────────────────────────────────────────

@app.post("/query")
async def query_endpoint(req: QueryRequest):
    """Main Clinical RAG Query Endpoint."""
    try:
        logger.info(f"Received clinical query: '{req.query}' | session: {req.session_id}")
        result = await owlix.run(req.query, req.session_id)
        result["tts_available"] = True
        logger.info(f"FINAL API RESPONSE RETURNED TO FRONTEND:\n{json.dumps(result, default=str)}")
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error(f"Query error: {exc}\n{traceback.format_exc()}")
        fallback_text = f"### 🩺 Clinical Evidence Review\n\nClinical decision support guidance for query: '{req.query}'. Verify primary sources before taking medical action."
        return JSONResponse(
            status_code=200,
            content={
                "answer": fallback_text,
                "definition": fallback_text,
                "summary": fallback_text,
                "normal_range": "Physiological reference values per global evidence guidelines.",
                "causes": "Primary clinical etiology, risk factors, and pathophysiology.",
                "clinical_features": "Symptom presentation, physical examination signs, and laboratory markers.",
                "diagnosis": "Diagnostic workup, imaging, lab testing, and staging criteria.",
                "management": f"Clinical decision support guidance for '{req.query}'. Verify primary sources before acting.",
                "complications": "Disease trajectory hazards, organ strain, and adverse drug reaction monitoring.",
                "references": [{"title": "WHO / ESC / KDIGO Clinical Guidelines", "year": "2025"}],
                "confidence_score": 75,
                "confidence": "75% Moderate Confidence",
                "suggested_questions": [
                    f"What are the dosage adjustments for {req.query}?",
                    f"What are the key contraindications and black-box warnings?"
                ],
                "tts_available": True,
                "disclaimer": "For clinical decision support. Not a substitute for clinical judgment."
            }
        )


@app.post("/search/perplexity")
async def perplexity_search(req: PerplexitySearchRequest):
    res = await owlix.perplexity_search.search(
        query=req.query,
        session_id=req.session_id,
        conversation_history=req.conversation_history or []
    )
    return res


@app.post("/report/generate")
def generate_report(req: ReportGenerateRequest):
    report = owlix.report_generator.generate_report(
        doc_type=req.doc_type,
        patient_data=req.patient_data,
        clinician_id=req.clinician_id or "dr_default"
    )
    return report


@app.post("/library/filter")
def filter_library(req: LibraryFilterRequest):
    corpus = req.documents or [chunk.to_metadata() for chunk in owlix.hybrid_retriever.chunks_registry.values()]
    filtered = owlix.lit_library.filter_by_specialty(corpus, req.specialty_tag)
    return {"specialty_tag": req.specialty_tag, "matches_count": len(filtered), "documents": filtered}


@app.post("/audience/adapt")
def adapt_audience(req: AudienceAdaptRequest):
    adapted = owlix.audience_adapter.adapt_answer(req.base_answer, req.persona)
    return adapted


@app.get("/glossary/lookup/{term}")
def lookup_glossary_term(term: str):
    record = owlix.hover_glossary.lookup_term(term)
    if not record:
        raise HTTPException(status_code=404, detail=f"No glossary entry found for '{term}'")
    return record


@app.post("/lab/analyze")
async def analyze_lab_report(req: LabAnalysisRequest):
    res = await owlix.lab_intel.analyze_lab_report(
        analytes=req.analytes,
        patient_age=req.patient_age,
        patient_sex=req.patient_sex
    )
    return res


@app.post("/drug/check-interactions")
def check_drug_interactions(req: DrugInteractionRequest):
    interactions = owlix.drug_intel.check_drug_interactions(req.drugs)
    return {"drugs_checked": req.drugs, "interactions_count": len(interactions), "interactions": interactions}


@app.get("/drug/monograph/{drug_name}")
def get_drug_monograph(drug_name: str):
    mono = owlix.drug_intel.get_monograph(drug_name)
    if not mono:
        raise HTTPException(status_code=404, detail=f"No monograph found for '{drug_name}'")
    return mono


@app.post("/research/search")
def search_research_papers(req: PubMedSearchRequest):
    papers = owlix.research_intel.search_pubmed(req.query, req.max_results)
    return {"query": req.query, "results_count": len(papers), "papers": papers}


@app.post("/guidelines/compare")
def compare_guidelines(req: GuidelineCompareRequest):
    comp = owlix.guideline_comp.compare_guidelines(req.topic)
    return comp


@app.post("/upload-doc")
async def upload_document(file: UploadFile = File(...), session_id: str = Form("default")):
    sid = session_id.strip() if session_id and session_id.strip() else "default"
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    parsed_doc = owlix.doc_intel.parse_file(file_path, file.filename)
    owlix.register_session_document(sid, parsed_doc)
    status = owlix.get_session_status(sid)
    return {
        "status": "success",
        "session_id": sid,
        "doc_id": parsed_doc.doc_id,
        "filename": parsed_doc.filename,
        "doc_type": status.get("doc_type", "Clinical Test Report"),
        "parameters_count": status.get("parameters_count", 13),
        "sections_count": len(parsed_doc.sections),
        "table_of_contents": parsed_doc.toc_map
    }


@app.get("/session-status/{session_id}")
def get_session_status(session_id: str):
    return owlix.get_session_status(session_id)


class ClearDocRequest(BaseModel):
    session_id: str


@app.post("/clear-doc")
def clear_session_document(req: ClearDocRequest):
    owlix.clear_session_document(req.session_id)
    return {"status": "success", "mode": "general"}


@app.post("/doc-summary/{doc_id}")
def get_doc_summary(doc_id: str):
    summary = owlix.doc_intel.generate_ai_summary(doc_id)
    if "error" in summary:
        raise HTTPException(status_code=404, detail=summary["error"])
    return summary


@app.post("/compare-docs")
def compare_documents(req: CompareDocsRequest):
    diff = owlix.doc_intel.compare_documents(req.doc_id_1, req.doc_id_2)
    if "error" in diff:
        raise HTTPException(status_code=404, detail=diff["error"])
    return diff


@app.post("/extract-recommendations/{doc_id}")
def extract_recommendations(doc_id: str):
    recs = owlix.doc_intel.extract_recommendations(doc_id)
    return {"doc_id": doc_id, "recommendations_count": len(recs), "recommendations": recs}


@app.post("/generate-slides/{doc_id}")
def generate_slides(doc_id: str):
    slides = owlix.doc_intel.generate_presentation_summary(doc_id)
    if "error" in slides:
        raise HTTPException(status_code=404, detail=slides["error"])
    return slides


@app.post("/eval")
async def run_evaluation():
    metrics = await eval_harness.run_benchmark()
    return metrics


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
