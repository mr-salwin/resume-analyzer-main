"""
Resume Analyzer API — FastAPI Backend
======================================
Endpoints:
  POST /api/v1/analyze          Full resume analysis
  POST /api/v1/predict-role     Predict candidate role
  POST /api/v1/extract-skills   Extract skills only
  POST /api/v1/extract-text     Raw text extraction
  GET  /api/v1/health           Health check
  GET  /api/v1/roles            Supported roles
  GET  /docs                    Swagger UI
"""

import io
import os
import pickle
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))
from utils.nlp_utils import (
    compute_keyword_score,
    extract_education,
    extract_email,
    extract_github,
    extract_linkedin,
    extract_name,
    extract_phone,
    extract_skills,
    extract_summary,
    extract_text_from_bytes,
    extract_years_of_experience,
    preprocess_text,
)

# ─────────────────────────────────────────────────────────────────────────────
# App Setup
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Resume Analyzer API",
    description=(
        "AI-powered resume analysis system. Upload DOCX resumes to extract "
        "candidate information, technical skills, and predict job role using "
        "a trained Machine Learning model."
    ),
    version="1.0.0",
    contact={"name": "Resume Analyzer", "email": "api@resumeanalyzer.dev"},
    license_info={"name": "MIT"},
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Load ML Model
# ─────────────────────────────────────────────────────────────────────────────

MODEL_PATH = Path(__file__).parent / "models" / "resume_classifier.pkl"
_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run train_model.py first.")
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
    return _model


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Schemas
# ─────────────────────────────────────────────────────────────────────────────

class ContactInfo(BaseModel):
    name: Optional[str] = Field(None, description="Candidate full name")
    email: Optional[str] = Field(None, description="Email address")
    phone: Optional[str] = Field(None, description="Phone number")
    linkedin: Optional[str] = Field(None, description="LinkedIn profile URL")
    github: Optional[str] = Field(None, description="GitHub profile URL")


class ExperienceInfo(BaseModel):
    mentioned_years: Optional[float] = Field(None, description="Years explicitly mentioned in resume")
    calculated_years: Optional[float] = Field(None, description="Years calculated from date ranges")
    estimated_years: Optional[float] = Field(None, description="Best estimate of total experience")


class RolePrediction(BaseModel):
    predicted_role: str = Field(..., description="Predicted job role/category")
    confidence: float = Field(..., description="Prediction confidence score (0-1)")
    top_predictions: list[dict] = Field(..., description="Top 5 role predictions with scores")


class ResumeAnalysisResponse(BaseModel):
    request_id: str = Field(..., description="Unique request identifier")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    filename: str = Field(..., description="Uploaded filename")
    word_count: int = Field(..., description="Total word count in resume")
    contact: ContactInfo
    professional_summary: Optional[str] = Field(None, description="Extracted professional summary")
    skills: list[str] = Field(..., description="Identified technical skills")
    experience: ExperienceInfo
    education: list[dict] = Field(..., description="Educational qualifications")
    role_prediction: RolePrediction
    raw_text_preview: str = Field(..., description="First 500 chars of extracted text")


class SkillExtractionResponse(BaseModel):
    request_id: str
    filename: str
    skills: list[str]
    skill_count: int
    processing_time_ms: float


class RolePredictionResponse(BaseModel):
    request_id: str
    filename: str
    predicted_role: str
    confidence: float
    top_predictions: list[dict]
    processing_time_ms: float


class TextExtractionResponse(BaseModel):
    request_id: str
    filename: str
    text: str
    word_count: int
    char_count: int
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    api_version: str


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

SUPPORTED_ROLES = [
    "Cloud Computing", "Cybersecurity", "Data Science",
    "Finance & Accounting", "Healthcare", "Human Resources",
    "Marketing", "Project Management", "Software Engineering",
    "Web Development",
]


def validate_docx(file: UploadFile):
    if not file.filename.endswith((".docx", ".doc")):
        raise HTTPException(
            status_code=400,
            detail=f"Only .docx files are supported. Got: {file.filename}",
        )


async def read_file_bytes(file: UploadFile) -> bytes:
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > 10 * 1024 * 1024:  # 10 MB limit
        raise HTTPException(status_code=413, detail="File too large. Max size is 10 MB.")
    return content


def predict_role(text: str) -> RolePrediction:
    model = get_model()
    processed = preprocess_text(text)
    
    proba = model.predict_proba([processed])[0]
    classes = model.classes_
    
    top_indices = proba.argsort()[::-1][:5]
    top_predictions = [
        {"role": classes[i], "confidence": round(float(proba[i]), 4)}
        for i in top_indices
    ]
    
    return RolePrediction(
        predicted_role=classes[top_indices[0]],
        confidence=round(float(proba[top_indices[0]]), 4),
        top_predictions=top_predictions,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check API health and model availability."""
    model_loaded = False
    try:
        get_model()
        model_loaded = True
    except Exception:
        pass
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_path=str(MODEL_PATH),
        api_version="1.0.0",
    )


@app.get("/api/v1/roles", tags=["System"])
async def get_supported_roles():
    """Return the list of job roles the model can predict."""
    return {"roles": SUPPORTED_ROLES, "count": len(SUPPORTED_ROLES)}


@app.post(
    "/api/v1/analyze",
    response_model=ResumeAnalysisResponse,
    tags=["Resume Analysis"],
    summary="Full Resume Analysis",
    description=(
        "Upload a DOCX resume and receive a comprehensive analysis including "
        "contact info, skills, experience, education, and ML-predicted role."
    ),
)
async def analyze_resume(file: UploadFile = File(..., description="DOCX resume file")):
    validate_docx(file)
    start = time.time()
    
    content = await read_file_bytes(file)
    
    try:
        text = extract_text_from_bytes(content)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to parse DOCX: {str(e)}")
    
    if not text.strip():
        raise HTTPException(status_code=422, detail="Could not extract any text from the file.")
    
    # Run all extractors
    contact = ContactInfo(
        name=extract_name(text),
        email=extract_email(text),
        phone=extract_phone(text),
        linkedin=extract_linkedin(text),
        github=extract_github(text),
    )
    skills = extract_skills(text)
    exp_raw = extract_years_of_experience(text)
    experience = ExperienceInfo(
        mentioned_years=exp_raw["mentioned"],
        calculated_years=exp_raw["calculated"],
        estimated_years=exp_raw["estimate"],
    )
    education = extract_education(text)
    summary = extract_summary(text)
    role_pred = predict_role(text)
    
    elapsed = round((time.time() - start) * 1000, 2)
    
    return ResumeAnalysisResponse(
        request_id=str(uuid.uuid4()),
        processing_time_ms=elapsed,
        filename=file.filename,
        word_count=len(text.split()),
        contact=contact,
        professional_summary=summary,
        skills=skills,
        experience=experience,
        education=education,
        role_prediction=role_pred,
        raw_text_preview=text[:500],
    )


@app.post(
    "/api/v1/predict-role",
    response_model=RolePredictionResponse,
    tags=["ML Prediction"],
    summary="Predict Candidate Role",
    description="Use the trained ML model to predict the best-fit job role for an uploaded resume.",
)
async def predict_candidate_role(file: UploadFile = File(...)):
    validate_docx(file)
    start = time.time()
    content = await read_file_bytes(file)
    
    try:
        text = extract_text_from_bytes(content)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to parse DOCX: {str(e)}")
    
    role_pred = predict_role(text)
    elapsed = round((time.time() - start) * 1000, 2)
    
    return RolePredictionResponse(
        request_id=str(uuid.uuid4()),
        filename=file.filename,
        predicted_role=role_pred.predicted_role,
        confidence=role_pred.confidence,
        top_predictions=role_pred.top_predictions,
        processing_time_ms=elapsed,
    )


@app.post(
    "/api/v1/extract-skills",
    response_model=SkillExtractionResponse,
    tags=["Extraction"],
    summary="Extract Technical Skills",
    description="Extract all recognized technical skills and technologies from a resume.",
)
async def extract_resume_skills(file: UploadFile = File(...)):
    validate_docx(file)
    start = time.time()
    content = await read_file_bytes(file)
    
    try:
        text = extract_text_from_bytes(content)
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))
    
    skills = extract_skills(text)
    elapsed = round((time.time() - start) * 1000, 2)
    
    return SkillExtractionResponse(
        request_id=str(uuid.uuid4()),
        filename=file.filename,
        skills=skills,
        skill_count=len(skills),
        processing_time_ms=elapsed,
    )


@app.post(
    "/api/v1/extract-text",
    response_model=TextExtractionResponse,
    tags=["Extraction"],
    summary="Extract Raw Text",
    description="Extract and return the raw text content from a DOCX resume.",
)
async def extract_resume_text(file: UploadFile = File(...)):
    validate_docx(file)
    start = time.time()
    content = await read_file_bytes(file)
    
    try:
        text = extract_text_from_bytes(content)
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))
    
    elapsed = round((time.time() - start) * 1000, 2)
    
    return TextExtractionResponse(
        request_id=str(uuid.uuid4()),
        filename=file.filename,
        text=text,
        word_count=len(text.split()),
        char_count=len(text),
        processing_time_ms=elapsed,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Serve Frontend
# ─────────────────────────────────────────────────────────────────────────────

frontend_path = Path(__file__).parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        return FileResponse(str(frontend_path / "index.html"))


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
