"""
main.py

RESPONSIBILITY:
  HTTP layer only. Receives requests, delegates to modules, returns responses.
  This file knows nothing about HOW things work — it only knows WHAT to call.

  Six endpoints:
    GET  /health       → server status check
    GET  /documents    → list all uploaded documents
    POST /upload       → process a PDF or TXT file
    POST /ask          → RAG question answering
    GET  /analytics    → crime statistics dashboard data
    POST /predict      → Random Forest case outcome prediction
    GET  /model-info   → ML model metadata

HOW TO RUN:
  cd backend
  pip install -r requirements.txt
  copy .env.example .env          # then fill in GEMINI_API_KEY
  uvicorn main:app --reload

OPEN INTERACTIVE DOCS:
  http://localhost:8000/docs

SINGLE RESPONSIBILITY PRINCIPLE:
  main.py delegates everything:
    document processing → document_processor.py
    RAG pipeline        → rag.py
    analytics           → analytics.py
    ML prediction       → predictor.py
    database            → database.py
    validation          → utils.py
  main.py orchestrates; modules implement.
"""

import os
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Load .env before any os.getenv() calls in imported modules
load_dotenv()

from analytics         import get_analytics
from database          import get_all_documents, get_document, init_db, insert_document
from document_processor import process_document
from predictor         import get_model_info, load_model, predict_outcome
from rag               import ask_question
from utils             import format_file_size, sanitize_filename, validate_file_size, validate_file_type

UPLOAD_DIR:   str = os.getenv("UPLOAD_DIR",   "uploads")
FRONTEND_URL: str = os.getenv("FRONTEND_URL", "http://localhost:5173")


# ── Startup / Shutdown ─────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs setup code before the server accepts requests.
    Using lifespan is the modern FastAPI pattern (replaces @app.on_event).

    STARTUP SEQUENCE:
      1. Create uploads/ and chroma_db/ directories (safe to call if exists)
      2. Initialize SQLite database (creates table if not exists)
      3. Load or train the ML model (fast — <2 sec on first run)
    """
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(os.getenv("CHROMA_DIR", "chroma_db"), exist_ok=True)
    init_db()
    load_model()
    yield
    # Shutdown: nothing to clean up for this project


# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="LegalMind AI",
    description=(
        "Legal document analysis powered by RAG (Gemini + ChromaDB), "
        "crime analytics (Pandas + NumPy), and ML prediction (Random Forest)."
    ),
    version="1.0.0",
    docs_url="/docs",
    lifespan=lifespan,
)

# ── CORS ───────────────────────────────────────────────────────────────────────
# Allows the React dev server (Vite: 5173, CRA: 3000) to call the API.
# Without CORS headers, the browser blocks all cross-origin requests.
# The browser enforces CORS — curl and Postman bypass it entirely.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ──────────────────────────────────────────────────

class AskRequest(BaseModel):
    doc_id:   str = Field(..., min_length=1, description="Document ID from /upload response")
    question: str = Field(..., min_length=3, description="Question to ask about the document")


class PredictRequest(BaseModel):
    case_type:      int = Field(..., ge=0, le=4,  description="0=Murder 1=Assault 2=Theft 3=Fraud 4=Robbery")
    evidence_score: int = Field(..., ge=1, le=10, description="Strength of evidence (1–10)")
    witness_count:  int = Field(..., ge=0, le=10, description="Number of witnesses (0–10)")
    prior_record:   int = Field(..., ge=0, le=1,  description="Prior criminal record (0=No, 1=Yes)")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    """
    Quick smoke test. Returns 200 if the server is running.
    Used by monitoring tools and the frontend to check connectivity.
    """
    return {"status": "ok", "version": "1.0.0"}


@app.get("/documents", tags=["Documents"])
def list_documents():
    """
    Returns all uploaded documents ordered by most recent first.
    The frontend uses this to populate the document selector in ChatPage.
    """
    return {"documents": get_all_documents()}


@app.post("/upload", tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Accepts a PDF or TXT file and runs the full processing pipeline:
      1. Validate MIME type and file size
      2. Save raw file to uploads/ with a unique prefixed name
      3. Extract text, clean, chunk, save manifest JSON
      4. Insert metadata into SQLite
      5. Return processing summary

    WHY async def?
      'await file.read()' is an I/O operation. 'async def' lets
      the event loop serve other requests while waiting for the
      file bytes — the server stays responsive under concurrent uploads.

    WHY uuid4().hex[:8] FOR doc_id?
      8 hex characters = 4 billion possible values.
      Collision probability for a portfolio project: effectively zero.
      Short enough to read in filesystem listings, safe in URLs.
    """
    # Validate
    try:
        file_type = validate_file_type(file.content_type)
        content   = await file.read()
        validate_file_size(content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Generate unique ID and sanitize filename
    doc_id     = uuid.uuid4().hex[:8]
    safe_name  = sanitize_filename(file.filename or "document")
    raw_path   = os.path.join(UPLOAD_DIR, f"{doc_id}_{safe_name}")

    # Save raw file
    with open(raw_path, "wb") as f:
        f.write(content)

    # Process: extract → clean → chunk → save manifest
    try:
        result = process_document(
            file_path=raw_path,
            original_filename=safe_name,
            file_type=file_type,
            doc_id=doc_id,
        )
    except ValueError as e:
        os.remove(raw_path)
        raise HTTPException(status_code=422, detail=str(e))

    # Persist metadata to SQLite
    insert_document(
        doc_id=doc_id,
        filename=safe_name,
        file_type=file_type,
        char_count=result["char_count"],
        chunk_count=result["chunk_count"],
    )

    return {
        "doc_id":          doc_id,
        "filename":        safe_name,
        "file_type":       file_type,
        "file_size":       format_file_size(len(content)),
        "file_size_bytes": len(content),
        "char_count":      result["char_count"],
        "chunk_count":     result["chunk_count"],
        "status":          "processed",
        "message":         (
            f"Processed into {result['chunk_count']} chunks. "
            "Ready to answer questions."
        ),
    }


@app.post("/ask", tags=["RAG"])
def ask(body: AskRequest):
    """
    Answers a question about an uploaded document using RAG:
      1. Validates the doc_id exists in SQLite
      2. Auto-indexes the document in ChromaDB on first ask
      3. Embeds the question with Gemini
      4. Retrieves top-4 most similar chunks
      5. Generates a grounded answer with Gemini 1.5 Flash
      6. Returns answer + source chunk citations

    REQUIRES: GEMINI_API_KEY in .env
    """
    doc = get_document(body.doc_id)
    if not doc:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{body.doc_id}' not found. Please upload it first.",
        )

    try:
        result = ask_question(body.doc_id, body.question.strip())
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"RAG pipeline error: {str(e)}",
        )

    return result


@app.get("/analytics", tags=["Analytics"])
def analytics():
    """
    Computes and returns crime statistics from crime_data.csv.
    Returns 4 datasets ready for Recharts:
      - by_state  : bar chart data
      - by_year   : line chart data
      - by_type   : pie chart data
      - summary   : scalar stats for info cards
    """
    try:
        return get_analytics()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analytics error: {str(e)}")


@app.post("/predict", tags=["ML"])
def predict(body: PredictRequest):
    """
    Predicts case outcome using the trained Random Forest model.
    Pydantic validates all 4 fields before this function body runs:
      case_type: 0–4, evidence_score: 1–10, witness_count: 0–10, prior_record: 0–1

    Returns: outcome class, confidence %, all class probabilities,
             top contributing feature, and full feature importance dict.
    """
    try:
        return predict_outcome(
            case_type=body.case_type,
            evidence_score=body.evidence_score,
            witness_count=body.witness_count,
            prior_record=body.prior_record,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/model-info", tags=["ML"])
def model_info():
    """
    Returns metadata about the trained Random Forest model.
    Used by the frontend to display model accuracy and feature info.
    """
    return get_model_info()
