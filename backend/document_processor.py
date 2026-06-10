"""
document_processor.py

RESPONSIBILITY:
  Owns the complete document ingestion pipeline:
    Raw file → Extract text → Clean text → Chunk text → Save manifest

  Called once per upload. Produces a JSON manifest file that the
  RAG module reads later when answering questions.

PIPELINE:
  Raw PDF/TXT file
      │
      ▼  extract_text_from_pdf() / extract_text_from_txt()
  Raw text  (may contain: null bytes, page numbers, extra whitespace)
      │
      ▼  clean_text()
  Clean text  (normalized, human-readable)
      │
      ▼  chunk_text()
  List[str]  (overlapping ~500-char chunks)
      │
      ▼  build_manifest()
  ChromaDB-ready dict  {ids, documents, metadatas}
      │
      ▼  process_document()
  uploads/<doc_id>_chunks.json  (saved to disk)
"""

import json
import os
import re
from pathlib import Path
from typing import Any

import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter

UPLOAD_DIR:    str = os.getenv("UPLOAD_DIR",    "uploads")
CHUNK_SIZE:    int = int(os.getenv("CHUNK_SIZE",    "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))


# ── Step 1: Text Extraction ────────────────────────────────────────────────────

def extract_text_from_pdf(file_path: str) -> str:
    """
    Opens a PDF in binary mode and extracts all text page by page.

    WHY BINARY MODE ("rb")?
      PDFs are a binary format (compressed streams, not plain text).
      Opening with "r" corrupts the data. "rb" reads raw bytes.

    WHY `page.extract_text() or ""`?
      extract_text() returns None for blank or image-only pages.
      Without `or ""`, concatenating None raises TypeError.

    LIMITATION:
      Scanned PDFs (photographed pages) return empty strings.
      Real text extraction from images requires OCR (Tesseract).
      Legal documents downloaded from court websites are digitally
      generated, so PyPDF2 works well in practice.
    """
    text_parts: list[str] = []
    try:
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text_parts.append(page.extract_text() or "")
    except PyPDF2.errors.PdfReadError as e:
        raise ValueError(
            f"Could not read PDF: {e}. "
            "Ensure the file is not password-protected or corrupted."
        )

    full_text = "\n".join(text_parts)
    if not full_text.strip():
        raise ValueError(
            "No text could be extracted. This PDF may be image-based (scanned). "
            "Please upload a text-based PDF or convert it to TXT first."
        )
    return full_text


def extract_text_from_txt(file_path: str) -> str:
    """
    Reads a plain text file with UTF-8 encoding.

    WHY errors='ignore'?
      Legal documents sometimes use legacy encodings (Windows-1252).
      errors='ignore' skips undecodable bytes instead of crashing.
      errors='replace' would insert '?' characters that pollute embeddings.
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    if not text.strip():
        raise ValueError("The uploaded TXT file is empty.")
    return text


# ── Step 2: Text Cleaning ──────────────────────────────────────────────────────

def clean_text(raw: str) -> str:
    """
    Normalizes raw extracted text to improve chunking and embedding quality.

    Each cleaning step removes a specific category of noise:

    1. Null bytes (\x00)
       PDF binary artifacts that confuse downstream text processing.

    2. Windows line endings (\r\n → \n)
       Normalize to Unix style for consistent regex behavior.

    3. Standalone page numbers
       "12", "- 12 -", "Page 12 of 50" appear on every page.
       re.MULTILINE makes ^ and $ match each line, not the whole string.

    4. Excessive blank lines
       3+ consecutive newlines → 2 (preserve paragraph breaks, remove excess).

    5. Multiple horizontal spaces
       [^\S\n] matches whitespace that is NOT a newline — so we collapse
       "   " to " " without destroying line breaks. Using \s+ here
       would also collapse newlines, which we want to keep.

    6. Strip each line
       Removes leading/trailing spaces from every individual line.
    """
    # 1. Remove null bytes
    text = raw.replace("\x00", "")

    # 2. Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 3. Remove standalone page numbers
    text = re.sub(r"^\s*-?\s*\d+\s*-?\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(
        r"^Page\s+\d+(\s+of\s+\d+)?\s*$", "", text,
        flags=re.MULTILINE | re.IGNORECASE,
    )

    # 4. Collapse 3+ blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 5. Collapse multiple horizontal spaces
    text = re.sub(r"[^\S\n]{2,}", " ", text)

    # 6. Strip each line
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


# ── Step 3: Text Chunking ──────────────────────────────────────────────────────

def chunk_text(text: str) -> list[str]:
    """
    Splits clean text into overlapping chunks using LangChain's
    RecursiveCharacterTextSplitter.

    SEPARATOR PRIORITY (tries each in order, uses next if chunk too large):
      "\n\n"  →  paragraph breaks  (best unit for legal documents)
      "\n"    →  line breaks
      ". "    →  sentence boundaries
      " "     →  word boundaries
      ""      →  character-level (last resort)

    WHY OVERLAPPING CHUNKS?
      Without overlap, a key sentence can be split across two chunks:
        Chunk 1: "...sentenced to 10 years rigorous"
        Chunk 2: "imprisonment under Section 302..."
      Neither chunk alone answers "What was the sentence?"

      With overlap=50, the boundary is repeated:
        Chunk 1: "...sentenced to 10 years rigorous"
        Chunk 2: "10 years rigorous imprisonment under Section 302..."
      Now Chunk 2 alone is sufficient. Overlap heals boundary splits.

    WHY ". " NOT "."?
      "Section 302 I.P.C." contains dots but is not a sentence end.
      Period + space is a much better heuristic for sentence boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [c.strip() for c in chunks if c.strip()]


# ── Step 4: Build ChromaDB Manifest ───────────────────────────────────────────

def build_manifest(
    chunks: list[str],
    doc_id: str,
    filename: str,
) -> dict[str, Any]:
    """
    Converts a list of text chunks into the exact format ChromaDB expects
    for collection.add().

    ChromaDB's add() signature:
      collection.add(
          ids=["id1", "id2", ...],
          documents=["text1", "text2", ...],
          metadatas=[{...}, {...}, ...],
          embeddings=[[...], [...], ...],  ← added by rag.py
      )

    WHY STORE METADATA PER CHUNK?
      When ChromaDB returns search results, it includes metadata.
      Storing filename and chunk_index lets the frontend show:
        "Source: judgment_2024.pdf (chunk 3 of 47)"

    WHY f"{doc_id}_chunk_{i}" AS IDS?
      ChromaDB requires unique string IDs per document.
      Using doc_id prefix makes IDs unique across all uploaded docs.
      Using chunk index makes IDs deterministic — same doc always
      produces the same IDs (idempotent, good for re-indexing).
    """
    return {
        "ids": [
            f"{doc_id}_chunk_{i}" for i in range(len(chunks))
        ],
        "documents": chunks,
        "metadatas": [
            {
                "doc_id":       doc_id,
                "filename":     filename,
                "chunk_index":  i,
                "total_chunks": len(chunks),
            }
            for i in range(len(chunks))
        ],
    }


# ── Main Entry Point ───────────────────────────────────────────────────────────

def process_document(
    file_path: str,
    original_filename: str,
    file_type: str,
    doc_id: str,
) -> dict[str, Any]:
    """
    Runs the full pipeline and saves the manifest JSON to disk.
    Called by main.py's /upload endpoint after saving the raw file.

    RETURNS:
      {
        doc_id, filename, char_count, chunk_count,
        manifest_path, manifest
      }

    SIDE EFFECT:
      Saves uploads/<doc_id>_chunks.json
      rag.py reads this file when answering questions.

    WHY SAVE TO DISK INSTEAD OF PASSING IN MEMORY?
      Separation of phases. Embedding with Gemini costs money per call.
      Saving chunks at upload time means we can re-index (or re-try
      a failed embedding) without re-extracting the PDF.
    """
    # Step 1: Extract
    if file_type == "pdf":
        raw = extract_text_from_pdf(file_path)
    else:
        raw = extract_text_from_txt(file_path)

    # Step 2: Clean
    clean = clean_text(raw)

    # Step 3: Chunk
    chunks = chunk_text(clean)
    if not chunks:
        raise ValueError(
            "Document produced no text chunks. "
            "The file may be too short or contain only images."
        )

    # Step 4: Build manifest
    manifest = build_manifest(chunks, doc_id, original_filename)

    # Step 5: Save to disk
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    manifest_path = os.path.join(UPLOAD_DIR, f"{doc_id}_chunks.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "doc_id":      doc_id,
                "filename":    original_filename,
                "file_type":   file_type,
                "char_count":  len(clean),
                "chunk_count": len(chunks),
                "manifest":    manifest,
            },
            f,
            indent=2,
            ensure_ascii=False,  # Preserve Devanagari, Tamil, etc.
        )

    return {
        "doc_id":        doc_id,
        "filename":      original_filename,
        "char_count":    len(clean),
        "chunk_count":   len(chunks),
        "manifest_path": manifest_path,
        "manifest":      manifest,
    }
