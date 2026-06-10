"""
rag.py

RESPONSIBILITY:
  Owns the complete RAG (Retrieval-Augmented Generation) pipeline.
  Two phases:
    1. index_document() — embed chunks and store in ChromaDB (runs once per doc)
    2. ask_question()   — embed question, retrieve chunks, generate answer

WHY RAG INSTEAD OF SENDING THE WHOLE DOCUMENT?
  A 100-page legal PDF ≈ 80,000 tokens.
  Sending 80,000 tokens per question is:
    - Expensive (Gemini charges per token)
    - Slow (large context = slow response)
    - Less accurate ("lost in the middle" problem: LLMs lose focus
      in very long contexts and miss details buried in the middle)

  RAG solves this: embed the document once, retrieve only the
  4 most relevant chunks at query time. The LLM sees 2,000 tokens
  max instead of 80,000. Faster, cheaper, more accurate.

LAZY INITIALIZATION PATTERN:
  Gemini clients and ChromaDB are initialized on first use, not at
  import time. This means the server starts instantly even if the
  GEMINI_API_KEY is not yet set. Errors surface only when a route
  is actually called.
"""

import json
import os
from pathlib import Path

import requests
import chromadb
from langchain_google_genai import ChatGoogleGenerativeAI

UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "uploads")
CHROMA_DIR: str = os.getenv("CHROMA_DIR", "chroma_db")


# ── Lazy singletons ────────────────────────────────────────────────────────────
# Initialized once on first use. Reused for all subsequent calls.
# This avoids creating a new Gemini client on every HTTP request.

_EMBED_URL_BASE = "https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004"

_collection = None
_llm        = None


def _embed_documents(texts: list) -> list:
    api_key = os.getenv("GEMINI_API_KEY", "")
    url = f"{_EMBED_URL_BASE}:batchEmbedContents?key={api_key}"
    payload = {
        "requests": [
            {
                "model": "models/text-embedding-004",
                "content": {"parts": [{"text": t}]},
                "taskType": "RETRIEVAL_DOCUMENT",
            }
            for t in texts
        ]
    }
    resp = requests.post(url, json=payload)
    resp.raise_for_status()
    return [e["values"] for e in resp.json()["embeddings"]]


def _embed_query(text: str) -> list:
    api_key = os.getenv("GEMINI_API_KEY", "")
    url = f"{_EMBED_URL_BASE}:embedContent?key={api_key}"
    payload = {
        "model": "models/text-embedding-004",
        "content": {"parts": [{"text": text}]},
        "taskType": "RETRIEVAL_QUERY",
    }
    resp = requests.post(url, json=payload)
    resp.raise_for_status()
    return resp.json()["embedding"]["values"]


def _get_collection():
    """
    Returns the ChromaDB collection, creating it if needed.

    PersistentClient saves the vector database to disk (chroma_db/).
    get_or_create_collection is safe to call on every startup.

    WHY cosine DISTANCE?
      Cosine similarity measures the angle between two vectors,
      ignoring magnitude. It is the standard metric for semantic
      text similarity. Two sentences with the same meaning will
      have similar direction even if different lengths.
      Euclidean distance (L2) penalizes longer texts — bad for RAG.
    """
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = client.get_or_create_collection(
            name="legal_docs",
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _get_llm():
    """
    Returns Gemini 1.5 Flash via LangChain.
    temperature=0.3 keeps answers factual and consistent.
    Higher temperature → more creative but less reliable for legal Q&A.
    """
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=os.getenv("GEMINI_API_KEY", ""),
            temperature=0.3,
        )
    return _llm


# ── Phase 1: Indexing ──────────────────────────────────────────────────────────

def index_document(doc_id: str) -> int:
    """
    Reads the chunk manifest saved by document_processor, embeds all
    chunks using Gemini, and stores them in ChromaDB.

    IDEMPOTENT: checks if the first chunk ID already exists before
    embedding. Re-uploading the same document won't create duplicates
    or waste API calls.

    RETURNS: number of chunks indexed (0 if already indexed).

    HOW EMBEDDINGS WORK:
      embed_documents() sends all chunk texts to Gemini's embedding
      endpoint in one batch. Each text → 768-dimensional float vector.
      Semantically similar texts produce similar vectors.
      "sentenced to prison" and "given a jail term" will be close
      in 768-dimensional space even though the words differ.
    """
    manifest_path = Path(UPLOAD_DIR) / f"{doc_id}_chunks.json"
    if not manifest_path.exists():
        raise ValueError(
            f"Chunk manifest not found for doc '{doc_id}'. "
            "Please upload the document first."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        saved = json.load(f)

    manifest = saved["manifest"]
    collection = _get_collection()

    # Check if already indexed
    first_id = manifest["ids"][0]
    existing = collection.get(ids=[first_id])
    if existing["ids"]:
        return 0  # Already indexed, nothing to do

    # Embed all chunks in one API call (batch is more efficient)
    vectors = _embed_documents(manifest["documents"])

    collection.add(
        ids=manifest["ids"],
        documents=manifest["documents"],
        metadatas=manifest["metadatas"],
        embeddings=vectors,
    )

    return len(manifest["ids"])


# ── Phase 2: Querying ──────────────────────────────────────────────────────────

def ask_question(doc_id: str, question: str) -> dict:
    """
    Full RAG query pipeline:
      1. Auto-index the document if not already in ChromaDB
      2. Embed the user's question into a 768-dim vector
      3. Query ChromaDB for the 4 most similar chunks from this doc
      4. Build a grounded prompt: context + question
      5. Send to Gemini 1.5 Flash
      6. Return answer + source attribution

    WHY AUTO-INDEX HERE?
      Embedding costs money. We defer it to first query time so
      users who upload but never ask don't incur API costs.

    WHY n_results=4?
      Empirically, 3-5 chunks is the sweet spot for legal Q&A.
      Fewer: may miss relevant context.
      More: increases prompt size, cost, and "lost in the middle" risk.

    WHY where={"doc_id": doc_id}?
      ChromaDB stores chunks from ALL uploaded documents together.
      The where filter restricts the search to only this document's
      chunks — otherwise questions might retrieve chunks from a
      completely different case.
    """
    # Auto-index on first ask for this document
    collection = _get_collection()
    first_chunk_id = f"{doc_id}_chunk_0"
    existing = collection.get(ids=[first_chunk_id])
    if not existing["ids"]:
        index_document(doc_id)

    # Embed question
    question_vector = _embed_query(question)

    # Retrieve top-4 most relevant chunks
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=4,
        where={"doc_id": doc_id},
    )

    if not results["documents"] or not results["documents"][0]:
        return {
            "answer":  "No relevant content found in this document.",
            "sources": [],
            "doc_id":  doc_id,
        }

    chunks    = results["documents"][0]
    metadatas = results["metadatas"][0]

    # Build grounded prompt
    context = "\n\n---\n\n".join(chunks)
    prompt = (
        "You are a legal document assistant. "
        "Answer the question using ONLY the context provided below. "
        "If the answer is not in the context, say exactly: "
        "'I cannot find this information in the document.'\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )

    # Generate answer
    llm = _get_llm()
    response = llm.invoke(prompt)

    # Build source citations
    sources = [
        {
            "chunk_id": meta.get("chunk_index"),
            "filename": meta.get("filename"),
            "preview":  chunk[:200] + "..." if len(chunk) > 200 else chunk,
        }
        for chunk, meta in zip(chunks, metadatas)
    ]

    return {
        "answer":  response.content,
        "sources": sources,
        "doc_id":  doc_id,
    }
