"""
FastAPI REST API

Endpoints:
  POST /ingest          — Upload and index a document
  POST /chat            — Query the agentic RAG
  POST /evaluate        — Run RAGAS evaluation on a question set
  GET  /health          — Health check
  GET  /stats           — Index statistics
"""

import os
import tempfile
import logging
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.core.ingestion import ingest_file, get_vector_store, get_embedding_model
from app.agents.rag_agent import AgenticRAG, AgentResponse
from app.evaluation.evaluator import RAGEvaluator, EvalSample

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# App init
# ─────────────────────────────────────────────

app = FastAPI(
    title="Agentic RAG API",
    description="Multi-source RAG with hybrid retrieval, self-correction, and RAGAS evaluation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singleton agent (loaded once on startup)
_agent: Optional[AgenticRAG] = None

def get_agent() -> AgenticRAG:
    global _agent
    if _agent is None:
        _agent = AgenticRAG()
    return _agent


# ─────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")
    show_trace: bool = Field(default=False, description="Include agent reasoning trace")


class SourceInfo(BaseModel):
    id: int
    content_preview: str
    metadata: dict
    relevance_score: float


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]
    query_intent: str
    iterations: int
    expanded_queries: List[str]
    used_web: bool
    context_score: float
    trace: Optional[List[dict]] = None


class EvalRequest(BaseModel):
    samples: List[dict] = Field(
        ...,
        description="List of {question, ground_truth(optional)} dicts"
    )


class IngestResponse(BaseModel):
    file: str
    pages_loaded: int
    chunks_created: int
    total_indexed: int
    message: str


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "agentic-rag"}


@app.get("/stats")
def stats():
    try:
        vector_store = get_vector_store(get_embedding_model())
        count = vector_store._collection.count()
        return {"vector_store_chunks": count, "status": "ok"}
    except Exception as e:
        return {"error": str(e)}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    """Upload a PDF, DOCX, or TXT file and index it."""
    allowed = {".pdf", ".docx", ".txt"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {allowed}")

    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = ingest_file(tmp_path)
        # Reload BM25 in the running agent
        agent = get_agent()
        agent.retriever.reload_bm25()
        return IngestResponse(**result, message="Document indexed successfully")
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(500, f"Ingestion failed: {str(e)}")
    finally:
        os.unlink(tmp_path)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Query the agentic RAG system."""
    if not request.query.strip():
        raise HTTPException(400, "Query cannot be empty")

    agent = get_agent()
    try:
        response: AgentResponse = agent.run(request.query)
    except Exception as e:
        logger.error(f"Agent error: {e}")
        raise HTTPException(500, f"Agent error: {str(e)}")

    return ChatResponse(
        answer=response.answer,
        sources=[SourceInfo(**s) for s in response.sources],
        query_intent=str(response.query_intent),
        iterations=response.iterations,
        expanded_queries=response.expanded_queries,
        used_web=response.used_web,
        context_score=response.context_score,
        trace=[{"step": t.step, "detail": t.detail} for t in response.trace] if request.show_trace else None,
    )


@app.post("/evaluate")
def evaluate(request: EvalRequest):
    """Run RAGAS evaluation on a set of questions."""
    if not request.samples:
        raise HTTPException(400, "No samples provided")

    samples = [
        EvalSample(
            question=s["question"],
            ground_truth=s.get("ground_truth")
        )
        for s in request.samples
    ]

    agent = get_agent()
    evaluator = RAGEvaluator(agent)

    try:
        results = evaluator.evaluate_batch(samples)
    except Exception as e:
        logger.error(f"Evaluation error: {e}")
        raise HTTPException(500, f"Evaluation failed: {str(e)}")

    return {"results": [r.summary() for r in results]}
