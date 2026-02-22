# Agentic RAG System

A production-grade Retrieval-Augmented Generation system with hybrid search, self-correction loops, multi-source retrieval, and automated evaluation.

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────┐
│           Query Analyzer (LLM)          │
│  Classifies: retrieval / web / direct   │
└────────────┬───────────────┬────────────┘
             │               │
      needs_retrieval    needs_web / direct
             │               │
             ▼               ▼
┌────────────────────┐  ┌──────────────┐
│  Hybrid Retriever  │  │  Web Search  │
│  ┌──────────────┐  │  │  (DuckDuckGo)│
│  │ ChromaDB     │  │  └──────────────┘
│  │ (vector)     │  │
│  ├──────────────┤  │
│  │ BM25         │  │
│  │ (keyword)    │  │
│  └──────┬───────┘  │
│         │ RRF      │
│         ▼ Fusion   │
│  ┌──────────────┐  │
│  │ Cross-Encoder│  │
│  │ Re-ranker    │  │
│  └──────────────┘  │
└────────┬───────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│         Context Assessor (LLM)          │
│   Is this context sufficient?           │
│   NO → Query Expansion → retry (max 3x) │
└────────────┬────────────────────────────┘
             │ YES
             ▼
┌─────────────────────────────────────────┐
│       Answer Generator (LLM)            │
│   Grounded answer with source citations │
└────────────┬────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────┐
│         RAGAS Evaluator                 │
│  Faithfulness | Relevancy | Precision   │
└─────────────────────────────────────────┘
```

## Key Concepts

| Concept | What it does | Why it matters |
|---|---|---|
| **Hybrid Search** | Vector + BM25 combined via RRF | Catches both semantic and exact-term matches |
| **Cross-Encoder Re-ranking** | Scores (query, chunk) pairs jointly | Far more accurate than cosine similarity alone |
| **Agentic Loop** | Self-assesses context quality, retries with expanded queries | Handles ambiguous questions without hallucinating |
| **Query Expansion** | LLM rewrites failed queries with new vocabulary | Overcomes vocabulary mismatch between user and documents |
| **Web Fallback** | Falls back to DuckDuckGo if docs insufficient | Graceful degradation for out-of-scope questions |
| **RAGAS Evaluation** | Scores faithfulness, relevancy, precision | Quantifies hallucination risk and retrieval quality |

## Quick Start

### 1. Setup

```bash
git clone <repo>
cd agentic-rag

# Install dependencies
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY or GROQ_API_KEY
```

### 2. Ingest Documents

```bash
# Single file
python cli.py ingest --file docs/your_document.pdf

# Entire directory
python cli.py ingest --dir docs/
```

### 3. Chat

```bash
# Interactive chat
python cli.py chat

# With agent reasoning trace
python cli.py chat --trace
```

### 4. REST API

```bash
python main.py
# Server at http://localhost:8000
# Docs at http://localhost:8000/docs
```

```bash
# Upload a document
curl -X POST http://localhost:8000/ingest \
  -F "file=@report.pdf"

# Ask a question
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the key findings?", "show_trace": true}'
```

### 5. Evaluate

```bash
# CLI evaluation
python cli.py evaluate --file data/sample_eval.json

# API evaluation
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"samples": [{"question": "What is X?", "ground_truth": "X is ..."}]}'
```

### 6. Docker

```bash
docker-compose up --build
```

## Project Structure

```
agentic-rag/
├── app/
│   ├── core/
│   │   ├── config.py        # Pydantic settings management
│   │   ├── ingestion.py     # Document loading, chunking, BM25 + ChromaDB indexing
│   │   └── retriever.py     # Hybrid retriever + cross-encoder re-ranker
│   ├── agents/
│   │   └── rag_agent.py     # Agentic loop: intent → retrieve → assess → expand → answer
│   ├── api/
│   │   └── routes.py        # FastAPI endpoints
│   └── evaluation/
│       └── evaluator.py     # RAGAS evaluation pipeline
├── main.py                  # API entry point
├── cli.py                   # Interactive CLI
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

## Configuration

All settings in `.env`:

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `groq` |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `HYBRID_ALPHA` | `0.5` | 0=BM25 only, 1=vector only |
| `RETRIEVAL_TOP_K` | `10` | Initial candidates |
| `RERANK_TOP_N` | `4` | Final chunks after re-ranking |
| `RELEVANCE_THRESHOLD` | `0.5` | Min score before self-correction |
| `MAX_ITERATIONS` | `3` | Max self-correction attempts |
| `ENABLE_WEB_FALLBACK` | `true` | Fall back to web search |

---

## Resume Bullet Points

- Built an **Agentic RAG system** with a self-correction loop — agent iteratively re-queries with LLM-expanded terms when retrieved context scores below a relevance threshold
- Implemented **hybrid retrieval** combining ChromaDB vector search (dense) and BM25 keyword search (sparse), fused via Reciprocal Rank Fusion (RRF), then re-ranked using a **Cross-Encoder** model
- Integrated **RAGAS evaluation pipeline** scoring answers on faithfulness, answer relevancy, and context precision — quantifying hallucination risk on each query
- Exposed as a **FastAPI** service with document ingestion, streaming chat, and batch evaluation endpoints; containerized with Docker
