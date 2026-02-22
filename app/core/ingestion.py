"""
Document Ingestion Pipeline
- Loads PDF, DOCX, TXT files
- Intelligent chunking with overlap
- Stores embeddings in ChromaDB (vector search)
- Builds BM25 index (keyword search)
- Both indexes used together for hybrid retrieval
"""

import os
import pickle
import logging
from pathlib import Path
from typing import List, Tuple

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

from app.core.config import settings

logger = logging.getLogger(__name__)

# BM25 index persisted alongside ChromaDB
BM25_INDEX_PATH = os.path.join(settings.chroma_persist_dir, "bm25_index.pkl")
BM25_DOCS_PATH  = os.path.join(settings.chroma_persist_dir, "bm25_docs.pkl")


# ─────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────

def load_document(file_path: str) -> List[Document]:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext in (".docx", ".doc"):
        loader = Docx2txtLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    docs = loader.load()
    logger.info(f"Loaded {len(docs)} pages/sections from {file_path}")
    return docs


# ─────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────

def chunk_documents(docs: List[Document]) -> List[Document]:
    """
    RecursiveCharacterTextSplitter tries to split on paragraphs → sentences → words.
    chunk_overlap ensures context isn't lost at boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=64,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    # Tag each chunk with its position for provenance tracking
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        chunk.metadata["chunk_total"] = len(chunks)
    logger.info(f"Split into {len(chunks)} chunks")
    return chunks


# ─────────────────────────────────────────────
# Embeddings
# ─────────────────────────────────────────────

def get_embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ─────────────────────────────────────────────
# Vector Store (ChromaDB)
# ─────────────────────────────────────────────

def get_vector_store(embedding_model=None) -> Chroma:
    if embedding_model is None:
        embedding_model = get_embedding_model()
    os.makedirs(settings.chroma_persist_dir, exist_ok=True)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=embedding_model,
        persist_directory=settings.chroma_persist_dir,
    )


def add_to_vector_store(chunks: List[Document], vector_store: Chroma) -> None:
    vector_store.add_documents(chunks)
    logger.info(f"Added {len(chunks)} chunks to ChromaDB")


# ─────────────────────────────────────────────
# BM25 Index (Keyword Search)
# ─────────────────────────────────────────────

def build_bm25_index(chunks: List[Document]) -> Tuple[BM25Okapi, List[Document]]:
    """
    BM25Okapi: probabilistic keyword ranking (TF-IDF on steroids).
    Tokenizes each chunk and builds an inverted index.
    """
    tokenized = [chunk.page_content.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized)
    logger.info(f"Built BM25 index over {len(chunks)} chunks")
    return bm25, chunks


def save_bm25_index(bm25: BM25Okapi, chunks: List[Document]) -> None:
    os.makedirs(settings.chroma_persist_dir, exist_ok=True)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)
    with open(BM25_DOCS_PATH, "wb") as f:
        pickle.dump(chunks, f)
    logger.info(f"BM25 index saved to {BM25_INDEX_PATH}")


def load_bm25_index() -> Tuple[BM25Okapi, List[Document]]:
    if not os.path.exists(BM25_INDEX_PATH):
        raise FileNotFoundError("BM25 index not found. Ingest documents first.")
    with open(BM25_INDEX_PATH, "rb") as f:
        bm25 = pickle.load(f)
    with open(BM25_DOCS_PATH, "rb") as f:
        chunks = pickle.load(f)
    logger.info(f"Loaded BM25 index with {len(chunks)} chunks")
    return bm25, chunks


# ─────────────────────────────────────────────
# Main Ingestion Entry Point
# ─────────────────────────────────────────────

def ingest_file(file_path: str) -> dict:
    """Full pipeline: load → chunk → embed → index."""
    logger.info(f"Starting ingestion for: {file_path}")

    # Load
    raw_docs = load_document(file_path)

    # Chunk
    chunks = chunk_documents(raw_docs)

    # Vector store
    embedding_model = get_embedding_model()
    vector_store = get_vector_store(embedding_model)
    add_to_vector_store(chunks, vector_store)

    # BM25 — load existing and merge if present
    try:
        _, existing_chunks = load_bm25_index()
        all_chunks = existing_chunks + chunks
    except FileNotFoundError:
        all_chunks = chunks

    bm25, all_chunks = build_bm25_index(all_chunks)
    save_bm25_index(bm25, all_chunks)

    return {
        "file": file_path,
        "pages_loaded": len(raw_docs),
        "chunks_created": len(chunks),
        "total_indexed": len(all_chunks),
    }


def ingest_directory(dir_path: str) -> List[dict]:
    """Ingest all supported files in a directory."""
    supported = {".pdf", ".docx", ".txt"}
    results = []
    for path in Path(dir_path).rglob("*"):
        if path.suffix.lower() in supported:
            try:
                result = ingest_file(str(path))
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to ingest {path}: {e}")
                results.append({"file": str(path), "error": str(e)})
    return results
