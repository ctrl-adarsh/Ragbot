"""
Configuration management using pydantic-settings.
All values can be overridden via environment variables or .env file.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Literal
import os


class Settings(BaseSettings):
    # ── LLM Provider ──────────────────────────────────────────────
    llm_provider: Literal["gemini", "openai", "groq"] = Field(default="gemini", description="LLM backend to use")
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    gemini_model: str = Field(default="gemini-2.0-flash", description="Gemini model name")
    openai_api_key: str = Field(default="", description="OpenAI API key")
    groq_api_key: str = Field(default="", description="Groq API key (free, fast)")
    llm_model: str = Field(default="gemini-2.0-flash", description="Model name (used for openai/groq providers)")
    llm_temperature: float = Field(default=0.0)

    # ── Embeddings ────────────────────────────────────────────────
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace embedding model"
    )
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model for re-ranking"
    )

    # ── Vector Store ──────────────────────────────────────────────
    chroma_persist_dir: str = Field(default="./data/chroma_db")
    collection_name: str = Field(default="documents")

    # ── Retrieval ─────────────────────────────────────────────────
    retrieval_top_k: int = Field(default=10, description="Initial candidates from retriever")
    rerank_top_n: int = Field(default=4, description="Final chunks after re-ranking")
    hybrid_alpha: float = Field(
        default=0.5,
        description="Weight for hybrid search: 0=BM25 only, 1=vector only, 0.5=balanced"
    )

    # ── Agentic ───────────────────────────────────────────────────
    max_iterations: int = Field(default=3, description="Max self-correction iterations")
    relevance_threshold: float = Field(
        default=0.5,
        description="Min re-ranker score to consider context sufficient"
    )
    enable_web_fallback: bool = Field(default=True)

    # ── API ───────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_workers: int = Field(default=1)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
