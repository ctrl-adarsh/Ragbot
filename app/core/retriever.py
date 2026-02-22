"""
Hybrid Retriever
Combines:
  1. Dense retrieval  — ChromaDB vector similarity (semantic meaning)
  2. Sparse retrieval — BM25 keyword matching (exact terms)

Uses Reciprocal Rank Fusion (RRF) to merge ranked results from both.
Then applies a Cross-Encoder Re-ranker to score the merged candidates
by direct relevance to the query.
"""

import logging
import numpy as np
from typing import List, Tuple, Dict

from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.core.config import settings
from app.core.ingestion import (
    get_embedding_model,
    get_vector_store,
    load_bm25_index,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Reciprocal Rank Fusion
# ─────────────────────────────────────────────

def reciprocal_rank_fusion(
    ranked_lists: List[List[Document]],
    k: int = 60
) -> List[Tuple[Document, float]]:
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}

    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            key = doc.page_content[:200]
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            doc_map[key] = doc

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(doc_map[key], score) for key, score in fused]


# ─────────────────────────────────────────────
# Cross-Encoder Re-ranker
# ─────────────────────────────────────────────

class CrossEncoderReranker:
    """
    Cross-encoder jointly encodes (query, passage) pairs.
    Much more accurate than cosine similarity.
    Used as a second-stage ranker on the top-K candidates.
    Scores are normalized to 0-1 via sigmoid.
    """

    def __init__(self):
        logger.info(f"Loading cross-encoder: {settings.reranker_model}")
        self.model = CrossEncoder(settings.reranker_model)

    def rerank(
        self,
        query: str,
        docs: List[Document],
        top_n: int = None
    ) -> List[Tuple[Document, float]]:
        if not docs:
            return []

        top_n = top_n or settings.rerank_top_n
        pairs = [(query, doc.page_content) for doc in docs]
        raw_scores = self.model.predict(pairs)

        # Normalize to 0-1 using sigmoid so scores are always positive
        normalized = 1 / (1 + np.exp(-np.array(raw_scores)))

        ranked = sorted(
            zip(docs, normalized),
            key=lambda x: x[1],
            reverse=True
        )

        logger.info(
            f"Re-ranked {len(docs)} candidates → top {top_n} | "
            f"top score: {ranked[0][1]:.3f} | bottom: {ranked[-1][1]:.3f}"
        )
        return ranked[:top_n]


# ─────────────────────────────────────────────
# Hybrid Retriever
# ─────────────────────────────────────────────

class HybridRetriever:

    def __init__(self):
        self.embedding_model = get_embedding_model()
        self.vector_store: Chroma = get_vector_store(self.embedding_model)
        self.bm25: BM25Okapi = None
        self.bm25_docs: List[Document] = []
        self.reranker = CrossEncoderReranker()
        self._load_bm25()

    def _load_bm25(self):
        try:
            self.bm25, self.bm25_docs = load_bm25_index()
        except FileNotFoundError:
            logger.warning("BM25 index not found. Keyword search disabled until documents are ingested.")

    def reload_bm25(self):
        self._load_bm25()

    def _vector_search(self, query: str, k: int) -> List[Document]:
        results = self.vector_store.similarity_search(query, k=k)
        logger.debug(f"Vector search returned {len(results)} docs")
        return results

    def _bm25_search(self, query: str, k: int) -> List[Document]:
        if self.bm25 is None:
            return []
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:k]
        results = [self.bm25_docs[i] for i in top_indices if scores[i] > 0]
        logger.debug(f"BM25 search returned {len(results)} docs")
        return results

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        rerank_top_n: int = None,
    ) -> List[Tuple[Document, float]]:
        top_k = top_k or settings.retrieval_top_k
        rerank_top_n = rerank_top_n or settings.rerank_top_n

        vector_results = self._vector_search(query, k=top_k)
        bm25_results = self._bm25_search(query, k=top_k)

        if not vector_results and not bm25_results:
            logger.warning("Both retrievers returned empty results")
            return []

        fused = reciprocal_rank_fusion([vector_results, bm25_results])
        candidates = [doc for doc, _ in fused[:top_k]]
        logger.info(f"After RRF fusion: {len(candidates)} candidates")

        reranked = self.reranker.rerank(query, candidates, top_n=rerank_top_n)
        return reranked

    def get_top_score(self, query: str) -> float:
        results = self.retrieve(query, top_k=5, rerank_top_n=1)
        if not results:
            return 0.0
        return float(results[0][1])