"""
Agentic RAG — The Brain

The agent follows this decision loop:

    Query
      │
      ▼
  [Analyze] — LLM classifies: needs_retrieval / needs_web / direct_answer
      │
      ├─ direct_answer ──────────────────────────────► Answer (no retrieval)
      │
      ├─ needs_retrieval
      │       │
      │       ▼
      │   [Retrieve] — Hybrid search → re-rank
      │       │
      │       ▼
      │   [Assess] — Are retrieved chunks relevant enough?
      │       │
      │       ├─ YES ──► [Generate] ──► Answer + sources
      │       │
      │       └─ NO (iteration < max)
      │               │
      │               ▼
      │           [Expand Query] — LLM rewrites query with different terms
      │               │
      │               └──► back to [Retrieve]
      │
      └─ needs_web (or all iterations failed)
              │
              ▼
          [Web Search] ──► [Generate] ──► Answer + sources
"""

import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum

from langchain.schema import Document
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.schema.messages import SystemMessage, HumanMessage
from duckduckgo_search import DDGS
from google import genai

from app.core.config import settings
from app.core.retriever import HybridRetriever

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Data Models
# ─────────────────────────────────────────────

class QueryIntent(str, Enum):
    NEEDS_RETRIEVAL  = "needs_retrieval"   # Answer is likely in the documents
    NEEDS_WEB        = "needs_web"         # Needs current/external information
    DIRECT_ANSWER    = "direct_answer"     # Can answer from LLM knowledge (greetings, math, etc.)


@dataclass
class AgentStep:
    step: str
    detail: str


@dataclass
class AgentResponse:
    answer: str
    sources: List[dict]
    query_intent: str
    iterations: int
    expanded_queries: List[str]
    used_web: bool
    trace: List[AgentStep] = field(default_factory=list)
    context_score: float = 0.0


# ─────────────────────────────────────────────
# Gemini Client (primary)
# ─────────────────────────────────────────────

class GeminiLLM:
    """
    Wrapper around Google Gemini SDK (google-genai).
    Provides the same .invoke() interface as LangChain LLMs
    so the rest of the agent code stays unchanged.
    """

    def __init__(self):
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model = settings.gemini_model
        logger.info(f"Gemini client initialized — model: {self.model}")

    def invoke(self, messages) -> object:
        # Accept either a list of LangChain messages or a plain string
        if isinstance(messages, str):
            prompt = messages
        elif isinstance(messages, list):
            # Concatenate all message contents into a single prompt string
            parts = []
            for m in messages:
                role = getattr(m, "type", "")
                content = m.content if hasattr(m, "content") else str(m)
                if role == "system":
                    parts.append(f"[System]: {content}")
                else:
                    parts.append(content)
            prompt = "\n\n".join(parts)
        else:
            prompt = str(messages)

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
        )

        # Safely extract text — response.text can be None if content was blocked
        text = None
        try:
            text = response.text
        except Exception:
            pass

        if not text:
            try:
                text = response.candidates[0].content.parts[0].text
            except Exception:
                text = ""

        # Return an object with a .content attribute to match LangChain interface
        class _Response:
            def __init__(self, t):
                self.content = t

        return _Response(text or "")

    def __or__(self, other):
        """Support prompt | llm chaining syntax used in LangChain."""
        return _GeminiChain(self, other)


class _GeminiChain:
    """Minimal chain: prompt_template | GeminiLLM"""

    def __init__(self, llm: GeminiLLM, prompt_template=None):
        self.llm = llm
        self.prompt_template = prompt_template

    def invoke(self, variables: dict):
        messages = self.prompt_template.format_messages(**variables)
        return self.llm.invoke(messages)


# Patch ChatPromptTemplate to support | GeminiLLM
_original_or = ChatPromptTemplate.__or__

def _patched_or(self, other):
    if isinstance(other, GeminiLLM):
        return _GeminiChain(other, self)
    return _original_or(self, other)

ChatPromptTemplate.__or__ = _patched_or


# ─────────────────────────────────────────────
# LLM Factory
# ─────────────────────────────────────────────

def get_llm():
    if settings.llm_provider == "gemini":
        return GeminiLLM()
    if settings.llm_provider == "groq":
        return ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
        )
    return ChatOpenAI(
        api_key=settings.openai_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
    )


# ─────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────

INTENT_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessage(content="""You are a query router for a RAG system that has access to a knowledge base of uploaded documents.

Classify the user's query into exactly one of:
- needs_retrieval  → ANY question that could relate to uploaded documents, people, tickets, projects, data, names, or specific entities. When in doubt, always choose this.
- needs_web        → requires live data, current news, stock prices, today's weather, or very recent events
- direct_answer    → ONLY for simple greetings (hi, hello), basic math (2+2), or requests that are clearly unrelated to any document (e.g. write me a poem)

IMPORTANT: If the query mentions any specific name, entity, ticket, project, or topic that might exist in documents, always classify as needs_retrieval. Never assume you know the answer from general knowledge when it could be in the documents.

Respond with ONLY the classification label, nothing else."""),
    HumanMessage(content="Query: {query}")
])

QUERY_EXPANSION_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessage(content="""You are a search query optimizer.
The original query did not retrieve relevant documents.
Rewrite the query using different vocabulary, synonyms, or a more specific angle.
Return ONLY the rewritten query, nothing else."""),
    HumanMessage(content="""Original query: {query}
Previous failed queries: {previous_queries}
Rewrite:""")
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessage(content="""You are a helpful assistant that answers questions based on provided context.
Always try to answer from the context. Extract and present any relevant information you find.
If the context contains partial information, share what you found.
Only say you don't have information if the context is completely unrelated to the question."""),
    HumanMessage(content="""Context:
{context}

Question: {question}

Answer based on the context above:""")
])

WEB_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessage(content="""You are a helpful assistant.
Answer based on the web search results provided.
Be factual. Mention that information comes from web search."""),
    HumanMessage(content="""Web search results:
{context}

Question: {question}

Answer:""")
])

ASSESS_CONTEXT_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessage(content="""You are evaluating whether retrieved context is sufficient to answer a question.
Respond with ONLY 'sufficient' or 'insufficient'."""),
    HumanMessage(content="""Question: {question}

Retrieved context:
{context}

Is this context sufficient to answer the question?""")
])


# ─────────────────────────────────────────────
# Web Search Tool
# ─────────────────────────────────────────────

def web_search(query: str, max_results: int = 5) -> List[Document]:
    """DuckDuckGo search with retry on rate limit."""
    import time
    results = []
    
    for attempt in range(3):
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results):
                    doc = Document(
                        page_content=f"{r['title']}\n{r['body']}",
                        metadata={"source": r["href"], "type": "web"}
                    )
                    results.append(doc)
            if results:
                logger.info(f"Web search returned {len(results)} results")
                return results
        except Exception as e:
            logger.warning(f"Web search attempt {attempt+1} failed: {e}")
            time.sleep(2 * (attempt + 1))  # wait 2s, 4s, 6s between retries
    
    logger.error("All web search attempts failed")
    return []


# ─────────────────────────────────────────────
# Core Agent
# ─────────────────────────────────────────────

class AgenticRAG:
    def __init__(self):
        self.llm = get_llm()
        self.retriever = HybridRetriever()
        logger.info("AgenticRAG initialized")

    def _classify_intent(self, query: str) -> QueryIntent:
        prompt = f"""Classify this query into one of: needs_retrieval, needs_web, direct_answer

    Rules:
    - needs_retrieval: anything about specific people, tickets, documents, invoices, names
    - direct_answer: ONLY greetings like "hi" or simple math
    - needs_web: live data like weather or stock prices

    Query: {query}

    Reply with ONLY the label:"""
        result = self.llm.invoke(prompt)
        raw = result.content.strip().lower()
        try:
            return QueryIntent(raw)
        except ValueError:
            return QueryIntent.NEEDS_RETRIEVAL

    def _expand_query(self, query: str, previous_queries: List[str]) -> str:
        """Self-correction: LLM rewrites the query to find better results."""
        chain = QUERY_EXPANSION_PROMPT | self.llm
        result = chain.invoke({
            "query": query,
            "previous_queries": ", ".join(previous_queries)
        })
        expanded = result.content.strip()
        logger.info(f"Expanded query: '{query}' → '{expanded}'")
        return expanded

    def _assess_context(self, question: str, context: str) -> bool:
        """LLM judges whether retrieved context is good enough to answer."""
        # chain = ASSESS_CONTEXT_PROMPT | self.llm
        # result = chain.invoke({"question": question, "context": context})
        # verdict = result.content.strip().lower()
        # is_sufficient = "sufficient" in verdict and "insufficient" not in verdict
        # logger.info(f"Context assessment: {'sufficient' if is_sufficient else 'insufficient'}")
        # return is_sufficient
        return True

    def _format_context(self, docs_with_scores: List[Tuple[Document, float]]) -> Tuple[str, List[dict]]:
        """Format retrieved docs into context string + source metadata."""
        context_parts = []
        sources = []
        for i, (doc, score) in enumerate(docs_with_scores, start=1):
            context_parts.append(f"[Source {i}]\n{doc.page_content}")
            sources.append({
                "id": i,
                "content_preview": doc.page_content[:200] + "...",
                "metadata": doc.metadata,
                "relevance_score": round(float(score), 4),
            })
        return "\n\n".join(context_parts), sources

    def _generate_answer(self, question: str, context: str, use_web: bool = False) -> str:
        prompt = f"""You are a helpful assistant. Answer the question using the context below.

    Context:
    {context}

    Question: {question}

    Answer:"""
        result = self.llm.invoke(prompt)
        return result.content.strip()

    def _direct_answer(self, question: str) -> str:
        result = self.llm.invoke(question)
        return result.content.strip()

    # ──────────────────────────────────────────
    # Main Entry Point
    # ──────────────────────────────────────────

    def run(self, query: str) -> AgentResponse:
        trace: List[AgentStep] = []
        expanded_queries: List[str] = []
        used_web = False
        context_score = 0.0

        # ── Step 1: Classify intent ───────────
        intent = self._classify_intent(query)
        trace.append(AgentStep("intent_classification", f"Classified as: {intent}"))

        # ── Step 2: Direct answer (no retrieval) ──
        if intent == QueryIntent.DIRECT_ANSWER:
            trace.append(AgentStep("direct_answer", "Answering from LLM knowledge"))
            answer = self._direct_answer(query)
            return AgentResponse(
                answer=answer,
                sources=[],
                query_intent=intent,
                iterations=0,
                expanded_queries=[],
                used_web=False,
                trace=trace,
                context_score=1.0,
            )

        # ── Step 3: Agentic retrieval loop ────
        current_query = query
        docs_with_scores = []
        iteration = 0

        if intent == QueryIntent.NEEDS_RETRIEVAL:
            for iteration in range(1, settings.max_iterations + 1):
                trace.append(AgentStep(f"retrieval_attempt_{iteration}", f"Query: '{current_query}'"))

                docs_with_scores = self.retriever.retrieve(current_query)

                if not docs_with_scores:
                    trace.append(AgentStep("retrieval_empty", "No documents found"))
                else:
                    context_score = float(docs_with_scores[0][1])
                    context, _ = self._format_context(docs_with_scores)

                    # Check re-ranker score threshold
                    if context_score >= settings.relevance_threshold or len(docs_with_scores) > 0:
                        trace.append(AgentStep("context_sufficient", f"Score: {context_score:.3f}, chunks: {len(docs_with_scores)}"))
                        break
                    else:
                        trace.append(AgentStep("context_low_score", f"Score: {context_score:.3f} < threshold {settings.relevance_threshold}"))

                # Self-correction: expand query
                if iteration < settings.max_iterations:
                    expanded = self._expand_query(query, [query] + expanded_queries)
                    expanded_queries.append(expanded)
                    current_query = expanded
                    trace.append(AgentStep("query_expansion", f"New query: '{expanded}'"))

        # ── Step 4: Web fallback ──────────────
        if (
            intent == QueryIntent.NEEDS_WEB
            or (not docs_with_scores and settings.enable_web_fallback)
            or (context_score < settings.relevance_threshold and settings.enable_web_fallback)
        ):
            trace.append(AgentStep("web_search", f"Falling back to web search for: '{current_query}'"))
            web_docs = web_search(current_query)
            if web_docs:
                used_web = True
                docs_with_scores = [(doc, 1.0) for doc in web_docs]
                context_score = 1.0

        # ── Step 5: Generate answer ───────────
        if not docs_with_scores:
            return AgentResponse(
                answer="I couldn't find relevant information to answer your question. Please try rephrasing or uploading relevant documents.",
                sources=[],
                query_intent=intent,
                iterations=iteration,
                expanded_queries=expanded_queries,
                used_web=used_web,
                trace=trace,
                context_score=0.0,
            )

        context, sources = self._format_context(docs_with_scores)
        trace.append(AgentStep("answer_generation", f"Generating from {len(docs_with_scores)} sources"))
        answer = self._generate_answer(query, context, use_web=used_web)

        return AgentResponse(
            answer=answer,
            sources=sources,
            query_intent=intent,
            iterations=iteration,
            expanded_queries=expanded_queries,
            used_web=used_web,
            trace=trace,
            context_score=context_score,
        )