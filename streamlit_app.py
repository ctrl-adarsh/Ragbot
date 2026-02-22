"""
Streamlit UI for Agentic RAG
Run with: streamlit run streamlit_app.py
"""

import sys
import os
# Ensure the project root is in the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import tempfile
import time
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

/* Background */
.stApp {
    background: #0a0a0f;
    color: #e8e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f0f1a;
    border-right: 1px solid #1e1e2e;
}
[data-testid="stSidebar"] * {
    color: #e8e8f0 !important;
}

/* Header */
.rag-header {
    padding: 2rem 0 1.5rem 0;
    border-bottom: 1px solid #1e1e2e;
    margin-bottom: 2rem;
}
.rag-title {
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #7c6af7 0%, #a78bfa 50%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    line-height: 1;
}
.rag-subtitle {
    font-size: 0.85rem;
    color: #6b6b8a;
    margin-top: 0.4rem;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.05em;
}

/* Chat messages */
.msg-user {
    background: #13131f;
    border: 1px solid #1e1e2e;
    border-radius: 12px 12px 4px 12px;
    padding: 1rem 1.2rem;
    margin: 0.75rem 0;
    margin-left: 15%;
    color: #e8e8f0;
    font-size: 0.95rem;
    line-height: 1.6;
}
.msg-assistant {
    background: #0f0f1a;
    border: 1px solid #252538;
    border-left: 3px solid #7c6af7;
    border-radius: 4px 12px 12px 12px;
    padding: 1rem 1.2rem;
    margin: 0.75rem 0;
    margin-right: 5%;
    color: #e8e8f0;
    font-size: 0.95rem;
    line-height: 1.6;
}
.msg-label {
    font-size: 0.7rem;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.08em;
    margin-bottom: 0.5rem;
    font-weight: 600;
}
.msg-label-user { color: #38bdf8; }
.msg-label-assistant { color: #7c6af7; }

/* Meta chips */
.meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.8rem;
}
.chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    letter-spacing: 0.05em;
    font-weight: 500;
}
.chip-intent  { background: #1a1a2e; color: #a78bfa; border: 1px solid #2d2d4a; }
.chip-iter    { background: #1a2a1a; color: #4ade80; border: 1px solid #2a3a2a; }
.chip-score   { background: #2a1a1a; color: #f87171; border: 1px solid #3a2a2a; }
.chip-web     { background: #1a2a2a; color: #38bdf8; border: 1px solid #2a3a3a; }

/* Sources */
.sources-header {
    font-size: 0.7rem;
    font-family: 'JetBrains Mono', monospace;
    color: #4b4b6a;
    letter-spacing: 0.1em;
    margin-top: 0.8rem;
    margin-bottom: 0.3rem;
    text-transform: uppercase;
}
.source-item {
    background: #13131f;
    border: 1px solid #1e1e2e;
    border-radius: 6px;
    padding: 0.5rem 0.7rem;
    margin: 0.2rem 0;
    font-size: 0.75rem;
    color: #8888a8;
    font-family: 'JetBrains Mono', monospace;
}
.source-score {
    color: #7c6af7;
    font-weight: 600;
}

/* Trace */
.trace-item {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    padding: 0.3rem 0.6rem;
    border-left: 2px solid #2d2d4a;
    margin: 0.2rem 0;
    color: #6b6b8a;
}
.trace-step { color: #a78bfa; }

/* Upload zone */
.upload-zone {
    border: 2px dashed #2d2d4a;
    border-radius: 12px;
    padding: 2rem;
    text-align: center;
    background: #0f0f1a;
    margin: 1rem 0;
}

/* Doc pill */
.doc-pill {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #13131f;
    border: 1px solid #1e1e2e;
    border-radius: 8px;
    padding: 0.6rem 0.8rem;
    margin: 0.3rem 0;
    font-size: 0.8rem;
}
.doc-name { color: #a78bfa; font-family: 'JetBrains Mono', monospace; }
.doc-meta { color: #4b4b6a; font-size: 0.7rem; }

/* Status banner */
.status-ok  { background:#0d1f0d; border:1px solid #1a3a1a; color:#4ade80; border-radius:8px; padding:0.6rem 1rem; font-size:0.82rem; font-family:'JetBrains Mono',monospace; }
.status-err { background:#1f0d0d; border:1px solid #3a1a1a; color:#f87171; border-radius:8px; padding:0.6rem 1rem; font-size:0.82rem; font-family:'JetBrains Mono',monospace; }

/* Input */
.stTextInput > div > div > input,
.stTextArea textarea {
    background: #13131f !important;
    border: 1px solid #252538 !important;
    color: #e8e8f0 !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
}
.stTextInput > div > div > input:focus,
.stTextArea textarea:focus {
    border-color: #7c6af7 !important;
    box-shadow: 0 0 0 2px rgba(124,106,247,0.15) !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #7c6af7, #5b4fd6) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Divider */
hr { border-color: #1e1e2e !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #0a0a0f; }
::-webkit-scrollbar-thumb { background: #2d2d4a; border-radius: 2px; }

/* Hide streamlit default elements */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingested_docs" not in st.session_state:
    st.session_state.ingested_docs = []
if "agent" not in st.session_state:
    st.session_state.agent = None
if "show_trace" not in st.session_state:
    st.session_state.show_trace = False


# ── Lazy agent loader ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_agent():
    from app.agents.rag_agent import AgenticRAG
    return AgenticRAG()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 1rem 0 0.5rem 0;">
        <div style="font-size:1.1rem;font-weight:800;letter-spacing:-0.02em;color:#a78bfa;">🧠 Agentic RAG</div>
        <div style="font-size:0.7rem;color:#4b4b6a;font-family:'JetBrains Mono',monospace;margin-top:0.2rem;">DOCUMENT INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Document Upload ──
    st.markdown("<div style='font-size:0.75rem;font-weight:700;letter-spacing:0.08em;color:#6b6b8a;text-transform:uppercase;margin-bottom:0.8rem;'>📁 Documents</div>", unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Upload PDF, TXT, or DOCX files to index",
    )

    if uploaded_files:
        if st.button("⚡ Index Documents", use_container_width=True):
            from app.core.ingestion import ingest_file

            progress = st.progress(0)
            status_placeholder = st.empty()

            for i, uploaded_file in enumerate(uploaded_files):
                # Skip already ingested
                if uploaded_file.name in [d["name"] for d in st.session_state.ingested_docs]:
                    continue

                status_placeholder.markdown(
                    f"<div class='status-ok'>⏳ Indexing {uploaded_file.name}...</div>",
                    unsafe_allow_html=True
                )

                ext = Path(uploaded_file.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                try:
                    result = ingest_file(tmp_path)

                    # Reload BM25 in agent if loaded
                    try:
                        agent = load_agent()
                        agent.retriever.reload_bm25()
                    except Exception:
                        pass

                    st.session_state.ingested_docs.append({
                        "name": uploaded_file.name,
                        "chunks": result["chunks_created"],
                        "pages": result["pages_loaded"],
                    })
                    status_placeholder.markdown(
                        f"<div class='status-ok'>✓ {uploaded_file.name} — {result['chunks_created']} chunks</div>",
                        unsafe_allow_html=True
                    )
                except Exception as e:
                    status_placeholder.markdown(
                        f"<div class='status-err'>✗ {uploaded_file.name}: {str(e)[:60]}</div>",
                        unsafe_allow_html=True
                    )
                finally:
                    os.unlink(tmp_path)

                progress.progress((i + 1) / len(uploaded_files))
                time.sleep(0.3)

            progress.empty()
            time.sleep(1)
            status_placeholder.empty()
            st.rerun()

    # ── Indexed docs list ──
    if st.session_state.ingested_docs:
        st.markdown(f"<div style='font-size:0.7rem;color:#4b4b6a;font-family:JetBrains Mono,monospace;margin:0.8rem 0 0.4rem 0;'>{len(st.session_state.ingested_docs)} INDEXED</div>", unsafe_allow_html=True)
        for doc in st.session_state.ingested_docs:
            st.markdown(f"""
            <div class='doc-pill'>
                <span class='doc-name'>📄 {doc['name'][:22]}{'...' if len(doc['name'])>22 else ''}</span>
                <span class='doc-meta'>{doc['chunks']} chunks</span>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # ── Settings ──
    st.markdown("<div style='font-size:0.75rem;font-weight:700;letter-spacing:0.08em;color:#6b6b8a;text-transform:uppercase;margin-bottom:0.8rem;'>⚙️ Settings</div>", unsafe_allow_html=True)

    st.session_state.show_trace = st.toggle("Show agent trace", value=st.session_state.show_trace)

    web_fallback = st.toggle("Web search fallback", value=True)

    st.divider()

    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="rag-header">
    <div class="rag-title">Agentic RAG</div>
    <div class="rag-subtitle">hybrid retrieval · self-correction · gemini-powered</div>
</div>
""", unsafe_allow_html=True)

# ── Empty state ──
if not st.session_state.messages:
    col1, col2, col3 = st.columns(3)
    cards = [
        ("📄", "Upload documents", "Drop PDFs, DOCX, or TXT files in the sidebar to index them"),
        ("🔍", "Ask anything", "The agent retrieves, self-corrects, and cites sources"),
        ("🌐", "Web fallback", "Falls back to live web search if documents are insufficient"),
    ]
    for col, (icon, title, desc) in zip([col1, col2, col3], cards):
        with col:
            st.markdown(f"""
            <div style="background:#0f0f1a;border:1px solid #1e1e2e;border-radius:12px;padding:1.5rem;text-align:center;height:140px;">
                <div style="font-size:1.8rem;margin-bottom:0.5rem;">{icon}</div>
                <div style="font-weight:700;font-size:0.9rem;color:#e8e8f0;margin-bottom:0.3rem;">{title}</div>
                <div style="font-size:0.75rem;color:#4b4b6a;line-height:1.5;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

# ── Chat history ──
chat_container = st.container()
with chat_container:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"""
            <div class="msg-user">
                <div class="msg-label msg-label-user">YOU</div>
                {msg["content"]}
            </div>
            """, unsafe_allow_html=True)
        else:
            resp = msg.get("response")
            answer_html = msg["content"].replace("\n", "<br>")

            # Meta chips
            chips = ""
            if resp:
                intent_label = str(resp.get("query_intent", "")).replace("QueryIntent.", "").replace("_", " ")
                chips += f"<span class='chip chip-intent'>⚡ {intent_label}</span>"
                chips += f"<span class='chip chip-iter'>↺ {resp.get('iterations', 0)} iter</span>"
                score = resp.get('context_score', 0)
                chips += f"<span class='chip chip-score'>◎ {score:.2f} score</span>"
                if resp.get("used_web"):
                    chips += "<span class='chip chip-web'>🌐 web</span>"
                if resp.get("expanded_queries"):
                    chips += f"<span class='chip chip-intent'>🔄 {len(resp['expanded_queries'])} expansions</span>"

            # Sources
            sources_html = ""
            if resp and resp.get("sources"):
                sources_html = "<div class='sources-header'>SOURCES</div>"
                for s in resp["sources"][:3]:
                    preview = s.get("content_preview", "")[:90]
                    score_val = s.get("relevance_score", 0)
                    sources_html += f"<div class='source-item'><span class='source-score'>[{s['id']}] {score_val:.3f}</span> · {preview}...</div>"

            # Trace
            trace_html = ""
            if st.session_state.show_trace and resp and resp.get("trace"):
                trace_html = "<div class='sources-header' style='margin-top:0.8rem;'>AGENT TRACE</div>"
                for t in resp["trace"]:
                    trace_html += f"<div class='trace-item'><span class='trace-step'>{t['step']}</span> → {t['detail']}</div>"

            st.markdown(f"""
            <div class="msg-assistant">
                <div class="msg-label msg-label-assistant">AGENT</div>
                {answer_html}
                <div class="meta-row">{chips}</div>
                {sources_html}{trace_html}
            </div>
            """, unsafe_allow_html=True)


# ── Chat input ────────────────────────────────────────────────────────────────
query = st.chat_input("Ask a question about your documents...")

if query:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})

    with st.spinner(""):
        try:
            agent = load_agent()
            response = agent.run(query)

            response_dict = {
                "query_intent": str(response.query_intent),
                "iterations": response.iterations,
                "context_score": response.context_score,
                "used_web": response.used_web,
                "expanded_queries": response.expanded_queries,
                "sources": response.sources,
                "trace": [{"step": t.step, "detail": t.detail} for t in response.trace],
            }

            st.session_state.messages.append({
                "role": "assistant",
                "content": response.answer,
                "response": response_dict,
            })

        except Exception as e:
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"⚠️ Error: {str(e)}",
                "response": None,
            })

    st.rerun()