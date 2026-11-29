"""Streamlit UI for RAG Document Search - Simple RAG vs ReAct Agent"""

import streamlit as st
from pathlib import Path
import sys
import time

# Add src to path
sys.path.append(str(Path(__file__).parent))

from rag_doc_search.config.config import Config
from rag_doc_search.document_ingestion.document_processor import DocumentProcessor
from rag_doc_search.vectorstore.vectorstore import VectorStore
from rag_doc_search.graph_builder.graph_builder import GraphBuilder

# Page configuration
st.set_page_config(
    page_title="RAG Document Search",
    page_icon="🔍",
    layout="wide",
)

# Less empty space at the top 
st.markdown("""
<style>
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
    }
    [data-testid="stSidebarUserContent"],
    [data-testid="stSidebarContent"] {
        padding-top: 0.5rem !important;
    }
    [data-testid="stSidebarHeader"] {
        height: 2rem;
        padding: 0.5rem 1rem 0 1rem;
    }
    header[data-testid="stHeader"] {
        height: 2rem;
        background: transparent;
    }
    hr {
        margin: 0.5rem 0 !important;
    }
</style>
""", unsafe_allow_html=True)

MODES = {
    "Simple RAG": "simple",
    "ReAct Agent": "agent",
}

MODE_HELP = {
    "simple": "Always searches your documents and answers ONLY from them. Fast and predictable.",
    "agent": "Decides which tool to use: your documents or Wikipedia. Slower, more flexible.",
}


# ---------------------------------------------------------------------------
# Cached building blocks
# ---------------------------------------------------------------------------

@st.cache_resource
def load_components():
    """Load LLM, documents and FAISS once (shared by both modes)."""
    llm = Config.get_llm()
    doc_processor = DocumentProcessor(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
    )
    vector_store = VectorStore(embedding_model=Config.EMBEDDING_MODEL)

    documents = doc_processor.process_urls(Config.DEFAULT_URLS)
    vector_store.create_vectorstore(documents, k=Config.RETRIEVER_K)

    # Count chunks per source (shown in the sidebar)
    sources = {}
    for d in documents:
        src = d.metadata.get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1

    return llm, vector_store.get_retriever(), len(documents), sources


@st.cache_resource
def build_system(mode: str):
    """Build one graph per mode, reusing the same LLM and retriever."""
    llm, retriever, _, _ = load_components()
    graph_builder = GraphBuilder(retriever=retriever, llm=llm, mode=mode)
    graph_builder.build()
    return graph_builder


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def show_sources(result: dict):
    """Show the real sources: tool results (agent) or retrieved chunks (simple RAG)."""
    tool_sources = result.get("tool_sources", [])

    if tool_sources:
        for i, src in enumerate(tool_sources, 1):
            st.text_area(
                f"Source {i} — tool: {src['tool']}",
                src["content"][:10000] + "...",
                height=160,
                disabled=True,
                #key=f"tool_src_{i}",
            )
    else:
        for i, doc in enumerate(result.get("retrieved_docs", []), 1):
            st.text_area(
                f"Document {i} — {doc.metadata.get('source', 'unknown')}",
                doc.page_content[:10000] + "...",
                height=160,
                disabled=True,
                #key=f"doc_src_{i}",
            )


def tools_used(result: dict) -> str:
    """Return a short label with the tools the agent used."""
    tool_sources = result.get("tool_sources", [])
    if not tool_sources:
        return "documents"
    names = sorted({s["tool"] for s in tool_sources})
    return ", ".join(names)

def short_name(src: str) -> str:
    """Short label for a source: last part of the URL or the file name."""
    if src.startswith("http"):
        return src.rstrip("/").split("/")[-1]
    return Path(src).name

# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main():
    if "history" not in st.session_state:
        st.session_state.history = []

    # Load shared components (once)
    try:
        with st.spinner("Loading documents and building the index..."):
            _, _, num_chunks, sources = load_components()
    except Exception as e:
        st.error(f"Failed to initialize: {e}")
        st.stop()

    # ----- Sidebar -----
    with st.sidebar:
        st.header("⚙️ Settings")
        mode_label = st.radio("Answer engine", list(MODES.keys()))
        mode = MODES[mode_label]
        st.caption(MODE_HELP[mode])

        st.divider()
        st.subheader("📚 Knowledge base")
        st.metric("Chunks loaded", num_chunks)
        lines = [f"{n} chunks · {short_name(src)}" for src, n in sources.items()]
        st.caption("  \n".join(lines))
        
        st.divider()
        st.caption(f"LLM: `{Config.LLM_MODEL}`")
        st.caption(f"Embeddings: `{Config.EMBEDDING_MODEL}`")


    rag_system = build_system(mode)

    # ----- Main area -----
    #st.title("🔍 RAG Document Search")
    st.markdown("### 🔍 RAG Document Search")
    st.caption(
        "Ask questions about the loaded documents and see where each answer comes from · "
        "Made by **Edilberto Matos** · [GitHub](https://github.com/pcsiemat/rag-end-doc-search)"
    )
    with st.form("search_form"):
        question = st.text_input(
            "Your question",
            placeholder="How many layers does the encoder have?",
        )
        submit = st.form_submit_button("🔍 Search", use_container_width=True)

    if submit and question:
        with st.spinner(f"Thinking with {mode_label}..."):
            start_time = time.time()
            try:
                result = rag_system.run(question)
            except Exception as e:
                st.error(f"Something went wrong while answering: {type(e).__name__}. Please try again.")
                print(f"ERROR: {e}")
                st.stop()
            elapsed = time.time() - start_time

        used = tools_used(result) if mode == "agent" else "documents"

        # Metrics row
        c1, c2, c3 = st.columns(3)
        c1.metric("Engine", mode_label)
        c2.metric("Response time", f"{elapsed:.2f} s")
        c3.metric("Source", used)

        st.markdown("### 💡 Answer")
        st.success(result["answer"])

        with st.expander("📄 Sources used", expanded=False):
            show_sources(result)

        st.session_state.history.append({
            "question": question,
            "answer": result["answer"],
            "time": elapsed,
            "mode": mode_label,
            "source": used,
        })

    # ----- History -----
    if st.session_state.history:
        st.divider()
        st.markdown("### 📜 Recent searches")
        for item in reversed(st.session_state.history[-5:]):
            st.markdown(f"**Q:** {item['question']}")
            st.markdown(f"**A:** {item['answer'][:200]}...")
            st.caption(f"{item['mode']} · {item['time']:.2f} s · source: {item['source']}")


if __name__ == "__main__":
    main()