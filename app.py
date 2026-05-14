import os
import tempfile
import streamlit as st
from pathlib import Path

from config import PRIMARY_MODEL, FALLBACK_MODEL, RETRIEVER_K
from db import list_sources, delete_source, collection_size
from ingest import ingest_file
from query import build_chain, format_docs

st.set_page_config(page_title="RAG Demo", layout="wide", page_icon="🤖")

# ── Session state ─────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []


@st.cache_resource(show_spinner="Loading RAG chain...")
def get_chain():
    return build_chain()


# ── Sidebar: Knowledge Base ───────────────────────────────────────────────────

with st.sidebar:
    st.title("📂 Knowledge Base")

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")
    if uploaded is not None:
        with st.spinner(f"Ingesting **{uploaded.name}**..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            try:
                n = ingest_file(tmp_path)
                # Rename temp file to original name so metadata source looks clean
                dest = Path("data") / uploaded.name
                dest.parent.mkdir(exist_ok=True)
                os.rename(tmp_path, dest)
                # Re-ingest with correct source path
                ingest_file(str(dest))
                get_chain.clear()
                st.success(f"Ingested **{uploaded.name}** ({n} chunks)")
            except Exception as e:
                st.error(str(e))
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    st.divider()

    sources = list_sources()
    total = collection_size()

    if sources:
        st.caption(f"{len(sources)} document(s) · {total} chunks")
        for src in sources:
            name = Path(src).name
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"📄 {name}")
            if col2.button("✕", key=f"del_{src}", help=f"Remove {name}"):
                with st.spinner(f"Removing {name}..."):
                    deleted = delete_source(src)
                    get_chain.clear()
                st.success(f"Removed {name} ({deleted} chunks)")
                st.rerun()
    else:
        st.info("No documents yet. Upload a PDF above.")

    st.divider()
    st.caption(f"**Model:** {PRIMARY_MODEL} → {FALLBACK_MODEL} (fallback)")
    st.caption(f"**Retriever k:** {RETRIEVER_K}")

# ── Main: Chat ────────────────────────────────────────────────────────────────

st.title("🤖 RAG Chat")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.caption(f"📄 {Path(s['source']).name} — page {s['page']}")

if prompt := st.chat_input("Ask a question about your documents..."):
    if not list_sources():
        st.warning("Upload and ingest a PDF first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                chain, retriever = get_chain()
                answer = chain.invoke(prompt)
                raw_sources = retriever.invoke(prompt)
                seen = set()
                sources = []
                for doc in raw_sources:
                    key = (doc.metadata.get("source", ""), doc.metadata.get("page", ""))
                    if key not in seen:
                        seen.add(key)
                        sources.append({"source": key[0], "page": key[1]})
            except Exception as e:
                answer = f"Error: {e}"
                sources = []

        st.markdown(answer)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.caption(f"📄 {Path(s['source']).name} — page {s['page']}")

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
