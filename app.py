import os
import re
import tempfile
import requests
import streamlit as st
from pathlib import Path

from config import (
    PRIMARY_MODEL,
    FALLBACK_MODEL,
    EMBED_MODEL,
    RETRIEVER_K,
    OLLAMA_BASE_URL,
    DEFAULT_COLLECTION,
    DATA_PATH,
)
from db import (
    list_sources,
    delete_source,
    collection_size,
    list_collections,
    create_collection,
    drop_collection,
)
from ingest import ingest_file, SUPPORTED_EXTENSIONS
from query import build_chain, _to_lc_history

st.set_page_config(page_title="RAG Demo", layout="wide", page_icon="🤖")

# ── Session state ─────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_collection" not in st.session_state:
    st.session_state.active_collection = DEFAULT_COLLECTION


@st.cache_resource(show_spinner="Loading RAG chain...")
def get_chain(collection_name: str):
    return build_chain(collection_name)


# ── Ollama health check ───────────────────────────────────────────────────────

@st.cache_data(ttl=30)
def ollama_status():
    """Return (ok: bool, models: list[str], error: str | None)."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        r.raise_for_status()
        names = [m["name"].split(":")[0] for m in r.json().get("models", [])]
        return True, sorted(set(names)), None
    except Exception as e:
        return False, [], str(e)


def _safe_collection_name(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9_-]+", "-", name)
    name = name.strip("-_")
    return name or DEFAULT_COLLECTION


def _reset_chat():
    st.session_state.messages = []


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🤖 RAG Demo")

    # Health
    ok, available, err = ollama_status()
    if ok:
        st.success(f"Ollama OK · {len(available)} model(s)")
        required = {PRIMARY_MODEL, EMBED_MODEL}
        missing = [m for m in required if m not in available]
        if missing:
            st.warning(
                "Missing model(s): " + ", ".join(missing)
                + ".\nRun: `ollama pull " + " ".join(missing) + "`"
            )
    else:
        st.error(f"Cannot reach Ollama at {OLLAMA_BASE_URL}\n\n{err}")

    st.divider()

    # Collections
    st.subheader("📚 Collections")
    cols = list_collections()
    active = st.session_state.active_collection
    if active not in cols:
        active = DEFAULT_COLLECTION
        st.session_state.active_collection = active

    picked = st.selectbox(
        "Active collection",
        cols,
        index=cols.index(active),
        key="collection_picker",
    )
    if picked != st.session_state.active_collection:
        st.session_state.active_collection = picked
        _reset_chat()
        st.rerun()

    with st.expander("Manage collections"):
        new_name = st.text_input("New collection name", placeholder="e.g. manuals")
        if st.button("Create", use_container_width=True):
            clean = _safe_collection_name(new_name)
            if clean and clean not in cols:
                create_collection(clean)
                st.session_state.active_collection = clean
                _reset_chat()
                st.success(f"Created collection '{clean}'")
                st.rerun()
            else:
                st.warning("Invalid or duplicate name.")

        if active != DEFAULT_COLLECTION and st.button(
            f"Delete '{active}'", type="secondary", use_container_width=True
        ):
            drop_collection(active)
            st.session_state.active_collection = DEFAULT_COLLECTION
            get_chain.clear()
            _reset_chat()
            st.success(f"Deleted '{active}'")
            st.rerun()

    st.divider()

    # Upload
    st.subheader("📂 Knowledge base")
    upload_types = [e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)]
    uploaded = st.file_uploader(
        f"Upload a document into '{active}'",
        type=upload_types,
        label_visibility="collapsed",
    )
    if uploaded is not None:
        with st.spinner(f"Ingesting **{uploaded.name}**..."):
            suffix = Path(uploaded.name).suffix
            dest_dir = Path(DATA_PATH) / active
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / uploaded.name
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            try:
                os.replace(tmp_path, dest)
                n = ingest_file(str(dest), collection_name=active)
                get_chain.clear()
                st.success(f"Ingested **{uploaded.name}** ({n} chunks)")
            except Exception as e:
                st.error(str(e))
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    # Sources
    sources = list_sources(active)
    total = collection_size(active)

    if sources:
        st.caption(f"{len(sources)} document(s) · {total} chunks")
        for src in sources:
            name = Path(src).name
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"📄 {name}")
            if col2.button("✕", key=f"del_{active}_{src}", help=f"Remove {name}"):
                with st.spinner(f"Removing {name}..."):
                    deleted = delete_source(src, collection_name=active)
                    get_chain.clear()
                st.success(f"Removed {name} ({deleted} chunks)")
                st.rerun()
    else:
        st.info("No documents in this collection yet.")

    st.divider()
    if st.button("🧹 Clear chat history", use_container_width=True):
        _reset_chat()
        st.rerun()

    st.caption(f"**Model:** {PRIMARY_MODEL} → {FALLBACK_MODEL} (fallback)")
    st.caption(f"**Embedding:** {EMBED_MODEL}")
    st.caption(f"**Retriever k:** {RETRIEVER_K} (hybrid + rerank)")

# ── Main: Chat ────────────────────────────────────────────────────────────────

st.title(f"💬 Chat · `{st.session_state.active_collection}`")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.caption(f"📄 {Path(s['source']).name} — page {s['page']}")

if prompt := st.chat_input("Ask a question about your documents..."):
    active = st.session_state.active_collection
    if not list_sources(active):
        st.warning(f"Collection '{active}' is empty. Upload a document first.")
        st.stop()

    history_for_chain = _to_lc_history(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_text = ""
        sources = []
        try:
            chain, _ = get_chain(active)
            stream = chain.stream({"input": prompt, "chat_history": history_for_chain})
            for chunk in stream:
                if "answer" in chunk:
                    full_text += chunk["answer"]
                    placeholder.markdown(full_text + "▌")
                if "context" in chunk and not sources:
                    seen = set()
                    for doc in chunk["context"]:
                        key = (
                            doc.metadata.get("source", ""),
                            doc.metadata.get("page", ""),
                        )
                        if key not in seen:
                            seen.add(key)
                            sources.append({"source": key[0], "page": key[1]})
            placeholder.markdown(full_text)
        except requests.ConnectionError:
            full_text = f"Cannot connect to Ollama at {OLLAMA_BASE_URL}."
            placeholder.error(full_text)
        except Exception as e:
            full_text = f"Error: {e}"
            placeholder.error(full_text)

        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.caption(f"📄 {Path(s['source']).name} — page {s['page']}")

    st.session_state.messages.append(
        {"role": "assistant", "content": full_text, "sources": sources}
    )
