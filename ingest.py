import os
import glob
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    BSHTMLLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHROMA_PATH, DATA_PATH, CHUNK_SIZE, CHUNK_OVERLAP, DEFAULT_COLLECTION
from db import get_vectorstore

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}


def _loader_for(filepath: str):
    ext = Path(filepath).suffix.lower()
    if ext == ".pdf":
        return PyPDFLoader(filepath)
    if ext == ".docx":
        return Docx2txtLoader(filepath)
    if ext in {".txt", ".md"}:
        return TextLoader(filepath, encoding="utf-8")
    if ext in {".html", ".htm"}:
        return BSHTMLLoader(filepath)
    raise ValueError(f"Unsupported file type: {ext}")


def load_documents(data_path: str):
    files = []
    for ext in SUPPORTED_EXTENSIONS:
        files += glob.glob(os.path.join(data_path, f"**/*{ext}"), recursive=True)
        files += glob.glob(os.path.join(data_path, f"*{ext}"))
    files = sorted(set(files))

    if not files:
        raise FileNotFoundError(
            f"No supported files found in '{data_path}'. "
            f"Drop files with extensions {sorted(SUPPORTED_EXTENSIONS)} and try again."
        )

    documents = []
    for path in files:
        print(f"  Loading: {path}")
        documents.extend(_loader_for(path).load())
    return documents


def _split(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def ingest(collection_name: str = DEFAULT_COLLECTION) -> int:
    print(f"Looking for documents in '{DATA_PATH}'...")
    documents = load_documents(DATA_PATH)
    print(f"Loaded {len(documents)} page(s)/section(s).")

    chunks = _split(documents)
    print(f"Split into {len(chunks)} chunk(s).")

    print(f"Embedding with Ollama into collection '{collection_name}'...")
    vs = get_vectorstore(collection_name)
    vs.add_documents(chunks)

    print(f"Stored {len(chunks)} chunk(s) in ChromaDB at '{CHROMA_PATH}'.")
    return len(chunks)


def ingest_file(filepath: str, collection_name: str = DEFAULT_COLLECTION) -> int:
    """Ingest a single file into the given collection. Returns chunk count."""
    docs = _loader_for(filepath).load()
    chunks = _split(docs)
    vs = get_vectorstore(collection_name)
    vs.add_documents(chunks)
    return len(chunks)


if __name__ == "__main__":
    ingest()
