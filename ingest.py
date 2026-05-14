import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from config import CHROMA_PATH, DATA_PATH, CHUNK_SIZE, CHUNK_OVERLAP
from db import get_embeddings


def load_pdfs(data_path: str):
    pdf_files = glob.glob(os.path.join(data_path, "**/*.pdf"), recursive=True)
    pdf_files += glob.glob(os.path.join(data_path, "*.pdf"))
    pdf_files = list(set(pdf_files))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in '{data_path}'. Drop some PDFs there and try again.")

    documents = []
    for path in pdf_files:
        print(f"  Loading: {path}")
        loader = PyPDFLoader(path)
        documents.extend(loader.load())

    return documents


def ingest():
    print(f"Looking for PDFs in '{DATA_PATH}'...")
    documents = load_pdfs(DATA_PATH)
    print(f"Loaded {len(documents)} page(s) from {len(set(d.metadata['source'] for d in documents))} file(s).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunk(s).")

    print("Embedding with Ollama...")
    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=CHROMA_PATH,
    )

    print(f"Stored {len(chunks)} chunk(s) in ChromaDB at '{CHROMA_PATH}'.")
    return len(chunks)


def ingest_file(filepath: str) -> int:
    """Ingest a single PDF file into ChromaDB."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    loader = PyPDFLoader(filepath)
    chunks = splitter.split_documents(loader.load())

    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=CHROMA_PATH,
    )
    return len(chunks)


if __name__ == "__main__":
    ingest()
