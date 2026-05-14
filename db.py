from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from config import CHROMA_PATH, EMBED_MODEL, OLLAMA_BASE_URL


def get_embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)


def get_vectorstore():
    return Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embeddings())


def list_sources() -> list[str]:
    """Return sorted list of unique source filenames in the vector store."""
    vs = get_vectorstore()
    result = vs.get(include=["metadatas"])
    sources = {m.get("source", "") for m in result["metadatas"] if m.get("source")}
    return sorted(sources)


def delete_source(source: str) -> int:
    """Delete all chunks belonging to a source file. Returns number of chunks deleted."""
    vs = get_vectorstore()
    result = vs.get(where={"source": source}, include=["metadatas"])
    ids = result["ids"]
    if ids:
        vs.delete(ids=ids)
    return len(ids)


def collection_size() -> int:
    """Return total number of chunks stored."""
    vs = get_vectorstore()
    return vs._collection.count()
