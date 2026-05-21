import chromadb
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from config import CHROMA_PATH, EMBED_MODEL, OLLAMA_BASE_URL, DEFAULT_COLLECTION


def get_embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)


def get_vectorstore(collection_name: str = DEFAULT_COLLECTION):
    return Chroma(
        collection_name=collection_name,
        persist_directory=CHROMA_PATH,
        embedding_function=get_embeddings(),
    )


def _client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


def list_collections() -> list[str]:
    """Return all collection names that exist in the persistent store."""
    names = [c.name for c in _client().list_collections()]
    if DEFAULT_COLLECTION not in names:
        names.append(DEFAULT_COLLECTION)
    return sorted(names)


def create_collection(name: str) -> None:
    _client().get_or_create_collection(name)


def drop_collection(name: str) -> None:
    try:
        _client().delete_collection(name)
    except Exception:
        pass


def list_sources(collection_name: str = DEFAULT_COLLECTION) -> list[str]:
    """Return sorted list of unique source filenames in the collection."""
    vs = get_vectorstore(collection_name)
    result = vs.get(include=["metadatas"])
    sources = {m.get("source", "") for m in result["metadatas"] if m.get("source")}
    return sorted(sources)


def delete_source(source: str, collection_name: str = DEFAULT_COLLECTION) -> int:
    """Delete all chunks belonging to a source file. Returns number of chunks deleted."""
    vs = get_vectorstore(collection_name)
    result = vs.get(where={"source": source}, include=["metadatas"])
    ids = result["ids"]
    if ids:
        vs.delete(ids=ids)
    return len(ids)


def collection_size(collection_name: str = DEFAULT_COLLECTION) -> int:
    vs = get_vectorstore(collection_name)
    return vs._collection.count()


def get_all_documents(collection_name: str = DEFAULT_COLLECTION):
    """Return all chunks as LangChain Documents (used to build BM25)."""
    from langchain_core.documents import Document
    vs = get_vectorstore(collection_name)
    result = vs.get(include=["documents", "metadatas"])
    docs = []
    for content, meta in zip(result["documents"], result["metadatas"]):
        docs.append(Document(page_content=content, metadata=meta or {}))
    return docs
