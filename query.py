from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import FlashrankRerank
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from config import (
    PRIMARY_MODEL,
    FALLBACK_MODEL,
    RETRIEVER_K,
    ENSEMBLE_FETCH_K,
    BM25_WEIGHT,
    VECTOR_WEIGHT,
    OLLAMA_BASE_URL,
    DEFAULT_COLLECTION,
)
from db import get_vectorstore, get_all_documents


ANSWER_PROMPT = """You are a helpful assistant. Answer the user's question using only the context below.
If the context does not contain enough information, say so honestly.

Context:
{context}"""

CONDENSE_PROMPT = (
    "Given the conversation so far and the user's latest question, "
    "rewrite the question as a standalone query that can be understood "
    "without the chat history. If the question is already standalone, return it as-is."
)


def _build_retriever(collection_name: str):
    """Hybrid (BM25 + vector) retriever wrapped with FlashRank re-ranking."""
    vs = get_vectorstore(collection_name)
    vector_retriever = vs.as_retriever(search_kwargs={"k": ENSEMBLE_FETCH_K})

    docs = get_all_documents(collection_name)
    if docs:
        bm25 = BM25Retriever.from_documents(docs)
        bm25.k = ENSEMBLE_FETCH_K
        base = EnsembleRetriever(
            retrievers=[bm25, vector_retriever],
            weights=[BM25_WEIGHT, VECTOR_WEIGHT],
        )
    else:
        base = vector_retriever

    reranker = FlashrankRerank(top_n=RETRIEVER_K)
    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=base,
    )


def _build_llm():
    primary = ChatOllama(model=PRIMARY_MODEL, base_url=OLLAMA_BASE_URL)
    fallback = ChatOllama(model=FALLBACK_MODEL, base_url=OLLAMA_BASE_URL)
    return primary.with_fallbacks([fallback])


def build_chain(collection_name: str = DEFAULT_COLLECTION):
    """Build a history-aware RAG chain. Returns (chain, retriever)."""
    retriever = _build_retriever(collection_name)
    llm = _build_llm()

    condense_prompt = ChatPromptTemplate.from_messages([
        ("system", CONDENSE_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware = create_history_aware_retriever(llm, retriever, condense_prompt)

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", ANSWER_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    qa_chain = create_stuff_documents_chain(llm, answer_prompt)

    chain = create_retrieval_chain(history_aware, qa_chain)
    return chain, retriever


def _to_lc_history(messages: list[dict]):
    """Convert UI message dicts to LangChain message tuples."""
    history = []
    for m in messages:
        role = m.get("role")
        content = m.get("content", "")
        if role in ("user", "human"):
            history.append(("human", content))
        elif role in ("assistant", "ai"):
            history.append(("ai", content))
    return history


def query(question: str, collection_name: str = DEFAULT_COLLECTION):
    chain, _ = build_chain(collection_name)
    print(f"\nQuestion: {question}\n")
    print("Answer:")
    result = chain.invoke({"input": question, "chat_history": []})
    answer = result["answer"]
    print(answer)

    contexts = result.get("context", [])
    if contexts:
        print("\nSources:")
        seen = set()
        for doc in contexts:
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            key = (src, page)
            if key not in seen:
                seen.add(key)
                print(f"  - {src} (page {page})")
    return answer


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print('Usage: python query.py "your question"')
        sys.exit(1)
    query(" ".join(sys.argv[1:]))
