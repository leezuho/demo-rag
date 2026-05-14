from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from config import PRIMARY_MODEL, FALLBACK_MODEL, RETRIEVER_K, OLLAMA_BASE_URL
from db import get_vectorstore

PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using only the context below.
If the context does not contain enough information, say so honestly.

Context:
{context}

Question: {question}

Answer:"""


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain():
    retriever = get_vectorstore().as_retriever(search_kwargs={"k": RETRIEVER_K})

    primary_llm = ChatOllama(model=PRIMARY_MODEL, base_url=OLLAMA_BASE_URL)
    fallback_llm = ChatOllama(model=FALLBACK_MODEL, base_url=OLLAMA_BASE_URL)
    llm = primary_llm.with_fallbacks([fallback_llm])

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever


def query(question: str):
    chain, retriever = build_chain()

    print(f"\nQuestion: {question}\n")
    print("Answer:")
    answer = chain.invoke(question)
    print(answer)

    sources = retriever.invoke(question)
    if sources:
        print("\nSources:")
        seen = set()
        for doc in sources:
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
        print("Usage: python query.py \"your question\"")
        sys.exit(1)
    query(" ".join(sys.argv[1:]))
