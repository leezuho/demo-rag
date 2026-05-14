import argparse


def main():
    parser = argparse.ArgumentParser(description="Local RAG demo with Ollama + ChromaDB")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest", help="Load PDFs from ./data and store embeddings in ChromaDB")

    query_parser = subparsers.add_parser("query", help="Ask a question against the ingested documents")
    query_parser.add_argument("question", nargs="+", help="The question to ask")

    args = parser.parse_args()

    if args.command == "ingest":
        from ingest import ingest
        ingest()

    elif args.command == "query":
        from query import query
        question = " ".join(args.question)
        query(question)


if __name__ == "__main__":
    main()
