# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Prerequisites

Ollama must be running locally. Pull the required models before use:

```bash
ollama pull llama3.2
ollama pull gemma3
ollama pull nomic-embed-text
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
mkdir -p data
```

## Usage

```bash
# Web UI (recommended)
streamlit run app.py

# CLI: ingest PDFs from ./data into ChromaDB
python main.py ingest

# CLI: query the ingested documents
python main.py query "What is this document about?"
```

## Architecture

The pipeline has two phases:

**Ingest** (`ingest.py`): PDFs in `./data/` → `PyPDFLoader` → `RecursiveCharacterTextSplitter` → `OllamaEmbeddings(nomic-embed-text)` → `ChromaDB` (persisted at `./chroma_db/`)

**Query** (`query.py`): User question → ChromaDB retriever (top-4) → RAG prompt → `ChatOllama(llama3.2)` with `.with_fallbacks([ChatOllama(gemma3)])` → answer + source citations

All model names and paths are configurable via `.env` (see `.env.example`). `config.py` is the single source of truth for runtime settings.
