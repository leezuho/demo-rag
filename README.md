# Demo RAG

A local Retrieval-Augmented Generation (RAG) demo with a web UI. Upload PDFs, manage your knowledge base, and chat with your documents — all running on your machine with no cloud API required.

## Tech Stack

| Layer | Technology |
|---|---|
| **UI** | Streamlit |
| **Orchestration** | LangChain |
| **LLM** | Ollama — `llama3.2` (primary) → `gemma3` (fallback) |
| **Embeddings** | Ollama — `nomic-embed-text` |
| **Vector store** | ChromaDB (local persistence) |
| **Document loader** | pypdf |

## How It Works

```
PDFs → chunk → embed (nomic-embed-text) → ChromaDB
                                               ↓
question → retrieve top-4 chunks → prompt → Ollama (llama3.2 → gemma3 fallback) → answer
```

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running

Pull the required models:

```bash
ollama pull llama3.2
ollama pull gemma3
ollama pull nomic-embed-text
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # optional: tweak model names or paths
mkdir -p data
```

## Usage

### Web UI (recommended)

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Upload PDFs from the sidebar, then chat in the main window. Documents can be removed individually from the sidebar.

### CLI

**1. Add PDFs** — copy files into `./data/`

**2. Ingest**

```bash
python main.py ingest
```

**3. Query**

```bash
python main.py query "What is this document about?"
```

## Configuration

All settings can be overridden in `.env`:

| Variable | Default | Description |
|---|---|---|
| `PRIMARY_MODEL` | `llama3.2` | Primary Ollama model |
| `FALLBACK_MODEL` | `gemma3` | Fallback if primary fails |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `RETRIEVER_K` | `4` | Number of chunks retrieved per query |
| `CHROMA_PATH` | `./chroma_db` | ChromaDB storage path |
| `DATA_PATH` | `./data` | PDF source folder |

## Project Structure

```
demo-rag/
├── data/           # Put your PDFs here
├── chroma_db/      # ChromaDB storage (auto-created, git-ignored)
├── app.py          # Streamlit web UI
├── config.py       # All settings loaded from env
├── db.py           # ChromaDB helpers (list, delete, stats)
├── ingest.py       # PDF ingestion pipeline
├── query.py        # RAG query pipeline
├── main.py         # CLI entry point
└── .env.example    # Config reference
```
