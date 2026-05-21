# Demo RAG

A local Retrieval-Augmented Generation (RAG) demo with a web UI. Upload documents, organise them into collections, and chat with your knowledge base — entirely on your machine, no cloud API required.

## Features

- 📄 **Multi-format ingestion** — PDF, DOCX, TXT, Markdown, HTML
- 📚 **Multi-collection** — separate knowledge bases per topic/project
- 🔎 **Hybrid retrieval** — BM25 + vector search, then re-ranked with FlashRank
- 💬 **Multi-turn chat** — history-aware retriever for follow-up questions
- ⚡ **Streaming responses** — tokens appear as they are generated
- 🩺 **Health check** — sidebar shows Ollama status and missing models
- 🐳 **Docker quickstart** — one command brings up Ollama + the app

## Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain |
| LLM | Ollama — `llama3.2` (primary) → `gemma3` (fallback) |
| Embeddings | Ollama — `nomic-embed-text` |
| Vector store | ChromaDB (local persistence) |
| Lexical retriever | BM25 (rank_bm25) |
| Re-ranker | FlashRank (CPU) |
| Loaders | pypdf, docx2txt, BeautifulSoup |

## How It Works

```
docs → chunk → embed (nomic-embed-text) → ChromaDB
                                              │
                          ┌───────────────────┴────────────────────┐
question + chat_history → │  BM25 ∪ Vector (top-10) → FlashRank   │
                          │  → top-4 chunks                        │
                          └───────────────────┬────────────────────┘
                                              ↓
                            prompt → Ollama (llama3.2 → gemma3 fallback) → answer
```

## Quick start — Docker (recommended)

```bash
docker compose up -d
bash scripts/pull-models.sh    # one-time: pull llama3.2, gemma3, nomic-embed-text
```

Open <http://localhost:8501>.

To stop:

```bash
docker compose down            # keeps data
docker compose down -v         # also wipes Ollama model volume
```

## Quick start — Local Python

Prerequisites: Python 3.10+, [Ollama](https://ollama.com) running.

```bash
ollama pull llama3.2
ollama pull gemma3
ollama pull nomic-embed-text

pip install -r requirements.txt
cp .env.example .env           # optional: tweak model names or paths
mkdir -p data

streamlit run app.py
```

## CLI

```bash
# Ingest all files under ./data into the default collection
python main.py ingest

# Ask a question against the default collection
python main.py query "What is this document about?"
```

The CLI uses the `default` collection. The web UI lets you create and switch collections.

## User Manual

Hướng dẫn từng bước để sử dụng app sau khi đã chạy `streamlit run app.py` (hoặc `docker compose up`).

### 1. Kiểm tra trạng thái Ollama

Khi mở app, **sidebar bên trái** sẽ hiện:

- ✅ `Ollama OK · N model(s)` — sẵn sàng dùng.
- ⚠️ `Missing model(s): ...` — chạy lệnh `ollama pull <tên-model>` được gợi ý ngay bên dưới.
- ❌ `Cannot reach Ollama at ...` — Ollama chưa chạy. Bật bằng `ollama serve` (local) hoặc `docker compose up ollama` (Docker).

### 2. Quản lý Collection (knowledge base)

Mỗi **collection** là một knowledge base riêng — ví dụ tách theo dự án, theo chủ đề, hoặc theo loại tài liệu.

- **Chọn collection đang dùng**: dùng dropdown `Active collection` ở sidebar.
- **Tạo mới**: mở mục `Manage collections` → nhập tên (chỉ chữ thường, số, `-`, `_`) → bấm **Create**.
- **Xoá**: chọn collection cần xoá → mở `Manage collections` → bấm **Delete '<tên>'**. (Không xoá được collection `default`.)
- **Lưu ý**: khi đổi collection, lịch sử chat sẽ được reset để tránh nhầm context.

### 3. Upload tài liệu

1. Chọn collection muốn nạp tài liệu vào.
2. Ở mục `Knowledge base`, kéo-thả hoặc bấm chọn file. Hỗ trợ: **PDF, DOCX, TXT, MD, HTML**.
3. App tự động:
   - Lưu file vào `data/<collection>/`
   - Tách thành chunk (mặc định 1000 ký tự, overlap 200)
   - Embed bằng `nomic-embed-text` và lưu vào ChromaDB
4. Khi xong, hiện `Ingested <tên file> (N chunks)`.

Mỗi file đã nạp xuất hiện ở danh sách bên dưới với nút `✕` để xoá khỏi knowledge base (không xoá file gốc trong `data/`).

### 4. Đặt câu hỏi (chat)

1. Gõ câu hỏi vào ô `Ask a question about your documents...` ở dưới cùng → Enter.
2. App sẽ:
   - Lấy top-10 chunk liên quan từ **BM25 + vector search**
   - Dùng **FlashRank** rerank xuống top-4
   - Gửi vào LLM `llama3.2` (hoặc fallback `gemma3`) và **stream** câu trả lời từng token
3. Bên dưới câu trả lời có expander **Sources** — click để xem file + số trang được trích dẫn.

### 5. Hội thoại nhiều lượt (multi-turn)

App nhớ context trong cùng session, nên có thể hỏi tiếp bằng đại từ:

> **You:** Tóm tắt chương 3 của tài liệu A.
> **Assistant:** ...
> **You:** Phần đó liên quan gì đến chương 5?  ← app hiểu "phần đó" = chương 3

- Bấm **🧹 Clear chat history** ở sidebar để bắt đầu lại từ đầu.
- Đổi collection cũng tự động clear chat.

### 6. Mẹo dùng hiệu quả

- **Câu hỏi cụ thể** cho kết quả tốt hơn câu chung chung. Thay vì "Tài liệu này nói gì?", hãy hỏi "Quy trình phê duyệt hợp đồng gồm những bước nào?".
- **Trích dẫn nguồn**: luôn mở Sources để xác minh — RAG có thể hiểu sai khi context không đủ.
- **Câu trả lời "không đủ thông tin"**: hệ thống được prompt để trả lời thành thật khi context thiếu. Nếu gặp, thử:
  - Upload thêm tài liệu liên quan
  - Tăng `RETRIEVER_K` trong `.env` (vd. lên 6-8)
  - Hỏi lại với keyword khớp hơn với nội dung tài liệu
- **Tài liệu lớn**: chia nhỏ thành nhiều file giúp BM25 và retriever phân biệt tốt hơn.
- **Performance**: lần hỏi đầu tiên sau khi khởi động app sẽ chậm (FlashRank tải model ~100 MB lần đầu); các lần sau rất nhanh.

### 7. Sử dụng qua CLI (không cần UI)

```bash
# Bỏ tài liệu vào ./data rồi ingest
python main.py ingest

# Hỏi
python main.py query "Câu hỏi của bạn"
```

CLI chỉ làm việc với collection `default`.

### 8. Xử lý sự cố nhanh

| Triệu chứng | Cách xử lý |
|---|---|
| Sidebar báo `Cannot reach Ollama` | Bật Ollama (`ollama serve`) hoặc kiểm tra `OLLAMA_BASE_URL` trong `.env` |
| Báo `Missing model(s)` | Chạy `ollama pull <tên-model>` theo gợi ý |
| Trả lời chậm / treo | Kiểm tra `ollama ps`, model đang chạy có thể quá lớn — đổi `PRIMARY_MODEL` sang model nhẹ hơn |
| Upload lỗi format | Kiểm tra extension thuộc PDF/DOCX/TXT/MD/HTML. File scan không OCR sẽ không đọc được text |
| Câu trả lời lạc đề | Bấm **Clear chat history** để loại bỏ context cũ gây nhiễu |
| Muốn reset hoàn toàn | Xoá thư mục `chroma_db/` và `data/` rồi khởi động lại app |

---

## Configuration

All settings can be overridden in `.env`:

| Variable | Default | Description |
|---|---|---|
| `PRIMARY_MODEL` | `llama3.2` | Primary Ollama model |
| `FALLBACK_MODEL` | `gemma3` | Fallback if primary fails |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `CHROMA_PATH` | `./chroma_db` | ChromaDB storage path |
| `DATA_PATH` | `./data` | Source folder for ingestion |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `RETRIEVER_K` | `4` | Final number of chunks after re-ranking |
| `ENSEMBLE_FETCH_K` | `10` | Chunks fetched from each retriever before re-rank |
| `BM25_WEIGHT` | `0.4` | Weight of BM25 in the ensemble |
| `VECTOR_WEIGHT` | `0.6` | Weight of vector search in the ensemble |
| `DEFAULT_COLLECTION` | `default` | Name of the default collection |

## Project Structure

```
demo-rag/
├── data/                    # Source documents (per-collection subdirs)
├── chroma_db/               # ChromaDB storage (auto-created, git-ignored)
├── scripts/
│   └── pull-models.sh       # One-off model pull inside Docker
├── app.py                   # Streamlit web UI
├── config.py                # All settings, loaded from env
├── db.py                    # ChromaDB helpers, collection management
├── ingest.py                # Multi-format ingestion pipeline
├── query.py                 # Hybrid + rerank + history-aware RAG chain
├── main.py                  # CLI entry point
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

## Tips

- **Empty collection on first run** — Create a new collection from the sidebar before uploading.
- **Switching collections clears the chat** — Chat history is per-session and reset on collection switch.
- **Slow first answer** — FlashRank downloads its model on first use (≈100 MB); subsequent answers are fast.
- **Ollama not reachable** — The sidebar shows a clear error. In Docker, the app uses `http://ollama:11434` automatically.
