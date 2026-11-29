# 🚀 Ultimate RAG Framework (2026 Edition)

[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Release](https://img.shields.io/badge/release-v1.2.0-009688.svg)](https://github.com/Taitv01/rag-framework-2026)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![Vietnamese NLP](https://img.shields.io/badge/NLP-Vietnamese_Aware-red.svg)](https://huggingface.co/BAAI/bge-m3)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Ultimate RAG Framework** là bộ công cụ Python toàn diện cho việc xây dựng, đánh giá và triển khai các hệ thống **Retrieval-Augmented Generation (RAG)** hiện đại. 

Hệ thống được tối ưu hóa đặc biệt cho **Tiếng Việt**, hỗ trợ đa dạng pipeline RAG (Naive, Advanced, Agentic, Graph, Adaptive, Cross-Story), cơ chế **tự động cập nhật file Markdown theo hash SHA-256**, cùng khả năng **Real-time SSE Streaming** và **Langfuse Tracing** đạt chuẩn Production.

---

## 🌟 Tính Năng Nổi Bật (Key Capabilities)

### 1. 🇻🇳 Tối Ưu Hóa Ngôn Ngữ Tiếng Việt (Vietnamese NLP Engine)
- **Embedding Models**: Hỗ trợ mặc định `BAAI/bge-m3` (1024d), `keepitreal/vietnamese-sbert` (768d), `bkai-foundation-models/vietnamese-bi-encoder`.
- **Vietnamese Reranker**: Tích hợp `AITeamVN/Vietnamese_Reranker` & `Qwen/Qwen3-Reranker-0.6B`.
- **Word Segmentation**: Tách từ Tiếng Việt chuyên sâu với `underthesea` (xử lý từ ghép "Thạch_Sanh", "đại_bàng").

### 2. ⚡ Real-Time SSE Streaming & Production API
- **Server-Sent Events (SSE)**: API `/query/stream` phản hồi câu trả lời theo thời gian thực (chunk-by-chunk) cho trải nghiệm người dùng tương tác tức thì.
- **Ox AI API chuyên biệt**: `/ox/chat`, `/ox/analyze`, `/ox/analyze/url` luôn dùng `stealth/ox-alpha`; có thể kết hợp context và citation từ kho RAG.
- **RESTful Endpoints**: `/query`, `/query/stream`, `/query/multimodal`, `/ox/*`, `/documents` (thêm, liệt kê, xoá), `/ingest`, `/search`, `/health`, `/ready`.
- **Rate Limiting & Authentication**: Giới hạn tần suất truy cập sliding-window và xác thực API-Key.

### 3. 📂 Thư Mục Markdown Refresh Tự Động (SHA-256 Incremental Ingestion)
- Tự động quét thư mục `.md`, tính toán hash SHA-256 cho từng file.
- **Chỉ cập nhật/thêm mới/xóa các file bị thay đổi** mà không cần index lại toàn bộ cơ sở dữ liệu.
- Phù hợp cho kho tri thức sống (living knowledge base): báo cáo, ghi chú MMO, tài liệu vận hành, kịch bản sáng tác.

### 4. 🧩 Đa Dạng RAG Pipelines (Multi-Pipeline Architecture)
- **Naive RAG**: Pipeline RAG cơ bản, siêu nhanh.
- **Advanced RAG**: Hybrid Search (Dense Vector + BM25) + Reranking + Parent-Child Chunking + Thẻ tài liệu (mỗi tài liệu một bản tóm tắt do LLM viết lúc index, cho câu hỏi trải trên nhiều tài liệu) + Semantic Cache + HyDE.
- **Agentic RAG**: AI Agents tự động đánh giá độ liên quan của tài liệu, chấm điểm ảo giác (hallucination) và viết lại câu hỏi (query rewrite).
- **Graph RAG**: Đồ thị tri thức do LLM trích lúc index (thực thể, quan hệ, cộng đồng Louvain kèm báo cáo); lúc query không gọi thêm LLM. Tắt mặc định, bật bằng `ENABLE_GRAPH=true` (extra `graph`).
- **Adaptive RAG**: Tự động phân loại độ phức tạp câu hỏi (Simple/Medium/Complex) để định tuyến pipeline tối ưu nhất.
- **Cross-Story RAG**: Tìm kiếm motif, so sánh nhân vật và phân tích bài học đạo đức trong kho truyện cổ tích/tiểu thuyết.

### 5. 📚 Thư Viện Tri Thức Thông Minh & OCR Chuyển Đổi (Smart Library & OCR Engine)
- **Tự động phân loại tài liệu (Auto-Classification)**: Tự động phân bổ file vào các danh mục thư viện (`Cổ tích / Kịch bản`, `Báo cáo / Tài chính`, `Học tập / Nghiên cứu`, `Vận hành / MMO`, `Tài liệu Scan / OCR`, `Chung`).
- **Trích xuất chữ từ ảnh & PDF Scan (OCR Engine)**: Đọc file ảnh (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`) và PDF dạng scan ảnh bằng PyTesseract / EasyOCR / Pillow với thuật toán làm sạch dấu Tiếng Việt.
- **Library Manifest & Tagging**: Quản lý kho tri thức tại `library/` với file `.rag_library_manifest.json` theo dõi metadata, tóm tắt tự động, và tìm kiếm theo tag.

### 6. 📊 Production Tracing & Monitoring (Langfuse & Docker)
- **Langfuse Integration** (SDK 4, extra `monitoring`): mỗi request là một trace; các bước rewrite, retrieve,
  rerank, grade, generate nằm bên trong, mỗi lời gọi LLM ghi model và số token để Langfuse tính chi phí.
  Không có Langfuse thì `query_detailed()` vẫn trả `steps` kèm thời gian từng bước.
- **Graceful Fallback**: Tự động chuyển sang ghi log nội bộ mượt mà khi không cấu hình khóa Langfuse.
- **Containerization**: `docker-compose.yml` sẵn sàng với 3 dịch vụ: FastAPI Server (`rag-api`), Qdrant Vector Store (`rag-qdrant`), và Redis Cache (`rag-redis`).

---

## 🏗️ Cấu Trúc Dự Án (Project Layout)

```text
D:\RAG/
├── src/
│   ├── api/             # FastAPI REST Server & SSE Streaming endpoints
│   ├── core/            # Loaders, Splitters, Embeddings, Retrievers, Vietnamese NLP, Markdown Indexer
│   ├── rag/             # Naive, Advanced, Agentic, Graph, Adaptive, và Cross-Story RAG pipelines
│   ├── agents/          # Retrieval, Grading, Hallucination, và Query Rewrite Agents
│   ├── story/           # Consistency Checker, Character Manager, World Builder cho truyện dài
│   ├── monitoring/      # Langfuse Tracer & Metrics Collector
│   ├── evaluation/      # RAG metrics, golden-set benchmark (retrieval + câu trả lời)
│   └── utils/           # Semantic Cache, Config loader, Logging
├── docs/                # Tài liệu chi tiết & hướng dẫn triển khai
├── evals/               # Bộ câu hỏi chuẩn + corpus + baseline (fairy_tales/)
├── examples/            # Ví dụ mã nguồn có thể chạy trực tiếp
├── scripts/             # eval.py: chạy benchmark và so sánh với baseline
├── tests/               # Bộ test suite tự động (200+ test cases, chạy trên CI)
├── Dockerfile           # Docker multi-stage build definition
├── docker-compose.yml   # Multi-service deployment (API + Qdrant + Redis)
├── PHASES.md            # Lộ trình phát triển qua từng giai đoạn
├── pyproject.toml       # Quản lý dependencies & cấu hình dự án
└── README.md            # Tài liệu hướng dẫn sử dụng
```

---

## ⚙️ Cài Đặt & Cấu Hình (Installation & Setup)

### 1. Khởi Tạo Môi Trường Python

```powershell
# Tạo môi trường ảo
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cập nhật pip & cài đặt dependencies
py -m pip install --upgrade pip
py -m pip install -e ".[dev,api,local-models]"
```

Phần lõi (`pip install -e .`) gồm LangChain, Qdrant client, FAISS, BM25, loader tài liệu và NLP tiếng Việt, **không kéo torch**. Vector store mặc định là **Qdrant**: không có `QDRANT_URL` thì Qdrant chạy nhúng và lưu dữ liệu trong `PERSIST_DIRECTORY` (mặc định `data/vector_store`), nên khởi động lại không mất index. Các tính năng nặng hoặc tùy chọn cài qua extras:

| Extra | Dùng cho |
|-------|----------|
| `local-models` | Embedding HuggingFace (mặc định `BAAI/bge-m3`) và reranker cross-encoder (kéo theo torch) |
| `chroma` | Vector store ChromaDB (`qdrant` vẫn nhận nhưng Qdrant đã nằm trong phần lõi) |
| `api` / `ui` | FastAPI server / Gradio UI |
| `ocr` | OCR ảnh và PDF scan (pytesseract, Pillow, pdf2image) |
| `monitoring` | Langfuse tracing |
| `web` / `graph` | Web search fallback / GraphRAG (networkx; Neo4j để lưu graph) |
| `eval` | RAGAS, DeepEval (bộ đánh giá có sẵn trong `src.evaluation` không cần) |
| `dev` | pytest, ruff, mypy... |
| `all` | Tất cả các extra ở trên |

Docker dùng `requirements.txt` (lõi + `local-models,qdrant,chroma,monitoring,api,web,graph`).

### 2. Cấu Hình Biến Môi Trường (`.env.local`)

Tạo file `.env.local` tại thư mục gốc dự án (file này được Git phớt lờ để bảo vệ bí mật):

```dotenv
# API Keys
OPENAI_API_KEY=sk-your-openai-api-key
ANTHROPIC_API_KEY=your-anthropic-api-key

# Ox Alpha qua OpenRouter
# OPENROUTER_API_KEY=sk-or-v1-your-openrouter-key
# OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
# OX_MODEL=stealth/ox-alpha
# OX_TEMPERATURE=1.0

# Tracing (Tùy chọn)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com

# Server & Auth Settings
ENABLE_API_AUTH=false
# Set API_KEYS to a freshly generated random admin key before enabling auth.
CORS_ORIGINS=http://localhost:3000,http://localhost:8000
MAX_MULTIMODAL_FILES=4
MAX_MULTIMODAL_TOTAL_SIZE_MB=50
```

---

## 💡 Hướng Dẫn Sử Dụng Nhanh (Quick Start)

### 1. Cập Nhật Thư Mục Markdown (Incremental Ingestion)

```python
from src.rag import AdvancedRAG

# Khởi tạo Advanced RAG với Hybrid Search
rag = AdvancedRAG(retrieval_method="hybrid")

# Quét và cập nhật thư mục Markdown (chỉ index file thêm mới hoặc sửa đổi)
result = rag.refresh_markdown_directory(r"D:\path\to\your\markdown_folder")
print("Kết quả refresh:", result)

# Truy vấn dữ liệu
answer = rag.query("Các số liệu mới nhất trong tài liệu là gì?")
print("Trả lời:", answer)
```

### 2. Sử Dụng Cross-Story RAG Cho Truyện Cổ Tích / Truyện Dài

```python
from src.rag import CrossStoryRAG

cross_rag = CrossStoryRAG()

# Tìm kiếm motif cổ tích trong kho dữ liệu
motifs = cross_rag.find_motifs("con vật biết nói", top_k=2)
print("Motifs tìm thấy:", motifs)

# So sánh 2 nhân vật
comparison = cross_rag.compare_characters("Thạch Sanh", "Lý Thông")
print("So sánh nhân vật:", comparison)
```

### 3. Đọc File & Tự Động Phân Bổ Vào Thư Viện Tri Thức (Smart Library & OCR)

```python
from src.rag import NaiveRAG

rag = NaiveRAG()

# Đọc file/ảnh scan/PDF, tự động OCR và tự động phân bổ vào danh mục thư viện (library/<category>/...)
result = rag.ingest_to_library("path/to/scanned_document.png")
print("Đã phân bổ vào danh mục:", result["records"][0]["category"])
print("Đường dẫn trong thư viện:", result["records"][0]["library_path"])

# Tìm kiếm trong thư viện theo danh mục hoặc từ khóa
docs_co_tich = rag.library_manager.get_documents_by_category("cổ_tích_kịch_bản")
print("Thống kê danh mục thư viện:", rag.library_manager.list_library_categories())
```

### 4. Phân Tích Ảnh/Video Với Ox Alpha + RAG

Kiểm tra Ox đã được cấu hình (route này không gọi nhà cung cấp và không lộ API key):

```bash
curl "http://localhost:8000/ox/status"
```

Chat văn bản trực tiếp bằng Ox, có thể dùng context từ kho RAG:

```bash
curl -X POST "http://localhost:8000/ox/chat" \
  -H "Content-Type: application/json" \
  -d '{"question":"Tóm tắt số liệu doanh thu trong kho tài liệu","k":5,"use_retrieval":true}'
```

Upload file cục bộ; đặt `use_retrieval=true` để bổ sung context và citation từ tài liệu đã index:

```bash
curl -X POST "http://localhost:8000/ox/analyze" \
  -F "question=Đối chiếu biểu đồ trong ảnh với số liệu trong kho tài liệu" \
  -F "files=@chart.png;type=image/png" \
  -F "files=@demo.mp4;type=video/mp4" \
  -F "k=5" \
  -F "use_retrieval=true"
```

Với video lớn hoặc media đã có URL công khai, dùng endpoint URL để tránh base64 upload:

```bash
curl -X POST "http://localhost:8000/ox/analyze/url" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Tóm tắt diễn biến và đối chiếu với tài liệu liên quan",
    "media": [{"type": "video", "url": "https://example.com/demo.mp4"}],
    "k": 5,
    "use_retrieval": true
  }'
```

Định dạng upload: PNG, JPEG, WebP, GIF, MP4, MPEG, MOV và WebM. API không ghi file media xuống đĩa và không trả lại URL nhạy cảm trong response. Các endpoint tổng quát `/query/multimodal` và `/query/multimodal/url` vẫn được giữ để dùng model đa phương thức mặc định của pipeline.

> **Quyền riêng tư:** media và prompt được gửi tới OpenRouter/Ox Alpha để xử lý. Ox Alpha là stealth preview; không gửi dữ liệu bí mật nếu chính sách lưu trữ của nhà cung cấp không phù hợp với yêu cầu của bạn.

---

## 🌐 Triển Khai API Server & Real-Time Streaming

### 1. Chạy API Server Trực Tiếp (Local)

```powershell
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

* **Swagger UI Docs**: `http://localhost:8000/docs`
* **Health Check**: `http://localhost:8000/health`

### 2. Gọi API Streaming với SSE (cURL Example)

```bash
curl -X POST "http://localhost:8000/query/stream" \
     -H "Content-Type: application/json" \
     -d '{"question": "Tóm tắt quy trình xử lý Tiếng Việt trong RAG"}'
```

Sự kiện đầu tiên (`"status": "sources"`) chứa đúng các đoạn đã đưa vào prompt,
gắn nhãn `[S1]`, `[S2]`... như trong câu trả lời; sự kiện `done` liệt kê các nguồn
câu trả lời thực sự trích.

**Lọc theo metadata** (`/query`, `/query/stream`; với `/search` gửi body `{"filter": ...}`).
Giá trị là list thì khớp với bất kỳ phần tử nào:

```bash
curl -X POST "http://localhost:8000/query" -H "Content-Type: application/json"      -d '{"question": "Tấm gọi bống thế nào?", "filter": {"file_name": ["tam_cam.md", "tam_cam.pdf"]}}'
```

**Ingest chạy nền**: `/ingest` trả về job ngay (HTTP 202). Mỗi file được index theo
tên (`upload/<tên file>`), upload lại cùng tên thì thay bản cũ:

```bash
curl -X POST "http://localhost:8000/ingest" -F "files=@tam_cam.pdf"   # {"job_id": "...", "status": "queued", ...}
curl "http://localhost:8000/ingest/<job_id>"                           # queued | running | succeeded | failed
curl -X POST "http://localhost:8000/ingest?wait=true" -F "files=@tam_cam.pdf"  # chờ index xong
```

**Liệt kê và xoá tài liệu**: `GET /documents` trả về từng tài liệu đã index (nguồn, tên
file, số chunk, đã có thẻ hay chưa). `DELETE /documents` xoá các tài liệu khớp filter
metadata, cùng thẻ tài liệu và phần knowledge graph của chúng (404 nếu không tài liệu
nào khớp):

```bash
curl "http://localhost:8000/documents"
curl -X DELETE "http://localhost:8000/documents" -H "Content-Type: application/json" \
     -d '{"filter": {"file_name": "tam_cam.pdf"}}'
```

### 3. Chạy Bằng Docker Compose (Production)

```powershell
# Khởi động full-stack API + Qdrant + Redis
docker-compose up -d --build
```

---

## 🧪 Kiểm Thử Hệ Thống (Verification & Testing)

Chạy bộ kiểm thử tự động với `pytest`:

```powershell
# Kiểm tra biên dịch code
py -m compileall src tests

# Chạy toàn bộ unit test suite
py -m pytest -v

# Lint (bộ rule được cố định trong pyproject.toml)
py -m ruff check src tests examples scripts
```

Test không bao giờ đọc `.env` / `.env.local`: `tests/conftest.py` đặt `RAG_DISABLE_DOTENV=1` và xoá các biến môi trường giống secret. CI (`.github/workflows/ci.yml`) chạy ruff và pytest trên Python 3.11–3.13 với bản cài lõi nhẹ `.[dev,api]`.

### Đo chất lượng RAG (golden set)

Mọi thay đổi về retrieval hay generation đều phải so với baseline trong
`evals/fairy_tales/baselines/` (95 câu hỏi về truyện cổ tích và kịch bản Hồ Gươm):

```powershell
# Retrieval, không cần LLM (cần extra local-models; lần đầu tải khoảng 4,5 GB model)
py scripts/eval.py retrieval --device cpu --baseline evals/fairy_tales/baselines/retrieval.json
```

Chi tiết chỉ số và chế độ đo câu trả lời: [`evals/fairy_tales/README.md`](evals/fairy_tales/README.md).
Kết quả baseline và nhận định: [`docs/upgrade_plan_2026.md`](docs/upgrade_plan_2026.md).

---

## 📜 Giấy Phép & Đóng Góp (License)

Dự án được phát hành theo giấy phép **[MIT License](LICENSE)**.

- **GitHub Repository**: [https://github.com/Taitv01/rag-framework-2026.git](https://github.com/Taitv01/rag-framework-2026.git)
