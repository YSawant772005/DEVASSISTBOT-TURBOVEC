# DevAssist TurboVec â€” Programming-Specific Assistant with RAG

DevAssist TurboVec is a local, single-user programming documentation assistant. Upload your own technical documentation (`PDF`, `TXT`, or `Markdown`), index it locally with **TurboVec 4-bit quantized `IdMapIndex`** + exact float32 re-scoring, and ask programming questions answered via a **Groq-hosted LLM** streamed token-by-token over WebSockets.

```text
Browser (Vue 3 + TypeScript SPA)          FastAPI (uvicorn, 1 worker)
â”œâ”€â”€ Documents / Examples / Settings  â”€â”€â–º  POST /upload -> extract -> chunk(500/50) -> TurboVec IdMapIndex (4-bit)
â””â”€â”€ Chat workspace                   â”€â”€â–º  WS /ws/chat  -> programming guardrail -> retrieve top-3 + exact rescore -> Groq stream
```

---

## Problem Statement & Product Decisions

- **Problem:** General AI chats hallucinate library APIs or lack private/version-specific documentation, while full enterprise RAG stacks require Docker, Postgres, and heavy infrastructure just to query one SDK manual.
- **Zero-Infra Local Scope:** Intentionally scoped with **no database, no auth, and no Docker** (`1` uvicorn worker, in-memory session state) so developers can launch it in seconds via `start-demo.ps1` / `start-demo.bat`.
- **FAISS -> TurboVec Upgrade (`backend/app/services/vector_store.py`):** Replaced FAISS with TurboVec's 4-bit quantized `IdMapIndex` (`BIT_WIDTH = 4`), using monotonic `uint64` chunk IDs for safe incremental document deletion (`add_with_ids` / `remove`) and exact float32 inner-product re-scoring over the shortlist to preserve cosine-ranking fidelity.
- **Server-Side Key Safety & Guardrails:** `GROQ_API_KEY` remains strictly in `backend/.env` (never shipped to the Vue bundle), and a centralized system prompt keeps responses focused on programming topics with graceful rate-limit handling.

## Quick Start

### 1. Backend (Python 3.11)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # Add GROQ_API_KEY
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (Node.js 20+)
```powershell
cd frontend
npm install
npm run dev                   # Opens http://localhost:5173
```

Or launch both together on Windows using `.\start-demo.ps1` / `start-demo.bat`.

## Endpoints & Protocol

- `GET /health` â€” Reports embedding model readiness, Groq key configuration, and indexed chunk count.
- `POST /upload` â€” Multipart upload (`.pdf`, `.txt`, `.md`, max 5 MB), 500-char / 50-overlap chunking, `all-MiniLM-L6-v2` 384-d embeddings.
- `GET /documents` & `DELETE /documents/{doc_id}` â€” List and safely remove documents from the TurboVec index.
- `WS /ws/chat` â€” Streams `status`, `sources`, `token`, `done`, and `error` events keyed by `request_id`, supporting mid-stream cancellation.

## Tests & Verification

- **Backend (`backend/tests/`):** Covers chunking, upload limits, policy guardrails, WebSocket streaming, provider error states, and TurboVec `IdMapIndex` integration (`test_turbovec_store.py`).
- **Frontend (`frontend/tests/`):** Vitest suite covering stores, markdown/code rendering, and socket client behavior.

## Known Limitations

- Document index and chat history are transient (in-memory only; restarting the backend clears uploaded docs).
- Scanned image-only PDFs without embedded text are rejected with a clear error message.


## My Role & Product Decisions (@YSawant772005)

- **What I Owned:** Product scoping, vector-search upgrade, security boundaries, and testing.
- **Built for Zero Friction:** Scoped as a simple 1-command local tool (no Docker or external database needed) so developers can upload SDK docs and start asking questions in seconds.
- **Protecting Answer Quality:** When switching from FAISS to 4-bit compressed `TurboVec` search, I added an exact math re-check on the top matches (`vector_store.py`) so faster search wouldn't lower answer quality.
