# AI Advisors Lab — local MVP

Three assistants: Lawyer, Cofounder and PA. Shared stack: FastAPI, PostgreSQL, Ollama, local embeddings, RAG, conversation history, explicit memory, PA tasks and SSE streaming.

## Setup (Windows PowerShell)

1. Install Python 3.11+, PostgreSQL 15+ and Ollama.
2. Pull the local models:
```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
ollama list
```
3. In PostgreSQL Query Tool / psql:
```sql
CREATE DATABASE ai_advisors_lab;
```
4. Open PowerShell in the extracted project:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```
Set `YOUR_PASSWORD` in `DATABASE_URL` to your PostgreSQL password.
5. Start:
```powershell
uvicorn app:app --reload
```
6. Open http://127.0.0.1:8000/docs and http://127.0.0.1:8000/health.

## Test
Swagger `POST /api/chat`:
```json
{"assistant":"lawyer","message":"What should a startup consider before incorporation?"}
```
Allowed assistants: `lawyer`, `cofounder`, `pa`.

Upload a text PDF/TXT/MD to `POST /api/documents/upload`. Ask about its content to test RAG.
`POST /api/chat/stream` streams tokens as Server-Sent Events.
PA can create a local task from requests such as "Add a task to review the proposal". View tasks at `GET /api/tasks`.

## Endpoints
- GET `/health`
- POST `/api/chat`, POST `/api/chat/stream`
- GET `/api/conversations`, GET `/api/conversations/{id}`
- POST `/api/documents/upload`, GET `/api/documents`
- GET/POST `/api/tasks`, PATCH `/api/tasks/{id}/complete`
- GET/POST `/api/memories`, DELETE `/api/memories/{id}`

## Security scope
This is a development MVP, not production-ready. `X-User-ID` is a development identity header, not authentication. Before external use add verified authentication, tenant authorization/RLS, rate limits, encryption, secret management, backups and security testing. PII masking and prompt-injection detection are heuristic and incomplete. Retrieved documents are untrusted data. Lawyer output is general information, not legal advice. PA tasks are database records, not calendar reminders. No web search, email sending, legal filing, payment, or shell execution is enabled. Memory is explicit and user-manageable; it does not silently store every conversation. Embeddings are JSONB in PostgreSQL and cosine similarity is computed in Python; migrate to pgvector for scale. Scanned PDFs need OCR.
