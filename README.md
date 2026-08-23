# RAG-Based Document Q&A Assistant

A Retrieval-Augmented Generation system that answers questions over uploaded
documents (PDF/TXT) by embedding and indexing document chunks in ChromaDB,
retrieving relevant context with LangChain, and generating grounded answers
with a Groq-hosted LLM. Exposed as a REST API with FastAPI, containerized
with Docker.

## Stack
- **Python + LangChain** — orchestrates the retrieval + generation pipeline
- **ChromaDB** — persistent vector store for document chunks
- **sentence-transformers (all-MiniLM-L6-v2)** — local embeddings, no API key needed
- **Groq (Llama 3.1 8B Instant)** — fast, free-tier LLM for answer generation
- **FastAPI** — REST API layer
- **Docker / docker-compose** — containerized deployment

## How it works
1. `POST /upload` — a PDF/TXT is loaded, split into overlapping chunks,
   embedded, and stored in ChromaDB tagged with a unique `document_id`.
2. `POST /ask` — the question is embedded and used to semantically search
   ChromaDB (optionally scoped to one `document_id`). The top-matching
   chunks are inserted into a prompt as grounding context, and Groq
   generates an answer constrained to that context — minimizing hallucination.
3. `GET /documents` / `DELETE /documents/{id}` — manage what's indexed.

---

## Setup (local, without Docker)

### 1. Get a free Groq API key
Go to https://console.groq.com/keys, sign up, and create a key.

### 2. Install dependencies
```
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment
Copy `.env.example` to `.env` and paste in your Groq key:
```
copy .env.example .env
```
Then edit `.env` and set `GROQ_API_KEY=your_actual_key`.

### 4. Run the API
```
py -m uvicorn app.main:app --reload
```
The API will be live at http://localhost:8000
Interactive docs (Swagger UI) at http://localhost:8000/docs

### 5. Test it
In a second terminal:
```
py test_api.py path\to\your\document.pdf
```
Or just use the Swagger UI at `/docs` to upload a file and ask questions.

---

## Setup (Docker)

### 1. Configure environment
Same as above — create `.env` from `.env.example` with your Groq key.

### 2. Build and run
```
docker compose up --build
```
The API will be live at http://localhost:8000 — same endpoints as above.
Uploaded files and the vector DB persist to your local `uploads/` and
`chroma_db/` folders via volume mounts.

---

## API Reference

| Method | Endpoint              | Description                                   |
|--------|-----------------------|------------------------------------------------|
| GET    | `/health`             | Health check                                    |
| POST   | `/upload`             | Upload a PDF/TXT, chunk + embed + index it     |
| POST   | `/ask`                | Ask a question (optionally scoped to a doc)    |
| GET    | `/documents`          | List all indexed documents                     |
| DELETE | `/documents/{id}`     | Delete a document and its chunks               |

### Example: `POST /ask`
```json
{
  "question": "What are the main findings in this report?",
  "document_id": "a1b2c3d4"
}
```
Response:
```json
{
  "answer": "The report finds that...",
  "sources": [
    {
      "document_id": "a1b2c3d4",
      "filename": "report.pdf",
      "chunk_index": 3,
      "content_preview": "...the study concluded that..."
    }
  ]
}
```

## Notes / Design Decisions
- **Embeddings run locally** (sentence-transformers) so indexing never
  needs an API call or costs money — only the final answer generation
  step calls Groq.
- **document_id filtering** lets the same vector store hold multiple
  documents while keeping Q&A scoped to one at a time, or searched
  across all of them if `document_id` is omitted.
- **Grounding-only prompt**: the system prompt explicitly instructs the
  LLM to answer only from retrieved context and say so when it can't,
  which is what keeps hallucination down.
- Swappable vector store: `get_vectorstore()` in `app/ingestion.py` is
  the only place ChromaDB is wired in — replacing it with FAISS would
  only require changes in that one function.
