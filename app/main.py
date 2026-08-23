"""
FastAPI entrypoint for the RAG-Based Document Q&A Assistant.

Endpoints:
  POST   /upload            -> upload a PDF/TXT, chunk + embed + index it
  POST   /ask                -> ask a question, optionally scoped to a document_id
  GET    /documents          -> list currently indexed documents
  DELETE /documents/{id}     -> remove a document and its chunks
  GET    /health              -> basic health check
"""
import os
import traceback

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.models import (
    UploadResponse, AskRequest, AskResponse, SourceChunk,
    DocumentListResponse, DocumentInfo, DeleteResponse,
)
from app.ingestion import ingest_document, save_upload, delete_document, list_documents
from app.rag_pipeline import answer_question

app = FastAPI(
    title="RAG Document Q&A Assistant",
    description="Upload documents and ask questions grounded in their content using RAG.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(settings.ALLOWED_EXTENSIONS)}",
        )

    file_bytes = await file.read()
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(status_code=400, detail=f"File too large ({size_mb:.1f}MB). Max {settings.MAX_FILE_SIZE_MB}MB.")

    saved_path = save_upload(file_bytes, file.filename)

    try:
        result = ingest_document(saved_path, file.filename)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {str(e)}")

    return UploadResponse(
        document_id=result["document_id"],
        filename=result["filename"],
        chunks_indexed=result["chunks_indexed"],
        message="Document indexed successfully.",
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        answer, retrieved_docs = answer_question(request.question, request.document_id)
    except RuntimeError as e:
        # e.g. missing API key
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {str(e)}")

    sources = [
        SourceChunk(
            document_id=d.metadata.get("document_id"),
            filename=d.metadata.get("filename"),
            chunk_index=d.metadata.get("chunk_index"),
            content_preview=(d.page_content[:200] + "...") if len(d.page_content) > 200 else d.page_content,
        )
        for d in retrieved_docs
    ]

    return AskResponse(answer=answer, sources=sources)


@app.get("/documents", response_model=DocumentListResponse)
def get_documents():
    docs = list_documents()
    return DocumentListResponse(documents=[DocumentInfo(**d) for d in docs])


@app.delete("/documents/{document_id}", response_model=DeleteResponse)
def remove_document(document_id: str):
    deleted = delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"No document found with id '{document_id}'")
    return DeleteResponse(document_id=document_id, message="Document deleted successfully.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
