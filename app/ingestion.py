"""
Handles loading documents, splitting them into chunks, and indexing them
into the persistent ChromaDB vector store.
"""
import os
import uuid
import shutil
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config import settings

# --- Embedding model is loaded once and reused across requests ---
_embeddings = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
    return _embeddings


def get_vectorstore() -> Chroma:
    """Returns a handle to the persistent Chroma collection."""
    return Chroma(
        collection_name="documents",
        embedding_function=get_embeddings(),
        persist_directory=settings.CHROMA_DIR,
    )


def _load_file(file_path: str) -> List[Document]:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader.load()


def ingest_document(file_path: str, original_filename: str) -> dict:
    """
    Loads a document, splits it into chunks, embeds them, and stores them
    in ChromaDB tagged with a unique document_id.

    Returns metadata about the ingested document.
    """
    document_id = str(uuid.uuid4())[:8]

    raw_docs = _load_file(file_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)

    if not chunks:
        raise ValueError("No extractable text found in the document.")

    # Attach metadata used later for filtering + citing sources
    for i, chunk in enumerate(chunks):
        chunk.metadata["document_id"] = document_id
        chunk.metadata["filename"] = original_filename
        chunk.metadata["chunk_index"] = i

    vectorstore = get_vectorstore()
    ids = [f"{document_id}_{i}" for i in range(len(chunks))]
    vectorstore.add_documents(chunks, ids=ids)

    return {
        "document_id": document_id,
        "filename": original_filename,
        "chunks_indexed": len(chunks),
    }


def delete_document(document_id: str) -> bool:
    """Deletes all chunks belonging to a document_id from ChromaDB."""
    vectorstore = get_vectorstore()
    existing = vectorstore.get(where={"document_id": document_id})
    if not existing["ids"]:
        return False
    vectorstore.delete(ids=existing["ids"])
    return True


def list_documents() -> List[dict]:
    """Returns a de-duplicated list of documents currently indexed."""
    vectorstore = get_vectorstore()
    all_items = vectorstore.get()
    seen = {}
    for metadata in all_items["metadatas"]:
        doc_id = metadata["document_id"]
        if doc_id not in seen:
            seen[doc_id] = {"document_id": doc_id, "filename": metadata["filename"], "chunks_indexed": 0}
        seen[doc_id]["chunks_indexed"] += 1
    return list(seen.values())


def save_upload(file_bytes: bytes, filename: str) -> str:
    """Saves an uploaded file to disk and returns its path."""
    safe_name = f"{uuid.uuid4().hex[:8]}_{filename}"
    dest_path = os.path.join(settings.UPLOAD_DIR, safe_name)
    with open(dest_path, "wb") as f:
        f.write(file_bytes)
    return dest_path
