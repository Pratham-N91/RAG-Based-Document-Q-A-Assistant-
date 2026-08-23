"""
Pydantic schemas for request/response bodies.
"""
from pydantic import BaseModel, Field
from typing import List, Optional


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks_indexed: int
    message: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask about the document(s)")
    document_id: Optional[str] = Field(
        None, description="Restrict retrieval to a single uploaded document. Omit to search across all documents."
    )


class SourceChunk(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    content_preview: str


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunks_indexed: int


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]


class DeleteResponse(BaseModel):
    document_id: str
    message: str
