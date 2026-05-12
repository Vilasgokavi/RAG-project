from pydantic import BaseModel, Field
from typing import List, Optional


class AskRequest(BaseModel):
    question: str = Field(..., description="The question to ask")
    top_k: int = Field(default=5, description="Number of relevant chunks to retrieve")


class SourceDocument(BaseModel):
    text: str
    page: Optional[int] = None
    filename: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceDocument]
    model_used: str


class UploadResponse(BaseModel):
    filename: str
    chunks_created: int
    status: str


class DocumentListResponse(BaseModel):
    documents: List[str]
    total_chunks: int


class HealthResponse(BaseModel):
    status: str
