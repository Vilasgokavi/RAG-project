import os
import shutil
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from backend.models import (
    AskRequest, AskResponse, UploadResponse,
    DocumentListResponse, HealthResponse, SourceDocument
)
from backend.ingestion import DocumentIngestion
from backend.embeddings import EmbeddingManager
from backend.rag_pipeline import RAGPipeline

load_dotenv()

app = FastAPI(
    title="RAG Document Q&A API",
    description="Ask questions about your PDF documents using RAG",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
ingestion = DocumentIngestion()
embedding_manager = EmbeddingManager()
rag_pipeline = RAGPipeline()

# Upload directory
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./data/uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and index a PDF document."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Save file
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    # Process and index
    try:
        chunks = ingestion.process_pdf(file_path)
        embedding_manager.add_documents(chunks)

        return {
            "filename": file.filename,
            "chunks_created": len(chunks),
            "status": "indexed successfully"
        }
    except Exception as e:
        os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """Ask a question about the indexed documents."""
    # Search for relevant chunks
    results = embedding_manager.search(request.question, top_k=request.top_k)

    if not results:
        return {
            "answer": "No relevant documents found. Please upload some PDFs first.",
            "sources": [],
            "model_used": "mistral"
        }

    # Generate answer
    answer = rag_pipeline.generate_answer(request.question, results)

    # Format sources
    sources = [
        SourceDocument(
            text=doc_text,
            page=metadata.get("chunk_index"),
            filename=metadata.get("filename")
        )
        for doc_text, metadata in results
    ]

    return {
        "answer": answer,
        "sources": sources,
        "model_used": "mistral"
    }


@app.get("/documents", response_model=DocumentListResponse)
async def list_documents():
    """List all indexed documents."""
    documents = embedding_manager.get_all_documents()
    return {
        "documents": documents,
        "total_chunks": embedding_manager.get_total_chunks()
    }


@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    """Delete a document from the index."""
    raise HTTPException(
        status_code=501,
        detail="Document deletion not yet implemented. Clear all documents instead."
    )


@app.delete("/clear")
async def clear_all():
    """Clear all documents from the index."""
    embedding_manager.clear_index()

    # Also delete uploaded files
    for filename in os.listdir(UPLOAD_DIR):
        file_path = os.path.join(UPLOAD_DIR, filename)
        try:
            os.remove(file_path)
        except Exception:
            pass

    return {"status": "cleared"}
