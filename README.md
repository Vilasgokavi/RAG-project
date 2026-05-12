# RAG Document Q&A System

A fully local, zero-cost AI system that lets you upload PDF documents and ask natural language questions about them. Built with Python, LangChain, FAISS, Sentence Transformers, FastAPI, and Streamlit.

## Features

- **Multi-format Support**: Load PDF documents
- **Semantic Search**: Find relevant document chunks using vector embeddings
- **Local Embeddings**: Uses sentence-transformers (no API key needed)
- **Persistent Storage**: FAISS stores embeddings for fast retrieval
- **Local LLM**: Powered by Ollama + Mistral (runs on your machine)
- **Interactive UI**: Clean Streamlit interface for uploading and Q&A

## Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | FastAPI |
| Frontend | Streamlit |
| Embeddings | sentence-transformers |
| Vector DB | FAISS |
| LLM | Ollama (Mistral) |
| Document Processing | pdfplumber, PyPDF2 |
| Orchestration | LangChain |

## Prerequisites

1. **Python 3.11**: [Download](https://www.python.org/downloads/release/python-3119/)
2. **Ollama**: [Download](https://ollama.com)

## Installation

### 1. Install Ollama and pull the model

```powershell
# Download from https://ollama.com, then:
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull mistral
```

### 2. Set up Python environment

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Running the Application

### Terminal 1 - Backend

```powershell
.\venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### Terminal 2 - Frontend

```powershell
.\venv\Scripts\Activate.ps1
streamlit run frontend/app.py
```

### Access the UI

Open **http://localhost:8501** in your browser.

## API Documentation

Once the backend is running, visit **http://localhost:8000/docs** for interactive API docs.

### Key Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/upload` | Upload a PDF document |
| POST | `/ask` | Ask a question |
| GET | `/documents` | List indexed documents |
| DELETE | `/clear` | Clear all documents |

## Configuration

Edit `.env` to customize:

```env
# Ollama settings
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral

# Vector store settings
VECTORSTORE_PATH=./vectorstore
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Chunking settings
CHUNK_SIZE=500
CHUNK_OVERLAP=50

# File upload settings
UPLOAD_DIR=./data/uploads
MAX_FILE_SIZE_MB=50
```

## Project Structure

```
rag-doc-qa/
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI app
│   ├── ingestion.py         # PDF loading + chunking
│   ├── embeddings.py        # Sentence Transformers + FAISS
│   ├── rag_pipeline.py      # LLM integration
│   └── models.py            # Pydantic models
├── frontend/
│   └── app.py               # Streamlit UI
├── data/
│   └── uploads/             # PDFs go here
├── vectorstore/             # FAISS index saved here
├── notebooks/
│   └── 01_experiment.ipynb  # For testing
├── docker-compose.yml
├── Dockerfile.backend
├── Dockerfile.frontend
├── requirements.txt
└── README.md
```

## Running with Docker

```powershell
docker-compose up --build
```

- Frontend: http://localhost:8501
- Backend API: http://localhost:8000/docs

## Troubleshooting

### `ModuleNotFoundError` on any import
Your venv is not activated. Run `.\venv\Scripts\Activate.ps1` and try again.

### `faiss-cpu` fails to install
You may be on Python 3.13. Recreate venv with Python 3.11: `py -3.11 -m venv venv`.

### Ollama connection refused
The Ollama service is not running. Open Ollama from Start Menu or run:
```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" serve
```

### Backend shows import errors
Make sure you're running from the `rag-doc-qa` directory with venv activated.

### PDF text extraction returns empty string
The PDF may be a scanned image (no selectable text). This project handles text-based PDFs only.

## License

MIT License
