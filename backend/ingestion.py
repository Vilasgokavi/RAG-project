import os
import pdfplumber
from PyPDF2 import PdfReader
from typing import List, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()


class DocumentIngestion:
    """Handles PDF loading, text extraction, and chunking."""

    def __init__(self):
        self.chunk_size = int(os.getenv("CHUNK_SIZE", 500))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 50))
        self.upload_dir = os.getenv("UPLOAD_DIR", "./data/uploads")

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def extract_text_from_pdf(self, file_path: str) -> Tuple[str, int]:
        """
        Extract text from a PDF file.
        Returns (text, num_pages).
        """
        # Try pdfplumber first (better for tables)
        try:
            text_pages = []
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_pages.append(page_text)

            if text_pages:
                return "\n\n".join(text_pages), len(pdf.pages)
        except Exception as e:
            print(f"pdfplumber failed: {e}, trying PyPDF2...")

        # Fallback to PyPDF2
        try:
            reader = PdfReader(file_path)
            text_pages = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    text_pages.append(text)

            if text_pages:
                return "\n\n".join(text_pages), len(reader.pages)
        except Exception as e:
            print(f"PyPDF2 failed: {e}")

        raise ValueError(f"Could not extract text from {file_path}")

    def chunk_text(self, text: str, filename: str) -> List[dict]:
        """
        Split text into overlapping chunks with metadata.
        """
        chunks = self.text_splitter.split_text(text)

        chunk_docs = []
        for i, chunk in enumerate(chunks):
            chunk_docs.append({
                "text": chunk,
                "metadata": {
                    "filename": filename,
                    "chunk_index": i
                }
            })

        return chunk_docs

    def process_pdf(self, file_path: str) -> List[dict]:
        """
        Full pipeline: extract text -> chunk -> return chunks with metadata.
        """
        filename = os.path.basename(file_path)
        text, num_pages = self.extract_text_from_pdf(file_path)
        chunks = self.chunk_text(text, filename)

        print(f"Processed {filename}: {num_pages} pages -> {len(chunks)} chunks")
        return chunks
