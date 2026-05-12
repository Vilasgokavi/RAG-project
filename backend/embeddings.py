import os
import faiss
import pickle
import numpy as np
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()


class EmbeddingManager:
    """Handles embedding generation and FAISS index management."""

    def __init__(self):
        self.model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.vectorstore_path = os.getenv("VECTORSTORE_PATH", "./vectorstore")
        self.index_file = os.path.join(self.vectorstore_path, "faiss.index")
        self.metadata_file = os.path.join(self.vectorstore_path, "metadata.pkl")

        # Ensure directory exists
        os.makedirs(self.vectorstore_path, exist_ok=True)

        # Load embedding model
        print(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        # Initialize or load FAISS index
        self.index = None
        self.doc_metadata = []
        self._load_or_create_index()

    def _load_or_create_index(self):
        """Load existing FAISS index or create new one."""
        if os.path.exists(self.index_file) and os.path.exists(self.metadata_file):
            print("Loading existing FAISS index...")
            self.index = faiss.read_index(self.index_file)
            with open(self.metadata_file, "rb") as f:
                self.doc_metadata = pickle.load(f)
            print(f"Loaded index with {len(self.doc_metadata)} documents")
        else:
            print("Creating new FAISS index...")
            self.index = faiss.IndexFlatL2(self.embedding_dim)
            self.doc_metadata = []

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return embeddings.astype("float32")

    def add_documents(self, chunks: List[dict]):
        """Add document chunks to the FAISS index."""
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.generate_embeddings(texts)

        # Add to FAISS index
        self.index.add(embeddings)

        # Store metadata
        for chunk in chunks:
            self.doc_metadata.append({
                "text": chunk["text"],
                "filename": chunk["metadata"]["filename"],
                "chunk_index": chunk["metadata"]["chunk_index"]
            })

        self._save_index()
        print(f"Added {len(chunks)} documents to index. Total: {len(self.doc_metadata)}")

    def _save_index(self):
        """Save FAISS index and metadata to disk."""
        faiss.write_index(self.index, self.index_file)
        with open(self.metadata_file, "wb") as f:
            pickle.dump(self.doc_metadata, f)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, dict]]:
        """
        Search for most similar documents.
        Returns list of (text, metadata) tuples.
        """
        query_embedding = self.model.encode([query], convert_to_numpy=True).astype("float32")

        # Search FAISS
        distances, indices = self.index.search(query_embedding, k=top_k)

        # Retrieve documents
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.doc_metadata):
                doc = self.doc_metadata[idx]
                results.append((doc["text"], {
                    "filename": doc["filename"],
                    "chunk_index": doc["chunk_index"],
                    "distance": float(distances[0][i])
                }))

        return results

    def get_all_documents(self) -> List[str]:
        """Get list of all unique document filenames."""
        filenames = set(doc["filename"] for doc in self.doc_metadata)
        return sorted(filenames)

    def get_total_chunks(self) -> int:
        """Get total number of chunks in index."""
        return len(self.doc_metadata)

    def clear_index(self):
        """Clear all documents from the index."""
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.doc_metadata = []
        self._save_index()
        print("Cleared vector index")
