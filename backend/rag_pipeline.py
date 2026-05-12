import os
import requests
from typing import List, Tuple
from dotenv import load_dotenv

load_dotenv()


class RAGPipeline:
    """Handles LLM integration and RAG chain using Ollama API directly."""

    def __init__(self):
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model_name = os.getenv("OLLAMA_MODEL", "mistral")

    def format_context(self, documents: List[Tuple[str, dict]]) -> str:
        """Format retrieved documents into a context string."""
        formatted = []
        for i, (text, metadata) in enumerate(documents, 1):
            source = metadata.get("filename", "Unknown")
            formatted.append(f"[Source: {source}]\n{text}")
        return "\n\n".join(formatted)

    def generate_answer(self, question: str, context_docs: List[Tuple[str, dict]]) -> str:
        """Generate an answer given question and retrieved context using Ollama API."""
        context = self.format_context(context_docs)

        prompt = f"""You are a helpful assistant that answers questions based on the provided document context.
Use only the information from the context to answer. If the answer is not in the context, say so.

Context from documents:
{context}

Question: {question}

Answer:"""

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=120
            )
            response.raise_for_status()
            result = response.json()
            answer = result.get("response", "").strip()

            if not answer:
                return "I received an empty response from the model. Please try again."

            return answer

        except requests.exceptions.ConnectionError:
            return "Cannot connect to Ollama. Make sure Ollama is running on port 11434."
        except requests.exceptions.Timeout:
            return "The model took too long to respond. Please try a simpler question."
        except Exception as e:
            return f"Error generating answer: {str(e)}"
