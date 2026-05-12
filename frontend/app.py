import streamlit as st
import requests
import os
from dotenv import load_dotenv

load_dotenv()

# Configuration
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", 50))

st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RAG Document Q&A System")
st.markdown("Ask questions about your PDF documents using AI")


def upload_file(file):
    """Upload a file to the backend."""
    files = {"file": (file.name, file.getvalue(), "application/pdf")}
    response = requests.post(f"{BACKEND_URL}/upload", files=files)
    return response.json()


def ask_question(question, top_k=5):
    """Send a question to the backend."""
    payload = {"question": question, "top_k": top_k}
    response = requests.post(f"{BACKEND_URL}/ask", json=payload)
    return response.json()


def get_documents():
    """Get list of indexed documents."""
    response = requests.get(f"{BACKEND_URL}/documents")
    return response.json()


# Sidebar
with st.sidebar:
    st.header("Document Management")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        help=f"Max size: {MAX_FILE_SIZE_MB}MB"
    )

    if uploaded_file:
        if uploaded_file.size > MAX_FILE_SIZE_MB * 1024 * 1024:
            st.error(f"File too large! Max size is {MAX_FILE_SIZE_MB}MB")
        else:
            with st.spinner("Processing document..."):
                result = upload_file(uploaded_file)
                if "chunks_created" in result:
                    st.success(f"✅ Indexed {result['chunks_created']} chunks")
                else:
                    st.error(f"Error: {result.get('detail', 'Unknown error')}")

    st.divider()

    # Show indexed documents
    st.subheader("Indexed Documents")
    try:
        docs = get_documents()
        if docs["documents"]:
            for doc in docs["documents"]:
                st.text(doc)
            st.caption(f"Total chunks: {docs['total_chunks']}")
        else:
            st.info("No documents indexed yet")
    except requests.ConnectionError:
        st.error("Backend not running")

    st.divider()

    if st.button("🗑️ Clear All Documents"):
        requests.delete(f"{BACKEND_URL}/clear")
        st.rerun()


# Main chat interface
st.header("Ask Questions")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("📚 View Sources"):
                for i, source in enumerate(message["sources"], 1):
                    st.markdown(f"**Source {i}** ({source.get('filename', 'Unknown')}):")
                    st.text(source["text"][:300] + "..." if len(source["text"]) > 300 else source["text"])

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = ask_question(prompt)
                answer = result.get("answer", "Sorry, I couldn't generate an answer.")
                st.markdown(answer)

                if result.get("sources"):
                    with st.expander("📚 View Sources"):
                        for i, source in enumerate(result["sources"], 1):
                            st.markdown(f"**Source {i}** ({source.get('filename', 'Unknown')}):")
                            st.text(source["text"][:300] + "..." if len(source["text"]) > 300 else source["text"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": result.get("sources", [])
                })
            except requests.ConnectionError:
                st.error("Cannot connect to backend. Make sure it's running on port 8000.")
