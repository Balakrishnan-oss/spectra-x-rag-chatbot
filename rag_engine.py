"""
rag_engine.py
--------------
Core RAG (Retrieval-Augmented Generation) logic.
 
Pipeline:
1. Load document (PDF / DOCX / TXT)
2. Split into overlapping chunks
3. Embed chunks with a local sentence-transformer model (free, runs on CPU)
4. Store embeddings in a FAISS vector index (local, in-memory)
5. On a query: embed the query, retrieve top-k similar chunks
6. Feed retrieved chunks + question to Google's Gemini API to generate the answer
"""
 
import os
import re
import textwrap
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
 
# ---------------------------------------------------------------------------
# 1. CONFIG
# ---------------------------------------------------------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"   # small, fast, runs on CPU, free & local
CHUNK_SIZE = 500                         # characters per chunk
CHUNK_OVERLAP = 100                      # overlap between chunks
TOP_K = 4                                # number of chunks to retrieve
GEMINI_MODEL = "gemini-3.6-flash"        # current fast/default model. "gemini-3.5-flash-lite" for lower cost/latency
 
 
def configure_gemini(api_key: str):
    """Set the Gemini API key. Must be called before generate_answer()."""
    genai.configure(api_key=api_key)
 
 
# ---------------------------------------------------------------------------
# 2. FILE LOADING
# ---------------------------------------------------------------------------
def load_file(file_path: str) -> str:
    """Extract raw text from a PDF, DOCX, or TXT file."""
    ext = os.path.splitext(file_path)[1].lower()
 
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
 
    elif ext == ".docx":
        import docx
        doc = docx.Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs)
 
    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
 
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF, DOCX, or TXT.")
 
 
# ---------------------------------------------------------------------------
# 3. CHUNKING
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()
 
 
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks (simple sliding window on characters)."""
    text = clean_text(text)
    if not text:
        return []
 
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks
 
 
# ---------------------------------------------------------------------------
# 4. VECTOR STORE (FAISS) -- local, free embeddings (does NOT use Gemini quota)
# ---------------------------------------------------------------------------
class VectorStore:
    def __init__(self, embed_model_name: str = EMBED_MODEL_NAME):
        self.model = SentenceTransformer(embed_model_name)
        self.index = None
        self.chunks = []
 
    def build(self, chunks: list[str]):
        """Embed chunks and build a FAISS index from scratch."""
        self.chunks = chunks
        embeddings = self.model.encode(chunks, show_progress_bar=False)
        embeddings = np.array(embeddings).astype("float32")
 
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)   # simple exact L2 search
        self.index.add(embeddings)
 
    def search(self, query: str, top_k: int = TOP_K) -> list[str]:
        """Return the top_k most relevant chunks for a query."""
        if self.index is None or not self.chunks:
            return []
 
        query_vec = self.model.encode([query]).astype("float32")
        distances, indices = self.index.search(query_vec, top_k)
        results = [self.chunks[i] for i in indices[0] if i < len(self.chunks)]
        return results
 
 
# ---------------------------------------------------------------------------
# 5. GENERATION (Gemini API)
# ---------------------------------------------------------------------------
def build_prompt(question: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)
    prompt = textwrap.dedent(f"""
    You are a helpful assistant. Answer the QUESTION using ONLY the CONTEXT below.
    If the answer is not contained in the context, say "I couldn't find that in the document."
    Be concise and cite specific details from the context where relevant.
 
    CONTEXT:
    {context}
 
    QUESTION:
    {question}
 
    ANSWER:
    """).strip()
    return prompt
 
 
def generate_answer(question: str, context_chunks: list[str], model: str = GEMINI_MODEL) -> str:
    prompt = build_prompt(question, context_chunks)
    gemini_model = genai.GenerativeModel(model)
    response = gemini_model.generate_content(prompt)
    return response.text
 
 
# ---------------------------------------------------------------------------
# 6. END-TO-END PIPELINE OBJECT (used by the Streamlit app)
# ---------------------------------------------------------------------------
class RAGPipeline:
    def __init__(self):
        self.store = VectorStore()
        self.ready = False
 
    def ingest(self, file_path: str):
        raw_text = load_file(file_path)
        chunks = chunk_text(raw_text)
        if not chunks:
            raise ValueError("No text could be extracted from this file.")
        self.store.build(chunks)
        self.ready = True
        return len(chunks)
 
    def ask(self, question: str, top_k: int = TOP_K, model: str = GEMINI_MODEL) -> tuple[str, list[str]]:
        if not self.ready:
            raise RuntimeError("No document has been ingested yet.")
        relevant_chunks = self.store.search(question, top_k=top_k)
        answer = generate_answer(question, relevant_chunks, model=model)
        return answer, relevant_chunks
 