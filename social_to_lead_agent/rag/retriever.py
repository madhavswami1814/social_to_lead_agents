"""
rag/retriever.py
RAG pipeline: retrieves the most semantically relevant knowledge-base
chunks for a given user query.

Primary  : sentence-transformers (all-MiniLM-L6-v2) + cosine similarity
Fallback : sklearn TF-IDF cosine similarity (no internet / model needed)

No external vector DB required — everything runs in memory.
"""

import json
import logging
import os
import warnings
import numpy as np
from pathlib import Path

# ── Silence HuggingFace / sentence-transformers noise ─────────────────────────
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)


# ── Helper: load knowledge base ────────────────────────────────────────────────
def _load_kb() -> tuple[list[dict], list[str]]:
    kb_path = (
        Path(__file__).parent.parent / "knowledge_base" / "autostream_kb.json"
    )
    with open(kb_path, encoding="utf-8") as f:
        data = json.load(f)
    chunks = data["chunks"]
    texts = [c["content"] for c in chunks]
    return chunks, texts


# ── Strategy 1: Sentence-Transformers (preferred, semantic) ────────────────────
class _SentenceTransformerRetriever:
    def __init__(self, chunks, texts):
        from sentence_transformers import SentenceTransformer
        print("📚 Loading semantic embedding model (first run — ~22 MB download)...")
        self.texts = texts
        self.chunks = chunks
        self.model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        self.embeddings = self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False,
        )
        print(f"✅ Semantic RAG ready — {len(chunks)} chunks indexed.\n")

    def retrieve(self, query: str, top_k: int) -> str:
        q_emb = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores = (self.embeddings @ q_emb.T).flatten()
        top_idx = np.argsort(scores)[::-1][:top_k]
        return "\n\n".join(self.texts[i] for i in top_idx)


# ── Strategy 2: TF-IDF (fallback, no internet needed) ─────────────────────────
class _TFIDFRetriever:
    def __init__(self, chunks, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity as cos_sim
        print("📚 Loading knowledge base with TF-IDF retriever (fallback mode)...")
        self.texts = texts
        self.chunks = chunks
        self._cos_sim = cos_sim
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(texts)
        print(f"✅ TF-IDF RAG ready — {len(chunks)} chunks indexed.\n")

    def retrieve(self, query: str, top_k: int) -> str:
        q_vec = self.vectorizer.transform([query])
        scores = self._cos_sim(q_vec, self.matrix).flatten()
        top_idx = np.argsort(scores)[::-1][:top_k]
        return "\n\n".join(self.texts[i] for i in top_idx)


# ── Public KnowledgeRetriever (auto-selects strategy) ─────────────────────────
class KnowledgeRetriever:
    """
    Singleton in-memory RAG retriever.

    Automatically picks sentence-transformers for semantic search if available,
    otherwise falls back to TF-IDF (works offline, no HuggingFace needed).
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._backend = None
        return cls._instance

    def __init__(self):
        if self._backend is not None:
            return

        chunks, texts = _load_kb()

        # Try semantic embeddings first; fall back to TF-IDF gracefully
        try:
            self._backend = _SentenceTransformerRetriever(chunks, texts)
        except Exception as e:
            print(f"⚠️  sentence-transformers unavailable ({e}). Using TF-IDF fallback.")
            self._backend = _TFIDFRetriever(chunks, texts)

    # ------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = 3) -> str:
        """
        Find the top-k most relevant chunks for a query.

        Args:
            query  : The user's question.
            top_k  : Number of chunks to return.

        Returns:
            A single string of retrieved chunks, separated by blank lines.
        """
        return self._backend.retrieve(query, top_k)