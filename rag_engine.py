"""
RAG Engine — the core logic (no FastAPI here)
=============================================
This module handles:
  1. Document chunking
  2. Embedding chunks into vectors
  3. Storing vectors in FAISS
  4. Similarity search at query time
  5. Answer generation with FLAN-T5

Teaching notes are inside each section.
"""

import re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1: CHUNKING
# ═══════════════════════════════════════════════════════════════════════════
#
# WHY CHUNK?
#   LLMs have context limits (~4000 tokens for small models).
#   Also, embedding a 10-page document as one vector loses detail.
#   You want to embed small, focused chunks so similarity search
#   finds the specific paragraph that answers your question.
#
# HOW?
#   Split by sentence boundaries, then group into chunks of ~200 words.
#   Overlap: each chunk shares a few sentences with the next.
#   Why overlap? So answers that span chunk boundaries aren't missed.
#
#   Example with overlap=1:
#     chunk 1: [s1, s2, s3, s4]
#     chunk 2: [s4, s5, s6, s7]   ← s4 is shared
#     chunk 3: [s7, s8, s9, s10]  ← s7 is shared

def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks of ~chunk_size words.

    Args:
        text:       full document text
        chunk_size: target words per chunk
        overlap:    words shared between consecutive chunks

    Returns:
        list of text chunks
    """
    # Clean up whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Split into words
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)

        if end == len(words):
            break
        start += chunk_size - overlap   # step forward, keeping overlap words

    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2: EMBEDDINGS
# ═══════════════════════════════════════════════════════════════════════════
#
# WHY EMBEDDINGS?
#   Text can't be searched mathematically as-is.
#   We convert each chunk into a vector (array of 384 numbers).
#   Similar texts → vectors that point in similar directions.
#
#   "AI alignment is hard" → [0.12, -0.34, 0.89, ...]  (384 numbers)
#   "Aligning AI with human values" → [0.14, -0.31, 0.91, ...] (nearby vector)
#   "The weather in Singapore" → [-0.67, 0.23, -0.12, ...] (far away)
#
# MODEL: all-MiniLM-L6-v2
#   - 80MB — very fast
#   - Outputs 384-dimensional vectors
#   - Trained to cluster semantically similar sentences together
#
# DISTANCE METRIC: cosine similarity
#   Measures the angle between two vectors.
#   cos(angle) = 1.0 → identical
#   cos(angle) = 0.0 → unrelated
#   cos(angle) < 0   → opposite meaning

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

print(f"Loading embedding model ({EMBEDDING_MODEL})...")
embedder = SentenceTransformer(EMBEDDING_MODEL)
print("Embedding model ready.")


def embed(texts: list[str]) -> np.ndarray:
    """Convert a list of texts to a 2D array of embedding vectors."""
    vectors = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    # Normalize for cosine similarity (FAISS IndexFlatIP uses inner product)
    faiss.normalize_L2(vectors)
    return vectors


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3: FAISS VECTOR STORE
# ═══════════════════════════════════════════════════════════════════════════
#
# WHY FAISS?
#   You have 1000 chunks, each a 384-dim vector.
#   Naive similarity search = compare query against all 1000 → O(n)
#   For 1M chunks that's too slow.
#   FAISS (Facebook AI Similarity Search) uses indexes to do this in O(log n).
#
# WE USE: IndexFlatIP
#   "Flat" = exact search (no approximation, fine for small datasets)
#   "IP"   = Inner Product (= cosine similarity after L2 normalization)
#
# The store keeps two things in sync:
#   - FAISS index: the vectors (for fast search)
#   - chunks list: the original text (to return after search)

class VectorStore:
    """In-memory FAISS vector store."""

    def __init__(self, dim: int = 384):
        self.dim    = dim
        self.index  = faiss.IndexFlatIP(dim)  # inner product = cosine after normalization
        self.chunks : list[str] = []           # parallel list of original texts

    @property
    def size(self) -> int:
        return self.index.ntotal

    def add(self, texts: list[str]) -> None:
        """Embed texts and add them to the store."""
        vectors = embed(texts)
        self.index.add(vectors)       # add to FAISS
        self.chunks.extend(texts)     # save originals

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Find the top_k most similar chunks to the query.

        Returns:
            list of {"chunk": str, "score": float} dicts, sorted by relevance
        """
        if self.size == 0:
            return []

        # Embed the query (same process as chunks)
        q_vec = embed([query])

        # FAISS returns distances (D) and indices (I)
        # D[0] = scores of top_k results
        # I[0] = indices into self.chunks
        k = min(top_k, self.size)
        D, I = self.index.search(q_vec, k)

        results = []
        for score, idx in zip(D[0], I[0]):
            if idx == -1:       # FAISS returns -1 for empty slots
                continue
            results.append({
                "chunk": self.chunks[idx],
                "score": float(round(score, 4)),
            })

        return results

    def clear(self) -> None:
        """Remove all documents."""
        self.index = faiss.IndexFlatIP(self.dim)
        self.chunks.clear()


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4: GENERATION
# ═══════════════════════════════════════════════════════════════════════════
#
# WHY FLAN-T5?
#   After retrieval, we have 3 relevant chunks.
#   We need to generate a natural language answer from them.
#
#   FLAN-T5 is an instruction-tuned T5 model.
#   You give it: "Answer the question based on the context: ..."
#   It outputs a concise answer.
#
#   Alternative: GPT-2 (too raw, not instruction-tuned)
#   Better alternative: Llama / Mistral (bigger, needs GPU)
#   FLAN-T5-base: 250MB, runs well on CPU, instruction-tuned

GENERATION_MODEL = "google/flan-t5-base"

print(f"Loading generation model ({GENERATION_MODEL})...")
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

gen_tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)
gen_model     = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL)
gen_model.eval()
print("Generation model ready.")


def generate_answer(question: str, context_chunks: list[str]) -> str:
    """
    Generate an answer to the question using retrieved context chunks.

    Uses FLAN-T5 directly (transformers 5.x dropped text2text-generation pipeline).
    Prompt instructs the model to answer only from the context — prevents hallucination.
    """
    context = "\n\n".join(context_chunks)

    prompt = (
        f"Answer the question based only on the context below. "
        f"If the context doesn't contain the answer, say 'I don't know'.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )

    inputs = gen_tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True,
    )

    with torch.no_grad():
        outputs = gen_model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,   # greedy — deterministic, better for factual Q&A
        )

    return gen_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
