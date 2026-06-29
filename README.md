# RAG API — Ask Questions About Any Document

Upload a `.txt` or `.pdf` file, then ask natural language questions. Answers are generated from retrieved document chunks — no hallucination.

Built with **FastAPI + sentence-transformers + FAISS + FLAN-T5**.

## How It Works

```
Upload doc → chunk (100 words) → embed (MiniLM) → store in FAISS
Ask question → embed question → similarity search → FLAN-T5 generates answer
```

## Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Status + chunks indexed |
| POST | `/upload` | Upload `.txt` or `.pdf` |
| POST | `/ask` | Ask a question |
| DELETE | `/clear` | Remove all documents |

## Quick Start

```bash
pip install -r requirements.txt
uvicorn main:app --port 8002
```

## Example

```bash
# Upload a document
curl -X POST http://localhost:8002/upload -F "file=@your_doc.txt"

# Ask a question
curl -X POST http://localhost:8002/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Constitutional AI?", "top_k": 2}'
```

```json
{
  "question": "What is Constitutional AI?",
  "answer": "a method developed by Anthropic to train AI assistants that are both helpful and harmless",
  "sources": [
    { "chunk": "Constitutional AI is a method...", "score": 0.5924 }
  ],
  "retrieval_ms": 13.68,
  "generation_ms": 1347.61
}
```

## Stack

| Component | Library | Role |
|-----------|---------|------|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Text → 384-dim vectors |
| Vector store | `faiss-cpu` | Fast similarity search |
| Generation | `google/flan-t5-base` | Answer from context |
| API | `FastAPI` | REST endpoints |

## Key Concepts

- **Chunking**: Documents split into 100-word overlapping windows — smaller chunks = more focused retrieval
- **Embeddings**: Each chunk converted to a 384-dim vector; similar text → nearby vectors
- **FAISS**: Cosine similarity search across all chunk vectors in milliseconds
- **RAG vs fine-tuning**: No model retraining needed — works on any document immediately
