# AliveAI Medical RAG Chatbot

Fully local medical RAG chatbot built with FastAPI, ChromaDB, SentenceTransformers, and Ollama.

## Stack

- Knowledge-base embeddings: `BAAI/bge-base-en-v1.5`
- NLP routing embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Vector database: ChromaDB with cosine similarity
- Local chat model: Ollama (`llama3.2:3b` by default, `OpenMeditron/Meditron3-8B` when available)
- Dataset: `keivalya/MedQuad-MedicalQnADataset`

## Project Layout

```text
app/
  agent/
  db/
  nlp/
scripts/
data/
chroma_db/
test_rag.py
```

## Setup

```bash
pip install -r requirements.txt
ollama pull llama3.2:3b
python scripts/download_dataset.py
python scripts/download_models.py   # optional fallback if Hugging Face TLS fails in Python
python scripts/download_hf_chat_model.py  # optional local HF fallback for chat when Ollama is unavailable
python scripts/prepare_dataset.py
python scripts/ingest.py
python -c "from test_rag import run_all_tests; run_all_tests()"
uvicorn app.main:app --reload --port 8000
```

## Endpoints

- `POST /chat`
- `GET /health`
- `POST /reset/{session_id}`
- `GET /validate?text1=chest+hurts&text2=chest+pain`

## Notes

- All models are loaded lazily and instantiated as singletons.
- Emergency intent is short-circuited before retrieval.
- ChromaDB persists to the local `chroma_db/` directory.
- If Python cannot download Hugging Face assets in your environment, `scripts/download_models.py` mirrors the two SentenceTransformer model repos into `models/`.
- `HealthAgent` tries Ollama first, then uses an extractive context fallback by default. Set `ALIVEAI_CHAT_FALLBACK=hf` to use local Hugging Face generation (`google/flan-t5-small`) instead.
