from __future__ import annotations

from pathlib import Path

import chromadb


CHROMA_PATH = Path(__file__).resolve().parents[2] / "chroma_db"
CHROMA_PATH.mkdir(parents=True, exist_ok=True)

client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = client.get_or_create_collection(
    name="medical_kb",
    metadata={"hnsw:space": "cosine"},
)


def get_collection():
    return collection
