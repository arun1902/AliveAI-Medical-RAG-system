from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from dotenv import load_dotenv

from fastapi import FastAPI
from pydantic import BaseModel

from app.agent.health_agent import HealthAgent
from app.agent.kb_embedding import KBEmbeddingService
from app.agent.kb_retrieval import validate_similarity
from app.db.chroma_client import get_collection
from app.nlp.nlp_service import NLPService

load_dotenv()
app = FastAPI(title="AliveAI Medical RAG Chatbot")

SESSION_AGENTS: dict[str, HealthAgent] = {}
DEFAULT_MODEL = os.getenv("ALIVEAI_HEALTH_MODEL", "llama3.2:3b")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-base-en-v1.5"
)

NLP_MODEL = os.getenv(
    "NLP_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


def get_agent(session_id: str) -> HealthAgent:
    if session_id not in SESSION_AGENTS:
        SESSION_AGENTS[session_id] = HealthAgent(model=DEFAULT_MODEL)
    return SESSION_AGENTS[session_id]


@app.on_event("startup")
async def startup_event() -> None:
    print("Loading NLP model...")
    NLPService(model_name=NLP_MODEL)

    print("Loading embedding model...")
    embedding_service = KBEmbeddingService(model_name=EMBEDDING_MODEL)
    embedding_service.load_model()

    print("All models loaded. Ready.")


@app.post("/chat")
async def chat(request: ChatRequest) -> dict:
    agent = get_agent(request.session_id)
    return agent.chat(request.message)


@app.get("/health")
async def health() -> dict:
    chroma_sqlite = Path(__file__).resolve().parents[1] / "chroma_db" / "chroma.sqlite3"
    chroma_count = -1
    try:
        with sqlite3.connect(chroma_sqlite) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM embeddings")
            chroma_count = int(cursor.fetchone()[0])
    except Exception:
        # Keep health endpoint resilient even if the vector DB is still initializing.
        chroma_count = -1

    return {"status": "ok", "chroma_count": chroma_count}


@app.post("/reset/{session_id}")
async def reset(session_id: str) -> dict:
    agent = get_agent(session_id)
    agent.reset()
    return {"status": "reset", "session_id": session_id}


@app.get("/validate")
async def validate(text1: str, text2: str) -> dict:
    score = validate_similarity(text1, text2)
    return {"text1": text1, "text2": text2, "similarity": score}
