from __future__ import annotations

import os
from pathlib import Path
from threading import Lock

import ollama
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.agent.kb_retrieval import retrieve_with_scores
from app.nlp.nlp_service import NLPService


class HFChatService:
    _instance: "HFChatService | None" = None
    _instance_lock = Lock()
    _model_lock = Lock()
    _default_model_name = os.getenv("ALIVEAI_HF_MODEL", "google/flan-t5-small")
    _local_model_dir = (
        Path(__file__).resolve().parents[2] / "models" / "google__flan-t5-small"
    )

    def __new__(cls) -> "HFChatService":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._tokenizer = None
                    cls._instance._model = None
        return cls._instance

    def _load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        with self._model_lock:
            if self._model is not None and self._tokenizer is not None:
                return

            model_source = (
                str(self._local_model_dir)
                if self._local_model_dir.exists()
                else self._default_model_name
            )
            self._tokenizer = AutoTokenizer.from_pretrained(model_source)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(model_source)
            self._model.eval()
            print(f"Hugging Face fallback model loaded: {self._default_model_name}")

    def generate(self, prompt: str, max_new_tokens: int = 220) -> str:
        self._load()
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        )
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.0,
            )
        return self._tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


class HealthAgent:
    def __init__(self, model: str = "llama3.2:3b") -> None:
        self.model = model
        self.conversation_history: list[dict[str, str]] = []
        self.system_prompt = (
            "You are a compassionate medical assistant. Answer health questions clearly "
            "in simple, layman language. Only use the provided context to answer. "
            "If context is insufficient, say you don't have enough information. "
            "Never diagnose. Always recommend consulting a doctor for serious symptoms."
        )

    def _append_history(self, user_message: str, assistant_message: str) -> None:
        self.conversation_history.append({"role": "user", "content": user_message})
        self.conversation_history.append({"role": "assistant", "content": assistant_message})
        self.conversation_history = self.conversation_history[-20:]

    @staticmethod
    def _extractive_fallback_answer(chunks: list[dict]) -> str:
        if not chunks:
            return (
                "I don't have enough information in my current knowledge base to answer that clearly. "
                "Please consult a doctor, especially if symptoms are serious."
            )
        evidence = " ".join(chunk["content"] for chunk in chunks[:2]).strip()
        return (
            f"From the available medical context: {evidence[:900]} "
            f"Please consult a doctor for personalized advice."
        )

    def chat(self, user_message: str) -> dict:
        nlp_result = NLPService().process(user_message)
        intent = nlp_result["intent"]
        disease_id = nlp_result["disease_id"]

        if intent == "emergency":
            return {
                "response": "⚠️ This sounds like a medical emergency. Please call emergency services (112) immediately.",
                "intent": "emergency",
                "context_used": [],
            }

        if intent == "greeting":
            return {
                "response": "Hello! I'm your health assistant. How can I help you today?",
                "intent": "greeting",
                "context_used": [],
            }

        chunks = retrieve_with_scores(user_message, disease_id=disease_id, top_k=5)
        if not chunks:
            answer = (
                "I don't have enough information in my current knowledge base to answer that clearly. "
                "Please consult a doctor, especially if the symptoms are serious or getting worse."
            )
            self._append_history(user_message, answer)
            return {
                "response": answer,
                "intent": intent,
                "disease_id": disease_id,
                "context_used": [],
                "nlp_confidence": nlp_result["intent_confidence"],
            }

        context = "\n\n".join(
            [f"[Source {index + 1}]: {chunk['content']}" for index, chunk in enumerate(chunks)]
        )
        messages = [
            {"role": "system", "content": f"{self.system_prompt}\n\nContext:\n{context}"},
            *self.conversation_history[-10:],
            {"role": "user", "content": user_message},
        ]

        try:
            response = ollama.chat(model=self.model, messages=messages)
            answer = response["message"]["content"].strip()
        except Exception as ollama_exc:  # pragma: no cover - depends on local Ollama runtime
            fallback_mode = os.getenv("ALIVEAI_CHAT_FALLBACK", "extractive").lower()
            if fallback_mode == "hf":
                try:
                    history_snippet = "\n".join(
                        [f"{item['role'].title()}: {item['content']}" for item in self.conversation_history[-6:]]
                    )
                    hf_prompt = (
                        f"{self.system_prompt}\n\n"
                        f"Context:\n{context}\n\n"
                        f"Conversation history:\n{history_snippet}\n\n"
                        f"User: {user_message}\nAssistant:"
                    )
                    answer = HFChatService().generate(hf_prompt)
                except Exception as hf_exc:
                    answer = (
                        f"I couldn't reach the local Ollama model ({ollama_exc}), and Hugging Face fallback "
                        f"also failed ({hf_exc}). Please ensure one local backend is available."
                    )
            else:
                answer = self._extractive_fallback_answer(chunks)

        self._append_history(user_message, answer)
        return {
            "response": answer,
            "intent": intent,
            "disease_id": disease_id,
            "context_used": [{"content": chunk["content"][:100], "score": chunk["score"]} for chunk in chunks],
            "nlp_confidence": nlp_result["intent_confidence"],
        }

    def reset(self) -> None:
        self.conversation_history.clear()
