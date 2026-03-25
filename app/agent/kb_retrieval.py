from __future__ import annotations

from app.agent.kb_embedding import KBEmbeddingService
from app.db.chroma_client import get_collection


def _query_collection(query: str, disease_id: str | None, top_k: int, include: list[str]):
    collection = get_collection()
    query_embedding = KBEmbeddingService().embed(query)
    query_kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": top_k,
        "include": include,
    }

    if disease_id and disease_id != "general":
        query_kwargs["where"] = {"disease_id": disease_id}

    return collection.query(**query_kwargs)


def retrieve(query: str, disease_id: str | None = None, top_k: int = 5) -> list[str]:
    results = _query_collection(query, disease_id, top_k, include=["documents"])
    documents = results.get("documents", [[]])
    if documents and documents[0]:
        return list(documents[0])

    if disease_id and disease_id != "general":
        fallback_results = _query_collection(query, None, top_k, include=["documents"])
        fallback_documents = fallback_results.get("documents", [[]])
        return list(fallback_documents[0]) if fallback_documents and fallback_documents[0] else []

    return []


def retrieve_with_scores(
    query: str,
    disease_id: str | None = None,
    top_k: int = 5,
) -> list[dict]:
    results = _query_collection(
        query,
        disease_id,
        top_k,
        include=["documents", "distances", "metadatas"],
    )

    documents = results.get("documents", [[]])
    distances = results.get("distances", [[]])
    metadatas = results.get("metadatas", [[]])

    if (not documents or not documents[0]) and disease_id and disease_id != "general":
        fallback_results = _query_collection(
            query,
            None,
            top_k,
            include=["documents", "distances", "metadatas"],
        )
        documents = fallback_results.get("documents", [[]])
        distances = fallback_results.get("distances", [[]])
        metadatas = fallback_results.get("metadatas", [[]])

    if not documents or not documents[0]:
        return []

    scored_results = []
    for content, distance, metadata in zip(documents[0], distances[0], metadatas[0]):
        score = 1 - float(distance)
        scored_results.append(
            {
                "content": content,
                "score": score,
                "metadata": metadata,
            }
        )

    return scored_results


def validate_similarity(text1: str, text2: str) -> float:
    embedding_one, embedding_two = KBEmbeddingService().embed_batch([text1, text2])
    return float(sum(value_a * value_b for value_a, value_b in zip(embedding_one, embedding_two)))
