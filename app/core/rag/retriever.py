"""Semantic retrieval and cross-encoder reranking."""

from app.core.settings import MIN_RERANK_SCORE, TOP_K, TOP_K_RETRIEVE


class Retriever:
    def __init__(self, collection, encoder, reranker):
        self.collection = collection
        self.encoder = encoder
        self.reranker = reranker

    def retrieve(self, query: str, category: str | None = None) -> list[dict]:
        query_embedding = self.encoder.encode([query]).tolist()
        where = {"category": category} if category else None
        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=TOP_K_RETRIEVE,
            where=where,
        )
        candidates = [
            {"text": text, "meta": metadata}
            for text, metadata in zip(
                result["documents"][0],
                result["metadatas"][0],
            )
        ]
        scores = self.reranker.predict(
            [(query, candidate["text"]) for candidate in candidates]
        )
        ranked = sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)
        if not ranked or float(ranked[0][0]) < MIN_RERANK_SCORE:
            return []
        return [candidate for score, candidate in ranked[:TOP_K] if float(score) >= MIN_RERANK_SCORE]
