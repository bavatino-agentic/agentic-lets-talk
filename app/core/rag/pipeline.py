"""Composable end-to-end RAG pipeline."""

from app.core.models.llm import get_llm_client, get_model_name
from app.core.models.semantic import create_encoder, create_reranker
from app.core.rag.documents import format_context
from app.core.rag.generation import confidence_for, generate_answer, validate_answer
from app.core.rag.indexer import load_or_build_index
from app.core.rag.prompts import load_prompts
from app.core.rag.retriever import Retriever


class RAGPipeline:
    def __init__(self):
        print("Initialising RAG engine...")
        self.encoder = create_encoder()
        self.reranker = create_reranker()
        self.client = get_llm_client()
        self.model = get_model_name()
        self.system_prompt, self.user_template = load_prompts()
        self.chunks, self.database, self.collection = load_or_build_index(self.encoder)
        self.retriever = Retriever(self.collection, self.encoder, self.reranker)
        print(f"RAG engine ready — {len(self.chunks)} chunks, model: {self.model}")

    def retrieve(self, query: str, category: str | None = None) -> list[dict]:
        return self.retriever.retrieve(query, category)

    def query(self, question: str, category: str | None = None) -> dict:
        retrieved = self.retrieve(question, category)
        if not retrieved:
            return {
                "answer": "I don't have information on that in the documentation.",
                "sources": [],
                "ok": False,
                "confidence": 0.0,
            }

        sources = [chunk["meta"]["doc_id"] for chunk in retrieved]
        messages = [
            {
                "role": "system",
                "content": self.system_prompt.format(product_name="Let's Talk"),
            },
            {
                "role": "user",
                "content": self.user_template.format(
                    context=format_context(retrieved),
                    question=question,
                ),
            },
        ]
        answer = generate_answer(self.client, self.model, messages, sources)
        ok = validate_answer(answer, sources)
        return {
            "answer": answer,
            "sources": sources,
            "ok": ok,
            "confidence": confidence_for(ok, len(retrieved)),
        }
