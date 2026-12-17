import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from app.core.evaluation.runner import evaluate_correctness, evaluate_retrieval
from app.core.feedback.review import feedback_to_golden, queue_for_review, save_feedback
from app.core.observability.queries import log_query
from app.core.rag.generation import confidence_for, generate_answer, validate_answer
from app.core.rag.retriever import Retriever


class GenerationTests(unittest.TestCase):
    def test_validate_answer_requires_a_retrieved_source(self):
        self.assertTrue(validate_answer("Answer. Source: [pricing]", ["pricing"]))
        self.assertFalse(validate_answer("Answer. Source: [unknown]", ["pricing"]))

    def test_generate_answer_retries_incomplete_response(self):
        first = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="length",
                    message=SimpleNamespace(content="Cut off"),
                )
            ]
        )
        second = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="Complete. Source: [pricing]"),
                )
            ]
        )
        client = Mock()
        client.chat.completions.create.side_effect = [first, second]

        answer = generate_answer(
            client,
            "test-model",
            [{"role": "user", "content": "Question"}],
            ["pricing"],
        )

        self.assertEqual(answer, "Complete. Source: [pricing]")
        self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_confidence_requires_validated_answer(self):
        self.assertEqual(confidence_for(True, 4), 0.85)
        self.assertEqual(confidence_for(False, 4), 0.55)
        self.assertEqual(confidence_for(False, 0), 0.0)


class RetrieverTests(unittest.TestCase):
    def test_retrieve_applies_category_and_reranker_order(self):
        collection = Mock()
        collection.query.return_value = {
            "documents": [["first", "second"]],
            "metadatas": [[{"doc_id": "first"}, {"doc_id": "second"}]],
        }
        encoder = Mock()
        encoder.encode.return_value.tolist.return_value = [[0.1]]
        reranker = Mock()
        reranker.predict.return_value = [0.2, 0.9]

        results = Retriever(collection, encoder, reranker).retrieve(
            "question", "pricing"
        )

        self.assertEqual(results[0]["meta"]["doc_id"], "second")
        self.assertEqual(
            collection.query.call_args.kwargs["where"], {"category": "pricing"}
        )


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.golden_set = [
            {
                "question": "How many?",
                "answer_contains": ["three"],
                "relevant_doc": "limits",
                "category": "pricing",
            }
        ]

    def test_evaluation_reports_retrieval_and_answer_hits(self):
        self.engine.retrieve.return_value = [
            {"text": "limits", "meta": {"doc_id": "limits"}}
        ]
        self.engine.query.return_value = {"answer": "There are three."}

        self.assertEqual(
            evaluate_retrieval(self.engine, self.golden_set)["precision"], 1.0
        )
        self.assertEqual(
            evaluate_correctness(self.engine, self.golden_set)["correctness"], 1.0
        )


class FeedbackTests(unittest.TestCase):
    def test_low_confidence_queue_and_correction_conversion(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            review_path = Path(temp_dir) / "review.jsonl"
            feedback_path = Path(temp_dir) / "feedback.jsonl"
            queued = queue_for_review(
                review_path,
                "Question?",
                {"answer": "Draft", "sources": [], "confidence": 0.55},
            )
            save_feedback(
                feedback_path,
                "Question?",
                "Draft",
                "edit",
                "Corrected answer",
            )

            self.assertTrue(queued)
            self.assertTrue(json.loads(review_path.read_text())["reviewed"] is False)
            cases = feedback_to_golden(feedback_path)
            self.assertEqual(cases[0]["question"], "Question?")
            self.assertEqual(cases[0]["answer_contains"], ["Corrected answer"])

    def test_query_observability_writes_structured_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "queries.jsonl"
            log_query(
                log_path,
                "Question?",
                {
                    "answer": "Answer",
                    "sources": ["pricing"],
                    "ok": True,
                    "confidence": 0.85,
                },
                125,
                "test-model",
                "pricing",
            )

            entry = json.loads(log_path.read_text(encoding="utf-8"))
            self.assertEqual(entry["category"], "pricing")
            self.assertEqual(entry["latency_ms"], 125)
            self.assertEqual(entry["sources"], ["pricing"])


if __name__ == "__main__":
    unittest.main()
