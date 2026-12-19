import unittest
from unittest.mock import Mock, patch

from src.agent.rag.pipeline import RAGPipeline


class RAGRefreshTests(unittest.TestCase):
    def test_changed_dataset_reloads_index_and_retriever(self):
        pipeline = object.__new__(RAGPipeline)
        pipeline.refresh_lock = __import__("threading").Lock()
        pipeline.system_prompt = "old"
        pipeline.user_template = "old"
        pipeline.index_checksum = "old:lets-talk:v2"
        pipeline.encoder = Mock()
        pipeline.reranker = Mock()
        new_collection = Mock()
        pipeline.chunks = []
        pipeline.database = Mock()
        pipeline.collection = Mock()
        pipeline.retriever = Mock()

        with (
            patch("src.agent.rag.pipeline.load_prompts", return_value=("new", "new")),
            patch("src.agent.rag.pipeline.dataset_checksum", return_value="new"),
            patch(
                "src.agent.rag.pipeline.load_or_build_index",
                return_value=(
                    [{
                        "text": "new",
                        "doc_id": "new",
                        "chunk_idx": 0,
                        "category": "product",
                    }],
                    Mock(),
                    new_collection,
                ),
            ),
        ):
            pipeline.refresh_knowledge()

        self.assertEqual(pipeline.system_prompt, "new")
        self.assertEqual(pipeline.user_template, "new")
        self.assertEqual(pipeline.chunks[0]["text"], "new")
        self.assertIs(pipeline.collection, new_collection)
        self.assertIs(pipeline.retriever.collection, new_collection)


if __name__ == "__main__":
    unittest.main()
