import tempfile
import unittest
from pathlib import Path

from app.core import DocumentStore, answer_question, chunk_text, embed


class ChunkTests(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(chunk_text("   "), [])

    def test_overlap_and_coverage(self):
        text = " ".join(f"word{i}" for i in range(400))
        chunks = chunk_text(text, size=200, overlap=40)
        self.assertGreater(len(chunks), 1)
        self.assertIn("word399", chunks[-1])


class EmbedTests(unittest.TestCase):
    def test_deterministic_and_normalised(self):
        a = embed("hello rag world")
        b = embed("hello rag world")
        self.assertEqual(a, b)
        norm = sum(v * v for v in a) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=6)


class StoreAndAnswerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = DocumentStore(Path(self.tmp.name) / "store.json")
        self.store.add_document(
            "Cats",
            "Cats are small domesticated mammals. Cats sleep for most of the day and groom themselves often.",
        )
        self.store.add_document(
            "Rockets",
            "Rockets use thrust to reach orbit. Rocket engines burn fuel and oxidizer to produce exhaust gas.",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_search_ranks_relevant_first(self):
        results = self.store.search("do cats sleep a lot", top_k=2)
        self.assertTrue(results)
        self.assertEqual(results[0]["document_title"], "Cats")

    def test_answer_has_citations(self):
        out = answer_question(self.store, "how do rockets reach orbit?")
        self.assertTrue(out["citations"])
        self.assertEqual(out["citations"][0]["document_title"], "Rockets")
        self.assertIn("mode", out)

    def test_persistence_roundtrip(self):
        reloaded = DocumentStore(Path(self.tmp.name) / "store.json")
        self.assertEqual(len(reloaded.list_documents()), 2)

    def test_empty_store_answer(self):
        empty = DocumentStore(Path(self.tmp.name) / "empty.json")
        out = answer_question(empty, "anything?")
        self.assertEqual(out["citations"], [])


if __name__ == "__main__":
    unittest.main()
