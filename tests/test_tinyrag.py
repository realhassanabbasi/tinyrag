"""Tests for tinyrag. Run: python -m unittest discover -s tests"""

import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tinyrag import (__version__, answerer, ask_batch, check, chunker,
                     compare, context, diff, evidence, merge, retriever,
                     lint, search, serve, skill_gate, skills, stats, store,
                     vectorizer)
from tinyrag.cli import main


class TestChunker(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(chunker.chunk_text(""), [])

    def test_short_text_single_chunk(self):
        self.assertEqual(chunker.chunk_text("a b c", size=10), ["a b c"])

    def test_overlap_keeps_context(self):
        chunks = chunker.chunk_text("w1 w2 w3 w4 w5 w6", size=4, overlap=2)
        self.assertEqual(chunks[0], "w1 w2 w3 w4")
        self.assertEqual(chunks[1], "w3 w4 w5 w6")  # overlap of 2 words

    def test_no_overlap(self):
        chunks = chunker.chunk_text("w1 w2 w3 w4", size=2, overlap=0)
        self.assertEqual(chunks, ["w1 w2", "w3 w4"])

    def test_bad_size_raises(self):
        with self.assertRaises(ValueError):
            chunker.chunk_text("hello", size=0)


class TestVectorizer(unittest.TestCase):
    def test_tokenize_lowercases(self):
        self.assertEqual(vectorizer.tokenize("Hello WORLD!"), ["hello", "world"])

    def test_idf_common_term_lower(self):
        idf = vectorizer.build_idf([["a", "b"], ["a", "c"], ["a", "d"]])
        self.assertLess(idf["a"], idf["b"])  # 'a' in every doc → less weight

    def test_vector_is_normalized(self):
        idf = vectorizer.build_idf([["x", "y"], ["x", "z"]])
        vec = vectorizer.vectorize(["x", "x", "y"], idf)
        norm = sum(w * w for w in vec.values()) ** 0.5
        self.assertAlmostEqual(norm, 1.0)

    def test_cosine_identical_is_one(self):
        idf = vectorizer.build_idf([["x", "y"]])
        vec = vectorizer.vectorize(["x", "y"], idf)
        self.assertAlmostEqual(vectorizer.cosine(vec, vec), 1.0)

    def test_cosine_disjoint_is_zero(self):
        idf = vectorizer.build_idf([["x"], ["y"]])
        a = vectorizer.vectorize(["x"], idf)
        b = vectorizer.vectorize(["y"], idf)
        self.assertEqual(vectorizer.cosine(a, b), 0.0)


class TestRetriever(unittest.TestCase):
    def test_best_match_first(self):
        docs = [["cat", "sat"], ["dog", "barked"], ["cat", "sat", "mat"]]
        idf = vectorizer.build_idf(docs)
        vecs = [vectorizer.vectorize(d, idf) for d in docs]
        q = vectorizer.vectorize(["cat", "mat"], idf)
        top = retriever.retrieve(q, vecs, k=2)
        self.assertEqual(top[0][0], 2)  # doc with both terms wins
        self.assertEqual(len(top), 2)


class TestAnswerer(unittest.TestCase):
    def _chunks(self):
        return [
            {"doc": "a.txt", "chunk_id": 0,
             "text": "Cats sleep all day. Dogs bark at night."},
            {"doc": "b.txt", "chunk_id": 0,
             "text": "Python is a programming language. It is very popular."},
        ]

    def test_picks_sentence_with_query_terms(self):
        chunks = self._chunks()
        docs = [vectorizer.tokenize(c["text"]) for c in chunks]
        idf = vectorizer.build_idf(docs)
        vecs = [vectorizer.vectorize(d, idf) for d in docs]
        q = vectorizer.vectorize(vectorizer.tokenize("what do dogs do"), idf)
        ranked = retriever.retrieve(q, vecs, k=2)
        res = answerer.answer(set(vectorizer.tokenize("what do dogs do")),
                              idf, ranked, chunks)
        self.assertIn("bark", res["text"])
        self.assertEqual(res["doc"], "a.txt")

    def test_no_match_says_so(self):
        chunks = self._chunks()
        docs = [vectorizer.tokenize(c["text"]) for c in chunks]
        idf = vectorizer.build_idf(docs)
        res = answerer.answer({"zzzqqq"}, idf, [(0, 0.01)], chunks)
        self.assertIsNone(res["doc"])
        self.assertEqual(res["confidence"], 0.0)


class TestStore(unittest.TestCase):
    def test_roundtrip(self):
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "idx.json")
            index = {"chunks": [{"doc": "a", "text": "hi"}],
                     "idf": {"hi": 1.0}, "vectors": [{"hi": 1.0}]}
            store.save_index(index, path)
            self.assertEqual(store.load_index(path), index)
        finally:
            shutil.rmtree(tmp)


class TestEndToEnd(unittest.TestCase):
    def test_index_and_ask_sample_docs(self):
        base = os.path.join(os.path.dirname(__file__), "..", "tinyrag",
                            "data", "sample_docs")
        records = chunker.chunk_folder(base)
        self.assertGreaterEqual(len(records), 3)
        toks = [vectorizer.tokenize(r["text"]) for r in records]
        idf = vectorizer.build_idf(toks)
        vecs = [vectorizer.vectorize(t, idf) for t in toks]
        q = "what is backpropagation"
        qv = vectorizer.vectorize(vectorizer.tokenize(q), idf)
        ranked = retriever.retrieve(qv, vecs, k=3)
        res = answerer.answer(set(vectorizer.tokenize(q)), idf, ranked, records)
        self.assertEqual(res["doc"], "neural-networks.txt")
        self.assertIn("backprop", res["text"].lower())


class TestEvidence(unittest.TestCase):
    def _chunks(self):
        return [
            {"doc": "a.txt", "chunk_id": 0,
             "text": "Cats sleep all day. Dogs bark at night."},
            {"doc": "b.txt", "chunk_id": 2,
             "text": "Python is a programming language. It is very popular."},
        ]

    def test_payload_shape(self):
        rows = evidence.evidence_payload([(0, 0.29), (1, 0.10)], self._chunks())
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], {"rank": 1, "doc": "a.txt", "chunk_id": 0,
                                   "score": 0.29,
                                   "excerpt": "Cats sleep all day. Dogs bark at night."})
        self.assertEqual(rows[1]["rank"], 2)
        self.assertEqual(rows[1]["doc"], "b.txt")
        self.assertEqual(rows[1]["chunk_id"], 2)

    def test_zero_score_dropped(self):
        rows = evidence.evidence_payload([(0, 0.29), (1, 0.0)], self._chunks())
        self.assertEqual(len(rows), 1)  # a zero-score chunk matched nothing

    def test_excerpt_truncates(self):
        long_text = "word " * 100
        chunks = [{"doc": "a.txt", "chunk_id": 0, "text": long_text}]
        rows = evidence.evidence_payload([(0, 0.5)], chunks, excerpt_chars=20)
        self.assertTrue(rows[0]["excerpt"].endswith("…"))
        self.assertLessEqual(len(rows[0]["excerpt"]), 21)

    def test_n_caps_rows(self):
        rows = evidence.evidence_payload([(0, 0.29), (1, 0.10)],
                                         self._chunks(), n=1)
        self.assertEqual(len(rows), 1)

    def test_format_evidence(self):
        rows = evidence.evidence_payload([(0, 0.29)], self._chunks())
        text = evidence.format_evidence(rows)
        self.assertIn("Evidence:", text)
        self.assertIn("1. a.txt (chunk 0, 0.29)", text)
        self.assertIn("Cats sleep all day", text)


class TestAskSources(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.idx = os.path.join(self.tmp, "index.json")
        base = os.path.join(os.path.dirname(__file__), "..", "tinyrag",
                            "data", "sample_docs")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", base, "--out", self.idx])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _ask(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["ask", *argv, "--index", self.idx])
        return buf.getvalue()

    def test_sources_shows_evidence(self):
        out = self._ask("what is backpropagation", "--sources", "2")
        self.assertIn("Evidence:", out)
        self.assertIn("neural-networks.txt", out)
        self.assertIn("1. ", out)

    def test_default_ask_hides_evidence(self):
        out = self._ask("what is backpropagation")
        self.assertNotIn("Evidence:", out)

    def test_json_carries_sources(self):
        out = self._ask("what is backpropagation", "--json")
        payload = json.loads(out)  # pure JSON, no stray text
        self.assertEqual(payload["doc"], "neural-networks.txt")
        self.assertIn("backprop", payload["answer"].lower())
        self.assertGreaterEqual(len(payload["sources"]), 1)
        self.assertEqual(payload["sources"][0]["rank"], 1)
        self.assertIn("excerpt", payload["sources"][0])

    def test_miss_has_no_evidence(self):
        out = self._ask("what is the capital of france", "--sources", "3")
        self.assertNotIn("Evidence:", out)
        self.assertIn("couldn't find anything", out)

    def test_version_is_1_20_0(self):
        self.assertEqual(__version__, "1.26.0")


class TestContext(unittest.TestCase):
    def _setup(self):
        chunks = [
            {"doc": "a.txt", "chunk_id": 0,
             "text": "Backpropagation computes gradients. "
                     "It uses the chain rule. "
                     "Neural networks learn from data."},
            {"doc": "b.txt", "chunk_id": 0,
             "text": "RAG grounds answers in retrieved documents. "
                     "Hallucination drops when the model quotes sources."},
            {"doc": "c.txt", "chunk_id": 0,
             "text": "Cats sleep all day. Dogs bark at night."},
        ]
        docs = [vectorizer.tokenize(c["text"]) for c in chunks]
        return chunks, vectorizer.build_idf(docs)

    def test_whole_chunks_kept_under_budget(self):
        chunks, idf = self._setup()
        total = sum(len(c["text"]) for c in chunks)
        fit = context.fit_context([(0, 0.9), (1, 0.8), (2, 0.7)], chunks,
                                  total + 100, {"backpropagation"}, idf)
        self.assertEqual(fit["kept"], 3)
        self.assertEqual(fit["trimmed"], 0)
        self.assertEqual(fit["dropped"], 0)
        self.assertFalse(fit["truncated"])
        self.assertEqual(fit["chars_in"], total)
        self.assertEqual(fit["chars_out"], total)
        self.assertEqual([e["chunk"]["text"] for e in fit["entries"]],
                         [c["text"] for c in chunks])

    def test_keeps_best_first_and_trims_next(self):
        chunks, idf = self._setup()
        first_sent = "RAG grounds answers in retrieved documents."
        budget = len(chunks[0]["text"]) + len(first_sent)
        fit = context.fit_context([(0, 0.9), (1, 0.8)], chunks, budget,
                                  {"rag"}, idf)
        self.assertEqual(fit["kept"], 2)
        self.assertEqual(fit["trimmed"], 1)
        self.assertEqual(fit["dropped"], 0)
        self.assertTrue(fit["truncated"])
        self.assertTrue(fit["entries"][1]["trimmed"])
        self.assertEqual(fit["entries"][1]["chunk"]["text"], first_sent)
        self.assertEqual(fit["chars_in"], budget)

    def test_trim_keeps_best_sentences_in_original_order(self):
        chunks = [
            {"doc": "a.txt", "chunk_id": 0,
             "text": "Data flows through layers. Cats sleep all day. "
                     "Backpropagation computes gradients."},
            {"doc": "b.txt", "chunk_id": 0,
             "text": "Data is everywhere in these notes."},
        ]
        docs = [vectorizer.tokenize(c["text"]) for c in chunks]
        idf = vectorizer.build_idf(docs)
        # "backpropagation" is rarer than "data", so the last sentence
        # scores highest and is picked first — but the trimmed chunk must
        # still read in original order, with the no-term middle sentence
        # dropped.
        s1 = "Data flows through layers."
        s3 = "Backpropagation computes gradients."
        fit = context.fit_context([(0, 0.9)], chunks,
                                  len(s1) + 1 + len(s3),
                                  {"data", "backpropagation"}, idf)
        self.assertEqual(fit["trimmed"], 1)
        self.assertEqual(fit["entries"][0]["chunk"]["text"],
                         f"{s1} {s3}")

    def test_trim_drops_sentences_without_query_terms(self):
        chunks, idf = self._setup()
        # Budget fits only the first sentence of chunk 1; the second has
        # no query term, so it is dropped rather than kept as filler.
        first_sent = "RAG grounds answers in retrieved documents."
        fit = context.fit_context([(1, 0.8)], chunks, len(first_sent),
                                  {"rag"}, idf)
        self.assertEqual(fit["entries"][0]["chunk"]["text"], first_sent)

    def test_drops_chunk_when_nothing_fits(self):
        chunks, idf = self._setup()
        fit = context.fit_context([(0, 0.9), (1, 0.8)], chunks, 5,
                                  {"backpropagation"}, idf)
        self.assertEqual(fit["kept"], 0)
        self.assertEqual(fit["dropped"], 2)
        self.assertTrue(fit["truncated"])
        self.assertEqual(fit["entries"], [])

    def test_zero_score_chunks_are_not_context(self):
        chunks, idf = self._setup()
        fit = context.fit_context([(0, 0.9), (2, 0.0)], chunks, 10 ** 6,
                                  {"backpropagation"}, idf)
        self.assertEqual(fit["kept"], 1)
        self.assertEqual(fit["chars_out"], len(chunks[0]["text"]))

    def test_budget_below_one_raises(self):
        chunks, idf = self._setup()
        with self.assertRaises(ValueError):
            context.fit_context([(0, 0.9)], chunks, 0,
                                {"backpropagation"}, idf)

    def test_score_sentence_prefers_rare_query_terms(self):
        # "backpropagation" in 1 of 3 docs, "data" in 2 of 3: the rare
        # term must score higher, and a sentence with no query term 0.
        idf = vectorizer.build_idf(
            [["backpropagation", "x"], ["data", "y"], ["data", "z"]])
        rare = context.score_sentence("Backpropagation computes gradients.",
                                      {"backpropagation"}, idf)
        common = context.score_sentence("Data flows through layers.",
                                        {"data"}, idf)
        self.assertGreater(rare, common)
        self.assertGreater(common, 0)
        self.assertEqual(
            context.score_sentence("Cats sleep all day.",
                                   {"backpropagation"}, idf), 0.0)

    def test_payload_schema(self):
        chunks, idf = self._setup()
        fit = context.fit_context([(0, 0.9), (1, 0.8)], chunks, 10 ** 6,
                                  {"backpropagation"}, idf)
        payload = context.context_payload(fit)
        self.assertEqual(set(payload), {"budget", "chars_in", "chars_out",
                                        "kept", "trimmed", "dropped",
                                        "truncated", "chunks"})
        row = payload["chunks"][0]
        self.assertEqual(set(row), {"doc", "chunk_id", "score", "trimmed",
                                    "chars", "text"})
        self.assertEqual(row["doc"], "a.txt")

    def test_format_context_marks_trimmed(self):
        chunks, idf = self._setup()
        first_sent = "RAG grounds answers in retrieved documents."
        budget = len(chunks[0]["text"]) + len(first_sent)
        fit = context.fit_context([(0, 0.9), (1, 0.8)], chunks, budget,
                                  {"rag"}, idf)
        out = context.format_context(fit)
        self.assertIn("Context:", out)
        self.assertIn("(trimmed)", out)
        self.assertIn(first_sent, out)

    def test_format_context_empty_budget(self):
        chunks, idf = self._setup()
        fit = context.fit_context([(0, 0.9)], chunks, 5,
                                  {"backpropagation"}, idf)
        self.assertIn("nothing fit", context.format_context(fit))


class TestAskContext(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.idx = os.path.join(self.tmp, "index.json")
        base = os.path.join(os.path.dirname(__file__), "..", "tinyrag",
                            "data", "sample_docs")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", base, "--out", self.idx])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _ask(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["ask", *argv, "--index", self.idx])
        return buf.getvalue()

    def test_max_context_prints_context_line(self):
        out = self._ask("what is backpropagation", "--max-context", "200")
        self.assertIn("context:", out)
        self.assertIn("/ 200 chars", out)

    def test_max_context_caps_chars_in_json(self):
        out = self._ask("what is backpropagation", "--max-context", "200",
                        "--json")
        payload = json.loads(out)  # pure JSON, no stray text
        self.assertEqual(payload["context"]["budget"], 200)
        self.assertLessEqual(payload["context"]["chars_in"], 200)
        self.assertTrue(payload["context"]["truncated"])
        self.assertIn("backprop", payload["answer"].lower())

    def test_show_context_prints_fitted_context(self):
        out = self._ask("what is backpropagation", "--max-context", "200",
                        "--show-context")
        self.assertIn("Context:", out)
        self.assertIn("neural-networks.txt", out)

    def test_show_context_without_budget_shows_whole_chunks(self):
        out = self._ask("what is backpropagation", "--show-context")
        self.assertIn("Context:", out)
        self.assertIn("0 trimmed, 0 dropped", out)

    def test_tiny_budget_misses_honestly(self):
        out = self._ask("what is backpropagation", "--max-context", "5")
        self.assertIn("couldn't find anything", out)
        self.assertIn("raise --max-context", out)

    def test_bad_budget_exits_1(self):
        with self.assertRaises(SystemExit) as cm:
            self._ask("what is backpropagation", "--max-context", "0")
        self.assertEqual(cm.exception.code, 1)

    def test_json_context_is_null_without_budget(self):
        out = self._ask("what is backpropagation", "--json")
        self.assertIsNone(json.loads(out)["context"])

    def test_huge_budget_answer_matches_no_budget(self):
        plain = self._ask("what is backpropagation")
        budgeted = self._ask("what is backpropagation",
                             "--max-context", "100000")
        self.assertIn("backprop", budgeted.lower())
        plain_answer = [l for l in plain.splitlines()
                        if l.startswith("A: ")][0]
        budgeted_answer = [l for l in budgeted.splitlines()
                           if l.startswith("A: ")][0]
        self.assertEqual(plain_answer, budgeted_answer)


class TestRefresh(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs = os.path.join(self.tmp, "docs")
        os.makedirs(self.docs)
        self.idx = os.path.join(self.tmp, "index.json")
        self._write("a.txt", "alpha beta gamma " * 30)
        self._write("b.txt", "delta epsilon zeta " * 30)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", self.docs, "--out", self.idx])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, name, text):
        with open(os.path.join(self.docs, name), "w", encoding="utf-8") as f:
            f.write(text)

    def _refresh(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["refresh", self.docs, "--index", self.idx, *argv])
        return buf.getvalue()

    def _ask(self, question):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["ask", question, "--index", self.idx])
        return buf.getvalue()

    def test_no_change_refresh_keeps_everything(self):
        out = self._refresh()
        self.assertIn("Unchanged: 2 (a.txt, b.txt)", out)
        self.assertIn("Added: 0", out)
        self.assertIn("index now: 2 documents, 2 chunks", out)
        self.assertIn("alpha", self._ask("what is alpha beta"))

    def test_edited_file_is_updated_and_searchable(self):
        self._write("a.txt", "quokka wombat koala " * 30)
        out = self._refresh()
        self.assertIn("Updated: 1 (a.txt)", out)
        self.assertIn("Unchanged: 1 (b.txt)", out)
        self.assertIn("quokka", self._ask("what is a quokka wombat"))

    def test_added_file_is_indexed(self):
        self._write("c.txt", "mango papaya guava " * 30)
        out = self._refresh()
        self.assertIn("Added: 1 (c.txt)", out)
        self.assertIn("mango", self._ask("what is mango papaya"))

    def test_deleted_file_is_removed(self):
        os.remove(os.path.join(self.docs, "b.txt"))
        out = self._refresh()
        self.assertIn("Removed: 1 (b.txt)", out)
        self.assertIn("index now: 1 documents, 1 chunks", out)
        self.assertIn("couldn't find anything",
                      self._ask("what is delta epsilon"))

    def test_legacy_index_rebuilds_once(self):
        index = store.load_index(self.idx)
        index.pop("meta", None)  # simulate a v1.1.0 index
        store.save_index(index, self.idx)
        out = self._refresh()
        self.assertIn("no file signatures", out)
        self.assertIn("Updated: 2 (a.txt, b.txt)", out)
        out2 = self._refresh()  # second refresh is a normal no-op
        self.assertNotIn("no file signatures", out2)
        self.assertIn("Unchanged: 2", out2)

    def test_missing_index_says_index_first(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["refresh", self.docs, "--index",
                  os.path.join(self.tmp, "nope.json")])
        self.assertIn("run `tinyrag index", buf.getvalue())

    def test_missing_folder_says_so(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["refresh", os.path.join(self.tmp, "gone"),
                  "--index", self.idx])
        self.assertIn("no such folder", buf.getvalue())

    def test_json_report_schema(self):
        out = self._refresh("--json")
        report = json.loads(out)  # pure JSON, no stray text
        self.assertEqual(report["added"], [])
        self.assertEqual(report["unchanged"], ["a.txt", "b.txt"])
        self.assertEqual(report["docs"], 2)
        self.assertEqual(report["chunks"], 2)
        self.assertFalse(report["legacy"])


class TestStats(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs = os.path.join(self.tmp, "docs")
        os.makedirs(self.docs)
        self.idx = os.path.join(self.tmp, "index.json")
        self._write("a.txt", "alpha beta gamma " * 30)
        self._write("b.txt", "delta epsilon zeta " * 30)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", self.docs, "--out", self.idx])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, name, text):
        with open(os.path.join(self.docs, name), "w", encoding="utf-8") as f:
            f.write(text)

    def _stats(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["stats", "--index", self.idx, *argv])
        return buf.getvalue()

    def _payload(self):
        return stats.stats_payload(store.load_index(self.idx))

    def test_payload_aggregates(self):
        payload = self._payload()
        self.assertEqual(payload["documents"], 2)
        self.assertEqual(payload["chunks"], 2)
        self.assertEqual(payload["terms"], 6)  # alpha..zeta, stopwords none
        self.assertEqual(payload["total_words"], 180)
        self.assertEqual(payload["avg_chunk_words"], 90.0)
        self.assertTrue(payload["has_data"])

    def test_per_doc_rows(self):
        payload = self._payload()
        self.assertEqual(payload["docs"], [
            {"doc": "a.txt", "chunks": 1, "words": 90},
            {"doc": "b.txt", "chunks": 1, "words": 90},
        ])
        self.assertEqual(payload["largest_doc"]["chunks"], 1)

    def test_top_terms_by_chunk_count(self):
        chunks = [
            {"doc": "a.txt", "chunk_id": 0, "text": "alpha beta"},
            {"doc": "b.txt", "chunk_id": 0, "text": "alpha gamma"},
            {"doc": "c.txt", "chunk_id": 0, "text": "delta"},
        ]
        idf = vectorizer.build_idf([vectorizer.tokenize(c["text"])
                                    for c in chunks])
        payload = stats.stats_payload({"chunks": chunks, "idf": idf,
                                       "vectors": []})
        self.assertEqual(payload["top_terms"][0],
                         {"term": "alpha", "chunks": 2})
        self.assertEqual(len(payload["top_terms"]), 4)

    def test_empty_index_payload(self):
        payload = stats.stats_payload({"chunks": [], "idf": {}, "vectors": []})
        self.assertFalse(payload["has_data"])
        self.assertEqual(payload["documents"], 0)
        self.assertEqual(payload["chunks"], 0)
        self.assertEqual(payload["terms"], 0)
        self.assertEqual(payload["docs"], [])
        self.assertEqual(payload["top_terms"], [])
        self.assertIsNone(payload["largest_doc"])
        self.assertIn("run `tinyrag index",
                      stats.format_stats(payload))

    def test_cli_text_output(self):
        out = self._stats()
        self.assertIn("Documents: 2", out)
        self.assertIn("Chunks: 2", out)
        self.assertIn("Vocabulary: 6 terms", out)
        self.assertIn("Words: 180 (avg 90.0 per chunk)", out)
        self.assertIn("a.txt — 1 chunk, 90 words", out)
        self.assertIn("Most common terms", out)
        self.assertIn("alpha — in 1 chunk", out)

    def test_cli_json_schema(self):
        payload = json.loads(self._stats("--json"))  # pure JSON, no stray text
        self.assertEqual(payload["documents"], 2)
        self.assertEqual(payload["chunks"], 2)
        self.assertEqual(payload["terms"], 6)
        self.assertEqual(payload["total_words"], 180)
        self.assertEqual(payload["avg_chunk_words"], 90.0)
        self.assertTrue(payload["has_data"])
        self.assertEqual(len(payload["docs"]), 2)
        self.assertEqual(len(payload["top_terms"]), 6)

    def test_cli_missing_index_says_index_first(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["stats", "--index", os.path.join(self.tmp, "nope.json")])
        self.assertIn("run `tinyrag index", buf.getvalue())

    def test_largest_doc_picks_most_chunks(self):
        chunks = [
            {"doc": "a.txt", "chunk_id": 0, "text": "alpha beta"},
            {"doc": "a.txt", "chunk_id": 1, "text": "gamma delta"},
            {"doc": "b.txt", "chunk_id": 0, "text": "epsilon zeta"},
        ]
        idf = vectorizer.build_idf([vectorizer.tokenize(c["text"])
                                    for c in chunks])
        payload = stats.stats_payload({"chunks": chunks, "idf": idf,
                                       "vectors": []})
        self.assertEqual(payload["largest_doc"],
                         {"doc": "a.txt", "chunks": 2, "words": 4})


class TestCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs = os.path.join(self.tmp, "docs")
        os.makedirs(self.docs)
        self.idx = os.path.join(self.tmp, "index.json")
        self.qfile = os.path.join(self.tmp, "questions.json")
        self._write("a.txt", "alpha beta gamma " * 30)
        self._write("b.txt", "delta epsilon zeta " * 30)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", self.docs, "--out", self.idx])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, name, text):
        with open(os.path.join(self.docs, name), "w", encoding="utf-8") as f:
            f.write(text)

    def _questions(self):
        return [
            {"question": "what is alpha beta", "expect": None},
            {"question": "what is delta epsilon", "expect": None},
        ]

    def _check(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["check", self.qfile, "--index", self.idx, *argv])
        return buf.getvalue()

    def _record(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["check", self.qfile, "--index", self.idx, "--record"])
        return buf.getvalue()

    def _save_questions(self, questions):
        check.save_questions(self.qfile, questions)

    def test_record_fills_expectations_from_index(self):
        self._save_questions(self._questions())
        out = self._record()
        self.assertIn("recorded 2 expectation(s)", out)
        recorded = check.load_questions(self.qfile)
        self.assertEqual(recorded[0]["expect"], "a.txt")
        self.assertEqual(recorded[1]["expect"], "b.txt")

    def test_check_steady_when_nothing_changed(self):
        self._save_questions(self._questions())
        self._record()
        payload = check.check_payload(store.load_index(self.idx),
                                      check.load_questions(self.qfile))
        self.assertEqual(payload["checked"], 2)
        self.assertEqual(payload["steady"], 2)
        self.assertEqual(payload["changed"], 0)
        self.assertEqual(payload["unrecorded"], 0)

    def test_check_flags_changed_after_edit_and_refresh(self):
        self._save_questions(self._questions())
        self._record()
        self._write("a.txt", "quokka wombat koala " * 30)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["refresh", self.docs, "--index", self.idx])
        payload = check.check_payload(store.load_index(self.idx),
                                      check.load_questions(self.qfile))
        self.assertEqual(payload["changed"], 1)
        changed = [r for r in payload["results"]
                   if r["verdict"] == "changed"][0]
        self.assertEqual(changed["question"], "what is alpha beta")
        self.assertEqual(changed["expect"], "a.txt")
        self.assertIsNone(changed["now"])  # alpha is gone: an honest miss
        self.assertEqual(payload["steady"], 1)

    def test_unrecorded_question_is_not_a_failure(self):
        self._save_questions(self._questions())
        payload = check.check_payload(store.load_index(self.idx),
                                      check.load_questions(self.qfile))
        self.assertEqual(payload["unrecorded"], 2)
        self.assertEqual(payload["changed"], 0)
        out = self._check()
        self.assertIn("no expectation recorded", out)
        self.assertIn("2 unrecorded", out)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            check.load_questions(os.path.join(self.tmp, "gone.json"))

    def test_malformed_json_raises(self):
        bad = os.path.join(self.tmp, "bad.json")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("{not json")
        with self.assertRaises(ValueError):
            check.load_questions(bad)
        with open(bad, "w", encoding="utf-8") as f:
            json.dump({"questions": [{"nope": 1}]}, f)
        with self.assertRaises(ValueError):
            check.load_questions(bad)

    def test_cli_text_and_json(self):
        self._save_questions(self._questions())
        self._record()
        out = self._check()
        self.assertIn("2 checked: 2 steady, 0 changed", out)
        self.assertIn("✓ what is alpha beta", out)
        payload = json.loads(self._check("--json"))  # pure JSON
        self.assertEqual(payload["checked"], 2)
        self.assertEqual(payload["steady"], 2)
        self.assertEqual(payload["results"][0]["verdict"], "steady")
        self.assertEqual(payload["results"][0]["expect"], "a.txt")
        self.assertEqual(payload["results"][0]["now"], "a.txt")

    def test_fail_on_change_exit_codes(self):
        self._save_questions(self._questions())
        self._record()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):  # steady: exit 0, no raise
            main(["check", self.qfile, "--index", self.idx,
                  "--fail-on-change"])
        self._write("a.txt", "quokka wombat koala " * 30)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["refresh", self.docs, "--index", self.idx])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                main(["check", self.qfile, "--index", self.idx,
                      "--fail-on-change"])
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("1 changed", buf.getvalue())

    def test_cli_missing_file_exits_1(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                main(["check", os.path.join(self.tmp, "gone.json"),
                      "--index", self.idx])
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("no such file", buf.getvalue())


class TestCheckBudget(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs = os.path.join(self.tmp, "docs")
        os.makedirs(self.docs)
        self.idx = os.path.join(self.tmp, "index.json")
        self.qfile = os.path.join(self.tmp, "questions.json")
        # Real sentences, so the budget can trim a chunk instead of
        # dropping it whole: one chunk per doc (30 short sentences each).
        self._write("a.txt", "Alpha beta gamma. " * 30)
        self._write("b.txt", "Delta epsilon zeta. " * 30)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", self.docs, "--out", self.idx])
        self._write_questions([
            {"question": "what is alpha beta", "expect": "a.txt"},
            {"question": "what is delta epsilon", "expect": "b.txt"},
        ])
        self.index = store.load_index(self.idx)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, name, text):
        with open(os.path.join(self.docs, name), "w", encoding="utf-8") as f:
            f.write(text)

    def _write_questions(self, entries):
        with open(self.qfile, "w", encoding="utf-8") as f:
            json.dump({"questions": entries}, f)

    def _payload(self, max_context=None):
        questions = check.load_questions(self.qfile)
        return check.check_payload(self.index, questions,
                                   max_context=max_context)

    def _run(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["check", self.qfile, "--index", self.idx, *argv])
        return buf.getvalue()

    def test_rows_agree_with_ask_budget(self):
        # The check row with a budget must equal the one-off ask with
        # the same budget — same pipeline, same fit, per question.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["ask", "what is alpha beta", "--index", self.idx,
                  "--max-context", "200", "--json"])
        cli = json.loads(buf.getvalue())
        row = self._payload(max_context=200)["results"][0]
        self.assertEqual(row["now"], cli["doc"])
        self.assertEqual(row["confidence"], cli["confidence"])
        self.assertEqual(row["context"], cli["context"])
        self.assertEqual(row["verdict"], "steady")

    def test_payload_carries_budget_and_context(self):
        payload = self._payload(max_context=200)
        self.assertEqual(payload["max_context"], 200)
        row = payload["results"][0]
        self.assertEqual(row["context"]["budget"], 200)
        self.assertLessEqual(row["context"]["chars_in"], 200)
        self.assertTrue(row["context"]["truncated"])
        plain = self._payload()
        self.assertIsNone(plain["max_context"])
        for row in plain["results"]:
            self.assertIsNone(row["context"])

    def test_tiny_budget_flags_change_honestly(self):
        # Baseline says a.txt; under a 5-char budget nothing fits,
        # so the answer vanishes — a change, not a pass.
        payload = self._payload(max_context=5)
        row = payload["results"][0]
        self.assertEqual(row["verdict"], "changed")
        self.assertIsNone(row["now"])
        self.assertEqual(row["context"]["kept"], 0)

    def test_record_under_budget_guards_budgeted_answers(self):
        recorded = check.record_expectations(
            self.index, check.load_questions(self.qfile), max_context=200)
        self.assertEqual(recorded[0]["expect"], "a.txt")
        self.assertEqual(recorded[1]["expect"], "b.txt")
        payload = check.check_payload(self.index, recorded,
                                      max_context=200)
        self.assertEqual(payload["steady"], 2)
        self.assertEqual(payload["changed"], 0)

    def test_bad_budget_raises(self):
        with self.assertRaises(ValueError):
            self._payload(max_context=0)
        with self.assertRaises(ValueError):
            check.record_expectations(
                self.index, check.load_questions(self.qfile),
                max_context=0)

    def test_cli_text_names_budget_in_summary(self):
        out = self._run("--max-context", "200")
        self.assertIn("2 checked: 2 steady, 0 changed", out)
        self.assertIn("(budget 200 chars/question)", out)
        plain = self._run()
        self.assertNotIn("budget", plain)

    def test_cli_json_carries_budget(self):
        payload = json.loads(self._run("--max-context", "200", "--json"))
        self.assertEqual(payload["max_context"], 200)
        self.assertEqual(payload["results"][0]["context"]["budget"], 200)

    def test_cli_record_names_budget(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["check", self.qfile, "--index", self.idx, "--record",
                  "--max-context", "200"])
        self.assertIn("recorded 2 expectation(s) in", buf.getvalue())
        self.assertIn("(budget 200 chars/question)", buf.getvalue())
        recorded = check.load_questions(self.qfile)
        self.assertEqual(recorded[0]["expect"], "a.txt")

    def test_cli_bad_budget_exits_1(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                main(["check", self.qfile, "--index", self.idx,
                      "--max-context", "0"])
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("max-context must be at least 1", buf.getvalue())


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs = os.path.join(self.tmp, "docs")
        os.makedirs(self.docs)
        self.idx = os.path.join(self.tmp, "index.json")
        self._write("a.txt", "alpha beta gamma " * 30)
        self._write("b.txt", "delta epsilon zeta " * 30)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", self.docs, "--out", self.idx])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, name, text):
        with open(os.path.join(self.docs, name), "w", encoding="utf-8") as f:
            f.write(text)

    def _search(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["search", "--index", self.idx, *argv])
        return buf.getvalue()

    def _payload(self, query, k=5):
        return search.search_payload(store.load_index(self.idx), query, k=k)

    def test_matches_known_term(self):
        payload = self._payload("alpha beta")
        self.assertEqual(payload["total"], 1)
        self.assertEqual(payload["matches"][0]["doc"], "a.txt")
        self.assertEqual(payload["matches"][0]["chunk_id"], 0)
        self.assertGreater(payload["matches"][0]["score"], 0.0)
        self.assertEqual(payload["searched_chunks"], 2)

    def test_best_first_across_docs(self):
        payload = self._payload("alpha delta gamma")
        self.assertEqual(payload["total"], 2)
        scores = [row["score"] for row in payload["matches"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(payload["matches"][0]["doc"], "a.txt")
        self.assertEqual(payload["matches"][1]["doc"], "b.txt")

    def test_no_overlap_returns_empty(self):
        payload = self._payload("quokka wombat")
        self.assertEqual(payload["total"], 0)
        self.assertEqual(payload["matches"], [])
        self.assertIn("No matches for", search.format_search(payload))

    def test_k_limits_rows(self):
        payload = self._payload("alpha delta", k=1)
        self.assertEqual(payload["total"], 1)
        self.assertEqual(len(payload["matches"]), 1)

    def test_agrees_with_ask_evidence(self):
        # Same query, same retriever: search's top row must equal the
        # top evidence row `ask --sources` would print.
        index = store.load_index(self.idx)
        query = "alpha beta"
        q_vec = vectorizer.vectorize(vectorizer.tokenize(query),
                                     index["idf"])
        ranked = retriever.retrieve(q_vec, index["vectors"], k=3)
        rows = evidence.evidence_payload(ranked, index["chunks"], n=3)
        payload = self._payload(query, k=3)
        self.assertEqual(payload["matches"][0]["doc"], rows[0]["doc"])
        self.assertEqual(payload["matches"][0]["chunk_id"],
                         rows[0]["chunk_id"])
        self.assertEqual(payload["matches"][0]["score"], rows[0]["score"])

    def test_cli_text_output(self):
        out = self._search("alpha beta")
        self.assertIn('1 match for "alpha beta"', out)
        self.assertIn("a.txt (chunk 0,", out)
        self.assertIn("alpha beta gamma", out)

    def test_cli_json_schema(self):
        payload = json.loads(self._search("alpha delta", "--json"))
        self.assertEqual(payload["query"], "alpha delta")
        self.assertEqual(payload["total"], 2)
        self.assertEqual(payload["searched_chunks"], 2)
        self.assertEqual(len(payload["matches"]), 2)
        self.assertEqual(
            sorted(payload["matches"][0]),
            ["chunk_id", "doc", "excerpt", "rank", "score"])

    def test_cli_no_match_message(self):
        out = self._search("quokka wombat")
        self.assertIn('No matches for "quokka wombat"', out)
        self.assertIn("Try different words", out)

    def test_cli_missing_index_says_index_first(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["search", "alpha",
                  "--index", os.path.join(self.tmp, "nope.json")])
        self.assertIn("run `tinyrag index", buf.getvalue())


class TestAskBatch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs = os.path.join(self.tmp, "docs")
        os.makedirs(self.docs)
        self.idx = os.path.join(self.tmp, "index.json")
        self.qs = os.path.join(self.tmp, "questions.json")
        self._write("a.txt", "alpha beta gamma " * 30)
        self._write("b.txt", "delta epsilon zeta " * 30)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", self.docs, "--out", self.idx])
        self._write_questions([
            {"question": "what is alpha beta"},
            {"question": "what is delta epsilon"},
            {"question": "quokka wombat"},
        ])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, name, text):
        with open(os.path.join(self.docs, name), "w", encoding="utf-8") as f:
            f.write(text)

    def _write_questions(self, entries):
        with open(self.qs, "w", encoding="utf-8") as f:
            json.dump({"questions": entries}, f)

    def _payload(self):
        questions = check.load_questions(self.qs)
        return ask_batch.ask_batch_payload(store.load_index(self.idx),
                                           questions)

    def _run(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["ask-batch", "--index", self.idx, *argv])
        return buf.getvalue()

    def test_answers_known_question(self):
        row = self._payload()["questions"][0]
        self.assertTrue(row["answered"])
        self.assertEqual(row["doc"], "a.txt")
        self.assertEqual(row["chunk_id"], 0)
        self.assertGreater(row["confidence"], 0.0)
        self.assertIn("alpha beta gamma", row["answer"])

    def test_miss_is_honest(self):
        row = self._payload()["questions"][2]
        self.assertFalse(row["answered"])
        self.assertIsNone(row["doc"])
        self.assertEqual(row["confidence"], 0.0)
        self.assertEqual(row["answer"],
                         "I couldn't find anything relevant in your "
                         "documents.")

    def test_counts_math(self):
        payload = self._payload()
        self.assertEqual(payload["total"], 3)
        self.assertEqual(payload["answered"], 2)
        self.assertEqual(payload["missed"], 1)

    def test_agrees_with_ask(self):
        # Same question, same pipeline: the batch row must equal what
        # the answerer gives for a one-off ask.
        index = store.load_index(self.idx)
        question = "what is alpha beta"
        q_vec = vectorizer.vectorize(vectorizer.tokenize(question),
                                     index["idf"])
        ranked = retriever.retrieve(q_vec, index["vectors"], k=3)
        single = answerer.answer(set(vectorizer.tokenize(question)),
                                 index["idf"], ranked, index["chunks"])
        row = self._payload()["questions"][0]
        self.assertEqual(row["answer"], single["text"])
        self.assertEqual(row["doc"], single["doc"])
        self.assertEqual(row["confidence"], single["confidence"])

    def test_markdown_report(self):
        md = ask_batch.ask_batch_markdown(self._payload())
        self.assertIn("# TinyRAG answers", md)
        self.assertIn("## 1. what is alpha beta", md)
        self.assertIn("alpha beta gamma", md)
        self.assertIn("*Source: a.txt (chunk 0,", md)
        self.assertIn("## 3. quokka wombat", md)
        self.assertIn("*No answer found in the indexed documents.*", md)

    def test_cli_text_output(self):
        out = self._run(self.qs)
        self.assertIn("3 questions · 2 answered, 1 missed:", out)
        self.assertIn("1. what is alpha beta", out)
        self.assertIn("alpha beta gamma", out)
        self.assertIn("↳ a.txt (chunk 0,", out)
        self.assertIn("I couldn't find anything relevant", out)

    def test_cli_json_schema(self):
        payload = json.loads(self._run(self.qs, "--json"))
        self.assertEqual(sorted(payload),
                         ["answered", "max_context", "missed", "questions",
                          "total"])
        self.assertEqual(payload["total"], 3)
        self.assertEqual(payload["answered"], 2)
        row = payload["questions"][0]
        self.assertEqual(sorted(row),
                         ["answer", "answered", "chunk_id", "confidence",
                          "context", "doc", "question"])

    def test_cli_writes_markdown_file(self):
        report = os.path.join(self.tmp, "answers.md")
        out = self._run(self.qs, "-o", report)
        self.assertIn(f"wrote 2 answers (1 missed) to {report}", out)
        with open(report, encoding="utf-8") as f:
            md = f.read()
        self.assertIn("# TinyRAG answers", md)
        self.assertIn("alpha beta gamma", md)

    def test_cli_missing_file_exits_1(self):
        with self.assertRaises(SystemExit) as ctx:
            self._run(os.path.join(self.tmp, "nope.json"))
        self.assertEqual(ctx.exception.code, 1)

    def test_cli_malformed_file_exits_1(self):
        bad = os.path.join(self.tmp, "bad.json")
        with open(bad, "w", encoding="utf-8") as f:
            f.write('{"questions": ["not an object"]}')
        with self.assertRaises(SystemExit) as ctx:
            self._run(bad)
        self.assertEqual(ctx.exception.code, 1)


class TestAskBatchBudget(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs = os.path.join(self.tmp, "docs")
        os.makedirs(self.docs)
        self.idx = os.path.join(self.tmp, "index.json")
        self.qs = os.path.join(self.tmp, "questions.json")
        # Real sentences, so the budget can trim a chunk instead of
        # dropping it whole: one chunk per doc (90 words each).
        self._write("a.txt", "Alpha beta gamma. " * 30)
        self._write("b.txt", "Delta epsilon zeta. " * 30)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", self.docs, "--out", self.idx])
        self._write_questions([
            {"question": "what is alpha beta"},
            {"question": "what is delta epsilon"},
            {"question": "quokka wombat"},
        ])
        self.index = store.load_index(self.idx)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, name, text):
        with open(os.path.join(self.docs, name), "w", encoding="utf-8") as f:
            f.write(text)

    def _write_questions(self, entries):
        with open(self.qs, "w", encoding="utf-8") as f:
            json.dump({"questions": entries}, f)

    def _payload(self, max_context=None):
        questions = check.load_questions(self.qs)
        return ask_batch.ask_batch_payload(self.index, questions,
                                           max_context=max_context)

    def _run(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["ask-batch", "--index", self.idx, *argv])
        return buf.getvalue()

    def test_rows_agree_with_ask_budget(self):
        # The batch row with a budget must equal the one-off ask with
        # the same budget — same pipeline, same fit, per question.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["ask", "what is alpha beta", "--index", self.idx,
                  "--max-context", "200", "--json"])
        cli = json.loads(buf.getvalue())
        row = self._payload(max_context=200)["questions"][0]
        self.assertEqual(row["answer"], cli["answer"])
        self.assertEqual(row["doc"], cli["doc"])
        self.assertEqual(row["confidence"], cli["confidence"])
        self.assertEqual(row["context"], cli["context"])

    def test_payload_context_shape(self):
        row = self._payload(max_context=200)["questions"][0]
        ctx = row["context"]
        self.assertEqual(ctx["budget"], 200)
        self.assertLessEqual(ctx["chars_in"], 200)
        self.assertTrue(ctx["truncated"])
        self.assertGreaterEqual(ctx["kept"], 1)
        self.assertEqual(ctx["chunks"][0]["doc"], "a.txt")
        self.assertIn("alpha", row["answer"].lower())

    def test_payload_no_budget_context_is_null(self):
        payload = self._payload()
        self.assertIsNone(payload["max_context"])
        for row in payload["questions"]:
            self.assertIsNone(row["context"])
        budgeted = self._payload(max_context=200)
        # Same answers — the sample sentences fit the budget.
        self.assertEqual(budgeted["questions"][0]["answer"],
                         payload["questions"][0]["answer"])

    def test_payload_tiny_budget_misses_honestly(self):
        row = self._payload(max_context=5)["questions"][0]
        self.assertFalse(row["answered"])
        self.assertIsNone(row["doc"])
        self.assertIn("couldn't find", row["answer"])
        self.assertEqual(row["context"]["kept"], 0)
        self.assertEqual(row["context"]["chars_in"], 0)

    def test_payload_huge_budget_matches_no_budget(self):
        plain = self._payload()
        huge = self._payload(max_context=100000)
        self.assertEqual(huge["questions"][0]["answer"],
                         plain["questions"][0]["answer"])
        self.assertFalse(huge["questions"][0]["context"]["truncated"])

    def test_bad_budget_raises(self):
        with self.assertRaises(ValueError):
            ask_batch.ask_one(self.index, "what is alpha beta",
                              max_context=0)
        with self.assertRaises(ValueError):
            self._payload(max_context=0)

    def test_cli_text_shows_context_line(self):
        out = self._run(self.qs, "--max-context", "200")
        self.assertIn("3 questions · 2 answered, 1 missed:", out)
        self.assertIn("context: ", out)
        self.assertIn("/ 200 chars", out)
        self.assertIn("(1 kept, 1 trimmed, 0 dropped)", out)

    def test_cli_json_carries_context_and_budget(self):
        payload = json.loads(self._run(self.qs, "--max-context", "200",
                                       "--json"))
        self.assertEqual(payload["max_context"], 200)
        row = payload["questions"][0]
        self.assertEqual(row["context"]["budget"], 200)
        self.assertLessEqual(row["context"]["chars_in"], 200)
        self.assertEqual(payload["questions"][2]["context"]["kept"], 0)

    def test_cli_bad_budget_exits_1(self):
        with self.assertRaises(SystemExit) as ctx:
            self._run(self.qs, "--max-context", "0")
        self.assertEqual(ctx.exception.code, 1)

    def test_markdown_carries_context_line(self):
        md = ask_batch.ask_batch_markdown(self._payload(max_context=200))
        self.assertIn("*Context: ", md)
        self.assertIn("/ 200 chars (1 kept, 1 trimmed, 0 dropped)*", md)
        plain = ask_batch.ask_batch_markdown(self._payload())
        self.assertNotIn("Context:", plain)


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs_a = os.path.join(self.tmp, "docs_a")
        self.docs_b = os.path.join(self.tmp, "docs_b")
        os.makedirs(self.docs_a)
        os.makedirs(self.docs_b)
        self.idx_a = os.path.join(self.tmp, "index_a.json")
        self.idx_b = os.path.join(self.tmp, "index_b.json")
        self.qs = os.path.join(self.tmp, "questions.json")
        self._write(self.docs_a, "a.txt",
                    "Alpha is first. Beta is second. "
                    "Wombats dig burrows.")
        self._write(self.docs_a, "b.txt",
                    "Rivers flow to the sea. "
                    "Mountains rise above the clouds.")
        self._write(self.docs_b, "a.txt",
                    "Alpha is first. Beta is second. "
                    "Alpha beta together.")
        self._write(self.docs_b, "b.txt",
                    "Rivers flow to the sea. "
                    "Mountains rise above the clouds. "
                    "Quokkas are small marsupials.")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", self.docs_a, "--out", self.idx_a])
            main(["index", self.docs_b, "--out", self.idx_b])
        self._write_questions([
            {"question": "what is alpha beta"},
            {"question": "where does the river flow"},
            {"question": "what do wombats dig"},
            {"question": "what are quokkas"},
            {"question": "zebra xylophone"},
        ])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, folder, name, text):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)

    def _write_questions(self, entries):
        with open(self.qs, "w", encoding="utf-8") as f:
            json.dump({"questions": entries}, f)

    def _payload(self):
        questions = check.load_questions(self.qs)
        return compare.compare_payload(store.load_index(self.idx_a),
                                       store.load_index(self.idx_b),
                                       questions)

    def _run(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["compare", self.idx_a, self.idx_b, *argv])
        return buf.getvalue()

    def test_changed_answer_same_doc(self):
        row = self._payload()["questions"][0]
        self.assertEqual(row["status"], "changed")
        self.assertEqual(row["doc_a"], "a.txt")
        self.assertEqual(row["doc_b"], "a.txt")
        self.assertEqual(row["answer_a"], "Alpha is first.")
        self.assertEqual(row["answer_b"], "Alpha beta together.")

    def test_same_answer(self):
        row = self._payload()["questions"][1]
        self.assertEqual(row["status"], "same")
        self.assertEqual(row["answer_a"], row["answer_b"])
        self.assertEqual(row["doc_a"], "b.txt")
        self.assertEqual(row["doc_b"], "b.txt")

    def test_lost_answer(self):
        row = self._payload()["questions"][2]
        self.assertEqual(row["status"], "lost-answer")
        self.assertEqual(row["answer_a"], "Wombats dig burrows.")
        self.assertIsNone(row["doc_b"])

    def test_new_answer(self):
        row = self._payload()["questions"][3]
        self.assertEqual(row["status"], "new-answer")
        self.assertIsNone(row["doc_a"])
        self.assertEqual(row["answer_b"],
                         "Quokkas are small marsupials.")

    def test_still_missed(self):
        row = self._payload()["questions"][4]
        self.assertEqual(row["status"], "still-missed")
        self.assertIsNone(row["doc_a"])
        self.assertIsNone(row["doc_b"])

    def test_moved_answer(self):
        # Same question, answered from a different document in B.
        docs_c = os.path.join(self.tmp, "docs_c")
        os.makedirs(docs_c)
        self._write(docs_c, "a.txt", "Gamma is third.")
        self._write(docs_c, "b.txt", "Alpha is first. Beta is second.")
        idx_c = os.path.join(self.tmp, "index_c.json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", docs_c, "--out", idx_c])
        payload = compare.compare_payload(
            store.load_index(self.idx_a), store.load_index(idx_c),
            [{"question": "what is alpha beta"}])
        row = payload["questions"][0]
        self.assertEqual(row["status"], "moved")
        self.assertEqual(row["doc_a"], "a.txt")
        self.assertEqual(row["doc_b"], "b.txt")

    def test_counts_math(self):
        payload = self._payload()
        self.assertEqual(payload["total"], 5)
        self.assertEqual(payload["same"], 1)
        self.assertEqual(payload["changed"], 1)
        self.assertEqual(payload["moved"], 0)
        self.assertEqual(payload["new_answer"], 1)
        self.assertEqual(payload["lost_answer"], 1)
        self.assertEqual(payload["still_missed"], 1)

    def test_agrees_with_ask(self):
        # Each side of a row must equal what ask_one gives on that index.
        index_a = store.load_index(self.idx_a)
        index_b = store.load_index(self.idx_b)
        row = self._payload()["questions"][0]
        a = ask_batch.ask_one(index_a, "what is alpha beta")
        b = ask_batch.ask_one(index_b, "what is alpha beta")
        self.assertEqual(row["answer_a"], a["answer"])
        self.assertEqual(row["answer_b"], b["answer"])
        self.assertEqual(row["doc_a"], a["doc"])
        self.assertEqual(row["doc_b"], b["doc"])

    def test_markdown_report(self):
        md = compare.compare_markdown(self._payload())
        self.assertIn("# TinyRAG index comparison", md)
        self.assertIn("## 1. what is alpha beta (changed)", md)
        self.assertIn("**Before:** Alpha is first.", md)
        self.assertIn("**After:** Alpha beta together.", md)
        self.assertIn("*Source: a.txt (confidence", md)
        self.assertIn("## 4. what are quokkas (new-answer)", md)
        self.assertIn("*No answer found in the first index.*", md)
        self.assertIn("## 5. zebra xylophone (still-missed)", md)
        self.assertIn("*No answer found in the second index.*", md)

    def test_cli_text_output(self):
        out = self._run(self.qs)
        self.assertIn("5 questions · 1 same, 1 changed, 1 new-answer, "
                      "1 lost-answer, 1 still-missed:", out)
        self.assertIn("1. what is alpha beta [changed]", out)
        self.assertIn("   A: Alpha is first.", out)
        self.assertIn("   B: Alpha beta together.", out)
        self.assertIn("      ↳ a.txt (confidence", out)
        self.assertIn("4. what are quokkas [new-answer]", out)

    def test_cli_json_schema(self):
        payload = json.loads(self._run(self.qs, "--json"))
        self.assertEqual(sorted(payload),
                         ["changed", "lost_answer", "max_context", "moved",
                          "new_answer", "questions", "same", "still_missed",
                          "total"])
        self.assertEqual(payload["total"], 5)
        self.assertEqual(payload["changed"], 1)
        self.assertIsNone(payload["max_context"])
        row = payload["questions"][0]
        self.assertEqual(sorted(row),
                         ["answer_a", "answer_b", "confidence_a",
                          "confidence_b", "context_a", "context_b",
                          "doc_a", "doc_b", "question", "status"])
        self.assertIsNone(row["context_a"])
        self.assertIsNone(row["context_b"])

    def test_cli_writes_markdown_file(self):
        report = os.path.join(self.tmp, "comparison.md")
        out = self._run(self.qs, "-o", report)
        self.assertIn(f"wrote comparison of 5 questions to {report}", out)
        with open(report, encoding="utf-8") as f:
            md = f.read()
        self.assertIn("# TinyRAG index comparison", md)
        self.assertIn("Alpha beta together.", md)

    def test_cli_missing_index_says_index_first(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["compare", os.path.join(self.tmp, "nope.json"),
                  self.idx_b, self.qs])
        self.assertIn("no first index found at", buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["compare", self.idx_a,
                  os.path.join(self.tmp, "nope.json"), self.qs])
        self.assertIn("no second index found at", buf.getvalue())

    def test_cli_missing_file_exits_1(self):
        with self.assertRaises(SystemExit) as ctx:
            self._run(os.path.join(self.tmp, "nope.json"))
        self.assertEqual(ctx.exception.code, 1)

    def test_cli_malformed_file_exits_1(self):
        bad = os.path.join(self.tmp, "bad.json")
        with open(bad, "w", encoding="utf-8") as f:
            f.write('{"questions": ["not an object"]}')
        with self.assertRaises(SystemExit) as ctx:
            self._run(bad)
        self.assertEqual(ctx.exception.code, 1)


class TestCompareBudget(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs_a = os.path.join(self.tmp, "docs_a")
        self.docs_b = os.path.join(self.tmp, "docs_b")
        os.makedirs(self.docs_a)
        os.makedirs(self.docs_b)
        self.idx_a = os.path.join(self.tmp, "index_a.json")
        self.idx_b = os.path.join(self.tmp, "index_b.json")
        self.qs = os.path.join(self.tmp, "questions.json")
        self._write(self.docs_a, "a.txt",
                    "Alpha is first. Beta is second. "
                    "Wombats dig burrows.")
        self._write(self.docs_a, "b.txt",
                    "Rivers flow to the sea. "
                    "Mountains rise above the clouds.")
        self._write(self.docs_b, "a.txt",
                    "Alpha is first. Beta is second. "
                    "Alpha beta together.")
        self._write(self.docs_b, "b.txt",
                    "Rivers flow to the sea. "
                    "Mountains rise above the clouds. "
                    "Quokkas are small marsupials.")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", self.docs_a, "--out", self.idx_a])
            main(["index", self.docs_b, "--out", self.idx_b])
        self._write_questions([
            {"question": "what is alpha beta"},
            {"question": "where does the river flow"},
            {"question": "what are quokkas"},
            {"question": "zebra xylophone"},
        ])
        self.index_a = store.load_index(self.idx_a)
        self.index_b = store.load_index(self.idx_b)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, folder, name, text):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)

    def _write_questions(self, entries):
        with open(self.qs, "w", encoding="utf-8") as f:
            json.dump({"questions": entries}, f)

    def _payload(self, max_context=None):
        questions = check.load_questions(self.qs)
        return compare.compare_payload(self.index_a, self.index_b,
                                       questions,
                                       max_context=max_context)

    def _run(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["compare", self.idx_a, self.idx_b, *argv])
        return buf.getvalue()

    def test_rows_agree_with_ask_budget_both_sides(self):
        # Each side of a budgeted row must equal what ask_one gives
        # on that index with the same budget.
        row = self._payload(max_context=200)["questions"][0]
        a = ask_batch.ask_one(self.index_a, "what is alpha beta",
                              max_context=200)
        b = ask_batch.ask_one(self.index_b, "what is alpha beta",
                              max_context=200)
        self.assertEqual(row["answer_a"], a["answer"])
        self.assertEqual(row["answer_b"], b["answer"])
        self.assertEqual(row["doc_a"], a["doc"])
        self.assertEqual(row["doc_b"], b["doc"])
        self.assertEqual(row["context_a"], a["context"])
        self.assertEqual(row["context_b"], b["context"])
        self.assertEqual(row["status"], "changed")

    def test_payload_carries_budget_and_contexts(self):
        payload = self._payload(max_context=200)
        self.assertEqual(payload["max_context"], 200)
        row = payload["questions"][0]
        self.assertEqual(row["context_a"]["budget"], 200)
        self.assertEqual(row["context_b"]["budget"], 200)
        plain = self._payload()
        self.assertIsNone(plain["max_context"])
        for row in plain["questions"]:
            self.assertIsNone(row["context_a"])
            self.assertIsNone(row["context_b"])

    def test_tiny_budget_flips_status_honestly(self):
        # No sentence fits in 10 chars on either side, so a question
        # that was "changed" becomes "still-missed" under the budget.
        row = self._payload(max_context=10)["questions"][0]
        self.assertEqual(row["status"], "still-missed")
        self.assertIsNone(row["doc_a"])
        self.assertIsNone(row["doc_b"])
        self.assertEqual(row["context_a"]["kept"], 0)

    def test_bad_budget_raises(self):
        with self.assertRaises(ValueError):
            self._payload(max_context=0)

    def test_cli_text_shows_context_lines_and_budget(self):
        out = self._run(self.qs, "--max-context", "200")
        self.assertIn("budget 200 chars/question", out)
        self.assertIn("context: ", out)
        self.assertIn("/ 200 chars", out)
        plain = self._run(self.qs)
        self.assertNotIn("context:", plain)
        self.assertNotIn("budget", plain)

    def test_cli_json_carries_budget(self):
        payload = json.loads(self._run(self.qs, "--max-context", "200",
                                       "--json"))
        self.assertEqual(payload["max_context"], 200)
        row = payload["questions"][0]
        self.assertEqual(row["context_a"]["budget"], 200)
        self.assertEqual(row["context_b"]["budget"], 200)

    def test_cli_bad_budget_exits_1(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                main(["compare", self.idx_a, self.idx_b, self.qs,
                      "--max-context", "0"])
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("max-context must be at least 1", buf.getvalue())

    def test_markdown_carries_context_lines(self):
        md = compare.compare_markdown(self._payload(max_context=200))
        self.assertIn("*Context: ", md)
        self.assertIn("/ 200 chars", md)
        plain = compare.compare_markdown(self._payload())
        self.assertNotIn("Context:", plain)


class TestMerge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs_a = os.path.join(self.tmp, "docs_a")
        self.docs_b = os.path.join(self.tmp, "docs_b")
        self.docs_c = os.path.join(self.tmp, "docs_c")
        for d in (self.docs_a, self.docs_b, self.docs_c):
            os.makedirs(d)
        self.idx_a = os.path.join(self.tmp, "index_a.json")
        self.idx_b = os.path.join(self.tmp, "index_b.json")
        self.idx_dup = os.path.join(self.tmp, "index_dup.json")
        self.idx_c = os.path.join(self.tmp, "index_c.json")
        self._write(self.docs_a, "a.txt",
                    "Alpha is first. Beta is second. "
                    "Wombats dig burrows.")
        self._write(self.docs_a, "b.txt",
                    "Rivers flow to the sea. "
                    "Mountains rise above the clouds.")
        self._write(self.docs_b, "c.txt",
                    "Quokkas are small marsupials. "
                    "Koalas sleep in trees.")
        self._write(self.docs_b, "d.txt",
                    "Deserts are dry. Oceans are deep.")
        # Same doc name as A, different text — a conflict.
        self._write(self.docs_c, "a.txt",
                    "Alpha is changed. Beta is gone.")
        self._write(self.docs_c, "e.txt",
                    "Eagles soar high. Falcons dive fast.")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", self.docs_a, "--out", self.idx_a])
            main(["index", self.docs_b, "--out", self.idx_b])
            main(["index", self.docs_a, "--out", self.idx_dup])
            main(["index", self.docs_c, "--out", self.idx_c])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, folder, name, text):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)

    def _merge(self, a=None, b=None, out=None):
        out = out or os.path.join(self.tmp, "merged.json")
        report = merge.merge_indexes(
            store.load_index(a or self.idx_a),
            store.load_index(b or self.idx_b), out)
        return report, store.load_index(out)

    def _run(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["merge", self.idx_a, self.idx_b, *argv])
        return buf.getvalue()

    def test_disjoint_merge_counts(self):
        report, _ = self._merge()
        self.assertEqual(report["docs_a"], 2)
        self.assertEqual(report["chunks_a"], 2)
        self.assertEqual(report["docs_b"], 2)
        self.assertEqual(report["chunks_b"], 2)
        self.assertEqual(report["docs"], 4)
        self.assertEqual(report["chunks"], 4)
        self.assertEqual(report["duplicates_skipped"], 0)
        self.assertEqual(report["conflicts_skipped"], 0)
        self.assertEqual(report["conflict_docs"], [])

    def test_merged_answers_from_both_sides(self):
        _, merged = self._merge()
        a = ask_batch.ask_one(merged, "what do wombats dig")
        self.assertEqual(a["answer"], "Wombats dig burrows.")
        self.assertEqual(a["doc"], "a.txt")
        b = ask_batch.ask_one(merged, "what are quokkas")
        self.assertEqual(b["answer"], "Quokkas are small marsupials.")
        self.assertEqual(b["doc"], "c.txt")

    def test_merged_agrees_with_ask(self):
        _, merged = self._merge()
        index_a = store.load_index(self.idx_a)
        index_b = store.load_index(self.idx_b)
        for question in ("what do wombats dig", "what are quokkas"):
            want = ask_batch.ask_one(
                index_a if "wombats" in question else index_b, question)
            got = ask_batch.ask_one(merged, question)
            self.assertEqual(got["answer"], want["answer"])
            self.assertEqual(got["doc"], want["doc"])

    def test_idf_rebuilt_over_merged_corpus(self):
        _, merged = self._merge()
        self.assertIn("quokkas", merged["idf"])
        self.assertIn("wombats", merged["idf"])
        index_a = store.load_index(self.idx_a)
        self.assertNotIn("quokkas", index_a["idf"])
        self.assertGreater(len(merged["idf"]), len(index_a["idf"]))

    def test_exact_duplicate_skipped(self):
        report, merged = self._merge(b=self.idx_dup)
        self.assertEqual(report["docs"], 2)
        self.assertEqual(report["chunks"], 2)
        self.assertEqual(report["duplicates_skipped"], 2)
        self.assertEqual(report["conflicts_skipped"], 0)
        self.assertEqual(len(merged["chunks"]), 2)

    def test_conflict_keeps_first(self):
        report, merged = self._merge(b=self.idx_c)
        self.assertEqual(report["docs"], 3)
        self.assertEqual(report["chunks"], 3)
        self.assertEqual(report["duplicates_skipped"], 0)
        self.assertEqual(report["conflicts_skipped"], 1)
        self.assertEqual(report["conflict_docs"], ["a.txt"])
        kept = [r for r in merged["chunks"]
                if r["doc"] == "a.txt" and r["chunk_id"] == 0][0]
        self.assertEqual(kept["text"], "Alpha is first. Beta is second. "
                                       "Wombats dig burrows.")

    def test_meta_merged_first_wins(self):
        _, merged = self._merge()
        self.assertEqual(sorted(merged["meta"]["docs"]),
                         ["a.txt", "b.txt", "c.txt", "d.txt"])

    def test_cli_text_output(self):
        out_path = os.path.join(self.tmp, "merged.json")
        out = self._run("-o", out_path)
        self.assertIn("merged 2 + 2 documents, 2 + 2 chunks "
                      "→ 4 documents, 4 chunks", out)
        self.assertIn(f"wrote merged index to {out_path}", out)
        self.assertTrue(os.path.exists(out_path))

    def test_cli_json_schema(self):
        out_path = os.path.join(self.tmp, "merged.json")
        payload = json.loads(self._run("-o", out_path, "--json"))
        self.assertEqual(sorted(payload),
                         ["chunks", "chunks_a", "chunks_b", "conflict_docs",
                          "conflicts_skipped", "docs", "docs_a", "docs_b",
                          "duplicates_skipped", "out"])
        self.assertEqual(payload["docs"], 4)
        self.assertEqual(payload["chunks"], 4)
        self.assertEqual(payload["out"], out_path)
        self.assertTrue(os.path.exists(out_path))

    def test_cli_missing_index_says_index_first(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["merge", os.path.join(self.tmp, "nope.json"),
                  self.idx_b, "-o", os.path.join(self.tmp, "m.json")])
        self.assertIn("no first index found at", buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["merge", self.idx_a,
                  os.path.join(self.tmp, "nope.json"),
                  "-o", os.path.join(self.tmp, "m.json")])
        self.assertIn("no second index found at", buf.getvalue())

    def test_cli_existing_output_refuses_without_force(self):
        out_path = os.path.join(self.tmp, "merged.json")
        self._run("-o", out_path)
        with open(out_path, encoding="utf-8") as f:
            before = f.read()
        out = self._run("-o", out_path)
        self.assertIn("already exists", out)
        with open(out_path, encoding="utf-8") as f:
            self.assertEqual(f.read(), before)
        out = self._run("-o", out_path, "--force")
        self.assertIn(f"wrote merged index to {out_path}", out)


class TestDiff(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.docs_a = os.path.join(self.tmp, "docs_a")
        self.docs_b = os.path.join(self.tmp, "docs_b")
        self.docs_c = os.path.join(self.tmp, "docs_c")
        for d in (self.docs_a, self.docs_b, self.docs_c):
            os.makedirs(d)
        self.idx_a = os.path.join(self.tmp, "index_a.json")
        self.idx_b = os.path.join(self.tmp, "index_b.json")
        self.idx_c = os.path.join(self.tmp, "index_c.json")
        self._write(self.docs_a, "a.txt",
                    "Alpha is first. Beta is second. "
                    "Wombats dig burrows.")
        self._write(self.docs_a, "b.txt",
                    "Rivers flow to the sea. "
                    "Mountains rise above the clouds.")
        self._write(self.docs_b, "c.txt",
                    "Quokkas are small marsupials. "
                    "Koalas sleep in trees.")
        self._write(self.docs_b, "d.txt",
                    "Deserts are dry. Oceans are deep.")
        # Same doc name as A, different text — a changed doc.
        self._write(self.docs_c, "a.txt",
                    "Alpha is changed. Beta is gone.")
        self._write(self.docs_c, "e.txt",
                    "Eagles soar high. Falcons dive fast.")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", self.docs_a, "--out", self.idx_a])
            main(["index", self.docs_b, "--out", self.idx_b])
            main(["index", self.docs_c, "--out", self.idx_c])

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _write(self, folder, name, text):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            f.write(text)

    def _index(self, chunks):
        return {"chunks": chunks}

    def _run(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["diff", self.idx_a, self.idx_b, *argv])
        return buf.getvalue()

    def test_identical_indexes(self):
        index = store.load_index(self.idx_a)
        payload = diff.diff_indexes(index, index)
        self.assertEqual(payload["docs_a"], 2)
        self.assertEqual(payload["docs_b"], 2)
        self.assertEqual(payload["shared"], 2)
        self.assertEqual(payload["only_a"], [])
        self.assertEqual(payload["only_b"], [])
        self.assertEqual(payload["identical"], ["a.txt", "b.txt"])
        self.assertEqual(payload["changed"], [])

    def test_only_in_each_side(self):
        payload = diff.diff_indexes(store.load_index(self.idx_a),
                                    store.load_index(self.idx_b))
        self.assertEqual(payload["only_a"], ["a.txt", "b.txt"])
        self.assertEqual(payload["only_b"], ["c.txt", "d.txt"])
        self.assertEqual(payload["identical"], [])
        self.assertEqual(payload["shared"], 0)
        self.assertEqual(payload["changed"], [])

    def test_changed_doc_chunk_math(self):
        a = self._index([
            {"doc": "a.txt", "chunk_id": 0, "text": "alpha beta"},
            {"doc": "a.txt", "chunk_id": 1, "text": "gamma delta"},
        ])
        b = self._index([
            {"doc": "a.txt", "chunk_id": 0, "text": "alpha beta"},
            {"doc": "a.txt", "chunk_id": 1, "text": "gamma CHANGED"},
            {"doc": "a.txt", "chunk_id": 2, "text": "epsilon zeta"},
        ])
        payload = diff.diff_indexes(a, b)
        self.assertEqual(payload["identical"], [])
        self.assertEqual(len(payload["changed"]), 1)
        row = payload["changed"][0]
        self.assertEqual(row["doc"], "a.txt")
        self.assertEqual(row["chunks_a"], 2)
        self.assertEqual(row["chunks_b"], 3)
        self.assertEqual(row["added"], [2])
        self.assertEqual(row["removed"], [])
        self.assertEqual(row["changed"], [1])

    def test_removed_chunk(self):
        a = self._index([
            {"doc": "a.txt", "chunk_id": 0, "text": "alpha beta"},
            {"doc": "a.txt", "chunk_id": 1, "text": "gamma delta"},
        ])
        b = self._index([
            {"doc": "a.txt", "chunk_id": 0, "text": "alpha beta"},
        ])
        row = diff.diff_indexes(a, b)["changed"][0]
        self.assertEqual(row["added"], [])
        self.assertEqual(row["removed"], [1])
        self.assertEqual(row["changed"], [])

    def test_empty_indexes(self):
        payload = diff.diff_indexes(self._index([]), self._index([]))
        self.assertEqual(payload["docs_a"], 0)
        self.assertEqual(payload["chunks_a"], 0)
        self.assertEqual(payload["shared"], 0)
        self.assertIn("no differences", diff.format_diff(payload))

    def test_format_text_changed_doc(self):
        payload = diff.diff_indexes(store.load_index(self.idx_a),
                                    store.load_index(self.idx_c))
        out = diff.format_diff(payload)
        self.assertIn("A: 2 documents, 2 chunks", out)
        self.assertIn("B: 2 documents, 2 chunks", out)
        self.assertIn("Only in A: 1 (b.txt)", out)
        self.assertIn("Only in B: 1 (e.txt)", out)
        self.assertIn("Identical: 0", out)
        self.assertIn("Changed: 1", out)
        self.assertIn("a.txt — 1 chunk → 1 chunk "
                      "(0 added, 0 removed, 1 changed)", out)

    def test_cli_text_output(self):
        out = self._run()
        self.assertIn("A: 2 documents, 2 chunks", out)
        self.assertIn("B: 2 documents, 2 chunks", out)
        self.assertIn("Only in A: 2 (a.txt, b.txt)", out)
        self.assertIn("Only in B: 2 (c.txt, d.txt)", out)
        self.assertIn("Identical: 0", out)
        self.assertIn("Changed: 0", out)
        self.assertNotIn("no differences", out)  # disjoint ≠ identical

    def test_cli_json_schema(self):
        payload = json.loads(self._run("--json"))
        self.assertEqual(sorted(payload),
                         ["changed", "chunks_a", "chunks_b", "docs_a",
                          "docs_b", "identical", "only_a", "only_b",
                          "shared"])
        self.assertEqual(payload["docs_a"], 2)
        self.assertEqual(payload["docs_b"], 2)
        self.assertEqual(payload["only_a"], ["a.txt", "b.txt"])

    def test_cli_missing_index_says_index_first(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["diff", os.path.join(self.tmp, "nope.json"),
                  self.idx_b])
        self.assertIn("no first index found at", buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["diff", self.idx_a,
                  os.path.join(self.tmp, "nope.json")])
        self.assertIn("no second index found at", buf.getvalue())

    def test_diff_predicts_merge_conflicts(self):
        # A changed doc in diff is exactly the doc merge resolves
        # first-wins — diff is the pre-merge check.
        payload = diff.diff_indexes(store.load_index(self.idx_a),
                                    store.load_index(self.idx_c))
        changed_docs = [row["doc"] for row in payload["changed"]]
        out = os.path.join(self.tmp, "merged.json")
        report = merge.merge_indexes(store.load_index(self.idx_a),
                                     store.load_index(self.idx_c), out)
        self.assertEqual(changed_docs, report["conflict_docs"])
        self.assertEqual(report["conflicts_skipped"], 1)


class TestServe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.idx = os.path.join(self.tmp, "index.json")
        base = os.path.join(os.path.dirname(__file__), "..", "tinyrag",
                            "data", "sample_docs")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", base, "--out", self.idx])
        self.index = store.load_index(self.idx)
        # A real server on localhost, ephemeral port, in a thread.
        self.server = serve.make_server(self.index, 0)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        shutil.rmtree(self.tmp)

    def _get(self, path):
        try:
            with urllib.request.urlopen(self.base_url + path) as res:
                return res.status, res.read().decode("utf-8"), \
                    res.headers.get_content_type()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8"), \
                exc.headers.get_content_type()

    def _post(self, path, raw):
        req = urllib.request.Request(
            self.base_url + path, data=raw.encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_payload_agrees_with_cli(self):
        # The browser answer must equal the terminal answer — same pipeline.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["ask", "what is backpropagation", "--index", self.idx,
                  "--json"])
        cli = json.loads(buf.getvalue())
        payload = serve.ask_payload(self.index, "what is backpropagation")
        self.assertEqual(payload["answer"], cli["answer"])
        self.assertEqual(payload["doc"], cli["doc"])
        self.assertEqual(payload["confidence"], cli["confidence"])
        self.assertEqual(payload["sources"], cli["sources"])

    def test_payload_miss_shape(self):
        payload = serve.ask_payload(self.index,
                                    "what is the capital of france")
        self.assertEqual(payload["doc"], None)
        self.assertEqual(payload["chunk_id"], None)
        self.assertEqual(payload["confidence"], 0.0)
        self.assertEqual(payload["sources"], [])
        self.assertIn("couldn't find", payload["answer"])

    def test_page_has_ask_form_and_no_external_assets(self):
        html = serve.render_page(3, 3)
        self.assertIn("<form", html)
        self.assertIn('id="q"', html)
        self.assertIn('fetch("/ask"', html)
        self.assertIn("3 documents", html)
        self.assertIn("3 chunks", html)
        self.assertNotIn('src="http', html)
        self.assertNotIn('href="http', html)
        self.assertNotIn("//cdn", html)

    def test_get_root_serves_page(self):
        status, body, ctype = self._get("/")
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "text/html")
        self.assertIn("TinyRAG", body)
        self.assertIn('id="q"', body)
        self.assertIn("3 documents", body)

    def test_health_schema(self):
        status, body, ctype = self._get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "application/json")
        payload = json.loads(body)
        self.assertEqual(payload, {
            "ok": True,
            "indexes": [{"name": "index", "docs": 3, "chunks": 3}],
            "max_context": None,
            "version": "1.26.0"})

    def test_post_ask_round_trip(self):
        status, payload = self._post(
            "/ask", json.dumps({"question": "what is backpropagation"}))
        self.assertEqual(status, 200)
        self.assertIn("backprop", payload["answer"].lower())
        self.assertEqual(payload["doc"], "neural-networks.txt")
        self.assertGreaterEqual(len(payload["sources"]), 1)
        self.assertEqual(payload["sources"][0]["rank"], 1)

    def test_post_ask_miss(self):
        status, payload = self._post(
            "/ask", json.dumps({"question": "what is the capital of france"}))
        self.assertEqual(status, 200)
        self.assertEqual(payload["doc"], None)
        self.assertIn("couldn't find", payload["answer"])

    def test_post_ask_empty_question_400(self):
        status, payload = self._post("/ask", json.dumps({"question": "  "}))
        self.assertEqual(status, 400)
        self.assertIn("error", payload)

    def test_post_ask_bad_json_400(self):
        status, payload = self._post("/ask", "not json{")
        self.assertEqual(status, 400)
        self.assertIn("error", payload)

    def test_unknown_route_404(self):
        status, _, _ = self._get("/nope")
        self.assertEqual(status, 404)
        status, _ = self._post("/askk", json.dumps({"question": "hi"}))
        self.assertEqual(status, 404)

    def test_cli_missing_index_says_index_first(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["serve", "--index", os.path.join(self.tmp, "nope.json")])
        self.assertIn("no index found", buf.getvalue())


class TestServeMulti(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.idx_dir = os.path.join(self.tmp, "indexes")
        os.makedirs(self.idx_dir)
        base = os.path.join(os.path.dirname(__file__), "..", "tinyrag",
                            "data", "sample_docs")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", base, "--out",
                  os.path.join(self.idx_dir, "course.json")])
        plants_docs = os.path.join(self.tmp, "plants_docs")
        os.makedirs(plants_docs)
        with open(os.path.join(plants_docs, "plants.txt"),
                  "w", encoding="utf-8") as f:
            f.write("Photosynthesis\n\nPhotosynthesis is the process by "
                    "which green plants convert sunlight, water and carbon "
                    "dioxide into oxygen and glucose. Chlorophyll in the "
                    "leaves captures light energy.")
        with contextlib.redirect_stdout(buf):
            main(["index", plants_docs, "--out",
                  os.path.join(self.idx_dir, "plants.json")])
        # Junk that must be skipped, never fatal.
        with open(os.path.join(self.idx_dir, "junk.json"),
                  "w", encoding="utf-8") as f:
            f.write("not json{")
        with open(os.path.join(self.idx_dir, "notanindex.json"),
                  "w", encoding="utf-8") as f:
            json.dump({"hello": "world"}, f)
        with open(os.path.join(self.idx_dir, "notes.txt"),
                  "w", encoding="utf-8") as f:
            f.write("ignored — not a .json file")
        self.indexes, self.skipped = serve.load_indexes(self.idx_dir)
        # A real server on localhost, ephemeral port, in a thread.
        self.server = serve.make_server(self.indexes, 0)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        shutil.rmtree(self.tmp)

    def _get(self, path):
        try:
            with urllib.request.urlopen(self.base_url + path) as res:
                return res.status, res.read().decode("utf-8"), \
                    res.headers.get_content_type()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8"), \
                exc.headers.get_content_type()

    def _post(self, path, raw):
        req = urllib.request.Request(
            self.base_url + path, data=raw.encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_load_indexes_names_and_skips(self):
        self.assertEqual(sorted(self.indexes), ["course", "plants"])
        self.assertEqual(self.skipped, ["junk.json", "notanindex.json"])

    def test_page_has_index_picker(self):
        status, body, ctype = self._get("/")
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "text/html")
        self.assertIn("<select", body)
        self.assertIn('value="course"', body)
        self.assertIn('value="plants"', body)
        self.assertIn("3 documents", body)

    def test_render_page_single_has_no_picker(self):
        self.assertNotIn("<select", serve.render_page(3, 3))
        multi = serve.render_page(3, 3, indexes=[("course", 3, 3),
                                                 ("plants", 1, 1)])
        self.assertIn("<select", multi)
        self.assertIn('value="plants"', multi)

    def test_health_lists_indexes(self):
        status, body, ctype = self._get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "application/json")
        payload = json.loads(body)
        self.assertEqual(payload, {
            "ok": True,
            "indexes": [{"name": "course", "docs": 3, "chunks": 3},
                        {"name": "plants", "docs": 1, "chunks": 1}],
            "max_context": None,
            "version": "1.26.0"})

    def test_ask_routes_to_named_index(self):
        status, payload = self._post(
            "/ask", json.dumps({"question": "what is backpropagation",
                                "index": "course"}))
        self.assertEqual(status, 200)
        self.assertEqual(payload["doc"], "neural-networks.txt")
        self.assertEqual(payload["index"], "course")
        status, payload = self._post(
            "/ask", json.dumps({"question": "what is photosynthesis",
                                "index": "plants"}))
        self.assertEqual(status, 200)
        self.assertEqual(payload["doc"], "plants.txt")
        self.assertEqual(payload["index"], "plants")

    def test_ask_wrong_index_misses_honestly(self):
        # The question matches plants, not course — routing must not
        # silently fall back to the other index.
        status, payload = self._post(
            "/ask", json.dumps({"question": "what is photosynthesis",
                                "index": "course"}))
        self.assertEqual(status, 200)
        self.assertEqual(payload["doc"], None)
        self.assertIn("couldn't find", payload["answer"])

    def test_ask_unknown_index_400(self):
        status, payload = self._post(
            "/ask", json.dumps({"question": "hi", "index": "nope"}))
        self.assertEqual(status, 400)
        self.assertIn("unknown index", payload["error"])
        self.assertEqual(payload["indexes"], ["course", "plants"])

    def test_ask_no_index_with_many_400(self):
        status, payload = self._post(
            "/ask", json.dumps({"question": "what is backpropagation"}))
        self.assertEqual(status, 400)
        self.assertIn("pick an index", payload["error"])
        self.assertEqual(payload["indexes"], ["course", "plants"])

    def test_payload_carries_index_name(self):
        payload = serve.ask_payload(self.indexes["course"],
                                    "what is backpropagation", name="course")
        self.assertEqual(payload["index"], "course")
        self.assertEqual(payload["doc"], "neural-networks.txt")

    def test_cli_index_dir_empty(self):
        empty = os.path.join(self.tmp, "empty")
        os.makedirs(empty)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["serve", "--index-dir", empty])
        self.assertIn("no indexes found", buf.getvalue())

    def test_cli_index_dir_missing(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["serve", "--index-dir",
                  os.path.join(self.tmp, "no-such-dir")])
        self.assertIn("no index folder", buf.getvalue())

    def test_cli_index_and_dir_conflict(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["serve", "--index",
                  os.path.join(self.idx_dir, "course.json"),
                  "--index-dir", self.idx_dir])
        self.assertIn("not both", buf.getvalue())


class TestServeBudget(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.idx = os.path.join(self.tmp, "index.json")
        base = os.path.join(os.path.dirname(__file__), "..", "tinyrag",
                            "data", "sample_docs")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", base, "--out", self.idx])
        self.index = store.load_index(self.idx)
        # A real server on localhost with a 200-char budget, ephemeral
        # port, in a thread — same harness as TestServe.
        self.server = serve.make_server(self.index, 0, max_context=200)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        shutil.rmtree(self.tmp)

    def _get(self, path):
        try:
            with urllib.request.urlopen(self.base_url + path) as res:
                return res.status, res.read().decode("utf-8"), \
                    res.headers.get_content_type()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8"), \
                exc.headers.get_content_type()

    def _post(self, path, raw):
        req = urllib.request.Request(
            self.base_url + path, data=raw.encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_payload_agrees_with_cli_budget(self):
        # The browser answer with a budget must equal the terminal
        # answer with the same budget — same pipeline, same fit.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["ask", "what is backpropagation", "--index", self.idx,
                  "--max-context", "200", "--json"])
        cli = json.loads(buf.getvalue())
        payload = serve.ask_payload(self.index, "what is backpropagation",
                                    max_context=200)
        self.assertEqual(payload["answer"], cli["answer"])
        self.assertEqual(payload["doc"], cli["doc"])
        self.assertEqual(payload["confidence"], cli["confidence"])
        self.assertEqual(payload["sources"], cli["sources"])
        self.assertEqual(payload["context"], cli["context"])

    def test_payload_context_shape(self):
        payload = serve.ask_payload(self.index, "what is backpropagation",
                                    max_context=200)
        ctx = payload["context"]
        self.assertEqual(ctx["budget"], 200)
        self.assertLessEqual(ctx["chars_in"], 200)
        self.assertTrue(ctx["truncated"])
        self.assertGreaterEqual(ctx["kept"], 1)
        self.assertEqual(ctx["chunks"][0]["doc"], "neural-networks.txt")

    def test_payload_no_budget_context_is_null(self):
        payload = serve.ask_payload(self.index, "what is backpropagation")
        self.assertIsNone(payload["context"])
        budgeted = serve.ask_payload(self.index, "what is backpropagation",
                                     max_context=200)
        # Same answer — the sample's answer sentence fits the budget.
        self.assertEqual(payload["answer"], budgeted["answer"])

    def test_payload_tiny_budget_misses_honestly(self):
        payload = serve.ask_payload(self.index, "what is backpropagation",
                                    max_context=5)
        self.assertEqual(payload["doc"], None)
        self.assertIn("couldn't find", payload["answer"])
        self.assertEqual(payload["context"]["kept"], 0)
        self.assertEqual(payload["context"]["chars_in"], 0)

    def test_payload_huge_budget_matches_no_budget(self):
        plain = serve.ask_payload(self.index, "what is backpropagation")
        huge = serve.ask_payload(self.index, "what is backpropagation",
                                 max_context=100000)
        self.assertEqual(huge["answer"], plain["answer"])
        self.assertFalse(huge["context"]["truncated"])

    def test_payload_bad_budget_raises(self):
        with self.assertRaises(ValueError):
            serve.ask_payload(self.index, "what is backpropagation",
                              max_context=0)
        with self.assertRaises(ValueError):
            serve.make_server(self.index, 0, max_context=0)

    def test_health_reports_budget(self):
        status, body, ctype = self._get("/health")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["max_context"], 200)
        self.assertEqual(payload["version"], "1.26.0")

    def test_post_ask_carries_context(self):
        status, payload = self._post(
            "/ask", json.dumps({"question": "what is backpropagation"}))
        self.assertEqual(status, 200)
        ctx = payload["context"]
        self.assertEqual(ctx["budget"], 200)
        self.assertLessEqual(ctx["chars_in"], 200)
        self.assertTrue(ctx["truncated"])
        self.assertIn("backprop", payload["answer"].lower())

    def test_page_renders_context_line(self):
        html = serve.render_page(3, 3)
        self.assertIn("data.context", html)
        self.assertIn("Context: ", html)
        self.assertIn("#answer .context", html)

    def test_cli_bad_budget_exits_1(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit):
                main(["serve", "--index", self.idx, "--max-context", "0"])
        self.assertIn("max-context must be at least 1", buf.getvalue())


class TestPickerBudget(unittest.TestCase):
    """The serve page's per-question budget box.

    One server with a 200-char budget serves two indexes (course +
    plants, the picker page); a second server with no budget serves
    the same course index alone. Same harness as TestServeMulti.
    """
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.idx_dir = os.path.join(self.tmp, "indexes")
        os.makedirs(self.idx_dir)
        base = os.path.join(os.path.dirname(__file__), "..", "tinyrag",
                            "data", "sample_docs")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["index", base, "--out",
                  os.path.join(self.idx_dir, "course.json")])
        plants_docs = os.path.join(self.tmp, "plants_docs")
        os.makedirs(plants_docs)
        with open(os.path.join(plants_docs, "plants.txt"),
                  "w", encoding="utf-8") as f:
            f.write("Photosynthesis\n\nPhotosynthesis is the process by "
                    "which green plants convert sunlight, water and carbon "
                    "dioxide into oxygen and glucose. Chlorophyll in the "
                    "leaves captures light energy.")
        with contextlib.redirect_stdout(buf):
            main(["index", plants_docs, "--out",
                  os.path.join(self.idx_dir, "plants.json")])
        self.indexes, _ = serve.load_indexes(self.idx_dir)
        self.course = self.indexes["course"]
        # Picker server: two indexes, 200-char server budget.
        self.server = serve.make_server(self.indexes, 0, max_context=200)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}"
        # Plain server: one index, no budget at all.
        self.plain = serve.make_server(self.course, 0)
        self.plain_thread = threading.Thread(
            target=self.plain.serve_forever, daemon=True)
        self.plain_thread.start()
        host, port = self.plain.server_address
        self.plain_url = f"http://{host}:{port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.plain.shutdown()
        self.plain.server_close()
        shutil.rmtree(self.tmp)

    def _get(self, url, path):
        try:
            with urllib.request.urlopen(url + path) as res:
                return res.status, res.read().decode("utf-8"), \
                    res.headers.get_content_type()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8"), \
                exc.headers.get_content_type()

    def _post(self, url, path, raw):
        req = urllib.request.Request(
            url + path, data=raw.encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_picker_page_has_budget_input_prefilled(self):
        status, body, ctype = self._get(self.base_url, "/")
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "text/html")
        self.assertIn("<select", body)  # the picker is still there
        self.assertIn('id="budget"', body)
        self.assertIn('value="200"', body)
        self.assertIn("Server budget: 200 chars", body)
        self.assertIn("capped at 200", body)

    def test_plain_page_budget_input_empty(self):
        status, body, ctype = self._get(self.plain_url, "/")
        self.assertEqual(status, 200)
        self.assertIn('id="budget"', body)
        self.assertNotIn('value="200"', body)
        self.assertIn("Leave empty for no budget.", body)

    def test_render_page_budget_variants(self):
        budgeted = serve.render_page(3, 3, max_context=200)
        self.assertIn('id="budget"', budgeted)
        self.assertIn('value="200"', budgeted)
        self.assertIn("Server budget: 200 chars", budgeted)
        plain = serve.render_page(3, 3)
        self.assertIn('id="budget"', plain)
        self.assertNotIn('value="', plain)
        self.assertIn("Leave empty for no budget.", plain)
        multi = serve.render_page(3, 3, indexes=[("course", 3, 3),
                                                 ("plants", 1, 1)],
                                  max_context=200)
        self.assertIn("<select", multi)
        self.assertIn('value="200"', multi)

    def test_post_ask_per_question_budget(self):
        # The browser answer with a per-question budget must equal the
        # terminal answer with the same budget — same pipeline.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["ask", "what is backpropagation", "--index",
                  os.path.join(self.idx_dir, "course.json"),
                  "--max-context", "100", "--json"])
        cli = json.loads(buf.getvalue())
        status, payload = self._post(
            self.plain_url, "/ask",
            json.dumps({"question": "what is backpropagation",
                        "max_context": 100}))
        self.assertEqual(status, 200)
        self.assertEqual(payload["answer"], cli["answer"])
        self.assertEqual(payload["doc"], cli["doc"])
        self.assertEqual(payload["confidence"], cli["confidence"])
        self.assertEqual(payload["context"], cli["context"])
        self.assertEqual(payload["context"]["budget"], 100)

    def test_post_ask_budget_capped_at_server_budget(self):
        status, payload = self._post(
            self.base_url, "/ask",
            json.dumps({"question": "what is backpropagation",
                        "index": "course", "max_context": 500}))
        self.assertEqual(status, 200)
        # Asked for 500, server budget is 200 — the answer reports 200.
        self.assertEqual(payload["context"]["budget"], 200)
        self.assertLessEqual(payload["context"]["chars_in"], 200)

    def test_post_ask_no_budget_key_keeps_server_budget(self):
        status, payload = self._post(
            self.base_url, "/ask",
            json.dumps({"question": "what is backpropagation",
                        "index": "course"}))
        self.assertEqual(status, 200)
        self.assertEqual(payload["context"]["budget"], 200)

    def test_post_ask_picker_index_plus_budget(self):
        status, payload = self._post(
            self.base_url, "/ask",
            json.dumps({"question": "what is photosynthesis",
                        "index": "plants", "max_context": 150}))
        self.assertEqual(status, 200)
        self.assertEqual(payload["doc"], "plants.txt")
        self.assertEqual(payload["index"], "plants")
        self.assertEqual(payload["context"]["budget"], 150)
        self.assertEqual(payload["context"]["kept"], 1)
        self.assertEqual(payload["context"]["trimmed"], 1)
        self.assertIn("photosynthesis", payload["answer"].lower())

    def test_post_ask_bad_budget_400(self):
        for bad in (0, -1, "abc", 1.5, True):
            status, payload = self._post(
                self.base_url, "/ask",
                json.dumps({"question": "what is backpropagation",
                            "index": "course", "max_context": bad}))
            self.assertEqual(status, 400, f"max_context={bad!r}")
            self.assertIn("error", payload)
            self.assertIn("max_context", payload["error"])


class TestSkill(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_frontmatter(self):
        text = skills.render_skill()
        self.assertTrue(text.startswith("---\nname: tinyrag\n"))
        self.assertIn("description: Answer questions over your own "
                      "documents", text)
        self.assertTrue(text.split("---")[1].strip().startswith("name:"))
        self.assertIn(f"version: {__version__}", text)

    def test_workflow_sections(self):
        text = skills.render_skill()
        for section in ("## The RAG loop", "## The rules", "## Commands",
                        "## Worked example (real output)", "## Quickstart"):
            self.assertIn(section, text)
        for cmd in ("index", "ask", "check", "compare", "serve",
                    "refresh", "ask-batch"):
            self.assertIn(f"`tinyrag {cmd}`", text)

    def test_commands_match_cli_parser(self):
        # The skill's command table must name exactly the subcommands
        # the real CLI parser knows — nothing missing, nothing invented.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        match = re.search(r"\{([^}]+)\}", buf.getvalue())
        self.assertIsNotNone(match, "no subcommand list in --help")
        parsed = {c.strip() for c in match.group(1).split(",")}
        listed = {name for name, _ in skills.COMMANDS}
        self.assertEqual(listed, parsed)

    def test_example_is_real_output(self):
        # Re-run the exact pipeline the skill renders and demand the
        # section quote it word for word.
        index = skills._sample_index()
        plain = ask_batch.ask_one(index, skills.EXAMPLE_QUESTION)
        budgeted = ask_batch.ask_one(index, skills.EXAMPLE_QUESTION,
                                     max_context=skills.EXAMPLE_BUDGET)
        text = skills.render_skill()
        self.assertIn(f'Q: "{skills.EXAMPLE_QUESTION}"', text)
        self.assertIn(f"A: {plain['answer']}", text)
        self.assertIn(f"Source: {plain['doc']} (chunk "
                      f"{plain['chunk_id']}, confidence "
                      f"{plain['confidence']})", text)
        self.assertIn(f"A: {budgeted['answer']}", text)
        fit = budgeted["context"]
        self.assertIn(f"Context: {fit['chars_in']} / {fit['budget']} chars "
                      f"({fit['kept']} kept, {fit['trimmed']} trimmed, "
                      f"{fit['dropped']} dropped)", text)
        self.assertTrue(plain["answered"])
        self.assertTrue(budgeted["answered"])

    def test_write_layout(self):
        path = skills.write_skill(self.tmp)
        self.assertEqual(path, os.path.join(self.tmp, "tinyrag",
                                            "SKILL.md"))
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), skills.render_skill())

    def test_cli_prints_skill(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill"])
        out = buf.getvalue()
        self.assertIn("name: tinyrag", out)
        self.assertIn("## The RAG loop", out)
        self.assertIn("## Worked example (real output)", out)

    def test_cli_out_writes_file(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--out", self.tmp])
        out = buf.getvalue()
        path = os.path.join(self.tmp, "tinyrag", "SKILL.md")
        self.assertIn(f"wrote {path}", out)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), skills.render_skill())


class TestServeExample(unittest.TestCase):
    def test_serve_example_is_real_output(self):
        # Re-run the exact round-trips the skill renders and demand
        # the section quote them word for word — including the cap.
        index = skills._sample_index()
        served = skills._serve_roundtrip(
            index, skills.EXAMPLE_QUESTION,
            skills.EXAMPLE_BUDGET, skills.EXAMPLE_BUDGET)
        capped = skills._serve_roundtrip(
            index, skills.EXAMPLE_QUESTION,
            skills.EXAMPLE_BUDGET, skills.EXAMPLE_OVER_BUDGET)
        text = skills.render_skill()
        self.assertIn(f"A: {served['answer']}", text)
        self.assertIn(skills._context_line(served["context"]), text)
        # The over-budget ask proves the cap: the reported budget is
        # the server's 200, not the 500 typed in the box.
        self.assertEqual(capped["context"]["budget"],
                         skills.EXAMPLE_BUDGET)
        self.assertIn(skills._context_line(capped["context"]), text)
        self.assertIn("Typing 500 in the box", text)
        self.assertTrue(served["answer"])
        self.assertTrue(capped["answer"])

    def test_serve_roundtrip_matches_cli(self):
        # The browser answer is the CLI answer: same pipeline, same
        # sentence, same fit — the skill must never teach a different
        # answer than `ask --max-context` gives.
        index = skills._sample_index()
        served = skills._serve_roundtrip(
            index, skills.EXAMPLE_QUESTION,
            skills.EXAMPLE_BUDGET, skills.EXAMPLE_BUDGET)
        cli = ask_batch.ask_one(index, skills.EXAMPLE_QUESTION,
                                max_context=skills.EXAMPLE_BUDGET)
        self.assertEqual(served["answer"], cli["answer"])
        self.assertEqual(served["doc"], cli["doc"])
        self.assertEqual(served["chunk_id"], cli["chunk_id"])
        self.assertEqual(served["confidence"], cli["confidence"])
        self.assertEqual(served["context"]["chars_in"],
                         cli["context"]["chars_in"])
        self.assertEqual(served["context"]["budget"],
                         cli["context"]["budget"])

    def test_serve_roundtrip_bad_budget(self):
        # A bad budget in the box is the server's 400, surfaced as
        # ValueError with the server's own message — never a mockup.
        index = skills._sample_index()
        with self.assertRaises(ValueError) as ctx:
            skills._serve_roundtrip(index, skills.EXAMPLE_QUESTION,
                                    skills.EXAMPLE_BUDGET, 0)
        self.assertIn("max_context must be a positive integer",
                      str(ctx.exception))

    def test_render_twice_identical(self):
        # The network step must not make the render flaky: two
        # renders of the same tree are byte-identical.
        self.assertEqual(skills.render_skill(), skills.render_skill())


class TestSkillDiff(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "SKILL.md")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, text):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(text)
        return self.path

    def test_in_sync(self):
        result = skills.diff_skill(self._write(skills.render_skill()))
        self.assertFalse(result["drifted"])
        self.assertEqual(result["installed_version"], __version__)
        self.assertEqual(result["current_version"], __version__)
        self.assertEqual(result["added"], [])
        self.assertEqual(result["removed"], [])
        self.assertEqual(result["changed"], [])

    def test_stale_version_only(self):
        # A pure version bump drifts, but reports no phantom section
        # change — the stamp is compared on its own.
        text = skills.render_skill().replace(
            f"version: {__version__}", "version: 1.17.0")
        result = skills.diff_skill(self._write(text))
        self.assertTrue(result["drifted"])
        self.assertEqual(result["installed_version"], "1.17.0")
        self.assertEqual(result["added"], [])
        self.assertEqual(result["changed"], [])

    def test_missing_stamp_drifts(self):
        text = skills.render_skill().replace(
            f"version: {__version__}\n", "")
        result = skills.diff_skill(self._write(text))
        self.assertTrue(result["drifted"])
        self.assertIsNone(result["installed_version"])

    def test_changed_section_named(self):
        text = skills.render_skill().replace(
            "Cite everything.", "Cite sometimes.")
        result = skills.diff_skill(self._write(text))
        self.assertTrue(result["drifted"])
        self.assertEqual(result["changed"], ["The rules"])

    def test_added_section_named(self):
        # Simulate an install from before a section existed: the
        # fresh export gained it, so it is "added".
        text = skills.render_skill()
        start = text.index("## Quickstart")
        result = skills.diff_skill(self._write(text[:start]))
        self.assertTrue(result["drifted"])
        self.assertEqual(result["added"], ["Quickstart"])

    def test_removed_section_named(self):
        text = skills.render_skill() + "\n## Old extra\n\nStale.\n"
        result = skills.diff_skill(self._write(text))
        self.assertTrue(result["drifted"])
        self.assertEqual(result["removed"], ["Old extra"])

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            skills.diff_skill(os.path.join(self.tmp, "nope.md"))

    def test_payload_schema(self):
        result = skills.diff_skill(self._write(skills.render_skill()))
        payload = skills.skill_diff_payload(result)
        self.assertEqual(set(payload), {"path", "installed_version",
                                        "current_version", "drifted",
                                        "added", "removed", "changed"})
        json.dumps(payload)  # must be JSON-serializable

    def test_skill_documents_diff_and_picker(self):
        text = skills.render_skill()
        self.assertIn("tinyrag skill --diff", text)
        self.assertIn("tinyrag serve --index-dir", text)
        self.assertIn("tinyrag serve --max-context 200", text)

    def test_cli_diff_in_sync(self):
        self._write(skills.render_skill())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--diff", self.path])
        self.assertIn("In sync", buf.getvalue())

    def test_cli_diff_drifted_and_fail(self):
        text = skills.render_skill().replace(
            f"version: {__version__}", "version: 1.17.0")
        self._write(text)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--diff", self.path])
        self.assertIn("Drifted", buf.getvalue())
        self.assertIn("installed: 1.17.0", buf.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                main(["skill", "--diff", self.path, "--fail"])
        self.assertEqual(ctx.exception.code, 1)

    def test_cli_diff_json(self):
        self._write(skills.render_skill())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--diff", self.path, "--json"])
        payload = json.loads(buf.getvalue())
        self.assertFalse(payload["drifted"])
        self.assertEqual(payload["current_version"], __version__)

    def test_cli_diff_missing_file_exits_1(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["skill", "--diff",
                      os.path.join(self.tmp, "nope.md")])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("no such file", buf.getvalue())


class TestSkillGate(unittest.TestCase):
    def test_default_drift_path(self):
        self.assertEqual(skill_gate.DEFAULT_DRIFT_PATHS,
                         ["skills/tinyrag/SKILL.md"])

    def test_workflow_guards_default_copy(self):
        out = skill_gate.render_workflow()
        self.assertIn("- run: tinyrag skill --diff "
                      "skills/tinyrag/SKILL.md --fail", out)
        self.assertIn("actions/checkout@v4", out)

    def test_hook_guards_default_copy(self):
        out = skill_gate.render_precommit_hook()
        self.assertIn("#!/bin/sh", out)
        self.assertIn("tinyrag skill --diff "
                      "skills/tinyrag/SKILL.md --fail", out)

    def test_custom_drift_paths(self):
        out = skill_gate.render_gate(["a/SKILL.md", "b/SKILL.md"])
        self.assertEqual(out.count("tinyrag skill --diff"), 4)
        self.assertIn("a/SKILL.md", out)
        self.assertIn("b/SKILL.md", out)

    def test_empty_drift_checks_nothing(self):
        out = skill_gate.render_gate([])
        self.assertNotIn("tinyrag skill --diff", out)
        self.assertIn("nothing to check", out)

    def test_path_with_spaces_is_quoted(self):
        out = skill_gate.render_workflow(["my skills/SKILL.md"])
        self.assertIn("'my skills/SKILL.md'", out)

    def test_bad_drift_raises(self):
        for bad in ["skills/tinyrag/SKILL.md", [""], [42], [None]]:
            with self.assertRaises(ValueError):
                skill_gate.render_gate(bad)

    def test_exported_skill_documents_gate(self):
        text = skills.render_skill()
        self.assertIn("tinyrag skill --gate", text)

    def test_cli_gate_prints_both(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--gate"])
        out = buf.getvalue()
        self.assertIn("GitHub Actions workflow:", out)
        self.assertIn("pre-commit hook:", out)
        self.assertIn("skills/tinyrag/SKILL.md --fail", out)

    def test_cli_gate_drift_and_no_drift(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--gate", "--drift", "x/SKILL.md",
                  "--drift", "y/SKILL.md"])
        self.assertEqual(buf.getvalue().count("--diff"), 4)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--gate", "--no-drift"])
        self.assertNotIn("--diff", buf.getvalue())

    def test_cli_gate_conflicts_exit_1(self):
        for argv in (["skill", "--gate", "--diff", "x.md"],
                     ["skill", "--gate", "--json"],
                     ["skill", "--gate", "--drift", "x.md",
                      "--no-drift"]):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    main(argv)
            self.assertEqual(ctx.exception.code, 1)

    def test_cli_drift_without_gate_exits_1(self):
        for argv in (["skill", "--drift", "x.md"],
                     ["skill", "--no-drift"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    main(argv)
            self.assertEqual(ctx.exception.code, 1)
            self.assertIn("only work with --gate", buf.getvalue())


class TestSkillGateCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.fresh = os.path.join(self.tmp, "fresh.md")
        with open(self.fresh, "w", encoding="utf-8") as fh:
            fh.write(skills.render_skill())
        self.stale = os.path.join(self.tmp, "stale.md")
        with open(self.stale, "w", encoding="utf-8") as fh:
            fh.write(skills.render_skill().replace(
                "version: " + __version__, "version: 1.17.0"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_check_fresh_copy_passes(self):
        result = skill_gate.check_gate([self.fresh])
        self.assertTrue(result["ok"])
        self.assertEqual(result["drifted"], [])
        self.assertIn("Gate: PASS",
                      skill_gate.format_gate_check(result))

    def test_check_stale_copy_fails_and_names_it(self):
        result = skill_gate.check_gate([self.fresh, self.stale])
        self.assertFalse(result["ok"])
        self.assertEqual(result["drifted"], [self.stale])
        out = skill_gate.format_gate_check(result)
        self.assertIn("drifted: " + self.stale, out)
        self.assertIn("Gate: FAIL", out)

    def test_check_missing_copy_is_drift_not_crash(self):
        missing = os.path.join(self.tmp, "nope.md")
        result = skill_gate.check_gate([missing])
        self.assertFalse(result["ok"])
        self.assertEqual(result["results"][0]["error"],
                         "no such file")
        self.assertIn("missing: " + missing,
                      skill_gate.format_gate_check(result))

    def test_check_empty_guards_nothing_and_passes(self):
        result = skill_gate.check_gate([])
        self.assertTrue(result["ok"])
        self.assertIn("nothing to check",
                      skill_gate.format_gate_check(result))

    def test_check_dedupes_paths(self):
        result = skill_gate.check_gate([self.fresh, self.fresh])
        self.assertEqual(result["paths"], [self.fresh])
        self.assertEqual(len(result["results"]), 1)

    def test_check_bad_drift_raises(self):
        with self.assertRaises(ValueError):
            skill_gate.check_gate("skills/tinyrag/SKILL.md")

    def test_payload_schema(self):
        payload = skill_gate.gate_check_payload(
            skill_gate.check_gate([self.fresh, self.stale]))
        self.assertEqual(set(payload),
                         {"ok", "paths", "drifted", "copies"})
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["drifted"], [self.stale])
        self.assertIsNone(payload["copies"][0]["error"])
        self.assertTrue(payload["copies"][1]["drifted"])

    def test_exported_skill_documents_gate_check(self):
        self.assertIn("tinyrag skill --gate --check",
                      skills.render_skill())

    def test_cli_gate_check_passes_fresh(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--gate", "--check",
                  "--drift", self.fresh])
        self.assertIn("in sync: " + self.fresh, buf.getvalue())
        self.assertIn("Gate: PASS", buf.getvalue())

    def test_cli_gate_check_stale_exits_1(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["skill", "--gate", "--check",
                      "--drift", self.stale])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("Gate: FAIL", buf.getvalue())

    def test_cli_gate_check_json(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--gate", "--check",
                  "--drift", self.fresh, "--json"])
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["paths"], [self.fresh])

    def test_cli_check_conflicts_exit_1(self):
        for argv in (["skill", "--check"],
                     ["skill", "--gate", "--check",
                      "--diff", "x.md"],
                     ["skill", "--gate", "--check", "--out", "d"],
                     ["skill", "--gate", "--check",
                      "--drift", "x.md", "--no-drift"]):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    main(argv)
            self.assertEqual(ctx.exception.code, 1)


class TestSkillGateFix(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.fresh = os.path.join(self.tmp, "fresh.md")
        with open(self.fresh, "w", encoding="utf-8") as fh:
            fh.write(skills.render_skill())
        self.stale = os.path.join(self.tmp, "stale.md")
        with open(self.stale, "w", encoding="utf-8") as fh:
            fh.write(skills.render_skill().replace(
                "version: " + __version__, "version: 1.17.0"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fix_refreshes_stale_copy_in_place(self):
        result = skill_gate.fix_gate([self.stale])
        self.assertTrue(result["ok"])
        self.assertEqual(result["fixed"], [self.stale])
        self.assertEqual(result["drifted"], [])
        with open(self.stale, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), skills.render_skill())

    def test_fix_creates_missing_copy_and_parents(self):
        missing = os.path.join(self.tmp, "skills", "tinyrag",
                               "SKILL.md")
        result = skill_gate.fix_gate([missing])
        self.assertTrue(result["ok"])
        self.assertEqual(result["fixed"], [missing])
        self.assertTrue(os.path.isfile(missing))

    def test_fix_leaves_fresh_copy_untouched(self):
        before = os.path.getmtime(self.fresh)
        result = skill_gate.fix_gate([self.fresh])
        self.assertTrue(result["ok"])
        self.assertEqual(result["fixed"], [])
        self.assertEqual(os.path.getmtime(self.fresh), before)
        self.assertIn("in sync: " + self.fresh,
                      skill_gate.format_gate_fix(result))

    def test_fix_mixed_copies_only_fixes_drifted(self):
        result = skill_gate.fix_gate([self.fresh, self.stale])
        self.assertTrue(result["ok"])
        self.assertEqual(result["fixed"], [self.stale])
        out = skill_gate.format_gate_fix(result)
        self.assertIn("fixed: " + self.stale, out)
        self.assertIn("Gate: PASS", out)

    def test_fix_empty_guards_nothing(self):
        result = skill_gate.fix_gate([])
        self.assertTrue(result["ok"])
        self.assertEqual(result["fixed"], [])
        self.assertIn("nothing to fix",
                      skill_gate.format_gate_fix(result))

    def test_fix_unwritable_path_is_error_not_crash(self):
        folder = os.path.join(self.tmp, "a-folder")
        os.makedirs(folder)
        result = skill_gate.fix_gate([folder])
        self.assertFalse(result["ok"])
        self.assertEqual(result["fixed"], [])
        self.assertEqual(result["fix_errors"][0]["path"], folder)
        self.assertIn("could not fix: " + folder,
                      skill_gate.format_gate_fix(result))

    def test_fix_payload_names_fixed_and_errors(self):
        payload = skill_gate.gate_check_payload(
            skill_gate.fix_gate([self.stale]))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["fixed"], [self.stale])
        self.assertEqual(payload["fix_errors"], [])
        self.assertEqual(payload["drifted"], [])

    def test_fix_bad_drift_raises(self):
        with self.assertRaises(ValueError):
            skill_gate.fix_gate("skills/tinyrag/SKILL.md")

    def test_exported_skill_documents_gate_fix(self):
        self.assertIn("tinyrag skill --gate --check --fix",
                      skills.render_skill())

    def test_cli_gate_check_fix_refreshes_and_passes(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--gate", "--check", "--fix",
                  "--drift", self.stale])
        self.assertIn("fixed: " + self.stale, buf.getvalue())
        self.assertIn("Gate: PASS", buf.getvalue())
        self.assertFalse(
            skills.diff_skill(self.stale)["drifted"])

    def test_cli_gate_check_fix_json(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--gate", "--check", "--fix",
                  "--drift", self.stale, "--json"])
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["fixed"], [self.stale])

    def test_cli_fix_conflicts_exit_1(self):
        for argv in (["skill", "--fix"],
                     ["skill", "--gate", "--fix"],
                     ["skill", "--gate", "--check", "--fix",
                      "--out", "d"],
                     ["skill", "--gate", "--check", "--fix",
                      "--diff", "x.md"]):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    main(argv)
            self.assertEqual(ctx.exception.code, 1)


class TestSkillGateDryRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.fresh = os.path.join(self.tmp, "fresh.md")
        with open(self.fresh, "w", encoding="utf-8") as fh:
            fh.write(skills.render_skill())
        self.stale = os.path.join(self.tmp, "stale.md")
        with open(self.stale, "w", encoding="utf-8") as fh:
            fh.write(skills.render_skill().replace(
                "version: " + __version__, "version: 1.17.0"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_dry_run_names_stale_writes_nothing(self):
        with open(self.stale, encoding="utf-8") as fh:
            before = fh.read()
        result = skill_gate.preview_fix_gate([self.stale])
        self.assertFalse(result["ok"])
        self.assertEqual(result["would_fix"], [self.stale])
        self.assertTrue(result["dry_run"])
        with open(self.stale, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), before)

    def test_dry_run_missing_creates_nothing(self):
        missing = os.path.join(self.tmp, "skills", "tinyrag",
                               "SKILL.md")
        result = skill_gate.preview_fix_gate([missing])
        self.assertEqual(result["would_fix"], [missing])
        self.assertFalse(os.path.exists(missing))

    def test_dry_run_fresh_copy_passes(self):
        before = os.path.getmtime(self.fresh)
        result = skill_gate.preview_fix_gate([self.fresh])
        self.assertTrue(result["ok"])
        self.assertEqual(result["would_fix"], [])
        self.assertEqual(os.path.getmtime(self.fresh), before)

    def test_dry_run_mixed_only_names_drifted(self):
        result = skill_gate.preview_fix_gate(
            [self.fresh, self.stale])
        self.assertEqual(result["would_fix"], [self.stale])
        out = skill_gate.format_gate_preview(result)
        self.assertIn("would fix: " + self.stale, out)
        self.assertIn("nothing written", out)
        self.assertIn("Gate: FAIL", out)

    def test_dry_run_empty_guards_nothing(self):
        result = skill_gate.preview_fix_gate([])
        self.assertTrue(result["ok"])
        self.assertEqual(result["would_fix"], [])
        self.assertIn("nothing to fix",
                      skill_gate.format_gate_preview(result))

    def test_dry_run_unwritable_named_not_crash(self):
        folder = os.path.join(self.tmp, "a-folder")
        os.makedirs(folder)
        result = skill_gate.preview_fix_gate([folder])
        self.assertFalse(result["ok"])
        self.assertEqual(result["would_fix"], [folder])

    def test_dry_run_payload_names_would_fix(self):
        payload = skill_gate.gate_check_payload(
            skill_gate.preview_fix_gate([self.stale]))
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["would_fix"], [self.stale])
        self.assertTrue(payload["dry_run"])
        self.assertNotIn("fixed", payload)

    def test_dry_run_bad_drift_raises(self):
        with self.assertRaises(ValueError):
            skill_gate.preview_fix_gate("skills/tinyrag/SKILL.md")

    def test_exported_skill_documents_dry_run(self):
        self.assertIn("--dry-run", skills.render_skill())
        self.assertIn("preview", skills.render_skill())

    def test_cli_dry_run_previews_and_fails_gate(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["skill", "--gate", "--check", "--fix",
                      "--dry-run", "--drift", self.stale])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("would fix: " + self.stale, buf.getvalue())
        self.assertTrue(
            skills.diff_skill(self.stale)["drifted"])

    def test_cli_dry_run_json(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit):
                main(["skill", "--gate", "--check", "--fix",
                      "--dry-run", "--drift", self.stale,
                      "--json"])
        payload = json.loads(buf.getvalue())
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["would_fix"], [self.stale])
        self.assertTrue(payload["dry_run"])

    def test_cli_dry_run_conflicts_exit_1(self):
        for argv in (["skill", "--dry-run"],
                     ["skill", "--gate", "--check", "--dry-run"],
                     ["skill", "--gate", "--fix", "--dry-run"],
                     ["skill", "--gate", "--check", "--fix",
                      "--dry-run", "--out", "d"]):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    main(argv)
            self.assertEqual(ctx.exception.code, 1)



class TestSkillGateBackup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.fresh = os.path.join(self.tmp, "fresh.md")
        with open(self.fresh, "w", encoding="utf-8") as fh:
            fh.write(skills.render_skill())
        self.stale = os.path.join(self.tmp, "stale.md")
        with open(self.stale, "w", encoding="utf-8") as fh:
            fh.write(skills.render_skill().replace(
                "version: " + __version__, "version: 1.17.0")
                + "\nHand edit: keep me.\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_backup_keeps_overwritten_copy_byte_for_byte(self):
        with open(self.stale, "rb") as fh:
            before = fh.read()
        result = skill_gate.fix_gate([self.stale], backup=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["backups"], [self.stale + ".bak"])
        with open(self.stale + ".bak", "rb") as fh:
            self.assertEqual(fh.read(), before)
        self.assertFalse(skills.diff_skill(self.stale)["drifted"])
        self.assertIn("backup kept: " + self.stale + ".bak",
                      skill_gate.format_gate_fix(result))

    def test_backup_missing_copy_gets_none(self):
        missing = os.path.join(self.tmp, "skills", "tinyrag",
                               "SKILL.md")
        result = skill_gate.fix_gate([missing], backup=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["backups"], [])
        self.assertFalse(os.path.exists(missing + ".bak"))

    def test_backup_fresh_copy_untouched_no_bak(self):
        before = os.path.getmtime(self.fresh)
        result = skill_gate.fix_gate([self.fresh], backup=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["backups"], [])
        self.assertFalse(os.path.exists(self.fresh + ".bak"))
        self.assertEqual(os.path.getmtime(self.fresh), before)

    def test_default_fix_writes_no_bak_and_payload_unchanged(self):
        result = skill_gate.fix_gate([self.stale])
        self.assertTrue(result["ok"])
        self.assertNotIn("backups", result)
        self.assertFalse(os.path.exists(self.stale + ".bak"))
        payload = skill_gate.gate_check_payload(result)
        self.assertNotIn("backups", payload)

    def test_backup_non_utf8_copy_is_drift_not_crash(self):
        bad = os.path.join(self.tmp, "bad.md")
        with open(bad, "wb") as fh:
            fh.write(b"\xff\xfe not utf-8 \x80")
        checked = skill_gate.check_gate([bad])
        self.assertFalse(checked["ok"])
        self.assertEqual(checked["results"][0]["error"],
                         "not valid UTF-8 text")
        result = skill_gate.fix_gate([bad], backup=True)
        self.assertTrue(result["ok"])
        with open(bad + ".bak", "rb") as fh:
            self.assertEqual(fh.read(), b"\xff\xfe not utf-8 \x80")

    def test_unwritable_backup_leaves_original_alone(self):
        os.makedirs(self.stale + ".bak")
        with open(self.stale, encoding="utf-8") as fh:
            before = fh.read()
        result = skill_gate.fix_gate([self.stale], backup=True)
        self.assertFalse(result["ok"])
        self.assertEqual(result["fixed"], [])
        self.assertEqual(len(result["fix_errors"]), 1)
        with open(self.stale, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), before)

    def test_backup_payload_names_backups(self):
        payload = skill_gate.gate_check_payload(
            skill_gate.fix_gate([self.stale], backup=True))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["backups"], [self.stale + ".bak"])

    def test_dry_run_backup_previews_and_writes_nothing(self):
        missing = os.path.join(self.tmp, "gone.md")
        result = skill_gate.preview_fix_gate(
            [self.stale, missing], backup=True)
        self.assertFalse(result["ok"])
        self.assertEqual(result["would_backup"],
                         [self.stale + ".bak"])
        self.assertFalse(os.path.exists(self.stale + ".bak"))
        out = skill_gate.format_gate_preview(result)
        self.assertIn("would keep backup: " + self.stale + ".bak",
                      out)
        payload = skill_gate.gate_check_payload(result)
        self.assertEqual(payload["would_backup"],
                         [self.stale + ".bak"])

    def test_exported_skill_documents_backup(self):
        self.assertIn("--backup", skills.render_skill())
        self.assertIn(".bak", skills.render_skill())

    def test_cli_backup_fix_text(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--gate", "--check", "--fix",
                  "--backup", "--drift", self.stale])
        self.assertIn("backup kept: " + self.stale + ".bak",
                      buf.getvalue())
        self.assertIn("Gate: PASS", buf.getvalue())
        self.assertTrue(os.path.exists(self.stale + ".bak"))

    def test_cli_backup_json(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--gate", "--check", "--fix",
                  "--backup", "--drift", self.stale, "--json"])
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["backups"], [self.stale + ".bak"])

    def test_cli_dry_run_backup_json_writes_nothing(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["skill", "--gate", "--check", "--fix",
                      "--dry-run", "--backup", "--drift",
                      self.stale, "--json"])
        self.assertEqual(ctx.exception.code, 1)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["would_backup"],
                         [self.stale + ".bak"])
        self.assertFalse(os.path.exists(self.stale + ".bak"))

    def test_cli_backup_conflicts_exit_1(self):
        for argv in (["skill", "--backup"],
                     ["skill", "--gate", "--check", "--backup"],
                     ["skill", "--gate", "--fix", "--backup"],
                     ["skill", "--gate", "--check", "--fix",
                      "--backup", "--out", "d"]):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    main(argv)
            self.assertEqual(ctx.exception.code, 1)


class TestSkillGateRestore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.copy = os.path.join(self.tmp, "SKILL.md")
        with open(self.copy, "w", encoding="utf-8") as fh:
            fh.write(skills.render_skill())
        self.hand = (skills.render_skill().replace(
            "version: " + __version__, "version: 1.24.0")
            + "\nHand edit: keep me.\n")
        with open(self.copy + ".bak", "w", encoding="utf-8") as fh:
            fh.write(self.hand)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_restore_puts_backup_back_byte_for_byte_bak_kept(self):
        result = skill_gate.restore_gate([self.copy])
        self.assertEqual(result["restored"], [self.copy])
        self.assertEqual(result["restore_errors"], [])
        with open(self.copy, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), self.hand)
        self.assertTrue(os.path.exists(self.copy + ".bak"))
        # restored hand edit drifts — verdict says so honestly
        self.assertFalse(result["ok"])
        self.assertIn("restored: " + self.copy,
                      skill_gate.format_gate_restore(result))

    def test_restore_identical_copy_untouched(self):
        with open(self.copy + ".bak", "w", encoding="utf-8") as fh:
            fh.write(skills.render_skill())
        before = os.path.getmtime(self.copy)
        result = skill_gate.restore_gate([self.copy])
        self.assertTrue(result["ok"])
        self.assertEqual(result["restored"], [])
        self.assertEqual(os.path.getmtime(self.copy), before)

    def test_restore_missing_backup_is_error_not_crash(self):
        os.remove(self.copy + ".bak")
        result = skill_gate.restore_gate([self.copy])
        self.assertEqual(result["restored"], [])
        self.assertEqual(len(result["restore_errors"]), 1)
        self.assertIn("no backup", result["restore_errors"][0]["error"])

    def test_restore_missing_copy_recreated_with_parents(self):
        gone = os.path.join(self.tmp, "a", "b", "SKILL.md")
        os.makedirs(os.path.dirname(gone))
        with open(gone + ".bak", "w", encoding="utf-8") as fh:
            fh.write(self.hand)
        result = skill_gate.restore_gate([gone])
        self.assertEqual(result["restored"], [gone])
        with open(gone, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), self.hand)

    def test_restore_non_utf8_backup_exact_bytes(self):
        with open(self.copy + ".bak", "wb") as fh:
            fh.write(b"\xff\xfe hand bytes \x80")
        result = skill_gate.restore_gate([self.copy])
        self.assertEqual(result["restored"], [self.copy])
        with open(self.copy, "rb") as fh:
            self.assertEqual(fh.read(), b"\xff\xfe hand bytes \x80")

    def test_restore_payload_and_plain_payload_clean(self):
        payload = skill_gate.gate_check_payload(
            skill_gate.restore_gate([self.copy]))
        self.assertEqual(payload["restored"], [self.copy])
        self.assertEqual(payload["restore_errors"], [])
        plain = skill_gate.gate_check_payload(
            skill_gate.check_gate([self.copy]))
        self.assertNotIn("restored", plain)
        self.assertNotIn("would_restore", plain)

    def test_preview_restore_writes_nothing(self):
        with open(self.copy, encoding="utf-8") as fh:
            before = fh.read()
        result = skill_gate.preview_restore_gate([self.copy])
        self.assertEqual(result["would_restore"], [self.copy])
        self.assertTrue(result["dry_run"])
        with open(self.copy, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), before)
        out = skill_gate.format_gate_restore_preview(result)
        self.assertIn("would restore: " + self.copy, out)
        payload = skill_gate.gate_check_payload(result)
        self.assertEqual(payload["would_restore"], [self.copy])
        self.assertTrue(payload["dry_run"])

    def test_preview_names_missing_backup_blocker(self):
        os.remove(self.copy + ".bak")
        result = skill_gate.preview_restore_gate([self.copy])
        self.assertEqual(result["would_restore"], [])
        self.assertEqual(len(result["restore_errors"]), 1)

    def test_exported_skill_documents_restore(self):
        self.assertIn("--restore", skills.render_skill())

    def test_cli_restore_text_exits_1_on_restored_drift(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["skill", "--gate", "--check", "--restore",
                      "--drift", self.copy])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("restored: " + self.copy, buf.getvalue())
        self.assertIn("Gate: FAIL", buf.getvalue())

    def test_cli_restore_dry_run_json_writes_nothing(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["skill", "--gate", "--check", "--restore",
                  "--dry-run", "--drift", self.copy, "--json"])
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["would_restore"], [self.copy])
        with open(self.copy, encoding="utf-8") as fh:
            self.assertNotIn("Hand edit", fh.read())

    def test_cli_restore_missing_backup_exits_1_even_on_pass(self):
        os.remove(self.copy + ".bak")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["skill", "--gate", "--check", "--restore",
                      "--drift", self.copy])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("could not restore", buf.getvalue())
        self.assertIn("Gate: PASS", buf.getvalue())

    def test_cli_restore_conflicts_exit_1(self):
        for argv in (["skill", "--restore"],
                     ["skill", "--gate", "--restore"],
                     ["skill", "--gate", "--check", "--restore",
                      "--fix"],
                     ["skill", "--gate", "--check", "--restore",
                      "--backup"],
                     ["skill", "--gate", "--check", "--dry-run"]):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    main(argv)
            self.assertEqual(ctx.exception.code, 1, argv)


class TestLint(unittest.TestCase):
    GOOD = ("# Refunds\n\n"
            "Refunds are issued within thirty days of purchase when the "
            "customer provides a valid receipt and the item is unused. "
            "The support team reviews every refund request and replies "
            "by email within two working days.\n\n"
            "## Exceptions\n\n"
            "Gift cards and downloaded software cannot be refunded "
            "after activation. Damaged items are replaced free of "
            "charge when reported within fourteen days of delivery, "
            "and return shipping is covered by the store for faulty "
            "products.\n\n"
            "## How to request\n\n"
            "Customers open the orders page, choose the item, and "
            "select request refund. The payment returns to the "
            "original card within five to ten working days after "
            "approval, and a confirmation email is sent with the "
            "reference number for tracking.\n")

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def test_good_doc_passes(self):
        path = self.write("refunds.md", self.GOOD)
        summary = lint.lint_paths([path])
        self.assertTrue(summary["ok"])
        self.assertGreaterEqual(summary["files"][0]["score"], 70)
        self.assertEqual(summary["files"][0]["stats"]["headings"], 3)

    def test_stub_fails_with_weakest(self):
        path = self.write("stub.md", "todo write stuff here\n")
        summary = lint.lint_paths([path])
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["files"][0]["weakest"], "substance")
        self.assertTrue(summary["files"][0]["feedback"])

    def test_min_moves_the_bar(self):
        path = self.write("refunds.md", self.GOOD)
        self.assertTrue(lint.lint_paths([path], minimum=50)["ok"])
        self.assertFalse(lint.lint_paths([path], minimum=100)["ok"])

    def test_recursive_hidden_and_suffix_rules(self):
        self.write("a.md", self.GOOD)
        self.write(os.path.join("sub", "b.txt"), self.GOOD + " Extra.")
        self.write(os.path.join(".hidden", "c.md"), self.GOOD)
        self.write("d.json", self.GOOD)
        found = lint.find_doc_files([self.dir])
        self.assertEqual([os.path.basename(f) for f in found],
                         ["a.md", "b.txt"])

    def test_explicit_file_and_dedupe(self):
        path = self.write("notes.rst", self.GOOD)
        self.assertEqual(lint.find_doc_files([path, path]), [path])

    def test_missing_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            lint.lint_paths([os.path.join(self.dir, "nope")])

    def test_empty_and_non_utf8_fail_plainly(self):
        empty = self.write("empty.md", "  \n")
        bad = os.path.join(self.dir, "bad.md")
        with open(bad, "wb") as fh:
            fh.write(b"\xff\xfe not utf-8")
        summary = lint.lint_paths([empty, bad])
        self.assertFalse(summary["ok"])
        self.assertEqual([f["error"] for f in summary["files"]],
                         ["empty", "unreadable: UnicodeDecodeError"])

    def test_no_files_is_not_ok(self):
        summary = lint.lint_paths([self.dir])
        self.assertEqual(summary["total"], 0)
        self.assertFalse(summary["ok"])
        self.assertIn("No document files found",
                      lint.format_lint(summary))

    def test_bad_minimum_raises(self):
        with self.assertRaises(ValueError):
            lint.lint_paths([self.dir], minimum=101)

    def test_exact_duplicate_fails_second_copy(self):
        first = self.write("a.md", self.GOOD)
        second = self.write("b.md", self.GOOD.upper())
        summary = lint.lint_paths([first, second])
        self.assertTrue(summary["files"][0]["passed"])
        self.assertFalse(summary["files"][1]["passed"])
        self.assertEqual(summary["files"][1]["duplicate_of"], first)
        self.assertNotIn("_digest", summary["files"][1])

    def test_repeated_lines_hurt_uniqueness(self):
        path = self.write("loop.md", "same line here.\n" * 30)
        result = lint.lint_file(path)
        self.assertLess(result["breakdown"]["uniqueness"], 20)

    def test_cli_exit_codes_and_json(self):
        good = self.write("refunds.md", self.GOOD)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["lint", good])
        self.assertIn("PASS", buf.getvalue())
        stub = self.write("stub.md", "todo\n")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["lint", stub, "--json"])
        self.assertEqual(ctx.exception.code, 1)
        payload = json.loads(buf.getvalue())
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["failed"], 1)

    def test_cli_missing_path_exits_1_and_skill_teaches_lint(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["lint", os.path.join(self.dir, "nope")])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("no such file or folder", buf.getvalue())
        self.assertIn("tinyrag lint", skills.render_skill())


if __name__ == "__main__":
    unittest.main()
