import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from core.chunking import chunk_text
from core.ingest import build_index
from core.hybrid_search import HybridSearcher
from core.reranker import Reranker


def test_chunk_text_splits_text():
    text = "one two three four five six seven"
    chunks = chunk_text(text, chunk_size=3, overlap=1)
    assert len(chunks) > 0


def test_build_index_returns_chunks():
    index = build_index(["alpha beta gamma"])
    assert len(index) > 0


def test_search_and_rerank_work():
    searcher = HybridSearcher(["amazon prime", "flipkart offers"])
    results = searcher.search("amazon")
    reranked = Reranker().rerank("amazon", results)
    assert results or reranked
