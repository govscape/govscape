import pytest

import numpy as np

from govscape.indexing.hybrid import (
    HybridIndex,
    HybridKeywordMetadataIndex,
    HybridSearchState,
    HybridVectorMetadataIndex,
)
from govscape.query import EqualityPredicate


class DummyHybridIndex:
    def __init__(self, rows):
        self.rows = rows
        self.queries = []

    def search(self, query, _predicates, _k, blacklist):
        self.queries.append((query, blacklist))
        rows = [row for row in self.rows if row[1] not in blacklist]
        state = HybridSearchState("test", len(rows), 1.0, 0.0, 0.0)
        metadata = {row[1]: [] for row in rows}
        return rows, metadata, state

    def total_entries(self):
        return len(self.rows)


def test_generic_hybrid_combines_two_indices_with_weights():
    text_index = DummyHybridIndex([(0.1, "text_only", "1"), (0.2, "shared", "1")])
    keyword_index = DummyHybridIndex([(0.1, "shared", "1"), (0.2, "keyword_only", "1")])
    hybrid = HybridIndex([text_index, keyword_index], weights=[0.2, 0.8])

    rows, metadata, _state = hybrid.search(
        ["text query", "keyword query"],
        predicates=[],
        target_results=3,
        blacklist={"text_only"},
        parallel=False,
    )

    assert [digest for _, digest, _ in rows] == [
        "shared",
        "keyword_only",
    ]
    assert text_index.queries == [("text query", {"text_only"})]
    assert keyword_index.queries == [("keyword query", {"text_only"})]
    assert set(metadata) == {"shared", "keyword_only"}


def test_generic_hybrid_supports_three_indices():
    indices = [
        DummyHybridIndex([(0.1, "text", "1")]),
        DummyHybridIndex([(0.1, "visual", "1")]),
        DummyHybridIndex([(0.1, "keyword", "1")]),
    ]
    hybrid = HybridIndex(indices, weights=[1.0, 1.0, 1.0])

    rows, _metadata, _state = hybrid.search(
        ["text", "visual", "keyword"],
        predicates=[],
        target_results=3,
        parallel=False,
    )

    assert {digest for _, digest, _ in rows} == {"text", "visual", "keyword"}
    assert [index.queries[0][0] for index in indices] == [
        "text",
        "visual",
        "keyword",
    ]


class DummyVectorIndex:
    fast_long_filters = False

    def __init__(self):
        self.search_calls = []
        self._vectors = {
            "doc_1.pdf": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "doc_2.pdf": np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            "doc_3.pdf": np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32),
        }

    def search(self, _query_embedding, _k):
        self.search_calls.append(_k)
        distances = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        names = ["doc_1.pdf", "doc_2.pdf", "doc_3.pdf"]
        pages = ["1", "2", "3"]
        return distances[:_k], names[:_k], pages[:_k]

    def get_vectors_for_digests(self, candidate_digests):
        names = [
            name
            for name in ["doc_1.pdf", "doc_2.pdf", "doc_3.pdf"]
            if name in candidate_digests
        ]
        vectors = np.asarray([self._vectors[name] for name in names], dtype=np.float32)
        pages = [
            "1" if name == "doc_1.pdf" else "2" if name == "doc_2.pdf" else "3"
            for name in names
        ]
        return vectors, names, pages

    def total_entries(self):
        return 3


class SelectiveMetadataIndex:
    def __init__(self):
        self.docs = {"doc_2.pdf"}

    def estimate_selectivity(self, predicates=None):
        return 0.001 if predicates else 1.0

    def total_entries(self):
        return 1000

    def get_candidate_digests(self, _predicates=None):
        return set(self.docs)

    def search(self, pdf_names, _predicates=None):
        return {
            name: [{"crawl_date": "20240101", "crawl_url": "", "sub_domain": ""}]
            for name in pdf_names
            if name == "doc_2.pdf"
        }


class BroadMetadataIndex:
    def __init__(self):
        self.docs = {f"doc_{i}.pdf" for i in range(1000)}

    def estimate_selectivity(self, predicates=None):
        return 0.9 if predicates else 1.0

    def total_entries(self):
        return 1000

    def get_candidate_digests(self, _predicates=None):
        return set(self.docs)

    def search(self, pdf_names, _predicates=None):
        return {
            name: [{"crawl_date": "20240101", "crawl_url": "", "sub_domain": ""}]
            for name in pdf_names
            if name in {"doc_1.pdf", "doc_2.pdf"}
        }


def test_hybrid_uses_prefilter_for_selective_predicates():
    hybrid = HybridVectorMetadataIndex(
        vector_index=DummyVectorIndex(),
        metadata_index=SelectiveMetadataIndex(),
    )

    rows, metadata, state = hybrid.search(
        query_embedding=np.ones(4, dtype=np.float32),
        predicates=[EqualityPredicate("sub_domain", "epa.gov")],
        target_results=2,
    )

    assert state.strategy == "prefilter"
    assert [name for _, name, _ in rows] == ["doc_2.pdf"]
    assert set(metadata.keys()) == {"doc_2.pdf"}


def test_hybrid_uses_postfilter_when_broad():
    hybrid = HybridVectorMetadataIndex(
        vector_index=DummyVectorIndex(),
        metadata_index=BroadMetadataIndex(),
    )

    rows, metadata, state = hybrid.search(
        query_embedding=np.ones(4, dtype=np.float32),
        predicates=[EqualityPredicate("sub_domain", "epa.gov")],
        target_results=2,
    )

    assert state.strategy == "postfilter"
    assert [name for _, name, _ in rows] == ["doc_1.pdf", "doc_2.pdf"]
    assert set(metadata.keys()) == {"doc_1.pdf", "doc_2.pdf"}
    assert hybrid.vector_index.search_calls[0] == 3


class HugeCandidateMetadataIndex(BroadMetadataIndex):
    def __init__(self):
        super().__init__()
        self.docs = {f"doc_{i}.pdf" for i in range(100001)}

    def estimate_selectivity(self, predicates=None):
        return 0.0001 if predicates else 1.0


class DummyKeywordIndex:
    fast_long_filters = False

    def __init__(self):
        self.search_calls = []
        self.search_filtered_calls = []

    def search(self, _query, k):
        self.search_calls.append(k)
        scores = [3.0, 2.0, 1.0]
        names = ["doc_1.pdf", "doc_2.pdf", "doc_3.pdf"]
        pages = ["1", "2", "3"]
        return scores[:k], names[:k], pages[:k]

    def search_filtered(self, _query, k, allowed_names):
        self.search_filtered_calls.append((k, set(allowed_names)))
        rows = [
            (2.5, "doc_2.pdf", "2"),
            (1.5, "doc_3.pdf", "3"),
        ]
        filtered = [row for row in rows if row[1] in allowed_names]
        return (
            [row[0] for row in filtered][:k],
            [row[1] for row in filtered][:k],
            [row[2] for row in filtered][:k],
        )

    def total_entries(self):
        return 3


class KeywordSelectiveMetadataIndex:
    def estimate_selectivity(self, predicates=None):
        return 0.001 if predicates else 1.0

    def total_entries(self):
        return 1000

    def get_candidate_digests(self, _predicates=None):
        return {"doc_2.pdf"}

    def search(self, pdf_names, _predicates=None):
        return {
            name: [{"crawl_date": "20240101", "crawl_url": "", "sub_domain": ""}]
            for name in pdf_names
            if name == "doc_2.pdf"
        }


def test_keyword_hybrid_prefilter_uses_name_filtered_search():
    keyword_index = DummyKeywordIndex()
    hybrid = HybridKeywordMetadataIndex(
        keyword_index=keyword_index,
        metadata_index=KeywordSelectiveMetadataIndex(),
    )

    rows, metadata, state = hybrid.search(
        query_embedding="resilience",
        predicates=[EqualityPredicate("sub_domain", "epa.gov")],
        target_results=2,
    )

    assert state.strategy == "prefilter"
    assert [name for _, name, _ in rows] == ["doc_2.pdf"]
    assert set(metadata.keys()) == {"doc_2.pdf"}
    assert keyword_index.search_filtered_calls
    assert not keyword_index.search_calls


class RepeatedPagesKeywordIndex(DummyKeywordIndex):
    """100,000 pages, of which the query matches 30 of doc_2.pdf's."""

    matches = 30

    def search(self, _query, k):
        self.search_calls.append(k)
        n = min(k, self.matches)
        return [1.0] * n, ["doc_2.pdf"] * n, [str(i) for i in range(n)]

    def search_filtered(self, query, k, allowed_names):
        self.search_filtered_calls.append((k, set(allowed_names)))
        result = self.search(query, k)
        self.search_calls.pop()
        return result

    def total_entries(self):
        return 100_000


def test_keyword_hybrid_stops_when_no_more_pages_match():
    predicates = [EqualityPredicate("sub_domain", "epa.gov")]

    keyword_index = RepeatedPagesKeywordIndex()
    hybrid = HybridKeywordMetadataIndex(keyword_index, KeywordSelectiveMetadataIndex())
    rows, _, state = hybrid.search("resilience", predicates, target_results=10)
    assert state.strategy == "prefilter"
    assert [name for _, name, _ in rows] == ["doc_2.pdf"]
    assert [k for k, _ in keyword_index.search_filtered_calls] == [10, 20, 40]

    keyword_index = RepeatedPagesKeywordIndex()
    hybrid = HybridKeywordMetadataIndex(keyword_index, BroadMetadataIndex())
    rows, _, state = hybrid.search("resilience", predicates, target_results=10)
    assert state.strategy == "postfilter"
    assert [name for _, name, _ in rows] == ["doc_2.pdf"]
    assert keyword_index.search_calls == [12, 24, 48]


def test_keyword_hybrid_stops_when_every_page_matches():
    keyword_index = RepeatedPagesKeywordIndex()
    keyword_index.matches = keyword_index.total_entries()
    hybrid = HybridKeywordMetadataIndex(keyword_index, BroadMetadataIndex())
    rows, _, state = hybrid.search("resilience", [], target_results=10)
    assert len(rows) == 1
    assert state.current_k == keyword_index.total_entries()


def test_keyword_hybrid_prefilter_applies_blacklist_before_search_filtered():
    keyword_index = DummyKeywordIndex()
    hybrid = HybridKeywordMetadataIndex(
        keyword_index=keyword_index,
        metadata_index=KeywordSelectiveMetadataIndex(),
    )

    rows, metadata, state = hybrid.search(
        query_embedding="resilience",
        predicates=[EqualityPredicate("sub_domain", "epa.gov")],
        target_results=2,
        blacklist={"doc_2.pdf"},
    )

    assert state.strategy == "prefilter"
    assert rows == []
    assert metadata == {}
    assert keyword_index.search_filtered_calls == []
    assert not keyword_index.search_calls


def test_hybrid_uses_postfilter_without_predicates():
    # A tiny metadata database makes prefiltering look cheaper, but without
    # predicates there are no candidates to prefilter on.
    class TinyMetadataIndex(BroadMetadataIndex):
        def total_entries(self):
            return 3

    hybrid = HybridVectorMetadataIndex(
        vector_index=DummyVectorIndex(),
        metadata_index=TinyMetadataIndex(),
    )

    rows, _, state = hybrid.search(
        query_embedding=np.ones(4, dtype=np.float32),
        predicates=[],
        target_results=2,
    )

    assert state.prefilter_cost <= state.postfilter_cost
    assert state.strategy == "postfilter"
    assert [name for _, name, _ in rows] == ["doc_1.pdf", "doc_2.pdf"]


class FilteredSearchVectorIndex:
    """50 pages each of PDFs 0 to 999, in order of distance."""

    fast_long_filters = True

    def __init__(self):
        self.pages = [(f"doc_{i // 50}.pdf", str(i % 50)) for i in range(50_000)]
        self.search_calls = []
        self.search_filtered_calls = []

    def _results(self, pages):
        names = [name for name, _ in pages]
        return np.arange(len(pages)), names, [page for _, page in pages]

    def search(self, _query, k):
        self.search_calls.append(k)
        return self._results(self.pages[:k])

    def search_filtered(self, _query, k, allowed_names):
        self.search_filtered_calls.append((k, set(allowed_names)))
        return self._results([p for p in self.pages if p[0] in allowed_names][:k])

    def total_entries(self):
        return len(self.pages)


class ListedMetadataIndex(BroadMetadataIndex):
    def __init__(self, docs, selectivity, crawls):
        self.docs = docs
        self.selectivity = selectivity
        self.crawls = crawls

    def estimate_selectivity(self, predicates=None):
        return self.selectivity if predicates else 1.0

    def total_entries(self):
        return self.crawls

    def search(self, pdf_names, _predicates=None):
        return {name: [{}] for name in pdf_names if name in self.docs}


def _filtered_search(hybrid_class, metadata_index, target_results, blacklist=None):
    vector_index = FilteredSearchVectorIndex()
    hybrid = hybrid_class(vector_index, metadata_index)
    rows, _, state = hybrid.search(
        np.ones(4, dtype=np.float32),
        [EqualityPredicate("sub_domain", "epa.gov")],
        target_results,
        blacklist=blacklist,
    )
    assert state.strategy == "postfilter"
    return [name for _, name, _ in rows], vector_index


@pytest.mark.parametrize(
    "hybrid_class", [HybridVectorMetadataIndex, HybridKeywordMetadataIndex]
)
def test_hybrid_lists_matches_before_searching(hybrid_class):
    docs = {f"doc_{i}.pdf" for i in range(0, 1000, 100)}
    metadata_index = ListedMetadataIndex(docs, selectivity=0.01, crawls=1_000_000)

    names, vector_index = _filtered_search(
        hybrid_class, metadata_index, target_results=3, blacklist={"doc_100.pdf"}
    )

    # Searched again for more pages until they're from enough PDFs.
    assert names == ["doc_0.pdf", "doc_200.pdf", "doc_300.pdf"]
    allowed = docs - {"doc_100.pdf"}
    calls = vector_index.search_filtered_calls
    assert calls == [(k, allowed) for k in [3, 6, 12, 24, 48, 96, 192]]
    assert vector_index.search_calls == []


@pytest.mark.parametrize(
    "hybrid_class", [HybridVectorMetadataIndex, HybridKeywordMetadataIndex]
)
def test_hybrid_stops_when_filter_matches_too_few(hybrid_class):
    docs = {"doc_5.pdf", "doc_9.pdf"}
    metadata_index = ListedMetadataIndex(docs, selectivity=0.01, crawls=1_000_000)

    names, vector_index = _filtered_search(
        hybrid_class, metadata_index, target_results=3
    )

    assert names == ["doc_5.pdf", "doc_9.pdf"]
    assert vector_index.search_filtered_calls[-1][0] == 192


@pytest.mark.parametrize(
    "hybrid_class", [HybridVectorMetadataIndex, HybridKeywordMetadataIndex]
)
def test_hybrid_does_not_list_broad_filters(hybrid_class):
    docs = {f"doc_{i}.pdf" for i in range(500)}
    metadata_index = ListedMetadataIndex(docs, selectivity=0.5, crawls=1_000_000)

    names, vector_index = _filtered_search(
        hybrid_class, metadata_index, target_results=3
    )

    assert names == ["doc_0.pdf", "doc_1.pdf", "doc_2.pdf"]
    assert vector_index.search_filtered_calls == []


@pytest.mark.parametrize(("pages", "compared"), [(100, True), (101, False)])
def test_vector_hybrid_compares_every_page_of_small_filters(
    monkeypatch, pages, compared
):
    monkeypatch.setattr(HybridVectorMetadataIndex, "MAX_PAGES_COMPARED", 100)
    docs = {"doc_5.pdf", "doc_9.pdf"}
    vector_index = FilteredSearchVectorIndex()
    vector_index.count_pages = lambda digests: pages
    vector_index.get_vectors_for_digests = lambda digests: (
        np.zeros((2, 4), dtype=np.float32),
        sorted(digests),
        ["0", "0"],
    )
    metadata_index = ListedMetadataIndex(docs, selectivity=0.01, crawls=100)
    metadata_index.get_candidate_digests = lambda predicates: docs
    hybrid = HybridVectorMetadataIndex(vector_index, metadata_index)

    rows, _, state = hybrid.search(
        np.ones(4), [EqualityPredicate("sub_domain", "epa.gov")], 2
    )

    assert state.strategy == "prefilter"
    assert [name for _, name, _ in rows] == ["doc_5.pdf", "doc_9.pdf"]
    assert (vector_index.search_filtered_calls == []) == compared


@pytest.mark.parametrize(
    ("hybrid_class", "listed"),
    [(HybridVectorMetadataIndex, True), (HybridKeywordMetadataIndex, False)],
)
def test_vector_hybrid_lists_broader_filters(hybrid_class, listed):
    docs = {f"doc_{i}.pdf" for i in range(0, 1000, 10)}
    # 300,000 crawls match, for 30 results.
    metadata_index = ListedMetadataIndex(docs, selectivity=0.1, crawls=3_000_000)

    names, vector_index = _filtered_search(
        hybrid_class, metadata_index, target_results=3
    )

    assert names == ["doc_0.pdf", "doc_10.pdf", "doc_20.pdf"]
    assert bool(vector_index.search_filtered_calls) == listed
