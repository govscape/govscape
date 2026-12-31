import random
from concurrent.futures import ThreadPoolExecutor

import pytest

from govscape.indexing import (
    LanceDBKeywordIndex,
    LuceneKeywordIndex,
    SQLiteKeywordIndex,
    TantivyKeywordIndex,
    WhooshKeywordIndex,
)


@pytest.fixture
def sample_documents():
    texts = [
        "Offshore wind procurement policy overview with federal incentives,",
        "Coastal resilience strategy for climate change adaptation planning&",
        "Transportation infrastructure funding updates and grants!",
        "Wildfire mitigation tactics for rural counties*",
        "Solar energy adoption roadmap for municipal buildings;",
        "Water conservation guidelines for drought-prone regions^",
        "Wastewater treatment modernization feasibility study",
        "Broadband expansion program for underserved communities",
        "Emergency management coordination best practices",
        "Public health outreach during extreme heat events",
        "Affordable housing development incentives summary",
        "Urban forestry initiatives to reduce heat islands",
        "Agricultural runoff reduction and watershed protection",
        "Electric vehicle charging infrastructure deployment plan",
        "Maritime port emissions reduction and monitoring",
    ]
    digests = [
        "wind_policy.pdf",
        "coastal_resilience.pdf",
        "transport_funding.pdf",
        "wildfire_mitigation.pdf",
        "solar_roadmap.pdf",
        "water_conservation.pdf",
        "wastewater_modernization.pdf",
        "broadband_expansion.pdf",
        "emergency_management.pdf",
        "public_health_heat.pdf",
        "affordable_housing.pdf",
        "urban_forestry.pdf",
        "agricultural_runoff.pdf",
        "ev_infrastructure.pdf",
        "maritime_emissions.pdf",
    ]
    pages = [5, 12, 3, 7, 9, 6, 4, 8, 10, 11, 13, 2, 14, 15, 1]
    return texts, digests, pages


@pytest.mark.parametrize(
    "index_cls",
    [
        LanceDBKeywordIndex,
        SQLiteKeywordIndex,
        WhooshKeywordIndex,
        LuceneKeywordIndex,
        TantivyKeywordIndex,
    ],
    ids=["lancedb", "sqlite", "whoosh", "lucene", "tantivy"],
)
def test_keyword_indexes_round_trip(tmp_path, index_cls, sample_documents):
    index_dir = tmp_path / "keyword_index"
    texts, digests, pages = sample_documents

    index = index_cls(index_dir.as_posix())
    index.build_index()
    index.add_batch(texts, digests, pages)
    index.save_index()

    assert index.total_entries() == len(texts)

    reloaded_index = index_cls(index_dir.as_posix())
    reloaded_index.load_index()

    assert reloaded_index.total_entries() == len(texts)

    expected_term_hits = [
        name
        for text, name in zip(texts, digests, strict=False)
        if "resilience" in text.lower()
    ]
    scores, found_pdfs, found_pages = reloaded_index.search("resilience", k=5)

    assert len(found_pdfs) == len(expected_term_hits)
    assert digests[1] in found_pdfs
    assert all(page.isdigit() for page in found_pages)

    phrase_scores, phrase_pdfs, phrase_pages = reloaded_index.search(
        '"coastal resilience"', k=2
    )

    assert len(phrase_pdfs) == 1
    assert phrase_pdfs[0] == digests[1]
    assert phrase_pages[0] == str(pages[1])

    allowed = {digests[1]}
    _, filtered_pdfs, _ = reloaded_index.search_filtered(
        "resilience", k=5, allowed_names=allowed
    )
    assert filtered_pdfs == [digests[1]]


def test_sqlite_keyword_index_search_filtered_is_thread_safe(
    tmp_path, sample_documents
):
    texts, digests, pages = sample_documents
    index_dir = tmp_path / "keyword_index"
    index = SQLiteKeywordIndex(index_dir.as_posix())
    index.build_index()
    index.add_batch(texts, digests, pages)
    index.save_index()

    index.load_index()
    allowed = {digests[1]}

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(index.search_filtered, "resilience", 5, allowed)
        _, filtered_pdfs, _ = future.result()

    assert filtered_pdfs == [digests[1]]


def test_tantivy_keyword_index_tolerates_messy_queries(tmp_path, sample_documents):
    texts, digests, pages = sample_documents
    index = TantivyKeywordIndex((tmp_path / "keyword_index").as_posix())
    index.build_index()
    index.add_batch(texts, digests, pages)

    for query in ['climate-change "adaptation', "wind: (policy", "*", "", "AND OR"]:
        index.search(query, k=5)  # Must not raise.
    _, found, _ = index.search("climate-change", k=5)
    assert digests[1] in found
    assert index.search_filtered("resilience", k=5, allowed_names=set()) == ([], [], [])


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("How were the permits reviewed?", {"permits"}),
        ("A permit", {"permit"}),
        # Words in capitals are names.
        ("WHO report", {"who"}),
        ("who report", {"who", "report"}),
        # A phrase's filler words match any word, but keep its other words' places.
        ('"freedom of information"', {"act"}),
        ('"freedom of the information"', set()),
        ('"of the" permit', {"permit"}),
        ("report NOT the", {"who", "report"}),
        ("the OR permit", {"permit"}),
        # Searches for nothing but filler words still search for them.
        ("to be or not to be", {"hamlet"}),
        ("the AND were", {"permits"}),
        ("", set()),
    ],
)
def test_tantivy_keyword_index_drops_filler_words(tmp_path, query, expected):
    pages = {
        "act": "freedom of information act request",
        "about": "information about freedom",
        "permits": "the permits were reviewed",
        "permit": "permit required",
        "hamlet": "to be or not to be",
        "who": "WHO report on malaria",
        "report": "report on malaria",
    }
    index = TantivyKeywordIndex((tmp_path / "keyword_index").as_posix())
    index.build_index()
    index.add_batch(list(pages.values()), list(pages), [0] * len(pages))

    assert set(index.search(query, k=10)[1]) == expected
    # Pages added after a search keep their filler words.
    index.add_batch(["the of and"], ["filler"], [0])
    assert index.search("the of and", k=10)[1] == ["filler"]


def test_tantivy_keyword_index_ignores_filler_words(tmp_path, sample_documents):
    texts, digests, pages = sample_documents
    index = TantivyKeywordIndex((tmp_path / "keyword_index").as_posix())
    index.build_index()
    index.add_batch(texts, digests, pages)

    _, found, _ = index.search("what is the strategy for coastal resilience", k=5)
    assert found == [digests[1]]
    # Phrases still match in order.
    assert index.search('"strategy for climate change"', k=5)[1] == [digests[1]]
    assert index.search('"strategy for the climate"', k=5)[1] == []
    # A search for nothing but filler words still searches for them.
    assert len(index.search("for", k=20)[1]) == sum(" for " in t for t in texts)


def test_tantivy_keyword_index_filters_with_page_digests(tmp_path, monkeypatch):
    rng = random.Random(0)
    index = TantivyKeywordIndex((tmp_path / "keyword_index").as_posix())
    index.build_index()
    # Several segments, with PDFs that are in more than one.
    for _ in range(3):
        digests = [f"pdf_{rng.randrange(200)}" for _ in range(300)]
        texts = ["solar " * rng.randint(1, 9) + "power " * (i % 2) for i in range(300)]
        index.add_batch(texts, digests, range(300))
    index.load_index()
    assert not index.fast_long_filters

    filters = [
        {f"pdf_{i}" for i in range(0, 200, step)} | {"missing"} for step in (1, 7, 90)
    ]
    searches = [
        (query, k, names)
        for query in ("solar", "solar power", "wind")
        for k in (1, 20, 1000)
        for names in filters
    ]
    expected = [index.search_filtered(*search) for search in searches]

    index.save_page_digests()
    index.load_index()
    assert index.fast_long_filters
    with monkeypatch.context() as patch:
        # Tantivy only ranks the results here; it doesn't look up the PDFs.
        patch.setattr("govscape.indexing.keyword.tantivy.Query", None)
        for search, (scores, digests, pages) in zip(searches, expected, strict=True):
            found = index.search_filtered(*search)
            # Looking up the PDFs adds 1 to each score.
            assert found[0] == pytest.approx([score - 1 for score in scores], abs=1e-6)
            assert set(found[1]) <= search[2]
            if len(scores) < search[1]:
                assert sorted(zip(*found[1:], strict=True)) == sorted(
                    zip(digests, pages, strict=True)
                )
    # When too few of the top results are from the PDFs, Tantivy looks them up.
    monkeypatch.setattr(TantivyKeywordIndex, "MAX_RANKED", 1)
    for search, results in zip(searches, expected, strict=True):
        assert index.search_filtered(*search)[1:] == results[1:]

    # The files don't match the index once pages are added.
    index.add_batch(["solar"], ["new"], [0])
    assert index.search_filtered("solar", 5, {"new"})[1] == ["new"]
    index.load_index()
    assert not index.fast_long_filters
    assert index.search_filtered("solar", 5, {"new"})[1] == ["new"]
