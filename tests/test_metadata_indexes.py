from concurrent.futures import ThreadPoolExecutor

import pytest

from govscape.indexing import (
    DuckDBMetadataIndex,
    SQLiteMetadataIndex,
)
from govscape.query import EqualityPredicate, RangePredicate

_RECORDS = [
    {
        "crawl_url": "https://epa.gov/reports/air_quality.pdf",
        "crawl_date": "20220315",
        "digest": "air_quality.pdf",
        "pretty_name": "Air Quality Report",
        "sub_domain": "epa.gov",
        "page_count": 42,
    },
    {
        "crawl_url": "https://energy.gov/reports/solar_grid.pdf",
        "crawl_date": "20230601",
        "digest": "solar_grid.pdf",
        "pretty_name": "Solar Grid Analysis",
        "sub_domain": "energy.gov",
        "page_count": 18,
    },
    {
        "crawl_url": "https://epa.gov/reports/water_quality.pdf",
        "crawl_date": "20240101",
        "digest": "water_quality.pdf",
        "pretty_name": "Water Quality Study",
        "sub_domain": "epa.gov",
        "page_count": 55,
    },
    {
        "crawl_url": "https://nasa.gov/reports/climate_data.pdf",
        "crawl_date": "20210820",
        "digest": "climate_data.pdf",
        "pretty_name": "Climate Data Summary",
        "sub_domain": "nasa.gov",
        "page_count": 77,
    },
    # Same digest crawled twice from the same domain on different dates.
    {
        "crawl_url": "https://epa.gov/reports/air_quality.pdf",
        "crawl_date": "20230101",
        "digest": "air_quality.pdf",
        "pretty_name": "Air Quality Report",
        "sub_domain": "epa.gov",
        "page_count": 44,
    },
]


@pytest.fixture(
    params=[SQLiteMetadataIndex, DuckDBMetadataIndex],
    ids=["sqlite", "duckdb"],
)
def index(request, tmp_path):
    index_cls = request.param
    idx = index_cls((tmp_path / "metadata_index").as_posix())
    idx.build_index()
    idx.add_batch(_RECORDS)
    idx.save_index()

    reloaded = index_cls((tmp_path / "metadata_index").as_posix())
    reloaded.load_index()
    return reloaded


def test_search_without_predicates(index):
    assert index.total_entries() == len(_RECORDS)
    result = index.search(["air_quality.pdf", "solar_grid.pdf", "does_not_exist.pdf"])
    assert set(result.keys()) == {"air_quality.pdf", "solar_grid.pdf"}
    # air_quality.pdf was crawled twice
    assert len(result["air_quality.pdf"]) == 2
    assert len(result["solar_grid.pdf"]) == 1
    record = result["solar_grid.pdf"][0]
    assert record["digest"] == "solar_grid.pdf"
    assert record["pretty_name"] == "Solar Grid Analysis"
    assert record["sub_domain"] == "energy.gov"
    assert record["page_count"] == 18


def test_domain_predicate(index):
    all_names = [r["digest"] for r in _RECORDS]
    result = index.search(all_names, [EqualityPredicate("sub_domain", "epa.gov")])
    for entries in result.values():
        for entry in entries:
            assert entry["sub_domain"] == "epa.gov"
    assert "solar_grid.pdf" not in result
    assert "climate_data.pdf" not in result


def test_date_predicate_crawled_after(index):
    all_names = [r["digest"] for r in _RECORDS]
    result = index.search(all_names, [RangePredicate("crawl_date", min_val="20230101")])
    for entries in result.values():
        for entry in entries:
            assert entry["crawl_date"] >= "20230101"
    assert "climate_data.pdf" not in result


def test_date_predicate_crawled_before(index):
    all_names = [r["digest"] for r in _RECORDS]
    result = index.search(all_names, [RangePredicate("crawl_date", max_val="20221231")])
    for entries in result.values():
        for entry in entries:
            assert entry["crawl_date"] <= "20221231"


def test_all_predicates_combined(index):
    all_names = [r["digest"] for r in _RECORDS]
    result = index.search(
        all_names,
        [
            EqualityPredicate("sub_domain", "epa.gov"),
            RangePredicate("crawl_date", min_val="20220101", max_val="20231231"),
        ],
    )
    for entries in result.values():
        for entry in entries:
            assert entry["sub_domain"] == "epa.gov"
            assert "20220101" <= entry["crawl_date"] <= "20231231"


def test_predicate_no_matches_returns_empty(index):
    result = index.search(
        ["air_quality.pdf"], [EqualityPredicate("sub_domain", "nasa.gov")]
    )
    assert result == {}


@pytest.mark.parametrize(
    ("predicate", "matching_crawls"),
    [
        (EqualityPredicate("sub_domain", "epa.gov"), 3),
        (EqualityPredicate("sub_domain", "nps.gov"), 0),
        (EqualityPredicate("crawl_date", "2022-03-15"), 1),
        (RangePredicate("crawl_date", min_val="2022-03-15"), 4),
        (RangePredicate("crawl_date", max_val="2022-03-15"), 2),
        (RangePredicate("crawl_date", min_val="20220101", max_val="20230101"), 2),
        (RangePredicate("crawl_date"), 5),
    ],
)
def test_selectivity_is_share_of_crawls(index, predicate, matching_crawls):
    selectivity = index.estimate_selectivity([predicate])
    assert selectivity == pytest.approx(matching_crawls / len(_RECORDS))


def _dates(start, end):
    # As the API makes them: one predicate for each end.
    return [
        RangePredicate("crawl_date", min_val=start),
        RangePredicate("crawl_date", max_val=end),
    ]


@pytest.mark.parametrize(
    ("predicates", "selectivity", "digests"),
    [
        (_dates("20220101", "20230101"), 2 / 5, {"air_quality.pdf"}),
        # air_quality.pdf was crawled before and after these dates, not between them.
        (_dates("20220401", "20221231"), 0, set()),
        (_dates("20230101", "20220101"), 0, set()),
        (
            [EqualityPredicate("sub_domain", "epa.gov"), *_dates("20230102", "2024")],
            3 / 5 * 1 / 5,
            set(),
        ),
        (
            [
                *_dates("20230102", "20240101"),
                EqualityPredicate("sub_domain", "epa.gov"),
            ],
            3 / 5 * 2 / 5,
            {"water_quality.pdf"},
        ),
    ],
)
def test_predicates_are_combined(index, predicates, selectivity, digests):
    assert index.estimate_selectivity(predicates) == pytest.approx(selectivity)
    assert index.get_candidate_digests(predicates) == digests


def test_predicates_match_the_same_crawl(index):
    # Crawls without a digest or website keep the tables' rows in step.
    index.add_batch(
        [
            {"crawl_date": "20250101", "sub_domain": "epa.gov"},
            {"crawl_date": "20250101", "digest": "no_site.pdf", "sub_domain": None},
            {"crawl_date": "20250101", "digest": "new.pdf", "sub_domain": "nps.gov"},
            {"crawl_date": "20210101", "digest": "new.pdf", "sub_domain": "epa.gov"},
        ]
    )
    nps, epa = (
        EqualityPredicate("sub_domain", site) for site in ("nps.gov", "epa.gov")
    )
    since_2025 = _dates("20250101", "20251231")
    assert index.get_candidate_digests([nps, *since_2025]) == {"new.pdf"}
    assert index.get_candidate_digests([*since_2025, nps]) == {"new.pdf"}
    # new.pdf was on epa.gov, but not then.
    assert "new.pdf" not in index.get_candidate_digests([epa, *since_2025])


def test_selectivity_includes_added_crawls(index):
    after_2023 = [RangePredicate("crawl_date", min_val="20230101")]
    assert index.estimate_selectivity(after_2023) == pytest.approx(3 / 5)
    index.add_batch([{**_RECORDS[0], "crawl_date": "20250101"}])
    assert index.estimate_selectivity(after_2023) == pytest.approx(4 / 6)


def test_concurrent_queries(index):
    # Hybrid search queries the metadata index from several threads at once.
    predicates = [EqualityPredicate("sub_domain", "epa.gov")]

    def query(_):
        return (
            index.estimate_selectivity(predicates),
            index.get_candidate_digests(predicates),
            sorted(index.search(["air_quality.pdf", "solar_grid.pdf"], predicates)),
        )

    expected = query(None)
    with ThreadPoolExecutor(max_workers=16) as executor:
        results = list(executor.map(query, range(400)))

    assert expected[0] == pytest.approx(0.6)
    assert all(result == expected for result in results)


@pytest.mark.parametrize(
    "index_cls", [SQLiteMetadataIndex, DuckDBMetadataIndex], ids=["sqlite", "duckdb"]
)
def test_page_images_round_trip(index_cls, tmp_path):
    directory = (tmp_path / "metadata_index").as_posix()
    idx = index_cls(directory)
    idx.build_index()
    idx.add_batch(_RECORDS)
    idx.add_page_images(
        {
            "air_quality.pdf": {"pack": "pack_a.jpegs", "offsets": [0, 10, 25]},
            "solar_grid.pdf": {"pack": "pack_a.jpegs", "offsets": [25, 40]},
        }
    )
    # A re-run batch replaces a PDF's entry rather than adding another.
    idx.add_page_images({"solar_grid.pdf": {"pack": "pack_b.jpegs", "offsets": [0, 9]}})
    idx.save_index()

    reloaded = index_cls(directory)
    reloaded.load_index()
    assert reloaded.page_images(["air_quality.pdf", "solar_grid.pdf", "nope.pdf"]) == {
        "air_quality.pdf": {"pack": "pack_a.jpegs", "offsets": [0, 10, 25]},
        "solar_grid.pdf": {"pack": "pack_b.jpegs", "offsets": [0, 9]},
    }
    assert reloaded.page_images([]) == {}
