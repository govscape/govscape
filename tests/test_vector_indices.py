from types import SimpleNamespace

import pytest

import numpy as np

from govscape.indexing import FAISSIndex, IVFPQDiskIndex, LanceDBVectorIndex


@pytest.mark.parametrize(
    ("index_name", "vector_index_class"),
    [
        ("faiss", FAISSIndex),
        ("lancedb", LanceDBVectorIndex),
    ],
    ids=["faiss", "lancedb"],
)
def test_vector_indices_round_trip(index_name, vector_index_class, tmp_path):
    embeddings = np.array(
        [
            [0.1, 0.2, 0.3, 0.4],
            [0.4, 0.3, 0.2, 0.1],
            [0.2, 0.1, 0.4, 0.3],
            [0.9, 0.1, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    pdf_names = [
        "energy_policy.pdf",
        "transportation_update.pdf",
        "water_quality.pdf",
        "grid_resilience.pdf",
    ]
    pdf_pages = [3, 8, 5, 12]
    query_vector = embeddings[0]
    k_neighbors = 2

    index_dir = tmp_path / f"{index_name}_index"
    index = vector_index_class(index_dir.as_posix())

    index.add_batch(embeddings, pdf_names, pdf_pages)
    index.build_index()
    index.save_index()

    assert index.total_entries() == len(pdf_names)

    reloaded_index = vector_index_class(index_dir.as_posix())
    reloaded_index.load_index()

    search_result = reloaded_index.search(query_vector, k_neighbors)

    distances = np.asarray(search_result[0]).reshape(-1)
    assert distances.size == k_neighbors
    assert np.isfinite(distances).all()

    second_component = search_result[1]
    if isinstance(second_component, list):
        indices = [pdf_names.index(name) for name in second_component[:k_neighbors]]
    else:
        indices = [
            int(idx) for idx in np.asarray(second_component).reshape(-1)[:k_neighbors]
        ]

    expected_order = np.argsort(np.linalg.norm(embeddings - query_vector, axis=1))[
        :k_neighbors
    ].tolist()
    assert indices == expected_order

    if len(search_result) > 2:
        pages_component = search_result[2]
        expected_pages = [pdf_pages[idx] for idx in indices[: len(pages_component)]]
        assert list(pages_component)[: len(expected_pages)] == expected_pages

    assert reloaded_index.total_entries() == len(pdf_names)


@pytest.fixture(scope="module")
def disk_index(tmp_path_factory):
    """A saved and loaded disk index of 4 pages for each of 1,500 PDFs, whose every
    cluster is searched, with its vectors and their PDFs."""
    vectors = np.random.default_rng(0).normal(size=(6000, 16)).astype(np.float16)
    digests = [f"PDF{i // 4:05d}" for i in range(len(vectors))]
    index = IVFPQDiskIndex(
        tmp_path_factory.mktemp("disk_index").as_posix(),
        nlist=32,
        m=8,
        train_size=5000,
        nprobe=32,
        use_gpu=False,
    )
    index.build_index()
    index.add_batch(vectors.astype(np.float32), digests, [i % 4 for i in range(6000)])
    index.save_index()
    return index, vectors.astype(np.float32), digests


def _exact_order(vectors, query, rows):
    distances = ((vectors[rows] - query) ** 2).sum(axis=1)
    return [rows[i] for i in np.argsort(distances)]


def test_disk_index_search(disk_index):
    index, vectors, digests = disk_index
    query = vectors[1234]

    distances, found, pages = index.search(query, 5)

    # 1,000 of the 6,000 pages are reranked, which the closest are surely among.
    nearest = _exact_order(vectors, query, list(range(6000)))[:5]
    assert found == [digests[row] for row in nearest]
    assert pages == [str(row % 4) for row in nearest]
    np.testing.assert_allclose(distances, ((vectors[nearest] - query) ** 2).sum(axis=1))


def test_disk_index_search_filtered_reads_only_allowed_pages(disk_index, monkeypatch):
    index, vectors, digests = disk_index
    query = vectors[1234]
    allowed = {f"PDF{i:05d}" for i in range(0, 1500, 30)}
    read = []
    read_vectors = index._read_vectors
    monkeypatch.setattr(
        index, "_read_vectors", lambda rows: read.extend(rows) or read_vectors(rows)
    )

    distances, found, pages = index.search_filtered(query, 10, allowed)

    allowed_rows = [row for row in range(6000) if digests[row] in allowed]
    nearest = _exact_order(vectors, query, allowed_rows)[:10]
    assert found == [digests[row] for row in nearest]
    assert pages == [str(row % 4) for row in nearest]
    np.testing.assert_allclose(distances, ((vectors[nearest] - query) ** 2).sum(axis=1))
    assert set(read) <= set(allowed_rows)


def test_disk_index_search_filtered_with_too_few_pages(disk_index):
    index, _vectors, _digests = disk_index
    query = np.zeros(16)

    _, found, pages = index.search_filtered(query, 10, {"PDF00007", "missing"})
    assert found == ["PDF00007"] * 4
    assert sorted(pages) == ["0", "1", "2", "3"]
    assert index.search_filtered(query, 10, {"missing"})[1] == []


def test_disk_index_get_vectors_for_digests(disk_index):
    index, vectors, _digests = disk_index

    found_vectors, found, pages = index.get_vectors_for_digests(
        ["PDF00009", "missing", "PDF00002"]
    )

    assert found == ["PDF00002"] * 4 + ["PDF00009"] * 4
    assert pages == ["0", "1", "2", "3"] * 2
    np.testing.assert_array_equal(
        found_vectors, vectors[[*range(8, 12), *range(36, 40)]]
    )


def test_disk_index_counts_pages(disk_index):
    index, _vectors, digests = disk_index
    assert index.count_pages(["PDF00009", "missing", "PDF00002"]) == 8
    assert index.count_pages(set(digests)) == len(digests)
    assert index.count_pages([]) == 0


def test_disk_index_search_filtered_limits_candidates(disk_index, monkeypatch):
    index, vectors, _digests = disk_index
    monkeypatch.setattr(type(index), "MAX_CANDIDATES", 1500)
    ks = []
    search = index.index.search
    monkeypatch.setattr(
        index,
        "index",
        SimpleNamespace(search=lambda q, k: ks.append(k) or search(q, k)),
    )

    _, found, _ = index.search_filtered(vectors[28], 10, {"PDF00007"})

    assert ks == [1500]
    assert set(found) == {"PDF00007"}
