import json
import sys
from pathlib import Path

import pytest

import duckdb

from govscape.data_loader import LocalDataLoader
from govscape.indexing import SQLiteMetadataIndex, TantivyKeywordIndex
from scripts.indexing import generate_index_keyword, generate_index_metadata

DIGESTS = [f"DIGEST{i}" for i in range(5)]


@pytest.fixture
def run_builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Runs a builder on tmp_path/remote, with tmp_path/data as its data directory."""

    def run(module, *args: str) -> None:
        script = tmp_path / "scripts" / "indexing" / "script.py"
        monkeypatch.setattr(module, "__file__", str(script))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                *(str(script), "--backend", "local", "--remote_data_dir", "serving"),
                *("--local_base_dir", str(tmp_path / "remote"), *args),
            ],
        )
        module.main()

    return run


def _upload_chunks(tmp_path: Path, name: str, files: dict[str, str]) -> None:
    for path, contents in files.items():
        file = tmp_path / name / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(contents)
    LocalDataLoader(str(tmp_path / "remote")).upload_directory(
        str(tmp_path / name), f"serving/{name}", compress=True, chunk_size=2
    )


@pytest.fixture
def pages(tmp_path: Path) -> list[tuple[str, str]]:
    pages = [(digest, str(page)) for digest in DIGESTS for page in range(2)]
    _upload_chunks(
        tmp_path,
        "txt",
        {f"{d}/{d}_{p}.txt": f"budget report {d} page{p}" for d, p in pages},
    )
    return pages


def _indexed_pages(directory: Path) -> list[tuple[str, str]]:
    index = TantivyKeywordIndex(str(directory))
    index.load_index()
    assert index.fast_long_filters
    _, digests, page_numbers = index.search("budget", 100)
    return sorted(zip(digests, page_numbers, strict=True))


@pytest.mark.parametrize("index_type", ["Tantivy", "SQLite", "Whoosh", "LanceDB"])
def test_keyword_builder(run_builder, tmp_path: Path, pages, index_type: str) -> None:
    run_builder(
        generate_index_keyword,
        *("--keyword_index_type", index_type, "--batch_size", "2"),
    )
    index = generate_index_keyword.INDEX_CLASSES[index_type](
        str(tmp_path / "remote" / "serving" / "index_keyword")
    )
    index.load_index()
    assert index.total_entries() == len(pages)
    _, digests, page_numbers = index.search("DIGEST3", 100)
    assert sorted(zip(digests, map(str, page_numbers), strict=True)) == [
        ("DIGEST3", "0"),
        ("DIGEST3", "1"),
    ]


@pytest.mark.parametrize("committed", [True, False])
@pytest.mark.parametrize("batches_before", [0, 2])
def test_keyword_builder_resumes(
    run_builder,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pages,
    committed: bool,
    batches_before: int,
) -> None:
    add_batch = TantivyKeywordIndex.add_batch
    batch_sizes: list[int] = []

    def interrupted_add_batch(self, texts, digests, page_numbers):
        if len(batch_sizes) == batches_before:
            if committed:
                add_batch(self, texts, digests, page_numbers)
            raise KeyboardInterrupt
        batch_sizes.append(len(texts))
        add_batch(self, texts, digests, page_numbers)

    with monkeypatch.context() as patch:
        patch.setattr(TantivyKeywordIndex, "add_batch", interrupted_add_batch)
        with pytest.raises(KeyboardInterrupt):
            run_builder(generate_index_keyword, "--batch_size", "1")
    remote_index = tmp_path / "remote" / "serving" / "index_keyword"
    assert not remote_index.exists()

    run_builder(generate_index_keyword, "--batch_size", "1")
    assert _indexed_pages(remote_index) == pages


def test_keyword_builder_restart(run_builder, tmp_path: Path, pages) -> None:
    run_builder(generate_index_keyword)
    checkpoint = tmp_path / "data/prod/checkpoints/keyword_Tantivy_checkpoint.json"
    state = json.loads(checkpoint.read_text())
    state["entries"] = state["previous"]["entries"] = 3
    checkpoint.write_text(json.dumps(state))
    with pytest.raises(RuntimeError, match="--restart"):
        run_builder(generate_index_keyword)

    run_builder(generate_index_keyword, "--restart")
    assert _indexed_pages(tmp_path / "remote" / "serving" / "index_keyword") == pages


@pytest.mark.parametrize("index_type", ["SQLite", "DuckDB"])
def test_metadata_builder(run_builder, tmp_path: Path, index_type: str) -> None:
    metadata = {
        digest: {"num_pages": i + 1, "pretty_name": f"name {i}"}
        for i, digest in enumerate(DIGESTS)
    }
    metadata[DIGESTS[0]]["page_images"] = {"pack": "pack_0", "offsets": [0, 5]}
    files = {f"{d}/metadata.json": json.dumps(m) for d, m in metadata.items()}
    _upload_chunks(tmp_path, "metadata", {**files, "BROKEN/metadata.json": "{"})
    # A PDF that was processed again, in another chunk.
    _upload_chunks(tmp_path, "metadata", {})
    LocalDataLoader(str(tmp_path / "remote")).upload_file(
        str(next((tmp_path / "remote/serving/metadata").iterdir())),
        "serving/metadata/chunk_again.tar.gz",
    )
    crawls = [
        ("https://www.epa.gov/a.pdf", "20200101000000", DIGESTS[0]),
        ("https://www.epa.gov/b.pdf", "20210101000000", f"sha1:{DIGESTS[0]}"),
        ("https://nasa.gov/c.pdf", "20200101000000", DIGESTS[1]),
        ("https://nasa.gov/d.pdf", "20200101000000", "NOT_PROCESSED"),
    ]
    cdx = tmp_path / "remote" / "cdx.parquet"
    with duckdb.connect() as con:
        con.execute("CREATE TABLE cdx (url TEXT, crawl_date TEXT, digest TEXT)")
        con.executemany("INSERT INTO cdx VALUES (?, ?, ?)", crawls)
        con.execute(f"COPY cdx TO '{cdx}' (FORMAT parquet)")

    # The second build starts again, rather than adding to the first.
    for _ in range(2):
        run_builder(
            generate_index_metadata,
            *("--cdx_parquet_key", "cdx.parquet", "--index_type", index_type),
            *("--batch_size", "1"),
        )

    remote_index = tmp_path / "remote" / "serving" / "index_metadata"
    assert len(list(remote_index.iterdir())) == 1
    if index_type == "DuckDB":
        return
    index = SQLiteMetadataIndex(str(remote_index))
    rows = index._read_connection().execute(
        "SELECT crawl_url, digest, sub_domain, page_count, pretty_name "
        "FROM metadata ORDER BY crawl_url"
    )
    assert rows.fetchall() == [
        ("https://nasa.gov/c.pdf", DIGESTS[1], "nasa.gov", 2, "name 1"),
        ("https://www.epa.gov/a.pdf", DIGESTS[0], "epa.gov", 1, "name 0"),
        ("https://www.epa.gov/b.pdf", DIGESTS[0], "epa.gov", 1, "name 0"),
    ]
    images = index._read_connection().execute("SELECT digest, pack FROM page_images")
    assert images.fetchall() == [(DIGESTS[0], "pack_0")]


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM metadata WHERE digest IN ('a', 'b')",
        "SELECT DISTINCT digest FROM metadata_sub_domain WHERE sub_domain = 'a.gov'",
        "SELECT COUNT(DISTINCT digest) FROM metadata_crawl_date WHERE crawl_date > '2'",
    ],
)
def test_metadata_lookups_use_indexes(tmp_path: Path, query: str) -> None:
    index = SQLiteMetadataIndex(str(tmp_path))
    index.build_index()
    index.save_index()
    plan = index._read_connection().execute(f"EXPLAIN QUERY PLAN {query}").fetchall()
    steps = [step for *_, step in plan]
    assert any(step.startswith("SEARCH") for step in steps)
    assert not any(step.startswith("SCAN") for step in steps)
