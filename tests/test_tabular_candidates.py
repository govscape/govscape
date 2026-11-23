import gzip
import io
import json
from pathlib import Path
from typing import Self

import pytest

import pyarrow.parquet as pq
import requests

from scripts.data_prep import tabular_candidates as candidates
from scripts.data_prep.tabular_candidates import parse_candidate, run_candidates


def _line(**fields) -> bytes:
    payload = {
        "url": "https://data.example.gov/a.csv",
        "mime": "text/csv",
        "status": "200",
        "digest": "sha1:AAA",
        "length": "100",
        "offset": "5",
        "filename": "crawl-data/x.warc.gz",
    }
    payload.update(fields)
    payload = {key: value for key, value in payload.items() if value is not None}
    return f"gov,example,data)/a.csv 20241129083225 {json.dumps(payload)}\n".encode()


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, True),
        ({"url": "https://x.gov/api?format=csv", "mime": "text/plain"}, False),
        (
            {
                "url": "https://x.gov/api?f=csv",
                "mime": "text/plain",
                "mime-detected": "text/csv",
            },
            True,
        ),
        ({"url": "https://x.gov/data.CSV", "mime": "application/octet-stream"}, True),
        ({"status": "404", "mime": "text/html"}, False),
        ({"status": "301"}, False),
        ({"status": "-", "mime": "warc/revisit"}, True),
        ({"url": "https://x.gov/page.html", "mime": "text/html"}, False),
        ({"url": "https://x.gov/api?id=1", "mime": "text/tab-separated-values"}, True),
        ({"url": "https://x.gov/genes.tsv", "mime": "text/plain"}, True),
        ({"url": "https://x.gov/index.TAB", "mime": "application/octet-stream"}, True),
        ({"url": "https://x.gov/table.html", "mime": "text/html"}, False),
    ],
)
def test_parse_candidate_signals(fields: dict, expected: bool) -> None:
    assert (parse_candidate(_line(**fields)) is not None) is expected


def test_parse_candidate_fields() -> None:
    row = parse_candidate(_line(), shard="s0")
    assert row is not None
    assert row["timestamp"] == "20241129083225"
    assert row["hostname"] == "data.example.gov"
    assert row["offset"] == 5 and row["length"] == 100
    assert row["extension"] == "csv"
    assert row["is_revisit"] is False


def _write_shard(path: Path, lines: list[bytes]) -> None:
    with gzip.open(path, "wb") as handle:
        handle.writelines(lines)


def _shards(shard_dir: Path) -> list[str]:
    return sorted(str(path) for path in shard_dir.glob("*.cdxj.gz"))


class _FakeResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.raw = io.BytesIO(content)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None


def _listing(keys: list[str], token: str | None) -> bytes:
    contents = "".join(f"<Contents><Key>{key}</Key></Contents>" for key in keys)
    more = f"<NextContinuationToken>{token}</NextContinuationToken>" if token else ""
    return (
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"{contents}{more}</ListBucketResult>"
    ).encode()


def test_list_index_shards_follows_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = "eot-index/collections/EOT-2024/indexes/"
    pages = {
        None: _listing([f"{prefix}cluster.summary", f"{prefix}b.cdxj.gz"], "next"),
        "next": _listing([f"{prefix}a.cdxj.gz"], None),
    }
    seen = []

    def fake_get(url: str, params: dict, timeout: int) -> _FakeResponse:
        seen.append(params.get("continuation-token"))
        return _FakeResponse(pages[params.get("continuation-token")])

    monkeypatch.setattr(candidates.requests, "get", fake_get)
    shards = candidates.list_index_shards(f"https://bucket.example/{prefix}")
    assert shards == [
        f"https://bucket.example/{prefix}a.cdxj.gz",
        f"https://bucket.example/{prefix}b.cdxj.gz",
    ]
    assert seen == [None, "next"]


def test_scan_shard_streams_and_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = gzip.compress(
        _line() + _line(url="https://x.gov/page.html", mime="text/html")
    )
    calls = []

    def fake_get(*_: object, **__: object) -> _FakeResponse:
        calls.append(1)
        if len(calls) == 1:
            raise requests.exceptions.ChunkedEncodingError("connection reset")
        return _FakeResponse(body)

    monkeypatch.setattr(candidates.requests, "get", fake_get)
    monkeypatch.setattr(candidates.time, "sleep", lambda _seconds: None)
    url = "https://bucket.example/indexes/eot24-cdx-00007.cdxj.gz"
    assert candidates._scan_shard((url, str(tmp_path))) == (
        "eot24-cdx-00007.cdxj.gz",
        2,
        1,
    )
    assert len(calls) == 2
    rows = pq.read_table(tmp_path / "eot24-cdx-00007.parquet").to_pylist()
    assert rows[0]["shard"] == "eot24-cdx-00007.cdxj.gz"


@pytest.mark.parametrize(
    ("url", "extension"),
    [
        ("https://x.gov/a/data.CSV?x=1", "csv"),
        ("https://x.gov/a/data.csv.gz", "csv.gz"),
        ("https://x.gov/a/", "unknown"),
        ("https://x.gov/a/README", "unknown"),
        (None, "unknown"),
    ],
)
def test_extract_url_extension(url: str | None, extension: str) -> None:
    assert candidates.extract_url_extension(url) == extension


def test_run_candidates_keeps_revisits_and_resumes(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    _write_shard(
        shard_dir / "eot24-cdx-00000.cdxj.gz",
        [
            _line(digest="sha1:AAA"),
            _line(digest="sha1:AAA", url="https://data.example.gov/b.csv"),
            _line(digest="sha1:AAA", mime="warc/revisit", status="-"),
            _line(digest="sha1:BBB", url="https://other.gov/c.csv"),
            _line(digest="sha1:CCC", status="404"),
            b"not json csv\n",
        ],
    )
    output_dir = tmp_path / "out"
    run_candidates(_shards(shard_dir), output_dir, num_workers=1)
    meta_path = output_dir / "candidates" / "eot24-cdx-00000.json"
    assert json.loads(meta_path.read_text()) == {"scanned_records": 6, "candidates": 4}
    rows = pq.read_table(output_dir / "candidates" / "eot24-cdx-00000.parquet")
    assert rows.column("is_revisit").to_pylist() == [False, False, True, False]

    stamp = meta_path.stat().st_mtime_ns
    run_candidates(_shards(shard_dir), output_dir, num_workers=1)
    assert meta_path.stat().st_mtime_ns == stamp


def test_parse_candidate_survives_urls_urlsplit_rejects() -> None:
    row = parse_candidate(_line(url="http://[foo/data.csv"))
    assert row is not None
    assert (row["hostname"], row["extension"]) == ("", "unknown")
