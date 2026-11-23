import base64
import contextlib
import gzip
import hashlib
import io
import json
import os
import uuid
from pathlib import Path
from typing import Self

import pytest

import boto3
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import urllib3
from warcio.exceptions import ArchiveLoadFailed
from warcio.statusandheaders import StatusAndHeaders, StatusAndHeadersParserException
from warcio.warcwriter import WARCWriter

from govscape.data_loader import LocalDataLoader
from scripts.data_prep import export_tabular_archive as export
from scripts.data_prep import source_coop
from scripts.data_prep.export_tabular_archive import (
    classify_prefix,
    prefer_wider_delimiter,
    run_in_parts,
)
from scripts.data_prep.source_coop import build_destination, object_sizes
from scripts.data_prep.tabular_candidates import CANDIDATE_SCHEMA

BODY = b"a,b\n1,2\n3,4\n"
# Same length as BODY, but not valid UTF-8, so DuckDB's default reader rejects it.
UNPARSABLE = b"a,b\n\xff,2\n3,4\n"


def _sha1(data: bytes) -> str:
    return base64.b32encode(hashlib.sha1(data).digest()).decode()


def _warc_bytes(
    payload: bytes, headers: list[tuple[str, str]], truncated: str | None = None
) -> bytes:
    buffer = io.BytesIO()
    writer = WARCWriter(buffer, gzip=True)
    writer.write_record(
        writer.create_warc_record(
            "https://x.gov/a.csv",
            "response",
            payload=io.BytesIO(payload),
            http_headers=StatusAndHeaders("200 OK", headers, protocol="HTTP/1.1"),
            warc_headers_dict={"WARC-Truncated": truncated} if truncated else None,
        )
    )
    return buffer.getvalue()


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.raw = io.BytesIO(body)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None


class _FakeSession:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def get(self, *_: object, **__: object) -> _FakeResponse:
        return _FakeResponse(self.body)


def _extract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    warc: bytes,
    digest: str,
    **task: object,
) -> dict:
    for folder in export.FOLDERS.values():
        (tmp_path / folder).mkdir(exist_ok=True)
    monkeypatch.setattr(export, "_session", _FakeSession(warc))
    return export.extract_one(
        {
            "digest": digest,
            "filename": "crawl-data/x.warc.gz",
            "offset": 0,
            "record_length": len(warc),
            "archive_dir": str(tmp_path),
            "url_shared": False,
        }
        | task
    )


def test_extract_plain_payload_matches_index(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    name = _sha1(BODY)
    result = _extract(monkeypatch, tmp_path, _warc_bytes(BODY, []), f"sha1:{name}")
    assert result["status"] == "ok"
    assert result["path"] == f"csvs/{name}.csv"
    assert result["export_digest"] == name
    assert result["raw_matches_index"] and result["stored_matches_index"]
    assert (tmp_path / result["path"]).read_bytes() == BODY
    assert result["stored_bytes"] == result["raw_bytes"] == len(BODY)
    assert not list((tmp_path / "csvs").glob(".*.part"))


def test_extract_decodes_gzip_and_keeps_index_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    encoded = gzip.compress(BODY)
    name = _sha1(encoded)
    result = _extract(
        monkeypatch,
        tmp_path,
        _warc_bytes(encoded, [("Content-Encoding", "gzip")]),
        f"sha1:{name}",
    )
    assert result["path"] == f"csvs/{name}.csv"
    assert (tmp_path / result["path"]).read_bytes() == BODY
    assert result["raw_matches_index"] is True
    assert result["stored_matches_index"] is False
    assert result["stored_sha1"] == _sha1(BODY)
    assert result["content_encoding"] == "gzip"


def test_extract_chunked_hashes_whole_raw_payload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chunked = b"%x\r\n%s\r\n0\r\n\r\n" % (len(BODY), BODY)
    name = _sha1(chunked)
    result = _extract(
        monkeypatch,
        tmp_path,
        _warc_bytes(chunked, [("Transfer-Encoding", "chunked")]),
        f"sha1:{name}",
    )
    assert (tmp_path / result["path"]).read_bytes() == BODY
    assert result["raw_bytes"] == len(chunked)
    assert result["raw_matches_index"] is True
    assert result["stored_matches_index"] is False


def test_extract_sha256_record_keeps_its_index_digest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = BODY.replace(b",", b"\t")
    digest = "sha256:" + hashlib.sha256(body).hexdigest()
    result = _extract(monkeypatch, tmp_path, _warc_bytes(body, []), digest)
    assert result["export_digest"] == digest
    assert result["path"] == f"tsvs/{digest}.tsv"
    assert (tmp_path / result["path"]).read_bytes() == body
    assert result["raw_matches_index"] is True


def test_extract_records_declared_content_length(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    warc = _warc_bytes(BODY, [("Content-Length", str(len(BODY) + 40))])
    result = _extract(monkeypatch, tmp_path, warc, f"sha1:{_sha1(BODY)}")
    assert result["http_content_length"] == len(BODY) + 40
    assert result["stored_bytes"] == len(BODY)


def test_selection_keeps_one_capture_on_timestamp_tie(tmp_path: Path) -> None:
    candidates = tmp_path / "c.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                _candidate(DIGEST_A, "20241101000200", filename="b.warc.gz", offset=2),
                _candidate(DIGEST_A, "20241101000200", filename="a.warc.gz", offset=9),
            ],
            schema=CANDIDATE_SCHEMA,
        ),
        candidates,
    )
    row = export.build_selection(str(candidates)).to_arrow_table().to_pylist()[0]
    assert (row["filename"], row["offset"]) == ("a.warc.gz", 9)


TAB_WITH_DATES = b"".join(
    b"December %d, 2006 8:04 AM\t%d\t4\t22\tno\n" % (day, day) for day in range(1, 8)
)


def test_extract_files_tab_data_whose_dates_contain_commas_as_tsv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    name = _sha1(TAB_WITH_DATES)
    result = _extract(
        monkeypatch, tmp_path, _warc_bytes(TAB_WITH_DATES, []), f"sha1:{name}"
    )
    assert result["path"] == f"tsvs/{name}.tsv"
    assert result["format"] == "tsv"
    assert result["delimiter"] == "\t"
    assert result["sample_columns"] == 5
    assert (tmp_path / result["path"]).read_bytes() == TAB_WITH_DATES
    assert not list((tmp_path / "csvs").iterdir())


def test_extract_keeps_file_with_title_line_and_parses_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = b"Title only\n" + b"".join(
        b"December %d, 2006 8:04 AM\t%d\t4\t22\tno\n" % (day, day)
        for day in range(1, 21)
    )
    result = _extract(
        monkeypatch, tmp_path, _warc_bytes(body, []), f"sha1:{_sha1(body)}"
    )
    assert result["status"] == "ok"
    assert result["path"].startswith("tsvs/")
    assert result["parsable"] is True
    assert (result["parsed_rows"], result["parsed_columns"]) == (20, 5)


def test_extract_rejects_bibtex(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = b"@article{x1,\n  author = {A, B},\n  title = {C, D},\n}\n"
    result = _extract(
        monkeypatch, tmp_path, _warc_bytes(body, []), f"sha1:{_sha1(body)}"
    )
    assert result["status"] == "rejected"
    assert result["error"] == "bibtex"
    assert not list((tmp_path / "csvs").iterdir())


@pytest.mark.parametrize(
    ("line", "sniffed", "expected"),
    [
        ("December 5, 2006\t1\t2\t3\tno\n", ",", "\t"),
        ("E0000154|Act|noun|pphr(of,np)|\n", ",", "|"),
        ("a,b;c,d\n", ",", ","),
        ("Palo Alto, IA\n", ",", ","),
    ],
)
def test_prefer_wider_delimiter(line: str, sniffed: str, expected: str) -> None:
    assert prefer_wider_delimiter(line * 5, sniffed) == expected


@pytest.mark.parametrize(
    ("url", "hostname", "kept"),
    [
        (
            "https://stereo.gsfc.nasa.gov/x/caption/a.txt",
            "stereo.gsfc.nasa.gov",
            True,
        ),
        ("https://www.wpc.ncep.noaa.gov/qpf/eroclimo/a.csv", "wpc", True),
        (
            "https://www.nist.gov/export/bibtex/ref/1",
            "nist",
            False,
        ),
        ("https://x.gov/a/site.css?v=2", "x.gov", False),
        ("https://x.gov/data.js", "x.gov", False),
        ("https://dlmf.nist.gov/1.2.E3.tex", "dlmf", False),
        ("https://x.gov/paper.bib", "x.gov", False),
        ("https://x.gov/caption/table.csv", "x.gov", True),
        ("https://x.gov/data.m.csv", "x.gov", True),
        ("https://x.gov/file.02m", "x.gov", True),
    ],
)
def test_selection_excludes_source_code_and_bibtex(
    tmp_path: Path, url: str, hostname: str, kept: bool
) -> None:
    candidates = tmp_path / "c.parquet"
    row = _candidate(DIGEST_A, "20241101000200", url=url, hostname=hostname)
    pq.write_table(pa.Table.from_pylist([row], schema=CANDIDATE_SCHEMA), candidates)
    selection = export.build_selection(str(candidates))
    assert (len(selection) == 1) is kept


def test_extract_records_bad_warc_as_unreadable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = _extract(monkeypatch, tmp_path, b"not a warc", f"sha1:{_sha1(BODY)}")
    assert result["status"] == "unreadable"
    assert result["error"]
    assert not list((tmp_path / "csvs").iterdir())


DIGEST_A = "sha1:" + "A" * 32
DIGEST_B = "sha1:" + "B" * 32
DIGEST_HTML = "sha1:" + "C" * 32
DIGEST_SHA256 = "sha256:" + "d" * 64
DIGEST_SUPERSEDED = "sha1:" + "E" * 32
DIGEST_ONLY_PARTIAL = "sha1:" + "F" * 32


def _candidate(digest: str, timestamp: str, **fields: object) -> dict:
    row: dict = dict.fromkeys(CANDIDATE_SCHEMA.names)
    row.update(
        shard="s",
        url=f"https://x.gov/{digest[-3:]}.csv",
        timestamp=timestamp,
        status="200",
        digest=digest,
        filename="w1.warc.gz",
        offset=int(timestamp[-4:]),
        length=10,
        hostname="x.gov",
        is_revisit=False,
    )
    row.update(fields)
    return row


@pytest.fixture
def candidates(tmp_path: Path) -> str:
    path = tmp_path / "candidates.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                _candidate(
                    DIGEST_A,
                    "20241101000200",
                    filename="crawl-data/EOT24-20241221063602-x.warc.gz",
                ),
                _candidate(DIGEST_A, "20241001000100", url="https://x.gov/first.csv"),
                _candidate(DIGEST_A, "20241201000300", is_revisit=True, status="-"),
                _candidate(DIGEST_B, "20241101000400"),
                _candidate(DIGEST_B, "20241201000450", is_revisit=True),
                _candidate(DIGEST_HTML, "20241101000500"),
                _candidate(DIGEST_SHA256, "20241101000600"),
                _candidate("sha1:short", "20241101000700"),
                _candidate(
                    DIGEST_SUPERSEDED, "20240901000800", url="https://x.gov/first.csv"
                ),
                _candidate(DIGEST_ONLY_PARTIAL, "20241101000900"),
            ],
            schema=CANDIDATE_SCHEMA,
        ),
        path,
    )
    return str(path)


NAME_A, NAME_B = "A" * 32, "B" * 32


def _status(digest: str, status: str, **fields: object) -> dict:
    return (
        dict.fromkeys(export.EXTRACT_SCHEMA.names)
        | fields
        | {
            "digest": digest,
            "status": status,
        }
    )


def _export(tmp_path: Path, candidates: str) -> Path:
    """An output directory after select, a stand-in extract part, and cdx."""
    output = tmp_path / "out"
    export.run_select(output, candidates, None)
    (output / "extract").mkdir()
    for folder in export.FOLDERS.values():
        (output / "archive" / folder).mkdir(parents=True)

    name_a, name_b = NAME_A, NAME_B
    (output / "archive" / "csvs" / f"{name_a}.csv").write_bytes(BODY)
    # B does not load in DuckDB (invalid UTF-8), so it goes to unparsable_cdx.
    (output / "archive" / "tsvs" / f"{name_b}.tsv").write_bytes(UNPARSABLE)
    (output / "archive" / "csvs" / f"{DIGEST_SHA256}.csv").write_bytes(BODY)

    def stored(digest: str, name: str, file_format: str, parsable: bool = True) -> dict:
        row: dict = dict.fromkeys(export.EXTRACT_SCHEMA.names)
        row.update(
            digest=digest,
            export_digest=name,
            status="ok",
            path=f"{export.FOLDERS[file_format]}/{name}.{file_format}",
            stored_bytes=len(BODY),
            raw_bytes=len(BODY),
            stored_sha1=_sha1(BODY),
            raw_matches_index=True,
            stored_matches_index=True,
            format=file_format,
            encoding="utf-8",
            delimiter="\t" if file_format == "tsv" else ",",
            sample_columns=2,
            parsable=parsable,
            parsed_rows=2 if parsable else None,
            parsed_columns=2 if parsable else None,
        )
        return row

    pq.write_table(
        pa.Table.from_pylist(
            [
                stored(DIGEST_A, name_a, "csv"),
                stored(DIGEST_B, name_b, "tsv", parsable=False),
                stored(DIGEST_SHA256, DIGEST_SHA256, "csv"),
                _status(DIGEST_HTML, "rejected", error="html"),
                # Truncated, and A is a complete copy of the same URL.
                _status(DIGEST_SUPERSEDED, "deferred", truncated="time"),
                _status(DIGEST_ONLY_PARTIAL, "unreadable"),
            ],
            schema=export.EXTRACT_SCHEMA,
        ),
        output / "extract" / "part-00000.parquet",
    )
    assert len(export.settle_partials(output, candidates)) == 0
    export.run_cdx(output, candidates)
    return output


def test_cdx_and_validate_end_to_end(tmp_path: Path, candidates: str) -> None:
    output = _export(tmp_path, candidates)
    name_a, name_b = NAME_A, NAME_B

    pdf_columns = ["url", "filename", "crawl_date", "digest", "offset", "length"]
    cdx = pq.read_table(output / "archive" / "cdx" / "complete_cdx.parquet")
    assert cdx.column_names == [*pdf_columns, "rows", "columns"]
    assert cdx.schema.field("offset").type == pa.int64()
    # Index order, status 200 captures only, with the date taken from the filename.
    assert cdx.column("offset").to_pylist() == [200, 100, 600]
    assert cdx.column("crawl_date").to_pylist()[:2] == ["20241221", ""]
    assert cdx.column("digest").to_pylist().count(name_a) == 2
    assert DIGEST_SHA256 in cdx.column("digest").to_pylist()
    assert set(cdx.column("rows").to_pylist()) == {2}

    unparsable = pq.read_table(output / "archive" / "cdx" / "unparsable_cdx.parquet")
    assert unparsable.column_names == pdf_columns
    assert unparsable.column("offset").to_pylist() == [400, 450]
    assert set(unparsable.column("digest").to_pylist()) == {name_b}

    assert not (output / "archive" / "cdx" / "file_stats.parquet").exists()
    stats = pq.read_table(output / "file_stats.parquet").to_pylist()
    assert {row["digest"] for row in stats} == {name_a, name_b, DIGEST_SHA256}
    assert next(r for r in stats if r["digest"] == name_a)["capture_count"] == 2

    assert export.run_validate(output) is True
    stray = output / "archive" / "csvs" / "stray.csv"
    stray.write_bytes(BODY)
    assert export.run_validate(output) is False
    stray.unlink()

    part = output / "extract" / "part-00000.parquet"
    rows = pq.read_table(part).to_pylist()
    pq.write_table(
        pa.Table.from_pylist(
            [row for row in rows if row["digest"] != DIGEST_B],
            schema=export.EXTRACT_SCHEMA,
        ),
        part,
    )
    assert export.run_validate(output) is False
    report = json.loads((output / "validation.json").read_text())
    assert report["checks"]["selected_without_extract_row"] == 1


def test_extract_chunked_sha256_record_keeps_index_digest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chunked = b"%x\r\n%s\r\n0\r\n\r\n" % (len(BODY), BODY)
    digest = "sha256:" + hashlib.sha256(BODY).hexdigest()
    warc = _warc_bytes(chunked, [("Transfer-Encoding", "chunked")])
    result = _extract(monkeypatch, tmp_path, warc, digest)
    assert result["export_digest"] == digest
    assert result["stored_sha1"] == _sha1(BODY)


def test_parts_refuse_a_different_task_list(tmp_path: Path) -> None:
    trial = duckdb.sql("SELECT i::VARCHAR AS digest FROM range(3) t(i)")
    full = duckdb.sql("SELECT i::VARCHAR AS digest FROM range(5) t(i)")
    export.require_same_tasks(trial, tmp_path)
    export.require_same_tasks(trial, tmp_path)
    with pytest.raises(RuntimeError, match="different task list"):
        export.require_same_tasks(full, tmp_path)


def test_retries_a_connection_dropped_mid_read() -> None:
    calls = []

    def flaky(result: dict) -> dict:
        calls.append(1)
        if len(calls) == 1:
            raise urllib3.exceptions.ProtocolError("connection reset")
        return result | {"status": "ok"}

    assert export.call_with_retry(flaky, {}) == {"status": "ok"}
    assert len(calls) == 2


def test_run_in_parts_writes_and_resumes(tmp_path: Path) -> None:
    relation = duckdb.sql(
        "SELECT 'ok' AS status, i::VARCHAR AS digest FROM range(5) t(i) ORDER BY i"
    )
    schema = pa.schema([("status", pa.string()), ("digest", pa.string())])
    run_in_parts(relation, tmp_path, dict, schema, "status", 2, 2)
    parts = sorted(tmp_path.glob("part-*.parquet"))
    assert len(parts) == 3
    stamp = parts[0].stat().st_mtime_ns
    run_in_parts(relation, tmp_path, dict, schema, "status", 2, 2)
    assert parts[0].stat().st_mtime_ns == stamp


EXPORTED_PATHS = {
    f"csvs/{NAME_A}.csv",
    f"tsvs/{NAME_B}.tsv",
    f"csvs/{DIGEST_SHA256}.csv",
}


def _files(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    }


def test_upload_publishes_files_and_clears_local_copies(
    tmp_path: Path, candidates: str
) -> None:
    output = _export(tmp_path, candidates)
    destination = build_destination("local", local_base_dir=str(tmp_path / "dest"))
    uploader = export.Uploader(output, destination, "upload-test", workers=2)
    uploader.submit(output / "extract" / "part-00000.parquet")
    uploader.finish()

    assert _files(tmp_path / "dest") == {f"upload-test/{p}" for p in EXPORTED_PATHS}
    assert _files(output / "archive" / "csvs") == set()
    manifest = pq.read_table(
        output / "upload" / "extract" / "part-00000.parquet"
    ).to_pylist()
    assert {row["path"] for row in manifest} == EXPORTED_PATHS
    assert all(row["error"] is None for row in manifest)

    # The local archive is empty now, so only the destination can pass validation.
    assert export.run_validate(output) is False
    assert export.run_validate(output, destination, "upload-test") is True
    uploader.upload_cdx(output)
    for name in export.CDX_FILES:
        assert (tmp_path / "dest" / "upload-test" / "cdx" / name).exists()


class _FlakyDestination(LocalDataLoader):
    def __init__(self, base_dir: str) -> None:
        super().__init__(base_dir)
        self.failing = True
        self.uploaded: list[str] = []

    def upload_file(self, local_path: str, remote_path: str) -> None:
        if self.failing and NAME_B in remote_path:
            raise OSError("proxy unavailable")
        self.uploaded.append(remote_path)
        super().upload_file(local_path, remote_path)


def test_failed_upload_stops_and_resumes_only_missing_files(
    tmp_path: Path, candidates: str
) -> None:
    output = _export(tmp_path, candidates)
    destination = _FlakyDestination(str(tmp_path / "dest"))
    with pytest.raises(export.UploadError, match="1 of 3 uploads"):
        export.Uploader(output, destination, workers=2).finish()
    assert (output / "archive" / "tsvs" / f"{NAME_B}.tsv").exists()
    assert not (output / "archive" / "csvs" / f"{NAME_A}.csv").exists()

    destination.failing = False
    destination.uploaded.clear()
    export.Uploader(output, destination, workers=2).finish()
    assert destination.uploaded == [f"tsvs/{NAME_B}.tsv"]
    assert _files(tmp_path / "dest") == EXPORTED_PATHS


def test_cdx_is_not_uploaded_before_validation_passes(
    tmp_path: Path, candidates: str
) -> None:
    output = _export(tmp_path, candidates)
    uploader = export.Uploader(
        output, build_destination("local", local_base_dir=str(tmp_path / "dest"))
    )
    with pytest.raises(export.UploadError, match="validation"):
        uploader.upload_cdx(output)
    (output / "validation.json").write_text('{"passed": false}')
    with pytest.raises(export.UploadError, match="validation"):
        uploader.upload_cdx(output)


def test_s3_destination_round_trip(
    tmp_path: Path,
    candidates: str,
    moto_server: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The direct route, run as if from an EC2 instance in the bucket's region.
    metadata = {"placement/region": "us-west-2", "public-ipv4": "1.2.3.4"}
    monkeypatch.setattr(source_coop, "_instance_metadata", metadata.get)
    bucket = "us-west-2.opendata.source.coop"
    product = f"tabular-{uuid.uuid4().hex[:8]}"
    client = boto3.client("s3", endpoint_url=moto_server)
    with contextlib.suppress(client.exceptions.BucketAlreadyOwnedByYou):
        client.create_bucket(Bucket=bucket)
    destination = build_destination(
        "s3",
        f"govscape/{product}",
        endpoint_url=moto_server,
        credentials_from_env=True,
    )
    output = _export(tmp_path, candidates)
    export.Uploader(output, destination, workers=2).finish()

    assert set(object_sizes(destination, "")) == EXPORTED_PATHS
    keys = client.list_objects_v2(Bucket=bucket, Prefix=f"govscape/{product}/")
    assert {item["Key"] for item in keys["Contents"]} == {
        f"govscape/{product}/{path}" for path in EXPORTED_PATHS
    }
    assert export.run_validate(output, destination) is True


def test_s3_destination_refuses_egress(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(source_coop, "_instance_metadata", lambda _path: None)
    with pytest.raises(ValueError, match="not on EC2"):
        build_destination("s3", "govscape/tabular", credentials_from_env=True)


@pytest.mark.parametrize("bucket_name", [None, "govscape", "govscape/"])
def test_s3_destination_needs_account_and_product(bucket_name: str | None) -> None:
    with pytest.raises(ValueError, match="account"):
        build_destination("s3", bucket_name, credentials_from_env=True)


def test_upload_requires_a_destination() -> None:
    with pytest.raises(SystemExit):
        export.parse_args(["--output_dir", "out", "upload"])
    with pytest.raises(SystemExit):
        export.parse_args(["--output_dir", "out", "extract", "--upload"])
    args = export.parse_args(["--output_dir", "out", "validate"])
    assert args.backend is None


def test_parse_shape_reports_duckdb_rows_and_columns(tmp_path: Path) -> None:
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    good.write_bytes(BODY)
    bad.write_bytes(UNPARSABLE)
    assert export.parse_shape(good) == {
        "parsable": True,
        "parsed_rows": 2,
        "parsed_columns": 2,
        "parse_error": None,
    }
    result = export.parse_shape(bad)
    assert result["parsable"] is False
    assert "unicode" in result["parse_error"].lower()


def test_parse_shape_treats_late_type_errors_as_unparsable(tmp_path: Path) -> None:
    path = tmp_path / "late.csv"
    # DuckDB sniffs a numeric column from the first rows; the last row breaks it.
    path.write_bytes(b"n\n" + b"1\n" * 200_000 + b"CONDUCTOR\n")
    result = export.parse_shape(path)
    assert result["parsable"] is False
    assert result["parse_error"]


def test_upload_resumes_after_a_crash_before_the_manifest(
    tmp_path: Path, candidates: str
) -> None:
    output = _export(tmp_path, candidates)
    destination = build_destination("local", local_base_dir=str(tmp_path / "dest"))
    export.Uploader(output, destination, workers=2).finish()
    # As if the process died after uploading and deleting, before the manifest.
    (output / "upload" / "extract" / "part-00000.parquet").unlink()
    export.Uploader(output, destination, workers=2).finish()
    manifest = pq.read_table(
        output / "upload" / "extract" / "part-00000.parquet"
    ).to_pylist()
    assert {row["path"] for row in manifest} == EXPORTED_PATHS
    assert all(row["error"] is None for row in manifest)


def test_cdx_needs_a_current_validation_of_the_same_destination(
    tmp_path: Path, candidates: str
) -> None:
    output = _export(tmp_path, candidates)
    destination = build_destination("local", local_base_dir=str(tmp_path / "dest"))
    uploader = export.Uploader(output, destination, workers=2, delete_local=False)
    uploader.finish()

    assert export.run_validate(output) is True
    with pytest.raises(export.UploadError, match="another destination"):
        uploader.upload_cdx(output)
    assert export.run_validate(output, destination, "other") is False
    with pytest.raises(export.UploadError):
        uploader.upload_cdx(output)

    assert export.run_validate(output, destination) is True
    cdx = output / "archive" / "cdx" / "complete_cdx.parquet"
    report_time = (output / "validation.json").stat().st_mtime
    os.utime(cdx, (report_time + 10, report_time + 10))
    with pytest.raises(export.UploadError, match="changed after validation"):
        uploader.upload_cdx(output)
    os.utime(cdx, (report_time - 10, report_time - 10))
    uploader.upload_cdx(output)


def test_one_column_read_of_a_wider_file_is_unparsable(tmp_path: Path) -> None:
    path = tmp_path / "ragged.csv"
    path.write_bytes(b"a,b\n1,2,3,4,5\n6\n7,8\n")
    assert export.parse_shape(path)["parsed_columns"] == 1
    result = export.parse_shape(path, sample_columns=3)
    assert result["parsable"] is False
    assert "one column" in result["parse_error"]
    single = tmp_path / "single.csv"
    single.write_bytes(b"x\ny\nz\n")
    assert export.parse_shape(single, sample_columns=1)["parsable"] is True


class _OutOfMemoryParser:
    def __init__(self, failures: int, real: duckdb.DuckDBPyConnection) -> None:
        self.failures = failures
        self.real = real

    def execute(self, query: str) -> duckdb.DuckDBPyConnection:
        if self.failures:
            self.failures -= 1
            raise duckdb.OutOfMemoryException("Out of Memory Error: failed to allocate")
        return self.real.execute(query)


def test_out_of_memory_is_retried_with_more_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.csv"
    path.write_bytes(BODY)
    fake = _OutOfMemoryParser(1, duckdb.connect())
    limits: list[str] = []

    def parser(limit: str) -> _OutOfMemoryParser:
        limits.append(limit)
        return fake

    monkeypatch.setattr(export, "_parser", parser)
    monkeypatch.setattr(export, "_PARSE_LOCK", tmp_path / "parse.lock")
    assert export.parse_shape(path)["parsable"] is True
    assert limits == list(export._PARSE_MEMORY_LIMITS)

    # Out of memory with the larger cap too: published, listed as unparsable.
    fake.failures = 2
    result = export.parse_shape(path)
    assert result["parsable"] is False
    assert "out of memory" in result["parse_error"].lower()


def test_base32_sha1_matches_eotarchive_digests() -> None:
    assert export.base32_sha1(BODY) == _sha1(BODY)


@pytest.mark.parametrize(
    ("payload", "verdict"),
    [
        (b"", "empty"),
        (b"  \n", "empty"),
        (b"<!DOCTYPE html><html>404</html>", "html"),
        (b"<?xml version='1.0'?><a/>", "xml"),
        (b'{"a": 1}', "json"),
        (b"PK\x03\x04rest", "zip"),
        (b"a,b\x00\x01", "binary"),
        (
            (
                b"1:21:D=2004100700:VVEL:200 mb:kpds=39,100,200:9hr fcst:\n"
                b"2:3064:D=2004100700:VVEL:500 mb:kpds=39,100,500:9hr fcst:\n"
            ),
            "grib_inventory",
        ),
        (b"1:0:d=2011101819:HGT:200 mb:6 hour fcst:\n", "grib_inventory"),
        (b"a,b\n1,2\n", None),
        (b"id,time\n1:30,12:30:00\n", None),
        (b'id,description\n1,"<html><b>bold</b></html>"\n', None),
    ],
)
def test_classify_prefix(payload: bytes, verdict: str | None) -> None:
    assert classify_prefix(payload) == verdict


def test_selection_lists_every_fetchable_file_and_shared_urls(
    candidates: str,
) -> None:
    rows = {
        row["digest"]: row
        for row in export.build_selection(candidates).to_arrow_table().to_pylist()
    }
    # The malformed digest is left out; content is only checked at extract time.
    assert set(rows) == {
        DIGEST_A,
        DIGEST_B,
        DIGEST_HTML,
        DIGEST_SHA256,
        DIGEST_SUPERSEDED,
        DIGEST_ONLY_PARTIAL,
    }
    assert rows[DIGEST_A]["capture_count"] == 2
    assert rows[DIGEST_A]["url"] == "https://x.gov/first.csv"
    assert rows[DIGEST_A]["offset"] == 100
    assert rows[DIGEST_A]["url_shared"] and rows[DIGEST_SUPERSEDED]["url_shared"]
    assert not rows[DIGEST_B]["url_shared"]


def test_extract_rejects_content_that_is_not_delimited_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = b"<!DOCTYPE html><html><body>Not found</body></html>"
    result = _extract(
        monkeypatch, tmp_path, _warc_bytes(body, []), f"sha1:{_sha1(body)}"
    )
    assert (result["status"], result["error"]) == ("rejected", "html")
    assert not any(tmp_path.rglob("*.csv"))


def test_extract_holds_back_a_truncated_copy_of_a_shared_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    warc = _warc_bytes(BODY, [], truncated="length")
    digest = f"sha1:{_sha1(BODY)}"
    held = _extract(monkeypatch, tmp_path, warc, digest, url_shared=True)
    assert (held["status"], held["truncated"]) == ("deferred", "length")
    assert not any(tmp_path.rglob("*.csv"))

    kept = _extract(
        monkeypatch, tmp_path, warc, digest, url_shared=True, keep_partial=True
    )
    assert (kept["status"], kept["truncated"]) == ("ok", "length")
    unshared = _extract(monkeypatch, tmp_path, warc, digest)
    assert unshared["status"] == "ok"


def test_partial_copy_is_fetched_when_its_complete_copy_is_not_exported(
    tmp_path: Path, candidates: str
) -> None:
    output = tmp_path / "out"
    export.run_select(output, candidates, None)
    (output / "extract").mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                _status(DIGEST_A, "rejected", error="html"),
                _status(DIGEST_SUPERSEDED, "deferred", truncated="time"),
            ],
            schema=export.EXTRACT_SCHEMA,
        ),
        output / "extract" / "part-00000.parquet",
    )
    tasks = export.settle_partials(output, candidates).to_arrow_table().to_pylist()
    assert [(row["digest"], row["keep_partial"]) for row in tasks] == [
        (DIGEST_SUPERSEDED, True)
    ]
    assert pq.read_table(output / "superseded.parquet").num_rows == 0


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        (b"a,b,c\n1,2,3\n4,5,6\n", ("csv", ",", 3)),
        (TAB_WITH_DATES, ("tsv", "\t", 5)),
        (b"a;b\n1;2\n3;4\n", ("csv", ";", 2)),
        (b'a\tb\n"x\t1\n"y\t2\n', ("tsv", "\t", 2)),
    ],
)
def test_sample_shape(sample: bytes, expected: tuple[str, str, int]) -> None:
    shape = export.sample_shape(sample)
    assert (shape["format"], shape["delimiter"], shape["sample_columns"]) == expected


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (urllib3.exceptions.ProtocolError("connection reset"), True),
        (TimeoutError(), True),
        (ArchiveLoadFailed("Unknown archive format"), False),
        (StatusAndHeadersParserException("bad status line", "HTTP/1.1"), False),
        (ValueError("malformed chunk"), False),
    ],
)
def test_only_network_errors_are_transient(error: Exception, transient: bool) -> None:
    assert export._is_transient(error) is transient


@pytest.mark.parametrize(
    ("status", "transient"), [(404, False), (416, False), (503, True)]
)
def test_http_status_decides_whether_an_error_is_transient(
    status: int, transient: bool
) -> None:
    response = requests.Response()
    response.status_code = status
    assert export._is_transient(requests.HTTPError(response=response)) is transient


def _fail_once(task: dict) -> dict:
    """A worker that fails the first time it sees a task flagged `flaky`."""
    marker = Path(task["marker_dir"]) / task["digest"]
    if task["flaky"] and not marker.exists():
        marker.touch()
        return {"digest": task["digest"], "status": "fetch_error"}
    return {"digest": task["digest"], "status": "ok"}


def test_run_in_parts_retries_only_failed_rows(tmp_path: Path) -> None:
    relation = duckdb.sql(
        f"SELECT i::VARCHAR AS digest, i = 2 AS flaky, '{tmp_path}' AS marker_dir "
        "FROM range(4) t(i) ORDER BY i"
    )
    schema = pa.schema([("digest", pa.string()), ("status", pa.string())])
    parts = tmp_path / "parts"
    args = (_fail_once, schema, "status", 2, 4)
    run_in_parts(relation, parts, *args, retry_status="fetch_error")
    part = parts / "part-00000.parquet"
    assert pq.read_table(part).column("status").to_pylist().count("fetch_error") == 1

    written: list[Path] = []
    run_in_parts(
        relation, parts, *args, on_part=written.append, retry_status="fetch_error"
    )
    rows = {row["digest"]: row["status"] for row in pq.read_table(part).to_pylist()}
    assert rows == {"0": "ok", "1": "ok", "2": "ok", "3": "ok"}
    assert written == [part]


def test_partials_wait_until_the_main_pass_has_no_failed_downloads(
    tmp_path: Path, candidates: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "out"
    export.run_select(output, candidates, None)
    (output / "extract").mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                _status(DIGEST_A, "fetch_error", error="ConnectionError: reset"),
                _status(DIGEST_SUPERSEDED, "deferred", truncated="time"),
            ],
            schema=export.EXTRACT_SCHEMA,
        ),
        output / "extract" / "part-00000.parquet",
    )
    monkeypatch.setattr(export, "run_in_parts", lambda *_args, **_kwargs: None)
    with pytest.raises(export.ExtractIncomplete, match="1 files failed"):
        export.run_extract(output, candidates, num_workers=1, batch_size=10)
    assert not (output / "superseded.parquet").exists()


def test_upload_clears_local_copies_already_uploaded(
    tmp_path: Path, candidates: str
) -> None:
    output = _export(tmp_path, candidates)
    destination = build_destination("local", local_base_dir=str(tmp_path / "dest"))
    export.Uploader(output, destination, workers=2, delete_local=False).finish()
    assert _files(output / "archive" / "csvs")
    export.Uploader(output, destination, workers=2).finish()
    assert _files(output / "archive" / "csvs") == set()


def test_extract_rejects_from_the_first_bytes_without_reading_the_rest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = b"PK\x03\x04" + b"\x00" * (4 * 1024 * 1024)
    result = _extract(
        monkeypatch, tmp_path, _warc_bytes(body, []), f"sha1:{_sha1(body)}"
    )
    assert (result["status"], result["error"]) == ("rejected", "zip")
    assert result["stored_bytes"] is None
    assert not list(tmp_path.glob(".*.part"))


@pytest.mark.parametrize(
    ("sample", "whole", "encoding"),
    [
        (b"a,b\n\xc3\xa9,1\n", True, "utf-8"),
        # A two-byte character cut off by the end of a sample of a longer body.
        (b"a,b\n1,\xc3", False, "utf-8"),
        # The same bytes ending the whole body are not UTF-8.
        (b"a,b\n1,caf\xe9", True, "latin-1"),
        (b"a,b\n1,caf\xe9,x\n", False, "latin-1"),
        (b"\xef\xbb\xbfa,b\n", True, "utf-8-sig"),
    ],
)
def test_detect_encoding(sample: bytes, whole: bool, encoding: str) -> None:
    assert export._detect_encoding(sample, whole) == encoding
