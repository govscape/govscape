#!/usr/bin/env python3
"""Build and publish the Source Coop tabular data product from the EOT-2024 index.

Five stages, each resumable and writing under a single output directory:

  select    One task per distinct file among the index candidates found by
            tabular_candidates.py.
            -> selection.parquet
  extract   Fetch each file once. Keep it if its first bytes are delimited text,
            store its decoded bytes, hash them against the index digest, and record
            how DuckDB's default CSV reader loads it. A truncated copy of a URL that
            was also captured under another digest is held back, then dropped if a
            complete copy was exported or fetched at the end otherwise.
            -> archive/{csvs,tsvs}/{DIGEST}.{ext}, extract/part-{n}.parquet,
               extract-partials/part-{n}.parquet
  cdx       Build the capture tables: complete_cdx for files DuckDB loads (with
            their rows and columns), unparsable_cdx for the rest.
            -> archive/cdx/{complete,unparsable}_cdx.parquet,
               file_stats.parquet (not published)
  validate  Cross-check the files (locally, or where they were uploaded) against
            those tables.
            -> validation.json
  upload    Upload extracted files not yet uploaded and, once validation of the
            destination has passed, the two CDX files. `extract --upload` does the
            file part while extracting, deleting local copies, so disk use stays
            bounded.
            -> upload/{extract,extract-partials}/part-{n}.parquet

See scripts/data_prep/tabular_archive.md for how to run the whole pipeline.
"""

from __future__ import annotations

import argparse
import base64
import csv
import fcntl
import hashlib
import io
import json
import logging
import multiprocessing
import os
import re
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import urllib3
from warcio.archiveiterator import ArchiveIterator

from scripts.data_prep.source_coop import (
    add_destination_arguments,
    build_destination,
    describe_destination,
    object_sizes,
)
from scripts.data_prep.tabular_candidates import BUCKET_URL, USER_AGENT, int_or_none

if TYPE_CHECKING:
    # Only for annotations: see build_destination for why govscape is not imported.
    from govscape.data_loader import DataLoader

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
csv.field_size_limit(2**31 - 1)

EXTRACT_SCHEMA = pa.schema(
    [
        ("digest", pa.string()),
        ("export_digest", pa.string()),
        # ok, rejected (content is not delimited text; `error` says what it is),
        # deferred (a truncated copy held back), unreadable (the index points at no
        # readable record; permanent) or fetch_error (transient).
        ("status", pa.string()),
        ("path", pa.string()),
        ("format", pa.string()),
        ("encoding", pa.string()),
        ("delimiter", pa.string()),
        ("sample_columns", pa.int64()),
        ("stored_bytes", pa.int64()),
        ("raw_bytes", pa.int64()),
        ("stored_sha1", pa.string()),
        ("raw_matches_index", pa.bool_()),
        ("stored_matches_index", pa.bool_()),
        ("content_encoding", pa.string()),
        ("transfer_encoding", pa.string()),
        ("http_content_length", pa.int64()),
        ("truncated", pa.string()),
        # How DuckDB's default CSV reader loads the stored file.
        ("parsable", pa.bool_()),
        ("parsed_rows", pa.int64()),
        ("parsed_columns", pa.int64()),
        ("parse_error", pa.string()),
        ("error", pa.string()),
    ]
)

UPLOAD_SCHEMA = pa.schema(
    [
        ("digest", pa.string()),
        ("path", pa.string()),
        ("bytes", pa.int64()),
        ("error", pa.string()),
    ]
)

FOLDERS = {"csv": "csvs", "tsv": "tsvs"}
CDX_FILES = ("complete_cdx.parquet", "unparsable_cdx.parquet")
# Main pass, then the truncated copies that turned out to have no complete copy.
EXTRACT_DIRS = ("extract", "extract-partials")
_SOURCE_CODE_EXTENSIONS = "css|js|tex|bib|f|for|pro|h|m"
# Source code and BibTeX served as CSV look like rows of text, so they are left out
# by URL; other non-tabular content is recognised from its first bytes.
_NOT_DELIMITED_TEXT = f"""(
    lower(c.first_capture.url) LIKE '%bibtex%'
    OR regexp_matches(
        lower(split_part(split_part(c.first_capture.url, '?', 1), '#', 1)),
        '\\.({_SOURCE_CODE_EXTENSIONS})$')
)"""
_DIGEST_PATTERN = "^(sha1:[A-Z2-7]{32}|sha256:[0-9a-f]{64})$"
_READ_SIZE = 1 << 20
# Files above this size are left out of the re-parsing spot check in validate.
_RECHECK_MAX_BYTES = 64 * 1024 * 1024
_RECHECK_SAMPLE = 500


def _parquet_glob(path: Path | str) -> str:
    return f"read_parquet('{path}')"


def _extract_results(output_dir: Path) -> str:
    """SQL for the latest extract row per digest across both extract passes."""
    globs = [
        str(output_dir / name / "*.parquet")
        for name in EXTRACT_DIRS
        if any((output_dir / name).glob("*.parquet"))
    ]
    return f"""(
        SELECT * EXCLUDE (pass) FROM (
            SELECT *, filename LIKE '%/extract-partials/%' AS pass
            FROM read_parquet({globs!r}, filename = true)
        )
        QUALIFY row_number() OVER (PARTITION BY digest ORDER BY pass DESC) = 1
    )"""


# ---------------------------------------------------------------------------
# Content checks on a file's first bytes
# ---------------------------------------------------------------------------


# wgrib inventory lines ("1:21:D=2004100700:VVEL:200 mb:kpds=39,100,200:...") are
# colon-delimited, but commas inside one field make them sniff as 3-column CSV.
_GRIB_INVENTORY = re.compile(rb"^\d+:\d+(\.\d+)?:d=\d{8,10}:", re.IGNORECASE)
# BibTeX entries ("@article{key,\n  author = {...},") are two-column by comma count.
_BIBTEX_ENTRY = re.compile(rb"^\s*@[a-z]+\s*\{", re.IGNORECASE)
SNIFF_BYTES = 64 * 1024
# The sample is extended until it holds a complete line, so very wide header rows
# (seen: 8k+ columns) are measured whole.
MAX_SAMPLE_BYTES = 16 * 1024 * 1024


def _detect_encoding(sample: bytes, whole: bool = False) -> str:
    """The encoding of a body from its first bytes; `whole` if they are all of it."""
    if sample.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    try:
        sample.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError as error:
        # A multi-byte character cut off at the end of the sample is still UTF-8.
        if error.reason == "unexpected end of data" and not whole:
            return "utf-8"
    return "latin-1"


def classify_prefix(sample: bytes) -> str | None:
    """Return a non-CSV verdict from the payload's first bytes, or None."""
    if not sample.strip():
        return "empty"
    if sample.startswith(b"PK\x03\x04"):
        return "zip"
    if sample.startswith(b"\x1f\x8b"):
        return "gzip"
    if _GRIB_INVENTORY.match(sample):
        return "grib_inventory"
    if _BIBTEX_ENTRY.match(sample):
        return "bibtex"
    if sample.startswith(b"%PDF"):
        return "pdf"
    is_utf16 = sample.startswith((b"\xff\xfe", b"\xfe\xff"))
    if not is_utf16 and b"\x00" in sample[:8192]:
        return "binary"
    head = sample.lstrip(b"\xef\xbb\xbf \t\r\n")[:512].lower()
    # Only at the start: a CSV field may contain HTML markup.
    if head.startswith((b"<!doctype html", b"<html")):
        return "html"
    if head.startswith(b"<"):
        return "xml"
    if head.startswith((b"{", b"[")):
        return "json"
    return None


def _sniff_delimiter(text_sample: str) -> str:
    try:
        return csv.Sniffer().sniff(text_sample, delimiters=",;\t|").delimiter
    except csv.Error:
        lines = text_sample.splitlines()[:50]
        counts = {d: sum(line.count(d) for line in lines) for d in ",;\t|"}
        best = max(counts, key=lambda d: counts[d])
        return best if counts[best] else ","


def _is_blank_row(row: list[str]) -> bool:
    return not row or (len(row) == 1 and not row[0].strip())


def _reader_options(delimiter: str, quoted: bool = True) -> dict:
    if quoted:
        return {"delimiter": delimiter}
    return {"delimiter": delimiter, "quoting": csv.QUOTE_NONE}


def _sample_rows(text: str, delimiter: str, quoted: bool) -> list[list[str]]:
    return [
        row
        for row in csv.reader(
            io.StringIO(text, newline=""), **_reader_options(delimiter, quoted)
        )
        if not _is_blank_row(row)
    ]


def _modal_shape(rows: list[list[str]]) -> tuple[int, float]:
    widths = Counter(len(row) for row in rows)
    if not widths:
        return 0, 0.0
    width, count = max(widths.items(), key=lambda item: item[::-1])
    return width, count / len(rows)


def _sample_consistency(rows: list[list[str]]) -> tuple[bool, float]:
    """(modal width >= 2, share of rows with the modal width) for a parsed sample."""
    width, share = _modal_shape(rows)
    return width >= 2, share


def complete_sample_lines(text_sample: str) -> str:
    """Drop the sample's last line, which may end mid-row."""
    last_break = max(text_sample.rfind("\n"), text_sample.rfind("\r"))
    return text_sample[:last_break] if last_break > 0 else text_sample


def prefer_wider_delimiter(text: str, delimiter: str) -> str:
    """Replace a sniffed delimiter when another one splits rows far more widely.

    csv.Sniffer picks `,` for tab-delimited rows starting with a date such as
    "December 5, 2006", which reads a 19-column table as two columns.
    """
    lines = [line for line in text.splitlines() if line.strip()][:200]
    if len(lines) < 3:
        return delimiter
    sample = "\n".join(lines)
    try:
        width, share = _modal_shape(_sample_rows(sample, delimiter, quoted=True))
        for candidate in ",;\t|":
            if candidate == delimiter:
                continue
            other_width, other_share = _modal_shape(
                _sample_rows(sample, candidate, quoted=True)
            )
            if other_width >= max(3, width + 2) and other_share >= max(0.95, share):
                return candidate
    except csv.Error:
        pass
    return delimiter


# ---------------------------------------------------------------------------
# Resumable parallel runs
# ---------------------------------------------------------------------------


@contextmanager
def open_response_record(session: requests.Session, task: dict) -> Iterator[Any]:
    """The task's WARC response record, read by byte range, or None if it has none."""
    offset, length = task["offset"], task["record_length"]
    with session.get(
        f"{BUCKET_URL}/{task['filename']}",
        headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        stream=True,
        timeout=(10, 300),
    ) as response:
        response.raise_for_status()
        records = ArchiveIterator(response.raw)
        yield next((r for r in records if r.rec_type == "response"), None)


# Network trouble, which a later attempt can get past. Reads of response.raw raise
# urllib3 errors rather than requests ones. Anything else (a malformed record, a bad
# offset, a 4xx) fails the same way every time.
_TRANSIENT_ERRORS = (
    requests.RequestException,
    urllib3.exceptions.HTTPError,
    ConnectionError,
    TimeoutError,
    EOFError,
)


def _is_transient(error: Exception) -> bool:
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status is not None:
        return status >= 500
    return isinstance(error, _TRANSIENT_ERRORS)


def call_with_retry(fetch: Callable[..., dict], *args: Any) -> dict:
    """Call `fetch`, retrying once if it fails with a transient error."""
    try:
        return fetch(*args)
    except Exception as error:
        if not _is_transient(error):
            raise
        return fetch(*args)


def _iter_task_batches(
    relation: duckdb.DuckDBPyRelation, batch_size: int
) -> Iterator[list[dict]]:
    reader = relation.to_arrow_reader(batch_size)
    pending: list[dict] = []
    for record_batch in reader:
        pending.extend(record_batch.to_pylist())
        while len(pending) >= batch_size:
            yield pending[:batch_size]
            pending = pending[batch_size:]
    if pending:
        yield pending


def require_same_tasks(relation: duckdb.DuckDBPyRelation, parts_dir: Path) -> None:
    """Refuse to resume parts written for a different task list.

    Parts are matched to tasks by position, so resuming with another task list (a
    trial run's, say) would silently skip or repeat files.
    """
    row = relation.aggregate("COUNT(*), bit_xor(hash(digest))").fetchone()
    assert row is not None
    fingerprint = f"{row[0]} {row[1]}"
    marker = parts_dir / "tasks.fingerprint"
    if marker.exists() and marker.read_text() != fingerprint:
        raise RuntimeError(
            f"{parts_dir} holds results for a different task list; "
            "use a new --output_dir"
        )
    parts_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(fingerprint)


def run_in_parts(
    relation: duckdb.DuckDBPyRelation,
    parts_dir: Path,
    worker: Callable[[dict], dict],
    schema: pa.Schema,
    status_field: str,
    num_workers: int,
    batch_size: int,
    on_part: Callable[[Path], None] | None = None,
    retry_status: str | None = None,
) -> None:
    """Run `worker` over every row, writing resumable part-{n}.parquet results.

    `relation` needs a `digest` column. `on_part` is called with each part's path
    once it has been written. On a re-run, finished parts are skipped, except that
    rows whose status is `retry_status` are run again and merged into their part.
    """
    require_same_tasks(relation, parts_dir)
    verdicts: Counter[str] = Counter()
    expected: dict[int, int] = {}
    results: dict[int, list[dict]] = {}
    in_flight: dict[Future, int] = {}
    started = time.monotonic()
    measured = 0

    def collect(done: Iterable[Future]) -> None:
        nonlocal measured
        for future in done:
            part_index = in_flight.pop(future)
            results[part_index].append(future.result())
            if len(results[part_index]) < expected[part_index]:
                continue
            part_results = results.pop(part_index)
            part_path = parts_dir / f"part-{part_index:05d}.parquet"
            tmp_path = part_path.with_suffix(".parquet.part")
            table = pa.Table.from_pylist(part_results, schema=schema)
            pq.write_table(table, tmp_path)
            os.replace(tmp_path, part_path)
            if on_part is not None:
                on_part(part_path)
            measured += len(part_results)
            verdicts.update(result[status_field] for result in part_results)
            logger.info(
                "Wrote %s — %d files this run, %.1f files/s — %s",
                part_path.name,
                measured,
                measured / (time.monotonic() - started),
                dict(verdicts),
            )

    # Tasks stream through a bounded window instead of batch-by-batch, so one huge
    # file only occupies one worker; a part is written once all its results arrive.
    window = num_workers * 4
    with ProcessPoolExecutor(
        num_workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        for part_index, tasks in enumerate(_iter_task_batches(relation, batch_size)):
            part_path = parts_dir / f"part-{part_index:05d}.parquet"
            kept: list[dict] = []
            if part_path.exists():
                done = pq.read_table(part_path)
                statuses = done.column(status_field).to_pylist()
                if retry_status not in statuses:
                    continue
                rows = done.to_pylist()
                retry = {r["digest"] for r in rows if r[status_field] == retry_status}
                kept = [r for r in rows if r["digest"] not in retry]
                tasks = [task for task in tasks if task["digest"] in retry]
                logger.info("Retrying %d tasks in %s", len(tasks), part_path.name)
            expected[part_index] = len(kept) + len(tasks)
            results[part_index] = kept
            for task in tasks:
                if len(in_flight) >= window:
                    done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                    collect(done)
                in_flight[executor.submit(worker, task)] = part_index
        collect(as_completed(list(in_flight)))


# ---------------------------------------------------------------------------
# Stage 1: select
# ---------------------------------------------------------------------------


def build_selection(candidate_glob: str) -> duckdb.DuckDBPyRelation:
    """One task per distinct file, in a stable pseudo-random order.

    Ordering by hash makes any prefix of the tasks a uniform random sample.
    `url_shared` marks files whose URL was also captured under another digest: if
    such a file turns out to be a truncated copy, extract holds it back until it
    knows whether a complete copy was exported.
    """
    return duckdb.sql(
        f"""
        WITH captures AS (
            SELECT digest,
                   COUNT(*) AS capture_count,
                   COUNT(DISTINCT url) AS url_count,
                   -- One struct, so a timestamp tie cannot mix fields of two captures.
                   arg_min(
                       struct_pack(url, hostname, filename, "offset", "length"),
                       (timestamp, filename, "offset")
                   ) AS first_capture
            FROM {_parquet_glob(candidate_glob)}
            WHERE NOT is_revisit AND regexp_matches(digest, '{_DIGEST_PATTERN}')
            GROUP BY digest
        ),
        urls AS (SELECT DISTINCT digest, url FROM {_parquet_glob(candidate_glob)}),
        shared AS (
            SELECT DISTINCT a.digest FROM urls a
            JOIN urls b ON a.url = b.url AND a.digest <> b.digest
        )
        SELECT c.digest, c.capture_count, c.url_count,
               c.first_capture.url AS url,
               c.first_capture.hostname AS hostname,
               c.first_capture.filename AS filename,
               c.first_capture."offset" AS "offset",
               c.first_capture."length" AS record_length,
               c.digest IN (SELECT digest FROM shared) AS url_shared
        FROM captures c
        WHERE NOT {_NOT_DELIMITED_TEXT}
        ORDER BY hash(c.digest), c.digest
        """
    )


def run_select(output_dir: Path, candidate_glob: str, max_files: int | None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    relation = build_selection(candidate_glob)
    if max_files is not None:
        relation = relation.limit(max_files)
    relation.to_parquet(str(output_dir / "selection.parquet"))
    summary = duckdb.sql(
        "SELECT COUNT(*), SUM(record_length), COUNT(*) FILTER (WHERE url_shared) "
        f"FROM {_parquet_glob(output_dir / 'selection.parquet')}"
    ).fetchone()
    logger.info("Selected (files, WARC record bytes, URL shared): %s", summary)


# ---------------------------------------------------------------------------
# Stage 2: extract
# ---------------------------------------------------------------------------


class _DigestHasher:
    """SHA-1 plus the index digest's own algorithm, over the same bytes."""

    def __init__(self, algorithm: str) -> None:
        self._sha1 = hashlib.sha1(usedforsecurity=False)
        # A sha1 index digest shares the SHA-1, so each byte is hashed once.
        self._index = (
            self._sha1
            if algorithm == "sha1"
            else hashlib.new(algorithm, usedforsecurity=False)
        )
        self.size = 0

    def update(self, data: bytes) -> None:
        self._sha1.update(data)
        if self._index is not self._sha1:
            self._index.update(data)
        self.size += len(data)

    @property
    def sha1_base32(self) -> str:
        return base64.b32encode(self._sha1.digest()).decode("ascii")

    def matches(self, algorithm: str, expected: str) -> bool:
        if algorithm == "sha1":
            return self.sha1_base32 == expected
        return self._index.hexdigest() == expected


def base32_sha1(data: bytes) -> str:
    """The form eotarchive uses for sha1 digests."""
    hasher = _DigestHasher("sha1")
    hasher.update(data)
    return hasher.sha1_base32


class _HashingReader:
    """Hash a WARC record's raw payload as warcio's decoders read through it."""

    def __init__(self, stream, hasher: _DigestHasher) -> None:
        self._stream = stream
        self._hasher = hasher

    def read(self, size: int = -1) -> bytes:
        data = self._stream.read(size)
        self._hasher.update(data)
        return data

    def readline(self, size: int = -1) -> bytes:
        data = self._stream.readline(size)
        self._hasher.update(data)
        return data

    def close(self) -> None:
        self._stream.close()

    def drain(self) -> None:
        while self.read(_READ_SIZE):
            pass


# Every extract worker parses at once, so each parser gets one thread and a small
# memory cap. A file that needs more is retried with a larger cap, one worker at a
# time, so a few large files cannot exhaust the machine.
_PARSE_MEMORY_LIMITS = ("1GB", "8GB")
_PARSE_LOCK = Path(tempfile.gettempdir()) / "govscape-tabular-parse.lock"
_PARSE_BATCH_ROWS = 8192
_parsers: dict[str, duckdb.DuckDBPyConnection] = {}


def _parser(memory_limit: str) -> duckdb.DuckDBPyConnection:
    if memory_limit not in _parsers:
        connection = duckdb.connect()
        connection.execute(
            f"SET threads = 1; SET memory_limit = '{memory_limit}'; "
            "SET preserve_insertion_order = false; SET enable_progress_bar = false"
        )
        _parsers[memory_limit] = connection
    return _parsers[memory_limit]


def _unparsable(error: str) -> dict:
    return {
        "parsable": False,
        "parsed_rows": None,
        "parsed_columns": None,
        "parse_error": error[:500],
    }


def _read_shape(path: Path, memory_limit: str) -> tuple[int, int]:
    quoted = str(path).replace("'", "''")
    reader = (
        _parser(memory_limit)
        .execute(f"SELECT * FROM read_csv('{quoted}')")
        .to_arrow_reader(_PARSE_BATCH_ROWS)
    )
    rows = sum(batch.num_rows for batch in reader)
    return rows, len(reader.schema)


def _is_out_of_memory(error: Exception) -> bool:
    return "out of memory" in str(error).lower()


@contextmanager
def _exclusive(lock_path: Path) -> Iterator[None]:
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def parse_shape(path: Path, sample_columns: int | None = None) -> dict:
    """Rows and columns as DuckDB's default CSV reader loads the file, or its error.

    Any reader error means not parsable: sniffing, a ragged row, encoding, a value
    that does not fit the type sniffed from the first rows (raised mid-stream, as
    OSError from Arrow), or running out of memory even with the larger cap. DuckDB
    falls back to one column when it cannot settle on a delimiter, so a one-column
    result for a file whose first rows are wider counts as unparsable too.
    """
    small, large = _PARSE_MEMORY_LIMITS
    try:
        try:
            rows, columns = _read_shape(path, small)
        except Exception as error:
            if not _is_out_of_memory(error):
                raise
            with _exclusive(_PARSE_LOCK):
                rows, columns = _read_shape(path, large)
    except Exception as error:
        return _unparsable(f"{type(error).__name__}: {error}")
    if columns == 1 and (sample_columns or 0) >= 2:
        return _unparsable(
            f"DuckDB read one column; the first rows have {sample_columns}"
        )
    return {
        "parsable": True,
        "parsed_rows": rows,
        "parsed_columns": columns,
        "parse_error": None,
    }


def _read_sample(stream) -> bytes:
    """A body's first bytes, extended until they hold a complete line."""
    sample = stream.read(SNIFF_BYTES)
    # Very wide header rows (seen: 8k+ columns) are measured whole.
    while (
        len(sample) < MAX_SAMPLE_BYTES
        and b"\n" not in sample
        and b"\r" not in sample
        and (more := stream.read(SNIFF_BYTES))
    ):
        sample += more
    return sample


def sample_shape(sample: bytes, whole: bool = False) -> dict:
    """Encoding, delimiter, folder and modal row width from a file's first bytes."""
    encoding = _detect_encoding(sample, whole)
    text = sample.decode(encoding, errors="replace")
    complete = complete_sample_lines(text)
    delimiter = prefer_wider_delimiter(complete, _sniff_delimiter(text))
    try:
        rows = _sample_rows(complete, delimiter, quoted=True)
        # TSV has no standard quoting: some exports quote fields, others contain
        # stray `"` that would swallow whole lines. Keep the more regular reading.
        if delimiter == "\t":
            unquoted = _sample_rows(complete, delimiter, quoted=False)
            if _sample_consistency(unquoted) > _sample_consistency(rows):
                rows = unquoted
        width, _ = _modal_shape(rows)
    except csv.Error:
        width = 0
    return {
        "encoding": encoding,
        "delimiter": delimiter,
        "format": "tsv" if delimiter == "\t" else "csv",
        "sample_columns": width,
    }


def _store_record(record, task: dict, archive_dir: Path, result: dict) -> dict:
    truncated = record.rec_headers.get("WARC-Truncated")
    result["truncated"] = truncated
    # A partial copy is dropped if a complete copy of one of its URLs is exported,
    # which is only known once every file has been seen.
    if truncated and task["url_shared"] and not task.get("keep_partial"):
        result["status"] = "deferred"
        return result
    algorithm, _, expected = task["digest"].partition(":")
    raw_hash = _DigestHasher(algorithm)
    stored_hash = _DigestHasher(algorithm)
    raw = _HashingReader(record.raw_stream, raw_hash)
    record.raw_stream = raw
    stream = record.content_stream()
    # Rejected from the first bytes, before the rest of the body is downloaded.
    sample = _read_sample(stream)
    rejected_as = classify_prefix(sample)
    if rejected_as is not None:
        result.update(status="rejected", error=rejected_as)
        return result
    following = stream.read(_READ_SIZE)
    shape = sample_shape(sample, whole=not following)
    # As in eota-pdf-archive, only sha1: is stripped; sha256: stays in the name.
    export_digest = task["digest"].removeprefix("sha1:")
    file_format = shape["format"]
    relative_path = f"{FOLDERS[file_format]}/{export_digest}.{file_format}"
    tmp_path = archive_dir / f".{task['digest'].replace(':', '_')}.part"
    try:
        with tmp_path.open("wb") as handle:
            for chunk in (sample, following):
                handle.write(chunk)
                stored_hash.update(chunk)
            while chunk := stream.read(_READ_SIZE):
                handle.write(chunk)
                stored_hash.update(chunk)
        # Decoders can stop before the end of the payload (e.g. a chunked trailer).
        raw.drain()
        os.replace(tmp_path, archive_dir / relative_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    result.update(parse_shape(archive_dir / relative_path, shape["sample_columns"]))
    headers = record.http_headers
    result.update(
        shape,
        export_digest=export_digest,
        status="ok",
        path=relative_path,
        stored_bytes=stored_hash.size,
        raw_bytes=raw_hash.size,
        stored_sha1=stored_hash.sha1_base32,
        raw_matches_index=raw_hash.matches(algorithm, expected),
        stored_matches_index=stored_hash.matches(algorithm, expected),
        content_encoding=headers.get_header("content-encoding") if headers else None,
        transfer_encoding=headers.get_header("transfer-encoding") if headers else None,
        http_content_length=(
            int_or_none(headers.get_header("content-length")) if headers else None
        ),
    )
    return result


_session: requests.Session | None = None


def _fetch_and_store(task: dict, archive_dir: Path, result: dict) -> dict:
    assert _session is not None
    with open_response_record(_session, task) as record:
        if record is None:
            result.update(status="unreadable", error="no response record")
            return result
        return _store_record(record, task, archive_dir, result)


def extract_one(task: dict) -> dict:
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers["user-agent"] = USER_AGENT
    archive_dir = Path(task["archive_dir"])
    result = dict.fromkeys(EXTRACT_SCHEMA.names) | {"digest": task["digest"]}
    try:
        return call_with_retry(_fetch_and_store, task, archive_dir, result)
    # Any failure is recorded per file rather than allowed to kill the pool.
    except Exception as error:
        result["status"] = "fetch_error" if _is_transient(error) else "unreadable"
        result["error"] = f"{type(error).__name__}: {error}"[:500]
    return result


def settle_partials(
    output_dir: Path, candidate_glob: str, columns: str = "*"
) -> duckdb.DuckDBPyRelation:
    """Tasks for the held-back partial copies that have no exported complete copy.

    The ones that do are written to superseded.parquet and never fetched.
    """
    selection = _parquet_glob(output_dir / "selection.parquet")
    con = duckdb.connect()
    con.execute(
        "CREATE VIEW main AS SELECT * FROM "
        f"{_parquet_glob(output_dir / 'extract' / '*.parquet')}"
    )
    con.execute(
        f"CREATE VIEW urls AS SELECT DISTINCT digest, url FROM "
        f"{_parquet_glob(candidate_glob)}"
    )
    con.execute(
        f"""
        COPY (
            SELECT DISTINCT d.digest FROM main d
            JOIN urls du ON du.digest = d.digest
            JOIN urls cu ON cu.url = du.url AND cu.digest <> d.digest
            JOIN main c ON c.digest = cu.digest
            WHERE d.status = 'deferred' AND c.status = 'ok' AND c.truncated IS NULL
        ) TO '{output_dir / "superseded.parquet"}' (FORMAT parquet)
        """
    )
    return con.sql(
        f"""
        SELECT {columns}, true AS keep_partial FROM {selection}
        WHERE digest IN (SELECT digest FROM main WHERE status = 'deferred')
          AND digest NOT IN (
              SELECT digest FROM {_parquet_glob(output_dir / "superseded.parquet")}
          )
        ORDER BY hash(digest), digest
        """
    )


class ExtractIncomplete(RuntimeError):
    pass


def _fetch_errors(parts_dir: Path) -> int:
    if not any(parts_dir.glob("*.parquet")):
        return 0
    row = duckdb.sql(
        f"SELECT COUNT(*) FROM {_parquet_glob(parts_dir / '*.parquet')} "
        "WHERE status = 'fetch_error'"
    ).fetchone()
    assert row is not None
    return row[0]


def run_extract(
    output_dir: Path,
    candidate_glob: str,
    num_workers: int,
    batch_size: int,
    uploader: Uploader | None = None,
) -> None:
    """Fetch every selected file; then settle and fetch the held-back partials.

    Files that failed to download are retried when extract runs again. Partial
    copies are only settled once the main pass has none left, so the list of
    partials to fetch cannot change after it has been started.
    """
    archive_dir = output_dir / "archive"
    for folder in FOLDERS.values():
        (archive_dir / folder).mkdir(parents=True, exist_ok=True)
    selection = _parquet_glob(output_dir / "selection.parquet")
    columns = f"*, '{archive_dir}' AS archive_dir"
    on_part = uploader.submit if uploader is not None else None
    try:
        main_dir, partials_dir = (output_dir / name for name in EXTRACT_DIRS)
        run_in_parts(
            duckdb.sql(
                f"SELECT {columns} FROM {selection} ORDER BY hash(digest), digest"
            ),
            main_dir,
            extract_one,
            EXTRACT_SCHEMA,
            "status",
            num_workers,
            batch_size,
            on_part=on_part,
            retry_status="fetch_error",
        )
        if failed := _fetch_errors(main_dir):
            raise ExtractIncomplete(
                f"{failed} files failed to download; run extract again to retry them"
            )
        partials = settle_partials(output_dir, candidate_glob, columns)
        logger.info("Fetching %d partial copies with no complete copy", len(partials))
        if len(partials):
            run_in_parts(
                partials,
                partials_dir,
                extract_one,
                EXTRACT_SCHEMA,
                "status",
                num_workers,
                batch_size,
                on_part=on_part,
                retry_status="fetch_error",
            )
            if failed := _fetch_errors(partials_dir):
                raise ExtractIncomplete(
                    f"{failed} partial copies failed to download; run extract again"
                )
    finally:
        # Upload whatever was extracted, even when stopping early.
        if uploader is not None:
            uploader.finish()


def remote_prefix(remote_data_dir: str) -> str:
    """Key prefix for a folder inside the destination: "dir/", or "" for its root."""
    folder = remote_data_dir.strip("/")
    return f"{folder}/" if folder else ""


class UploadError(RuntimeError):
    pass


class Uploader:
    """Upload extracted files part by part, recording each part under upload/.

    Parts are uploaded in the background while extraction continues, at most
    `max_pending_parts` behind it, so local disk holds only a few parts at a time.
    A part's manifest lists the files that reached the destination; re-running
    uploads only what is missing.
    """

    def __init__(
        self,
        output_dir: Path,
        destination: DataLoader,
        remote_data_dir: str = "",
        workers: int = 32,
        delete_local: bool = True,
        max_pending_parts: int = 2,
    ) -> None:
        self._output_dir = output_dir
        self._archive_dir = output_dir / "archive"
        self._manifest_dir = output_dir / "upload"
        self._destination = destination
        self._prefix = remote_prefix(remote_data_dir)
        self._delete_local = delete_local
        self._max_pending_parts = max_pending_parts
        self._files = ThreadPoolExecutor(workers)
        self._parts = ThreadPoolExecutor(1)
        self._pending: list[Future] = []

    def remote_path(self, path: str) -> str:
        return self._prefix + path

    def submit(self, part_path: Path) -> None:
        self._pending.append(self._parts.submit(self.upload_part, part_path))
        # Waiting here bounds disk use and surfaces upload failures promptly.
        while len(self._pending) > self._max_pending_parts:
            self._pending.pop(0).result()

    def finish(self) -> None:
        try:
            for future in self._pending:
                future.result()
            self._pending.clear()
            # Parts finished in an earlier, interrupted run are uploaded here.
            for name in EXTRACT_DIRS:
                for part_path in sorted(
                    (self._output_dir / name).glob("part-*.parquet")
                ):
                    self.upload_part(part_path)
        finally:
            self._files.shutdown()
            self._parts.shutdown()

    def upload_part(self, part_path: Path) -> None:
        manifest = self._manifest_dir / part_path.parent.name / part_path.name
        manifest.parent.mkdir(parents=True, exist_ok=True)
        uploaded = []
        if manifest.exists():
            uploaded = [
                row
                for row in pq.read_table(manifest).to_pylist()
                if row["error"] is None
            ]
        done = {row["path"] for row in uploaded}
        if self._delete_local:
            # Copies of uploaded files, e.g. left by a crash after the manifest.
            for path in done:
                (self._archive_dir / path).unlink(missing_ok=True)
        columns = ["digest", "status", "path", "stored_bytes"]
        todo = [
            row
            for row in pq.read_table(part_path, columns=columns).to_pylist()
            if row["status"] == "ok" and row["path"] not in done
        ]
        if manifest.exists() and not todo:
            return
        results = list(self._files.map(self._upload_one, todo))
        tmp_path = manifest.with_suffix(".parquet.part")
        pq.write_table(
            pa.Table.from_pylist(uploaded + results, schema=UPLOAD_SCHEMA), tmp_path
        )
        os.replace(tmp_path, manifest)
        # Deleting only once the manifest records the upload keeps a crash from
        # losing track of files that are uploaded but no longer on disk.
        if self._delete_local:
            for row in results:
                if row["error"] is None:
                    (self._archive_dir / row["path"]).unlink(missing_ok=True)
        failures = [row for row in results if row["error"] is not None]
        if failures:
            # Usually expired credentials or a proxy outage; stop rather than churn.
            raise UploadError(
                f"{len(failures)} of {len(todo)} uploads in {part_path.name} failed, "
                f"e.g. {failures[0]['path']}: {failures[0]['error']}"
            )
        logger.info("Uploaded %s: %d files", part_path.name, len(results))

    def _upload_one(self, row: dict) -> dict:
        local_path = self._archive_dir / row["path"]
        result = {
            "digest": row["digest"],
            "path": row["path"],
            "bytes": row["stored_bytes"],
            "error": None,
        }
        remote = self.remote_path(row["path"])
        try:
            # Gone locally after an earlier run uploaded it but did not record it.
            if not local_path.exists() and self._destination.exists(remote):
                return result
            self._destination.upload_file(str(local_path), remote)
        # Any failure is recorded per file so the manifest stays complete.
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"[:500]
        return result

    def upload_cdx(self, output_dir: Path) -> None:
        """Publish both CDX files, once validation of this destination has passed."""
        report_path = output_dir / "validation.json"
        if not report_path.exists():
            raise UploadError("No validation.json; run validate first")
        report = json.loads(report_path.read_text())
        cdx_paths = [self._archive_dir / "cdx" / name for name in CDX_FILES]
        validated_at = report_path.stat().st_mtime
        if not report["passed"]:
            problem = "validation failed"
        elif (
            report.get("destination") != describe_destination(self._destination)
            or report.get("remote_data_dir") != self._prefix
        ):
            problem = "validation checked another destination or folder"
        elif any(path.stat().st_mtime > validated_at for path in cdx_paths):
            problem = "the CDX files changed after validation"
        else:
            problem = ""
        if problem:
            raise UploadError(f"Not uploading cdx: {problem}; re-run validate")
        for name in CDX_FILES:
            self._destination.upload_file(
                str(self._archive_dir / "cdx" / name), self.remote_path(f"cdx/{name}")
            )
            logger.info("Uploaded cdx/%s", name)


# ---------------------------------------------------------------------------
# Stage 3: cdx
# ---------------------------------------------------------------------------


def run_cdx(output_dir: Path, candidate_glob: str) -> None:
    cdx_dir = output_dir / "archive" / "cdx"
    cdx_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(
        "CREATE VIEW stored AS SELECT * FROM "
        f"{_extract_results(output_dir)} WHERE status = 'ok'"
    )
    # Built by the rules of scripts/data_prep/process_cdxs.py, which made
    # eota-pdf-archive/cdx/complete_cdx.parquet: status 200 captures in index order,
    # with crawl_date taken from the WARC filename. Files DuckDB loads also get the
    # rows and columns it read; the others go to unparsable_cdx with the six columns.
    complete, unparsable = CDX_FILES
    for name, parsable, extra in (
        (complete, True, ', s.parsed_rows AS "rows", s.parsed_columns AS "columns"'),
        (unparsable, False, ""),
    ):
        con.execute(
            f"""
            COPY (
                SELECT c.url, c.filename,
                       regexp_extract(c.filename, '[0-9]{{8}}') AS crawl_date,
                       s.export_digest AS digest, c."offset", c."length" AS length
                       {extra}
                FROM read_parquet('{candidate_glob}', file_row_number = true) c
                JOIN stored s ON c.digest = s.digest
                WHERE c.status = '200' AND s.parsable = {parsable}
                ORDER BY c.shard, c.file_row_number
            ) TO '{cdx_dir / name}' (FORMAT parquet, COMPRESSION snappy)
            """
        )
    con.execute(
        f"""
        COPY (
            SELECT s.export_digest AS digest,
                   s.format,
                   s.path,
                   t.url,
                   t.hostname,
                   t.capture_count,
                   s.stored_bytes AS payload_bytes,
                   s.stored_sha1 AS payload_sha1,
                   s.raw_matches_index AS raw_matches_digest,
                   s.stored_matches_index AS payload_matches_digest,
                   s.content_encoding,
                   s.transfer_encoding,
                   s.http_content_length,
                   -- Crawlers can lose a body without writing WARC-Truncated.
                   (
                       s.content_encoding IS NULL
                       AND s.transfer_encoding IS NULL
                       AND coalesce(s.http_content_length > s.stored_bytes, false)
                   ) AS short_of_content_length,
                   s.truncated,
                   s.encoding,
                   s.delimiter,
                   s.sample_columns,
                   s.parsable,
                   s.parsed_rows,
                   s.parsed_columns,
                   s.parse_error
            FROM stored s
            JOIN {_parquet_glob(output_dir / "selection.parquet")} t
              ON s.digest = t.digest
            ORDER BY s.export_digest
        ) TO '{output_dir / "file_stats.parquet"}' (FORMAT parquet, COMPRESSION snappy)
        """
    )
    logger.info("Wrote %s", cdx_dir)


# ---------------------------------------------------------------------------
# Stage 4: validate
# ---------------------------------------------------------------------------


def _scalar(con: duckdb.DuckDBPyConnection, query: str) -> int:
    row = con.sql(query).fetchone()
    assert row is not None
    return row[0] or 0


def _stored_objects(
    archive_dir: Path, destination: DataLoader | None, remote_data_dir: str
) -> dict[str, int]:
    """{path: size} of the exported files, wherever they are now."""
    if destination is None:
        return {
            f"{folder}/{entry.name}": entry.stat().st_size
            for folder in FOLDERS.values()
            for entry in os.scandir(archive_dir / folder)
        }
    prefix = remote_prefix(remote_data_dir)
    objects: dict[str, int] = {}
    for folder in FOLDERS.values():
        sizes = object_sizes(destination, f"{prefix}{folder}/")
        objects.update((key.removeprefix(prefix), size) for key, size in sizes.items())
    return objects


def run_validate(
    output_dir: Path,
    destination: DataLoader | None = None,
    remote_data_dir: str = "",
) -> bool:
    """Write validation.json and return whether every structural check passed.

    With a `destination`, objects are listed and spot-checked where they were
    uploaded instead of in the local archive directory.
    """
    archive_dir = output_dir / "archive"
    con = duckdb.connect()
    complete, unparsable = (archive_dir / "cdx" / name for name in CDX_FILES)
    con.execute(f"CREATE VIEW complete AS SELECT * FROM {_parquet_glob(complete)}")
    con.execute(f"CREATE VIEW unparsable AS SELECT * FROM {_parquet_glob(unparsable)}")
    con.execute(
        'CREATE VIEW cdx AS SELECT url, filename, crawl_date, digest, "offset", '
        "length FROM complete UNION ALL BY NAME SELECT * FROM unparsable"
    )
    con.execute(
        "CREATE VIEW stats AS SELECT * FROM "
        f"{_parquet_glob(output_dir / 'file_stats.parquet')}"
    )
    con.execute(f"CREATE VIEW extract AS SELECT * FROM {_extract_results(output_dir)}")
    con.execute(
        "CREATE VIEW selection AS SELECT * FROM "
        f"{_parquet_glob(output_dir / 'selection.parquet')}"
    )
    superseded = output_dir / "superseded.parquet"
    con.execute(
        "CREATE VIEW superseded AS SELECT * FROM "
        + (
            _parquet_glob(superseded)
            if superseded.exists()
            else "(SELECT '' AS digest)"
        )
    )

    on_disk = _stored_objects(archive_dir, destination, remote_data_dir)
    logger.info("Found %d stored objects", len(on_disk))
    listed = dict(con.sql("SELECT path, payload_bytes FROM stats").fetchall())
    checks = {
        # Transient: re-running `extract` retries them. Files whose index entry
        # points at no readable record (`unreadable`) are permanent.
        "failed_extracts": _scalar(
            con, "SELECT COUNT(*) FROM extract WHERE status = 'fetch_error'"
        ),
        "unsettled_partials": _scalar(
            con,
            "SELECT COUNT(*) FROM extract WHERE status = 'deferred' "
            "AND digest NOT IN (SELECT digest FROM superseded)",
        ),
        "selected_without_extract_row": _scalar(
            con,
            "SELECT COUNT(*) FROM selection "
            "WHERE digest NOT IN (SELECT digest FROM extract)",
        ),
        "extract_rows_not_selected": _scalar(
            con,
            "SELECT COUNT(*) FROM extract "
            "WHERE digest NOT IN (SELECT digest FROM selection)",
        ),
        "objects_without_stats_row": len(on_disk.keys() - listed.keys()),
        "stats_rows_without_object": len(listed.keys() - on_disk.keys()),
        "object_size_mismatches": sum(
            on_disk[path] != size for path, size in listed.items() if path in on_disk
        ),
        "stats_digests_malformed": _scalar(
            con,
            "SELECT COUNT(*) FROM stats WHERE NOT regexp_matches("
            "digest, '^([A-Z2-7]{32}|sha256:[0-9a-f]{64})$')",
        ),
        "cdx_digests_not_in_stats": _scalar(
            con,
            "SELECT COUNT(*) FROM cdx WHERE digest NOT IN (SELECT digest FROM stats)",
        ),
        "stats_digests_not_in_cdx": _scalar(
            con,
            "SELECT COUNT(*) FROM stats WHERE digest NOT IN (SELECT digest FROM cdx)",
        ),
        "cdx_bad_crawl_dates": _scalar(
            con,
            "SELECT COUNT(*) FROM cdx "
            # Empty when the WARC filename has no date, as in eota-pdf-archive.
            "WHERE crawl_date IS NULL "
            "OR NOT regexp_matches(crawl_date, '^([0-9]{8})?$')",
        ),
        "cdx_duplicate_captures": _scalar(
            con,
            'SELECT COUNT(*) - COUNT(DISTINCT (filename, "offset")) FROM cdx',
        ),
        "files_in_both_cdx": _scalar(
            con,
            "SELECT COUNT(DISTINCT digest) FROM complete "
            "WHERE digest IN (SELECT digest FROM unparsable)",
        ),
        "files_in_wrong_cdx": _scalar(
            con,
            """
            SELECT COUNT(*) FROM stats
            WHERE (parsable AND digest NOT IN (SELECT digest FROM complete))
               OR (NOT parsable AND digest NOT IN (SELECT digest FROM unparsable))
            """,
        ),
        "complete_cdx_shape_mismatches": _scalar(
            con,
            """
            SELECT COUNT(*) FROM complete c JOIN stats s USING (digest)
            WHERE c."rows" IS DISTINCT FROM s.parsed_rows
               OR c."columns" IS DISTINCT FROM s.parsed_columns
            """,
        ),
    }

    # Re-parse a sample of stored objects; DuckDB should read the same shape again.
    sample = con.sql(
        f"""
        SELECT path, sample_columns, parsable, parsed_rows, parsed_columns FROM stats
        WHERE payload_bytes <= {_RECHECK_MAX_BYTES}
        ORDER BY hash(digest) LIMIT {_RECHECK_SAMPLE}
        """
    ).fetchall()
    reparse_mismatches = []
    with tempfile.TemporaryDirectory() as tmp:
        for path, sample_columns, *expected in sample:
            # A missing object is already counted in stats_rows_without_object.
            if path not in on_disk:
                continue
            local_path = archive_dir / path
            if destination is not None:
                local_path = Path(tmp) / "object"
                destination.download_file(
                    remote_prefix(remote_data_dir) + path, str(local_path)
                )
            shape = parse_shape(local_path, sample_columns)
            observed = [
                shape[key] for key in ("parsable", "parsed_rows", "parsed_columns")
            ]
            if observed != expected:
                reparse_mismatches.append(path)

    passed = not any(checks.values()) and not reparse_mismatches
    report = {
        "checks": checks,
        "passed": passed,
        "objects_checked_at": "local archive" if destination is None else "destination",
        "destination": (
            describe_destination(destination) if destination is not None else None
        ),
        "remote_data_dir": remote_prefix(remote_data_dir),
        "reparsed_files": len(sample),
        "reparse_mismatches": reparse_mismatches,
        "selected_files": _scalar(con, "SELECT COUNT(*) FROM selection"),
        "exported_files": _scalar(con, "SELECT COUNT(*) FROM stats"),
        "parsable_files": _scalar(con, "SELECT COUNT(*) FROM stats WHERE parsable"),
        "superseded_partials": _scalar(con, "SELECT COUNT(*) FROM superseded"),
        "cdx_rows": _scalar(con, "SELECT COUNT(*) FROM complete"),
        "unparsable_cdx_rows": _scalar(con, "SELECT COUNT(*) FROM unparsable"),
        "extract_status": dict(
            con.sql("SELECT status, COUNT(*) FROM extract GROUP BY 1").fetchall()
        ),
        "rejected_as": dict(
            con.sql(
                "SELECT error, COUNT(*) FROM extract WHERE status = 'rejected' "
                "GROUP BY 1 ORDER BY 2 DESC"
            ).fetchall()
        ),
        "stored_bytes": _scalar(con, "SELECT SUM(payload_bytes) FROM stats"),
        "digest_matches": [
            dict(
                zip(
                    (
                        "index_algorithm",
                        "raw_matches",
                        "stored_matches",
                        "content_encoding",
                        "transfer_encoding",
                        "files",
                    ),
                    row,
                    strict=True,
                )
            )
            for row in con.sql(
                """
                SELECT split_part(digest, ':', 1), raw_matches_index,
                       stored_matches_index, lower(content_encoding),
                       lower(transfer_encoding), COUNT(*)
                FROM extract WHERE status = 'ok'
                GROUP BY ALL ORDER BY 6 DESC
                """
            ).fetchall()
        ],
    }
    (output_dir / "validation.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )
    logger.info("Validation:\n%s", json.dumps(report, indent=2, default=str))
    return passed


def _add_destination_arguments(parser: argparse.ArgumentParser) -> None:
    """Destination flags, named like those of govscape.utils.base_argument_parser."""
    parser.add_argument(
        "--backend",
        choices=["s3", "local"],
        default=None,
        help="Where files are uploaded: s3 for Source Coop, local for a directory.",
    )
    parser.add_argument(
        "--local_base_dir", help="Destination directory for the local backend"
    )
    parser.add_argument(
        "--remote_data_dir",
        default="",
        help="Folder inside the destination, e.g. for a test upload (default: root)",
    )
    add_destination_arguments(parser)


def _destination(args: argparse.Namespace) -> DataLoader | None:
    if args.backend is None:
        return None
    try:
        return build_destination(
            args.backend,
            args.bucket_name,
            args.local_base_dir,
            route=args.route,
            region=args.region,
            endpoint_url=args.endpoint_url,
            profile=args.profile,
            credentials_from_env=args.credentials_from_env,
            instance_credentials=args.instance_credentials,
            allow_egress=args.allow_egress,
            # boto3 runs up to 10 threads per file for large multipart uploads.
            max_pool_connections=args.upload_workers * 10 + 8,
        )
    except ValueError as error:
        sys.exit(str(error))


def _uploader(args: argparse.Namespace, destination: DataLoader) -> Uploader:
    return Uploader(
        args.output_dir,
        destination,
        args.remote_data_dir,
        workers=args.upload_workers,
        delete_local=not args.keep_local,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output_dir", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    candidates_help = "Candidate parquet glob from tabular_candidates.py."

    select = subparsers.add_parser("select", help="Choose the files to fetch")
    select.add_argument("--candidates", required=True, help=candidates_help)
    select.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Only take the first N files (a uniform random sample).",
    )

    extract = subparsers.add_parser("extract", help="Fetch, check and store files")
    extract.add_argument("--candidates", required=True, help=candidates_help)
    extract.add_argument("--num_workers", type=int, default=(os.cpu_count() or 1) * 4)
    extract.add_argument("--batch_size", type=int, default=5_000)
    extract.add_argument(
        "--upload",
        action="store_true",
        help="Upload each part to the destination as soon as it is extracted.",
    )
    extract.add_argument(
        "--keep_local", action="store_true", help="Keep local copies after upload."
    )
    _add_destination_arguments(extract)

    cdx = subparsers.add_parser("cdx", help="Build the CDX files and file_stats")
    cdx.add_argument("--candidates", required=True, help=candidates_help)

    validate = subparsers.add_parser(
        "validate",
        help="Cross-check the archive; with --backend, check the destination.",
    )
    _add_destination_arguments(validate)

    upload = subparsers.add_parser("upload", help="Upload what is not yet uploaded")
    upload.add_argument(
        "--include_cdx",
        action="store_true",
        help="Also upload the two CDX files; requires a passed validation.",
    )
    upload.add_argument(
        "--keep_local", action="store_true", help="Keep local copies after upload."
    )
    _add_destination_arguments(upload)
    args = parser.parse_args(argv)
    uploading = args.command == "upload" or (args.command == "extract" and args.upload)
    if uploading and args.backend is None:
        parser.error("--backend is required to upload")
    return args


def main() -> None:
    args = parse_args()
    if args.command == "select":
        run_select(args.output_dir, args.candidates, args.max_files)
    elif args.command == "extract":
        if args.batch_size <= 0:
            sys.exit("--batch_size must be positive")
        destination = _destination(args) if args.upload else None
        uploader = _uploader(args, destination) if destination is not None else None
        run_extract(
            args.output_dir,
            args.candidates,
            args.num_workers,
            args.batch_size,
            uploader,
        )
    elif args.command == "cdx":
        run_cdx(args.output_dir, args.candidates)
    elif args.command == "validate":
        if not run_validate(args.output_dir, _destination(args), args.remote_data_dir):
            sys.exit("Validation failed; see validation.json")
    else:
        destination = _destination(args)
        assert destination is not None
        uploader = _uploader(args, destination)
        uploader.finish()
        if args.include_cdx:
            uploader.upload_cdx(args.output_dir)


if __name__ == "__main__":
    main()
