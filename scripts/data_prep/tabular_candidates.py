#!/usr/bin/env python3
"""Find CSV and TSV captures in the End of Term 2024 index.

Scans the EOT-2024 CDXJ index shards, streamed from the public eot-index or read
from a local copy, for successful captures that look like CSV or TSV (declared
MIME, detected MIME, or a .csv/.tsv/.tab extension). Revisit records are kept so
that every capture of a file can be listed. Each shard is written once complete,
so an interrupted scan resumes with the shards it has not finished.

    poetry run python -m scripts.data_prep.tabular_candidates \\
        --output_dir /data/eot-tabular
"""

import argparse
import gzip
import json
import logging
import multiprocessing
import os
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import SplitResult, urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
import requests
import urllib3

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)

USER_AGENT = "govscape/0.1 (EOT tabular archive; kdeeds@cs.washington.edu)"
BUCKET_URL = "https://eotarchive.s3.amazonaws.com"
INDEX_URL = f"{BUCKET_URL}/eot-index/collections/EOT-2024/indexes/"
_S3_XML = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_SHARD_ATTEMPTS = 3

CSV_MIMES = frozenset(
    {
        "text/csv",
        "application/csv",
        "text/comma-separated-values",
        "text/x-csv",
        "application/x-csv",
        "text/x-comma-separated-values",
    }
)
TSV_MIMES = frozenset({"text/tab-separated-values", "text/tsv", "text/x-tsv"})
TSV_EXTENSIONS = frozenset({"tsv", "tab"})

# Cheap prefilter before JSON parsing. Substring checks on the lowercased line
# are ~7x faster than one case-insensitive regex alternation over these hints.
_CANDIDATE_HINTS = (b"csv", b"comma-separated", b"tsv", b"tab-separated", b".tab")

CANDIDATE_SCHEMA = pa.schema(
    [
        ("shard", pa.string()),
        ("url", pa.string()),
        ("timestamp", pa.string()),
        ("status", pa.string()),
        ("mime", pa.string()),
        ("mime_detected", pa.string()),
        ("digest", pa.string()),
        ("filename", pa.string()),
        ("offset", pa.int64()),
        ("length", pa.int64()),
        ("hostname", pa.string()),
        ("extension", pa.string()),
        ("is_revisit", pa.bool_()),
    ]
)

_MULTIPART_EXTENSIONS = (
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
    ".csv.gz",
    ".json.gz",
    ".xml.gz",
    ".html.gz",
    ".txt.gz",
)


def _split(url: str | None) -> SplitResult | None:
    """urlsplit, or None for a URL it rejects (e.g. an unbalanced "[" in the host)."""
    if not url:
        return None
    try:
        return urlsplit(url)
    except ValueError:
        return None


def extract_url_extension(url: str | None) -> str:
    """Lower-case extension of a URL's last path segment, or "unknown"."""
    parts = _split(url)
    if parts is None:
        return "unknown"
    basename = os.path.basename((parts.path or "").rstrip("/"))
    if not basename or basename in {".", ".."}:
        return "unknown"
    lower_name = basename.lower()
    for suffix in sorted(_MULTIPART_EXTENSIONS, key=len, reverse=True):
        if lower_name.endswith(suffix):
            return suffix.lstrip(".")
    if lower_name.endswith(".") or "." not in basename:
        return "unknown"
    return os.path.splitext(basename)[1].lstrip(".").lower() or "unknown"


def _hostname(url: str | None) -> str:
    parts = _split(url)
    if parts is None:
        return ""
    return parts.netloc.lower().split(":", 1)[0]


def int_or_none(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return None


def parse_candidate(raw_line: bytes, shard: str = "") -> dict | None:
    """Return a candidate row if this CDXJ line is a successful CSV-like capture."""
    lowered = raw_line.lower()
    if not any(hint in lowered for hint in _CANDIDATE_HINTS):
        return None
    parts = raw_line.split(b" ", 2)
    if len(parts) < 3:
        return None
    try:
        data = json.loads(parts[2])
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None

    url = data.get("url")
    mime = (data.get("mime") or "").strip().lower()
    mime_detected = (data.get("mime-detected") or "").strip().lower()
    extension = extract_url_extension(url)
    is_revisit = mime == "warc/revisit"
    is_csv_like = (
        mime in CSV_MIMES | TSV_MIMES
        or mime_detected in CSV_MIMES | TSV_MIMES
        or extension == "csv"
        or extension in TSV_EXTENSIONS
    )
    # Revisits carry status "-" or the original status; keep them for capture counts.
    status = str(data.get("status") or "").strip()
    if not is_csv_like or (status != "200" and not is_revisit):
        return None

    return {
        "shard": shard,
        "url": url,
        "timestamp": parts[1].decode("ascii", errors="replace"),
        "status": status,
        "mime": mime or None,
        "mime_detected": mime_detected or None,
        "digest": data.get("digest"),
        "filename": data.get("filename"),
        "offset": int_or_none(data.get("offset")),
        "length": int_or_none(data.get("length")),
        "hostname": _hostname(url),
        "extension": extension,
        "is_revisit": is_revisit,
    }


def list_index_shards(index_url: str = INDEX_URL) -> list[str]:
    """URLs of the *.cdxj.gz shards under a prefix of a public S3 bucket."""
    parts = urlsplit(index_url)
    bucket_url = f"{parts.scheme}://{parts.netloc}/"
    params = {"list-type": "2", "prefix": parts.path.lstrip("/")}
    shards: list[str] = []
    while True:
        response = requests.get(bucket_url, params=params, timeout=60)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        keys = (key.text or "" for key in root.iterfind("s3:Contents/s3:Key", _S3_XML))
        shards.extend(bucket_url + key for key in keys if key.endswith(".cdxj.gz"))
        token = root.findtext("s3:NextContinuationToken", namespaces=_S3_XML)
        if not token:
            return sorted(shards)
        params["continuation-token"] = token


@contextmanager
def _open_shard(source: str) -> Iterator[gzip.GzipFile]:
    if not source.startswith(("http://", "https://")):
        with gzip.open(source, "rb") as handle:
            yield handle
        return
    with requests.get(
        source, headers={"user-agent": USER_AGENT}, stream=True, timeout=(10, 300)
    ) as response:
        response.raise_for_status()
        with gzip.GzipFile(fileobj=response.raw) as handle:
            yield handle


def _read_candidates(source: str, shard: str) -> tuple[list[dict], int]:
    rows: list[dict] = []
    scanned = 0
    with _open_shard(source) as handle:
        for raw_line in handle:
            scanned += 1
            candidate = parse_candidate(raw_line, shard)
            if candidate is not None:
                rows.append(candidate)
    return rows, scanned


def _scan_shard(args: tuple[str, str]) -> tuple[str, int, int]:
    source, output_dir = args
    shard = Path(urlsplit(source).path).name
    output_path = Path(output_dir) / f"{shard.removesuffix('.cdxj.gz')}.parquet"
    if output_path.exists():
        meta = json.loads(output_path.with_suffix(".json").read_text())
        return shard, meta["scanned_records"], meta["candidates"]

    # A streamed shard is a multi-GB download; a dropped connection or a truncated
    # gzip stream restarts that shard, since nothing is written until it completes.
    for attempt in range(1, _SHARD_ATTEMPTS + 1):
        try:
            rows, scanned = _read_candidates(source, shard)
            break
        except (
            requests.RequestException,
            urllib3.exceptions.HTTPError,
            OSError,
            EOFError,
        ) as error:
            if attempt == _SHARD_ATTEMPTS:
                raise
            logger.warning(
                "%s: attempt %d failed (%s); retrying", shard, attempt, error
            )
            time.sleep(30 * attempt)

    part_path = output_path.with_suffix(".parquet.part")
    pq.write_table(pa.Table.from_pylist(rows, schema=CANDIDATE_SCHEMA), part_path)
    output_path.with_suffix(".json").write_text(
        json.dumps({"scanned_records": scanned, "candidates": len(rows)}) + "\n"
    )
    os.replace(part_path, output_path)
    return shard, scanned, len(rows)


def run_candidates(shards: list[str], output_dir: Path, num_workers: int) -> None:
    candidate_dir = output_dir / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    if not shards:
        raise FileNotFoundError("No *.cdxj.gz index shards found")
    logger.info("Scanning %d shards with %d workers", len(shards), num_workers)
    total_scanned = total_candidates = 0
    with multiprocessing.get_context("spawn").Pool(num_workers) as pool:
        for shard, scanned, found in pool.imap_unordered(
            _scan_shard, [(source, str(candidate_dir)) for source in shards]
        ):
            total_scanned += scanned
            total_candidates += found
            logger.info("%s: %d records, %d candidates", shard, scanned, found)
    logger.info(
        "Done: %d records scanned, %d candidates", total_scanned, total_candidates
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Writes candidates/{shard}.parquet (and a .json summary) under this.",
    )
    parser.add_argument(
        "--index_url",
        default=INDEX_URL,
        help=f"Public S3 prefix whose *.cdxj.gz shards are streamed (default: "
        f"{INDEX_URL})",
    )
    parser.add_argument(
        "--shard_dir",
        type=Path,
        default=None,
        help="Read *.cdxj.gz shards from this local directory instead.",
    )
    parser.add_argument(
        "--max_shards",
        type=int,
        default=None,
        help="Only scan the first N shards (useful for testing).",
    )
    parser.add_argument(
        "--num_workers", type=int, default=max(1, (os.cpu_count() or 2) - 1)
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    shards = (
        sorted(str(path) for path in args.shard_dir.glob("*.cdxj.gz"))
        if args.shard_dir
        else list_index_shards(args.index_url)
    )
    run_candidates(shards[: args.max_shards], args.output_dir, args.num_workers)


if __name__ == "__main__":
    main()
