#!/usr/bin/env python3
"""Upload a small sample of the tabular export to Source Coop, to test the route.

Sends up to --max_files CSVs and TSVs plus the matching subsets of the CDX files from
an export_tabular_archive archive directory, into {remote_data_dir}/ inside the
product, by the same route and with the same egress check as export_tabular_archive
(see scripts/data_prep/source_coop.py). It then checks that every object arrived,
re-downloads a few to compare their hashes, and writes a report.

Credentials are never taken from the command line, printed or saved. Without
--profile, --instance_credentials or --credentials_from_env the script asks for
them with hidden prompts.

    poetry run python -m scripts.data_prep.upload_tabular_sample \\
        --archive_dir /data/trial/export/archive \\
        --bucket_name govscape/eota-tabular-archive --dry_run
"""

import argparse
import json
import logging
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import requests
from boto3.s3.transfer import TransferConfig

from scripts.data_prep.export_tabular_archive import CDX_FILES, base32_sha1
from scripts.data_prep.source_coop import (
    add_destination_arguments,
    check_egress,
    list_sizes,
    make_session,
    resolve_target,
    target_client,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)

_MULTIPART_THRESHOLD = 8 * 1024 * 1024


def choose_files(archive_dir: Path, max_files: int, max_file_mb: int) -> list[dict]:
    """A reproducible sample of files, each small enough to keep the test cheap."""
    stats = archive_dir.parent / "file_stats.parquet"
    columns = ("digest", "path", "payload_bytes", "payload_sha1")
    rows = duckdb.sql(
        f"""
        SELECT {", ".join(columns)} FROM read_parquet('{stats}')
        WHERE format IN ('csv', 'tsv') AND payload_bytes <= {max_file_mb * 1024 * 1024}
        ORDER BY hash(digest), digest
        LIMIT {max_files}
        """
    ).fetchall()
    return [dict(zip(columns, row, strict=True)) for row in rows]


def check_local_files(archive_dir: Path, files: list[dict]) -> list[str]:
    problems = []
    for file in files:
        path = archive_dir / file["path"]
        if not path.is_file():
            problems.append(f"missing: {path}")
        elif path.stat().st_size != file["payload_bytes"]:
            problems.append(f"wrong size: {path}")
    return problems


def write_cdx_subset(archive_dir: Path, files: list[dict], output_dir: Path) -> None:
    """Write each CDX file limited to the sampled digests."""
    con = duckdb.connect()
    digests = duckdb.sql(
        "SELECT unnest($d) AS digest", params={"d": [f["digest"] for f in files]}
    )
    con.register("sampled", digests.to_arrow_table())
    for name in CDX_FILES:
        source = archive_dir / "cdx" / name
        if not source.exists():
            continue
        con.execute(
            f"""
            COPY (
                SELECT t.* FROM read_parquet('{source}') t
                SEMI JOIN sampled USING (digest)
            ) TO '{output_dir / name}' (FORMAT parquet, COMPRESSION snappy)
            """
        )


def upload_one(client, bucket: str, key: str, path: Path) -> dict:
    size = path.stat().st_size
    result = {"key": key, "bytes": size, "multipart": size >= _MULTIPART_THRESHOLD}
    started = time.monotonic()
    try:
        client.upload_file(
            str(path),
            bucket,
            key,
            Config=TransferConfig(
                multipart_threshold=_MULTIPART_THRESHOLD,
                multipart_chunksize=_MULTIPART_THRESHOLD,
                max_concurrency=4,
            ),
        )
    # Any failure is recorded per file, so one bad upload still gives a full report.
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"[:500]
    result["seconds"] = round(time.monotonic() - started, 3)
    return result


def verify_upload(client, bucket: str, root: str, uploaded: dict[str, int]) -> dict:
    """Check every expected object is listed under `root` with the right size."""
    listed = list_sizes(client, bucket, f"{root}/")
    return {
        "objects_listed": len(listed),
        "missing": sorted(uploaded.keys() - listed.keys()),
        "wrong_size": sorted(
            key
            for key, size in uploaded.items()
            if key in listed and listed[key] != size
        ),
    }


def verify_hashes(
    client, bucket: str, root: str, files: list[dict], count: int
) -> dict:
    """Download a few objects and compare them to the hash in file_stats."""
    mismatched = []
    for file in files[:count]:
        key = f"{root}/{file['path']}"
        body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        if base32_sha1(body) != file["payload_sha1"]:
            mismatched.append(key)
    return {"files_checked": min(count, len(files)), "hash_mismatches": mismatched}


def _report_errors(check, *args) -> dict:
    """Run a verification step, keeping a failure in the report instead of crashing."""
    try:
        return check(*args)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"[:500]}


def check_anonymous_read(endpoint: str, bucket: str, key: str) -> int | None:
    """HTTP status of an unsigned read, to show whether the upload is already public."""
    try:
        response = requests.get(
            f"{endpoint}/{bucket}/{key}", headers={"Range": "bytes=0-99"}, timeout=30
        )
    except requests.RequestException:
        return None
    return response.status_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--archive_dir",
        type=Path,
        required=True,
        help="archive/ directory of an export_tabular_archive run.",
    )
    parser.add_argument(
        "--remote_data_dir",
        default="upload-test",
        help="Folder inside the product, keeping the test apart from the real layout.",
    )
    parser.add_argument("--max_files", type=int, default=1000)
    parser.add_argument(
        "--max_file_mb", type=int, default=64, help="Leave out files larger than this."
    )
    parser.add_argument(
        "--max_total_gb",
        type=float,
        default=2.0,
        help="Stop before uploading if the sample is larger than this.",
    )
    parser.add_argument("--verify_sample", type=int, default=20)
    parser.add_argument(
        "--report", type=Path, default=Path("source_coop_upload_test_report.json")
    )
    parser.add_argument(
        "--dry_run", action="store_true", help="Show the plan and upload nothing."
    )
    parser.add_argument("--yes", action="store_true", help="Skip the confirmation.")
    add_destination_arguments(parser)
    args = parser.parse_args(argv)
    try:
        args.target = resolve_target(
            args.route, args.bucket_name or "", args.region, args.endpoint_url
        )
    except ValueError as error:
        parser.error(str(error))
    args.remote_data_dir = args.remote_data_dir.strip("/")
    if not args.remote_data_dir:
        parser.error(
            "--remote_data_dir must name a folder: the product root holds the "
            "published archive and its CDX files"
        )
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    files = choose_files(args.archive_dir, args.max_files, args.max_file_mb)
    if not files:
        sys.exit("No CSV or TSV files found to upload")
    if problems := check_local_files(args.archive_dir, files):
        sys.exit(
            f"{len(problems)} local files are unusable, e.g. {problems[0]}. "
            "`extract --upload` deletes local copies; export a sample with "
            "--keep_local (KEEP_LOCAL=1 for run_tabular_archive.sh) first."
        )

    total_bytes = sum(file["payload_bytes"] for file in files)
    multipart = sum(file["payload_bytes"] >= _MULTIPART_THRESHOLD for file in files)
    target = args.target
    bucket, root = target.bucket, f"{target.prefix}{args.remote_data_dir}"
    logger.info(
        "Plan: %d files (%d large enough for multipart) plus the matching CDX "
        "subsets, %.1f MB, to s3://%s/%s/ via %s (%s route). Objects on Source "
        "Coop may be publicly readable as soon as they are uploaded.",
        len(files),
        multipart,
        total_bytes / 1e6,
        bucket,
        root,
        target.endpoint_url,
        target.route,
    )
    if total_bytes > args.max_total_gb * 1e9:
        sys.exit(f"Sample exceeds --max_total_gb {args.max_total_gb}")
    try:
        check_egress(target, args.allow_egress)
    except ValueError as error:
        sys.exit(str(error))
    if args.dry_run:
        logger.info("Dry run: nothing uploaded.")
        return 0
    if not args.yes and input("Upload these? Type yes: ").strip() != "yes":
        logger.info("Cancelled.")
        return 1

    try:
        session = make_session(
            args.profile,
            args.credentials_from_env,
            args.instance_credentials,
            prompt=True,
        )
        # Each worker can run several parts of a multipart upload at once.
        client = target_client(target, session, args.upload_workers * 4 + 2)
    except ValueError as error:
        sys.exit(str(error))
    with tempfile.TemporaryDirectory() as tmp:
        cdx_dir = Path(tmp)
        write_cdx_subset(args.archive_dir, files, cdx_dir)
        uploads = [
            (f"{root}/{file['path']}", args.archive_dir / file["path"])
            for file in files
        ] + [
            (f"{root}/cdx/{path.name}", path)
            for path in sorted(cdx_dir.glob("*.parquet"))
        ]
        started = time.monotonic()
        # One upload first, so wrong credentials or IDs stop the run immediately.
        results = [upload_one(client, bucket, *uploads[0])]
        if "error" in results[0]:
            logger.error("First upload failed: %s", results[0]["error"])
        else:
            with ThreadPoolExecutor(args.upload_workers) as pool:
                results += pool.map(
                    lambda item: upload_one(client, bucket, *item), uploads[1:]
                )
        seconds = time.monotonic() - started

    failures = [result for result in results if "error" in result]
    succeeded = {r["key"]: r["bytes"] for r in results if "error" not in r}
    listing = hashes = {"skipped": "nothing was uploaded"}
    if succeeded:
        listing = _report_errors(verify_upload, client, bucket, root, succeeded)
        hashes = _report_errors(
            verify_hashes,
            client,
            bucket,
            root,
            [file for file in files if f"{root}/{file['path']}" in succeeded],
            args.verify_sample,
        )
    report = {
        "destination": f"s3://{bucket}/{root}/",
        "route": target.route,
        "endpoint": target.endpoint_url,
        "objects_attempted": len(results),
        "objects_succeeded": len(succeeded),
        "bytes_uploaded": sum(succeeded.values()),
        "seconds": round(seconds, 1),
        "objects_per_second": round(len(results) / seconds, 1) if seconds else None,
        "multipart_attempted": sum(result["multipart"] for result in results),
        "multipart_succeeded": sum(
            result["multipart"] and "error" not in result for result in results
        ),
        "failures": failures,
        "listing": listing,
        "hashes": hashes,
        "anonymous_read_status": (
            check_anonymous_read(target.endpoint_url, bucket, next(iter(succeeded)))
            if succeeded
            else None
        ),
    }
    # Objects written by another account can end up unreadable to the public,
    # depending on the bucket's ownership settings; the product must be public.
    report["publicly_readable"] = report["anonymous_read_status"] in (200, 206)
    report["passed"] = bool(succeeded) and not (
        not report["publicly_readable"]
        or failures
        or "error" in listing
        or "error" in hashes
        or listing.get("missing")
        or listing.get("wrong_size")
        or hashes.get("hash_mismatches")
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Report written to %s:\n%s",
        args.report,
        json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=2),
    )
    outcome = "PASSED" if report["passed"] else "FAILED"
    logger.info("%s: %d failed uploads", outcome, len(failures))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
