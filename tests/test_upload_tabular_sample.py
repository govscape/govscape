import base64
import hashlib
import json
from pathlib import Path

import pytest

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from scripts.data_prep import source_coop
from scripts.data_prep import upload_tabular_sample as upload

BUCKET = "us-west-2.opendata.source.coop"
PREFIX = "govscape/tabular/upload-test/"
SMALL = b"a,b\n1,2\n"
# Large enough to go through a multipart upload.
LARGE = b"a,b\n" + b"1,2\n" * (3 * 1024 * 1024)


def _digest(index: int) -> str:
    return base64.b32encode(f"digest-number-{index:06d}".encode()[:20]).decode()


def _sha1(data: bytes) -> str:
    return base64.b32encode(hashlib.sha1(data).digest()).decode()


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    root = tmp_path / "archive"
    (root / "csv").mkdir(parents=True)
    (root / "tsv").mkdir()
    (root / "cdx").mkdir()
    stats, cdx = [], []
    bodies = [SMALL] * 4 + [LARGE]
    for index, body in enumerate(bodies):
        digest = _digest(index)
        (root / "csv" / f"{digest}.csv").write_bytes(body)
        stats.append(
            {
                "digest": digest,
                "format": "csv",
                "path": f"csv/{digest}.csv",
                "payload_bytes": len(body),
                "payload_sha1": _sha1(body),
            }
        )
        cdx.append({"url": f"https://x.gov/{index}.csv", "digest": digest})
    tsv_digest = _digest(99)
    (root / "tsv" / f"{tsv_digest}.tsv").write_bytes(b"a\tb\n")
    stats.append(
        {
            "digest": tsv_digest,
            "format": "tsv",
            "path": f"tsv/{tsv_digest}.tsv",
            "payload_bytes": 4,
            "payload_sha1": _sha1(b"a\tb\n"),
        }
    )
    cdx.append({"url": "https://x.gov/a.tsv", "digest": tsv_digest})
    pq.write_table(pa.Table.from_pylist(stats), tmp_path / "file_stats.parquet")
    pq.write_table(pa.Table.from_pylist(cdx), root / "cdx" / "complete_cdx.parquet")
    return root


@pytest.fixture(autouse=True)
def in_bucket_region(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run as if on an EC2 instance in the bucket's region, with a public IP."""
    metadata = {"placement/region": "us-west-2", "public-ipv4": "1.2.3.4"}
    monkeypatch.setattr(source_coop, "_instance_metadata", metadata.get)


@pytest.fixture
def s3_endpoint(moto_server: str) -> str:
    # The conftest moto server lives for the whole session; start from a clean one.
    requests.post(f"{moto_server}/moto-api/reset", timeout=10)
    client = _client(moto_server)
    client.create_bucket(
        Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": "us-west-2"}
    )
    # Public reads, like the real product bucket.
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": "*",
                "Action": "s3:GetObject",
                "Resource": f"arn:aws:s3:::{BUCKET}/*",
            }
        ],
    }
    client.put_bucket_policy(Bucket=BUCKET, Policy=json.dumps(policy))
    return moto_server


def _client(endpoint: str):
    return boto3.client("s3", endpoint_url=endpoint, region_name="us-west-2")


def _keys(endpoint: str) -> set[str]:
    listed = _client(endpoint).list_objects_v2(Bucket=BUCKET).get("Contents", [])
    return {item["Key"] for item in listed}


def _argv(archive: Path, tmp_path: Path, endpoint: str, *extra: str) -> list[str]:
    return [
        "--archive_dir",
        str(archive),
        "--bucket_name",
        "govscape/tabular",
        "--endpoint_url",
        endpoint,
        "--credentials_from_env",
        "--yes",
        "--report",
        str(tmp_path / "report.json"),
        *extra,
    ]


def test_uploads_sample_with_matching_cdx(
    archive: Path, tmp_path: Path, s3_endpoint: str
) -> None:
    argv = _argv(archive, tmp_path, s3_endpoint, "--max_files", "3")
    assert upload.main(argv) == 0

    report = json.loads((tmp_path / "report.json").read_text())
    assert report["passed"] is True
    assert report["publicly_readable"] is True
    assert report["objects_succeeded"] == 4
    assert report["listing"]["objects_listed"] == 4
    assert "testing" not in (tmp_path / "report.json").read_text()

    keys = _keys(s3_endpoint)
    assert all(key.startswith(PREFIX) for key in keys)
    assert {key for key in keys if "/cdx/" in key} == {
        f"{PREFIX}cdx/complete_cdx.parquet",
    }
    file_digests = {
        key.rsplit("/", 1)[1].rsplit(".", 1)[0]
        for key in keys
        if key.endswith((".csv", ".tsv"))
    }
    assert len(file_digests) == 3

    name = "complete_cdx.parquet"
    body = (
        _client(s3_endpoint)
        .get_object(Bucket=BUCKET, Key=f"{PREFIX}cdx/{name}")["Body"]
        .read()
    )
    (tmp_path / name).write_bytes(body)
    assert (
        set(pq.read_table(tmp_path / name, columns=["digest"]).column(0).to_pylist())
        == file_digests
    )


def test_multipart_upload_round_trips(
    archive: Path, tmp_path: Path, s3_endpoint: str
) -> None:
    assert upload.main(_argv(archive, tmp_path, s3_endpoint)) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["multipart_attempted"] == report["multipart_succeeded"] == 1
    assert report["hashes"]["files_checked"] == 6
    assert report["hashes"]["hash_mismatches"] == []
    assert any(key.endswith(".tsv") for key in _keys(s3_endpoint))


def test_dry_run_uploads_nothing(
    archive: Path, tmp_path: Path, s3_endpoint: str
) -> None:
    argv = _argv(archive, tmp_path, s3_endpoint, "--dry_run")
    assert upload.main(argv) == 0
    assert _keys(s3_endpoint) == set()
    assert not (tmp_path / "report.json").exists()


def test_declined_confirmation_uploads_nothing(
    archive: Path,
    tmp_path: Path,
    s3_endpoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("builtins.input", lambda _prompt: "no")
    argv = [arg for arg in _argv(archive, tmp_path, s3_endpoint) if arg != "--yes"]
    assert upload.main(argv) == 1
    assert _keys(s3_endpoint) == set()


def test_stops_when_sample_is_too_large(
    archive: Path, tmp_path: Path, s3_endpoint: str
) -> None:
    argv = _argv(archive, tmp_path, s3_endpoint, "--max_total_gb", "0.000001")
    with pytest.raises(SystemExit, match="max_total_gb"):
        upload.main(argv)
    assert _keys(s3_endpoint) == set()


def test_missing_local_file_stops_before_upload(
    archive: Path, tmp_path: Path, s3_endpoint: str
) -> None:
    next((archive / "csv").iterdir()).unlink()
    with pytest.raises(SystemExit, match="unusable"):
        upload.main(_argv(archive, tmp_path, s3_endpoint))
    assert _keys(s3_endpoint) == set()


def test_failed_uploads_fail_the_run(
    archive: Path, tmp_path: Path, s3_endpoint: str
) -> None:
    # Another region's bucket, which does not exist on the mock server.
    argv = _argv(
        archive, tmp_path, s3_endpoint, "--region", "eu-west-1", "--allow_egress"
    )
    assert upload.main(argv) == 1
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["passed"] is False
    assert report["objects_attempted"] == 1
    assert "NoSuchBucket" in report["failures"][0]["error"]
    assert report["listing"] == {"skipped": "nothing was uploaded"}


def test_verification_failure_is_reported_not_raised(
    archive: Path,
    tmp_path: Path,
    s3_endpoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: object) -> dict:
        raise RuntimeError("listing not supported")

    monkeypatch.setattr(upload, "verify_upload", broken)
    assert upload.main(_argv(archive, tmp_path, s3_endpoint)) == 1
    report = json.loads((tmp_path / "report.json").read_text())
    assert "listing not supported" in report["listing"]["error"]


def test_egress_is_refused_before_anything_is_uploaded(
    archive: Path,
    tmp_path: Path,
    s3_endpoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        source_coop, "_instance_metadata", {"placement/region": "us-east-2"}.get
    )
    with pytest.raises(SystemExit, match="allow_egress"):
        upload.main(_argv(archive, tmp_path, s3_endpoint, "--dry_run"))
    assert _keys(s3_endpoint) == set()


@pytest.mark.parametrize("bucket_name", ["govscape", "a/b/c", "a/"])
def test_bucket_name_must_be_account_and_product(bucket_name: str) -> None:
    with pytest.raises(SystemExit):
        upload.parse_args(["--archive_dir", ".", "--bucket_name", bucket_name])


@pytest.mark.parametrize("folder", ["", "/"])
def test_sample_refuses_the_product_root(folder: str) -> None:
    with pytest.raises(SystemExit):
        upload.parse_args(
            ["--archive_dir", ".", "--bucket_name", "a/b", "--remote_data_dir", folder]
        )


def test_objects_the_public_cannot_read_fail_the_run(
    archive: Path,
    tmp_path: Path,
    s3_endpoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(upload, "check_anonymous_read", lambda *_: 403)
    assert upload.main(_argv(archive, tmp_path, s3_endpoint)) == 1
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["publicly_readable"] is False
    assert report["passed"] is False
