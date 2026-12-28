import os
import time
import uuid
from pathlib import Path

import pytest

import boto3

from scripts.serving.run_gunicorn import download_indices
from scripts.serving.start_api_server import _get_arg_parser

INDEX_FILES = [
    "index/ivfpq.index",
    "index/digest_rows.lmdb/data.mdb",
    "index_img_pg/ivfpq.index",
    "index_keyword/tantivy/meta.json",
    "index_metadata/metadata.db",
]


def _inodes(local_dir: Path) -> dict[str, int]:
    return {name: os.stat(local_dir / name).st_ino for name in INDEX_FILES}


@pytest.fixture
def serving_bucket(moto_server: str):
    client = boto3.client("s3", endpoint_url=moto_server)
    bucket = f"test-bucket-{uuid.uuid4().hex[:12]}"
    client.create_bucket(Bucket=bucket)
    for name in [*INDEX_FILES, "embeddings/chunk_0.tar.gz"]:
        client.put_object(Bucket=bucket, Key=f"repo/serving/{name}", Body=b"old")
    return client, bucket


def test_download_indices_skips_current_files(
    serving_bucket, moto_server: str, tmp_path: Path
) -> None:
    client, bucket = serving_bucket
    args = _get_arg_parser().parse_args(
        [
            *("--backend", "s3", "--bucket_name", f"{bucket}/repo/"),
            *("--endpoint_url", moto_server, "--remote_data_directory", "serving"),
            *("--local_data_directory", str(tmp_path)),
        ]
    )

    download_indices(args)
    assert all((tmp_path / name).read_bytes() == b"old" for name in INDEX_FILES)
    assert not (tmp_path / "embeddings").exists()

    # Downloads replace files, so a file that keeps its inode was skipped.
    before = _inodes(tmp_path)
    download_indices(args)
    assert _inodes(tmp_path) == before

    # The new file has the same size; S3 modification times are in seconds.
    time.sleep(1.1)
    updated = "index/ivfpq.index"
    client.put_object(Bucket=bucket, Key=f"repo/serving/{updated}", Body=b"new")
    download_indices(args)
    assert (tmp_path / updated).read_bytes() == b"new"
    after = _inodes(tmp_path)
    assert [name for name in INDEX_FILES if after[name] != before[name]] == [updated]
