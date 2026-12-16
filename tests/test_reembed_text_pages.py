import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

import pyarrow as pa
import pyarrow.parquet as pq

from govscape.data_loader import LocalDataLoader
from scripts.pipeline import reembed_text_pages

PAGES = {"AAAA": 3, "BBBB": 2, "CCCC": 2}  # digest -> page count


class FakeModel:
    d = 4

    def encode_text_batch(self, texts):
        return np.array([[len(text)] * self.d for text in texts], dtype=np.float32)


def _members(remote: Path, prefix: str) -> dict[str, dict[str, bytes]]:
    """Each chunk's key (under prod-serving/) and its members' bytes."""
    chunks = {}
    for path in sorted((remote / "prod-serving" / prefix).glob("chunk_*.tar.gz")):
        with tarfile.open(path, "r:gz") as tar:
            chunks[f"{prefix}/{path.name}"] = {
                info.name: tar.extractfile(info).read()  # type: ignore[union-attr]
                for info in tar
            }
    return chunks


def _run(remote: Path, monkeypatch, *extra: str) -> None:
    monkeypatch.setattr(reembed_text_pages, "build_text_model", lambda _: FakeModel())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reembed_text_pages.py",
            "--backend=local",
            f"--local_base_dir={remote}",
            "--remote_data_dir=prod-serving/",
            "--pages_file=pages.parquet",
            "--chunks_per_group=1",
            *extra,
        ],
    )
    reembed_text_pages.main()


def test_reembed_text_pages(tmp_path: Path, monkeypatch) -> None:
    local, remote = tmp_path / "local", tmp_path / "remote"
    loader = LocalDataLoader(base_dir=str(remote))
    for digest, num_pages in PAGES.items():
        for page in range(num_pages):
            txt = local / "txt" / digest / f"{digest}_{page}.txt"
            txt.parent.mkdir(parents=True, exist_ok=True)
            txt.write_text("x" * (10 + page) + f" {digest}")
            npy = local / "embeddings" / digest / f"{digest}_{page}.npy"
            npy.parent.mkdir(parents=True, exist_ok=True)
            np.save(npy, np.zeros(FakeModel.d, dtype=np.float32))
    for prefix in ("txt", "embeddings"):
        loader.upload_directory(
            str(local / prefix), f"prod-serving/{prefix}", compress=True, chunk_size=3
        )
    txt_chunks = _members(remote, "txt")
    embedding_chunks = _members(remote, "embeddings")
    txt_chunk_of = {
        name.removesuffix(".txt"): key
        for key, members in txt_chunks.items()
        for name in members
    }
    embedding_chunk_of = {
        name.removesuffix(".npy"): key
        for key, members in embedding_chunks.items()
        for name in members
    }
    # Re-embed one page in each of two chunks, and two pages of a third.
    wanted = [("AAAA", 0), ("AAAA", 2), ("BBBB", 1), ("CCCC", 1)]
    rows = [
        {
            "digest": digest,
            "page": page,
            "txt_chunk": txt_chunk_of[f"{digest}/{digest}_{page}"],
            "embeddings_chunk": embedding_chunk_of[f"{digest}/{digest}_{page}"],
        }
        for digest, page in wanted
    ]
    pq.write_table(pa.Table.from_pylist(rows), remote / "prod-serving/pages.parquet")

    # A pilot of one chunk, then the rest, resumed from the checkpoint.
    _run(remote, monkeypatch, "--max_chunks=1")
    checkpoint = remote / "prod-serving/checkpoints/reembed_pages_0_checkpoint.json"
    assert json.loads(checkpoint.read_text())["chunks_done"] == 1
    _run(remote, monkeypatch)
    assert json.loads(checkpoint.read_text()) == {
        "chunks_done": len({row["embeddings_chunk"] for row in rows}),
        "chunks_total": len({row["embeddings_chunk"] for row in rows}),
    }

    after = _members(remote, "embeddings")
    assert after.keys() == embedding_chunks.keys()
    for key, members in after.items():
        assert list(members) == list(embedding_chunks[key])  # Same members, order.
        for name, data in members.items():
            vector = np.load(io.BytesIO(data))
            digest, number = name.removesuffix(".npy").split("/")[1].rsplit("_", 1)
            if (digest, int(number)) in wanted:
                expected = len("x" * (10 + int(number)) + f" {digest}")
                assert np.array_equal(vector, np.full(FakeModel.d, expected))
            else:
                assert data == embedding_chunks[key][name]  # Untouched.
