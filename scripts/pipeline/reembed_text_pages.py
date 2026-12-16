"""Recomputes the text embeddings of listed pages in place.

--pages_file is a parquet file with a row per page to re-embed: digest, page,
txt_chunk and embeddings_chunk (the keys, under --remote_data_dir, of the chunk
archives holding the page's text and embedding), e.g. the pages whose embeddings
were truncated. Each embeddings chunk is downloaded with its text chunk, the
listed pages are embedded again, and the chunk is rewritten with the same
members in the same order and uploaded to the same key, so readers see the new
embeddings in place of the old.

The chunks are dealt out across servers like the pipeline's shards. Each server
works through its chunks in order, a group at a time, and checkpoints how many
it has finished, so it resumes where it left off.
"""

import io
import json
import logging
import os
import shutil
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from govscape.config import DataModel
from govscape.data_loader import DataLoader, build_data_loader
from govscape.processing.text_embedding_stage import build_text_model
from govscape.utils import base_argument_parser


@dataclass
class Chunk:
    embeddings_key: str
    txt_key: str
    # Member names in the embeddings chunk, e.g. {digest}/{digest}_{page}.npy.
    members: list[str]
    embeddings_tar: bytes = b""
    texts: list[str] | None = None


def _read_text(data: bytes) -> str:
    # The same decoding and newline handling as read_txt_file's open().
    return io.TextIOWrapper(io.BytesIO(data)).read()


def _download(data_loader: DataLoader, key: str, tmp_dir: str) -> bytes:
    path = os.path.join(tmp_dir, os.path.basename(key))
    data_loader.download_file(key, path)
    with open(path, "rb") as f:
        data = f.read()
    os.remove(path)
    return data


def fetch(data_loader: DataLoader, remote_dm: DataModel, chunk: Chunk, tmp_dir: str):
    """Downloads the chunk's embeddings archive and the listed pages' texts."""
    chunk.embeddings_tar = _download(
        data_loader, os.path.join(remote_dm.data_dir, chunk.embeddings_key), tmp_dir
    )
    txt_tar = _download(
        data_loader, os.path.join(remote_dm.data_dir, chunk.txt_key), tmp_dir
    )
    wanted = {member.removesuffix(".npy") + ".txt" for member in chunk.members}
    texts = {}
    with tarfile.open(fileobj=io.BytesIO(txt_tar), mode="r:gz") as tar:
        for info in tar:
            if info.name in wanted:
                file = tar.extractfile(info)
                assert file is not None
                texts[info.name] = _read_text(file.read())
    missing = wanted - texts.keys()
    if missing:
        raise ValueError(
            f"{chunk.txt_key} lacks {len(missing)} page(s), e.g. {min(missing)}"
        )
    chunk.texts = [texts[m.removesuffix(".npy") + ".txt"] for m in chunk.members]
    return chunk


def rewrite(chunk: Chunk, embeddings: np.ndarray) -> bytes:
    """The chunk's archive with the listed members' embeddings replaced."""
    replacements = {}
    for member, embedding in zip(chunk.members, embeddings, strict=True):
        buffer = io.BytesIO()
        np.save(buffer, embedding)
        replacements[member] = buffer.getvalue()
    out = io.BytesIO()
    replaced = 0
    with (
        tarfile.open(fileobj=io.BytesIO(chunk.embeddings_tar), mode="r:gz") as src,
        tarfile.open(fileobj=out, mode="w:gz") as dst,
    ):
        for info in src:
            data = replacements.get(info.name)
            if data is None:
                file = src.extractfile(info)
                dst.addfile(info, file)
                continue
            info.size = len(data)
            dst.addfile(info, io.BytesIO(data))
            replaced += 1
    if replaced != len(replacements):
        raise ValueError(
            f"{chunk.embeddings_key} has {replaced} of the "
            f"{len(replacements)} listed pages"
        )
    return out.getvalue()


def upload(
    data_loader: DataLoader,
    remote_dm: DataModel,
    chunk: Chunk,
    data: bytes,
    tmp_dir: str,
):
    path = os.path.join(tmp_dir, os.path.basename(chunk.embeddings_key))
    with open(path, "wb") as f:
        f.write(data)
    data_loader.upload_file(
        path, os.path.join(remote_dm.data_dir, chunk.embeddings_key)
    )
    os.remove(path)


def load_chunks(path: str, server_id: int, num_servers: int) -> list[Chunk]:
    """This server's chunks, in order, with the pages to re-embed in each."""
    table = pq.read_table(
        path, columns=["digest", "page", "txt_chunk", "embeddings_chunk"]
    )
    all_chunks = sorted(pc.unique(table["embeddings_chunk"]).to_pylist())
    mine = all_chunks[server_id::num_servers]
    table = table.filter(pc.is_in(table["embeddings_chunk"], value_set=pa.array(mine)))
    members: dict[str, list[str]] = {key: [] for key in mine}
    txt_keys: dict[str, str] = {}
    for digest, page, txt_key, key in zip(
        *(
            table[c].to_pylist()
            for c in ("digest", "page", "txt_chunk", "embeddings_chunk")
        ),
        strict=True,
    ):
        members[key].append(f"{digest}/{digest}_{page}.npy")
        txt_keys[key] = txt_key
    return [Chunk(key, txt_keys[key], members[key]) for key in mine]


def main():
    parser = base_argument_parser(description="Re-embed listed pages' text in place")
    parser.add_argument(
        "--pages_file",
        required=True,
        help="Key, under --remote_data_dir, of the parquet list of pages",
    )
    parser.add_argument("--text_model_type", default="Qwen3vLLM")
    parser.add_argument("--num_servers", type=int, default=1)
    parser.add_argument("--server_id", type=int, default=0)
    parser.add_argument(
        "--chunks_per_group",
        type=int,
        default=16,
        help="Chunks embedded together, and checkpointed together",
    )
    parser.add_argument(
        "--max_chunks",
        type=int,
        default=None,
        help="Stop after this many chunks (e.g. for a pilot)",
    )
    parser.add_argument("--io_workers", type=int, default=32)
    args = parser.parse_args()

    remote_dm = DataModel(args.remote_data_dir)
    data_loader = build_data_loader(
        args.backend,
        args.bucket_name,
        local_base_dir=args.local_base_dir,
        profile_name=args.profile,
        endpoint_url=args.endpoint_url,
    )
    work_dir = tempfile.mkdtemp(prefix="reembed_")
    try:
        stem = os.path.splitext(os.path.basename(args.pages_file))[0]
        job_name = f"reembed_{stem}_{args.server_id}"
        remote_checkpoint = remote_dm.checkpoint_file_path(job_name)
        local_checkpoint = os.path.join(work_dir, "checkpoint.json")
        done = 0
        if data_loader.exists(remote_checkpoint):
            data_loader.download_file(remote_checkpoint, local_checkpoint)
            with open(local_checkpoint) as f:
                done = json.load(f)["chunks_done"]

        pages_path = os.path.join(work_dir, "pages.parquet")
        data_loader.download_file(
            os.path.join(remote_dm.data_dir, args.pages_file), pages_path
        )
        chunks = load_chunks(pages_path, args.server_id, args.num_servers)
        total = len(chunks)
        end = total if args.max_chunks is None else min(total, done + args.max_chunks)
        logging.info(
            f"{total} chunks for this server, {done} already done; doing {end - done}"
        )

        def save_checkpoint(chunks_done: int):
            with open(local_checkpoint, "w") as f:
                json.dump({"chunks_done": chunks_done, "chunks_total": total}, f)
            data_loader.upload_file(local_checkpoint, remote_checkpoint)

        model = build_text_model(args.text_model_type)
        groups = [
            chunks[i : min(i + args.chunks_per_group, end)]
            for i in range(done, end, args.chunks_per_group)
        ]

        # While the GPU embeds one group, the next is downloaded and the previous
        # rewritten and uploaded. A group's checkpoint is only saved once all of
        # it is uploaded, and groups are uploaded in order.
        with (
            ThreadPoolExecutor(args.io_workers) as io_pool,
            ThreadPoolExecutor(1) as fetcher,
            ThreadPoolExecutor(1) as uploader,
        ):

            def fetch_group(group):
                return list(
                    io_pool.map(
                        lambda c: fetch(data_loader, remote_dm, c, work_dir), group
                    )
                )

            def upload_group(group, embeddings):
                offsets = np.cumsum([0] + [len(c.members) for c in group])
                list(
                    io_pool.map(
                        lambda i: upload(
                            data_loader,
                            remote_dm,
                            group[i],
                            rewrite(group[i], embeddings[offsets[i] : offsets[i + 1]]),
                            work_dir,
                        ),
                        range(len(group)),
                    )
                )

            next_fetch = fetcher.submit(fetch_group, groups[0]) if groups else None
            pending = None
            position = done
            for i in range(len(groups)):
                assert next_fetch is not None
                group = next_fetch.result()
                if i + 1 < len(groups):
                    next_fetch = fetcher.submit(fetch_group, groups[i + 1])
                texts = [text for chunk in group for text in chunk.texts or []]
                embeddings = model.encode_text_batch(texts)
                if pending is not None:
                    pending.result()
                    save_checkpoint(position)
                position += len(group)
                pending = uploader.submit(upload_group, group, embeddings)
                logging.info(
                    f"Group {i + 1}/{len(groups)}: {len(texts)} pages embedded, "
                    f"through chunk {position}/{total}"
                )
            if pending is not None:
                pending.result()
                save_checkpoint(position)
        logging.info(f"Done: {position}/{total} chunks")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    main()
