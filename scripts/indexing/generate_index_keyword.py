"""Build a keyword index of a serving directory's page text, and upload it to the
serving directory's index_keyword directory once it's finished.

--batch_size and --num_pages_to_process count the pipeline's text chunks, of up to
1,000 pages each. A checkpoint is kept on the local disk, next to the index, so a
restarted build adds only the remaining chunks; --restart ignores it.
"""

import json
import logging
import os
import shutil
import time
from collections.abc import Callable

from govscape.config import DataModel
from govscape.data_loader import (
    LocalDataLoader,
    RemoteDirectoryIterator,
    build_data_loader,
)
from govscape.indexing import (
    LanceDBKeywordIndex,
    LuceneKeywordIndex,
    SQLiteKeywordIndex,
    TantivyKeywordIndex,
    WhooshKeywordIndex,
)
from govscape.utils import base_argument_parser

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)

INDEX_CLASSES: dict[str, Callable] = {
    "LanceDB": LanceDBKeywordIndex,
    "SQLite": SQLiteKeywordIndex,
    "Whoosh": WhooshKeywordIndex,
    "Lucene": LuceneKeywordIndex,
    "Tantivy": TantivyKeywordIndex,
}


def read_page(name: str, contents: bytes) -> tuple[str, str, str]:
    """The text, digest and page of a <digest>/<digest>_<page>.txt file."""
    digest = os.path.basename(os.path.dirname(name))
    page = name.removesuffix(".txt").rpartition("_")[2]
    return contents.decode(errors="replace"), digest, page


def main():
    parser = base_argument_parser(description="Generate keyword index")
    parser.set_defaults(batch_size=500)
    parser.add_argument(
        "--keyword_index_type",
        choices=list(INDEX_CLASSES),
        default="Tantivy",
        help="Type of keyword index to use",
    )
    parser.add_argument(
        "--restart", action="store_true", help="Ignore an existing checkpoint"
    )
    args = parser.parse_args()

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    local_dm = DataModel(os.path.join(project_root, "data", "prod"))
    remote_dm = DataModel(args.remote_data_dir)
    local_index = local_dm.index_keyword_directory
    checkpoint_path = local_dm.checkpoint_file_path(
        f"keyword_{args.keyword_index_type}"
    )

    data_loader = build_data_loader(
        args.backend,
        args.bucket_name,
        local_base_dir=args.local_base_dir,
        profile_name=args.profile,
        endpoint_url=args.endpoint_url,
    )
    checkpoint_loader = LocalDataLoader(local_dm.data_dir)
    if args.restart or not checkpoint_loader.exists(checkpoint_path):
        checkpoint_loader.delete_object(checkpoint_path)
        shutil.rmtree(local_index, ignore_errors=True)
    index = INDEX_CLASSES[args.keyword_index_type](local_index)
    index.load_index()
    entries = index.total_entries()

    # Each checkpoint is saved before its batch is added, so if the build stopped
    # in between, the index is still at the previous one.
    if checkpoint_loader.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            state = json.load(f)
        if state["entries"] != entries:
            state = state["previous"]
        if state["entries"] != entries:
            raise RuntimeError(
                f"{local_index} doesn't match its checkpoint; rerun with --restart"
            )
        checkpoint_loader.upload_bytes(json.dumps(state).encode(), checkpoint_path)
        logging.info(f"Resuming after {entries} pages")

    times = {"download": 0.0, "keyword_indexing_time": 0.0, "upload": 0.0}
    chunks_read = 0
    with RemoteDirectoryIterator(
        data_loader,
        remote_dm.txt_directory,
        remote_checkpoint_path=checkpoint_path,
        local_checkpoint_path=checkpoint_path + ".tmp",
        local_dir=local_dm.txt_directory,
        checkpoint_loader=checkpoint_loader,
        read_file=read_page,
    ) as remote_iter:
        while not remote_iter.finished and chunks_read < args.num_pages_to_process:
            start = time.time()
            previous = {**remote_iter.checkpoint_state(), "entries": entries}
            max_keys = min(args.batch_size, args.num_pages_to_process - chunks_read)
            batch = remote_iter.download_batch(max_keys=max_keys)
            chunks_read += max_keys
            times["download"] += time.time() - start
            if not batch:
                continue

            start = time.time()
            entries += len(batch)
            remote_iter.save_checkpoint(
                {
                    **remote_iter.checkpoint_state(),
                    "entries": entries,
                    "previous": previous,
                }
            )
            index.add_batch(*zip(*batch, strict=True))
            index.save_index()
            times["keyword_indexing_time"] += time.time() - start
            logging.info(f"{entries} pages indexed; seconds so far: {times}")

    if isinstance(index, TantivyKeywordIndex):
        index.save_page_digests()

    start = time.time()
    data_loader.upload_directory(local_index, remote_dm.index_keyword_directory)
    times["upload"] = time.time() - start
    data_loader.upload_bytes(
        json.dumps({**times, "pages": entries}, indent=2).encode(),
        remote_dm.performance_file_path("keyword_index"),
    )
    logging.info(f"Uploaded the index of {entries} pages; seconds: {times}")


if __name__ == "__main__":
    main()
