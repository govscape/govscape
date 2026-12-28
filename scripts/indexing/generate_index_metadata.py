"""Build a metadata index of a serving directory's PDFs and their crawls, and
upload it to the serving directory's index_metadata directory once it's finished.

--batch_size and --num_pages_to_process count the pipeline's metadata chunks, of up
to 1,000 PDFs each. The PDFs are gathered in a local DuckDB table and joined with
the CDX once. An interrupted build starts again, but keeps the downloaded CDX.
"""

import json
import logging
import os
import shutil

import duckdb
import pyarrow as pa

from govscape.config import PDF_ARCHIVE_CDX_KEY, DataModel
from govscape.data_loader import (
    LocalDataLoader,
    RemoteDirectoryIterator,
    build_data_loader,
)
from govscape.indexing import DuckDBMetadataIndex, SQLiteMetadataIndex
from govscape.utils import base_argument_parser, extract_subdomain

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)

CRAWLS_PER_BATCH = 100_000

PDFS_SCHEMA = pa.schema(
    {"digest": pa.string(), "page_count": pa.int64(), "pretty_name": pa.string()}
)


def read_metadata(name: str, contents: bytes) -> dict | None:
    """The index's fields from a <digest>/metadata.json file."""
    try:
        metadata = json.loads(contents)
    except ValueError as error:
        logging.warning(f"Error reading {name}: {error}")
        return None
    return {
        "digest": os.path.basename(os.path.dirname(name)),
        "page_count": metadata.get("num_pages"),
        "pretty_name": metadata.get("pretty_name", ""),
        "page_images": metadata.get("page_images"),
    }


def main():
    parser = base_argument_parser(description="Generate metadata index")
    parser.set_defaults(batch_size=500)
    parser.add_argument(
        "--cdx_parquet_key",
        default=PDF_ARCHIVE_CDX_KEY,
        help="Key of the CDX parquet file within the PDF archive",
    )
    parser.add_argument(
        "--index_type",
        choices=["SQLite", "DuckDB"],
        default="SQLite",
        help="Type of index to create",
    )
    args = parser.parse_args()

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    local_dm = DataModel(os.path.join(project_root, "data", "prod"))
    remote_dm = DataModel(args.remote_data_dir)
    local_index = local_dm.index_metadata_directory
    build_dir = os.path.join(local_dm.data_dir, "metadata_build")
    cdx_path = os.path.join(local_dm.data_dir, "CDX", "cdx_metadata.parquet")

    data_loader = build_data_loader(
        args.backend,
        args.bucket_name,
        local_base_dir=args.local_base_dir,
        profile_name=args.profile,
        endpoint_url=args.endpoint_url,
    )
    pdf_data_loader = build_data_loader(
        args.backend,
        args.pdf_bucket_name,
        local_base_dir=args.local_base_dir,
        profile_name=args.pdf_profile,
        endpoint_url=args.endpoint_url,
    )
    if not os.path.exists(cdx_path):
        logging.info("Downloading the CDX")
        pdf_data_loader.download_file(args.cdx_parquet_key, cdx_path)

    for directory in (local_index, build_dir):
        shutil.rmtree(directory, ignore_errors=True)
        os.makedirs(directory)
    index: SQLiteMetadataIndex | DuckDBMetadataIndex
    if args.index_type == "SQLite":
        index = SQLiteMetadataIndex(local_index)
    else:
        index = DuckDBMetadataIndex(local_index)
    index.build_index()

    # On disk, so that DuckDB can spill the join there too.
    con = duckdb.connect(os.path.join(build_dir, "pdfs.duckdb"))
    con.execute(
        "CREATE TABLE pdfs (digest VARCHAR, page_count BIGINT, pretty_name VARCHAR)"
    )
    # The checkpoint is never saved: the build always starts from the first chunk.
    checkpoint_path = os.path.join(build_dir, "checkpoint.json")
    chunks_read = 0
    with RemoteDirectoryIterator(
        data_loader,
        remote_dm.metadata_directory,
        remote_checkpoint_path=checkpoint_path,
        local_checkpoint_path=checkpoint_path,
        local_dir=local_dm.metadata_directory,
        checkpoint_loader=LocalDataLoader(build_dir),
        read_file=read_metadata,
    ) as remote_iter:
        while not remote_iter.finished and chunks_read < args.num_pages_to_process:
            max_keys = min(args.batch_size, args.num_pages_to_process - chunks_read)
            rows = [row for row in remote_iter.download_batch(max_keys=max_keys) if row]
            chunks_read += max_keys
            con.register("batch", pa.Table.from_pylist(rows, schema=PDFS_SCHEMA))
            con.execute("INSERT INTO pdfs SELECT * FROM batch")
            con.unregister("batch")
            page_images = {
                r["digest"]: r["page_images"] for r in rows if r["page_images"]
            }
            if page_images:
                index.add_page_images(page_images)
            logging.info(f"{chunks_read} chunks read")

    # A PDF that was processed twice can be in two chunks.
    logging.info("Joining the PDFs with the CDX")
    crawls = con.execute(
        """
        SELECT c.url, c.crawl_date, p.digest, p.pretty_name, p.page_count
        FROM read_parquet(?) c
        INNER JOIN (
            SELECT
                digest,
                any_value(pretty_name) AS pretty_name,
                any_value(page_count) AS page_count
            FROM pdfs
            GROUP BY digest
        ) p ON p.digest = REPLACE(c.digest, 'sha1:', '')
        """,
        [cdx_path],
    )
    crawls_added = 0
    while batch := crawls.fetchmany(CRAWLS_PER_BATCH):
        index.add_batch(
            [
                {
                    "crawl_url": url,
                    "crawl_date": crawl_date,
                    "digest": digest,
                    "pretty_name": pretty_name,
                    "sub_domain": extract_subdomain(url),
                    "page_count": page_count,
                }
                for url, crawl_date, digest, pretty_name, page_count in batch
            ]
        )
        crawls_added += len(batch)
        logging.info(f"{crawls_added} crawls added")
    con.close()
    shutil.rmtree(build_dir)

    logging.info("Saving the index")
    index.save_index()
    data_loader.upload_directory(local_index, remote_dm.index_metadata_directory)
    logging.info("Uploaded the index")


if __name__ == "__main__":
    main()
