Remote data is split across two source.coop repositories, both accessed through the
source.coop S3 proxy (`https://data.source.coop`) as bucket `govscape`, with the
repository name as the key prefix (see `govscape/config.py`).

The PDF archive ([govscape/eota-pdf-archive](https://source.coop/govscape/eota-pdf-archive))
holds the raw inputs:

* pdfs/{digest}.pdf
* cdx/complete_cdx.parquet

The derivative data repository ([govscape/eota-derivative-data](https://source.coop/govscape/eota-derivative-data))
holds everything derived from the PDFs:

* {test,dev,prod}-serving/txt/{digest}/{digest}_{pg_no}.txt
* {test,dev,prod}-serving/img/{digest}/{digest}_{pg_no}.jpeg
* {test,dev,prod}-serving/embeddings/{digest}/{digest}_{pg_no}.np
* {test,dev,prod}-serving/embeddings_img_pg/{digest}/{digest}_{pg_no}.np
* {test,dev,prod}-serving/index/faiss_index.pkl
* {test,dev,prod}-serving/index/forward_index.lmdb/ (LMDB, default) or forward_index.db (SQLite)
* {test,dev,prod}-serving/index_keyword/{whoosh idx files}
* {test,dev,prod}-serving/index_img_pg/faiss_index.pkl
* {test,dev,prod}-serving/index_img_pg/forward_index.lmdb/ (LMDB, default) or forward_index.db (SQLite)
* {test,dev,prod}-serving/index_metadata/metadata.db
* {test,dev,prod}-serving/metadata/{digest}/metadata.json
* {test,dev,prod}-serving/performance/performance_{job_name}.json
* {test,dev,prod}-serving/checkpoints/checkpoint_{job_name/server_id}.json
* {test,dev,prod}-serving/blacklist.txt

The blacklist.txt file is optional. When present, it contains PDF digests (one per line) to hide from all search results and `/pages/<pdf_id>` lookups, used for privacy and copyright takedown requests. Blank lines and lines starting with `#` are ignored, so operational annotations like `# DMCA ticket-1234` are allowed.

The complete_cdx.parquet file has the following columns:

* url : The URL that the PDF was crawled from
* crawl_date : The date that the pdf was crawled as an 8 digit number (YYYYMMDD)
* digest : The hash digest of the pdf as a 32 character string
* filename : The prefix within the eotarchive bucket where the pdf's warc file can be found.
* offset : The pdf's offset into the warc file
* length : The number of bytes corresponding to the pdf's warc record.

Each vector index directory holds a forward index mapping a PDF digest to the exact vectors of its pages. It is maintained by the vector index and used for prefiltered (metadata-filtered) search. Its format is chosen with `--forward_index_type`: LMDB (default) or SQLite. The same type must be used for index building and serving.

The metadata.db database has a table with the columns:
* url TEXT,
* crawl_date TEXT,
* digest TEXT,
* pretty_name TEXT,
* sub_domain TEXT,
* page_count INTEGER

Note: The PDF digest should always be a 32 character string without a "sha1:" prefix.

## Tabular data product

`scripts/data_prep/export_tabular_archive.py` builds a third repository, [govscape/eota-tabular-archive](https://source.coop/govscape/eota-tabular-archive), matching the `govscape/eota-pdf-archive` data product on Source Coop. It is written directly to the S3 bucket `us-west-2.opendata.source.coop` (key prefix `govscape/eota-tabular-archive/`) rather than through the proxy; see `scripts/data_prep/tabular_archive.md`. Where this document and that archive differ, the archive wins:

* cdx/complete_cdx.parquet <-- files that DuckDB's default CSV reader loads
* cdx/unparsable_cdx.parquet <-- every other exported file
* csvs/{digest}.csv <-- comma, semicolon and pipe delimited files
* tsvs/{digest}.tsv

Both CDX files are built by the rules of `scripts/data_prep/process_cdxs.py`: one row per status 200 capture, in index order, with the same columns as pdf_metadata.parquet. complete_cdx.parquet adds `rows` and `columns`, the shape `read_csv` with default options gives (`rows` excludes a header row DuckDB detects). DuckDB falls back to a single column when it cannot settle on a delimiter, so a file it reads as one column counts as unparsable when the first rows of the file have more. A file is listed in exactly one of the two. `crawl_date` is the first 8 digit run in `filename`, so it can be empty and can differ from the capture date. `digest` is the index digest with any `sha1:` prefix removed, so captures indexed with sha256 keep the literal form `sha256:{hex}`, in object names too.

An export run also writes a working file_stats.parquet beside `archive/`, which is used by validation and is not published. It has one row per file:

* digest : The digest used in the object's name and in complete_cdx.parquet
* format : `csv` or `tsv`
* path : The object's path relative to the archive root
* url, hostname : Where the earliest capture was crawled from
* capture_count : The number of non-revisit captures of the file
* payload_bytes : The size of the stored object
* payload_sha1 : The base32 SHA-1 of the stored object
* raw_matches_digest : Whether the digest matches the record's payload before any decoding
* payload_matches_digest : Whether the digest matches the stored object
* content_encoding, transfer_encoding : The HTTP headers of the stored capture
* http_content_length : The `Content-Length` header of the stored capture, if any
* short_of_content_length : Whether the object is shorter than `Content-Length` promised on a plain response, meaning the body was probably cut off without a `WARC-Truncated` record
* truncated : The record's `WARC-Truncated` reason, or null for a complete capture
* encoding, delimiter, sample_columns : The text encoding, field delimiter and most common row width, all from the file's first bytes
* parsable, parsed_rows, parsed_columns, parse_error : Whether DuckDB's default CSV reader loads the object, the shape it reads, or its error

Exported files are every index capture that looks like CSV or TSV (see `scripts/data_prep/tabular_candidates.py`) whose first bytes are text, except source code and BibTeX served as CSV. Bodies that start as HTML, JSON, XML, archives, PDF, binary data or GRIB inventories are left out, as are empty bodies. A truncated copy is left out when a complete copy of one of its URLs is exported. Objects hold the HTTP payload with transfer and content encoding removed.
