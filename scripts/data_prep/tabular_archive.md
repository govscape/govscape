# EOT-2024 tabular archive (CSV/TSV)

Builds the Source Coop data product `govscape/eota-tabular-archive`: the CSV and TSV
files in the End of Term 2024 web archive, laid out like `govscape/eota-pdf-archive`
(see "Tabular data product" in `DATA_MODEL.md`). The second half of this file is the
decision log behind it.

| Script | Does |
|---|---|
| `scripts/data_prep/tabular_candidates.py` | Finds every CSV/TSV capture in the EOT-2024 index |
| `scripts/data_prep/export_tabular_archive.py` | Fetches each distinct file once, keeps delimited text, parses it with DuckDB and uploads it, builds the CDX files, validates |
| `scripts/data_prep/upload_tabular_sample.py` | Uploads 1,000 files from a trial export run with `KEEP_LOCAL=1`, to test the Source Coop route |
| `scripts/data_prep/source_coop.py` | Source Coop route, egress check, credentials and destination, shared by the two above; `python -m` runs the check alone |
| `scripts/data_prep/run_tabular_archive.sh` | Runs every stage in order; re-run it to resume |

## Running it

### 1. Machine

Run on an EC2 instance in us-west-2, where the product's bucket
(`us-west-2.opendata.source.coop`) is. Files are written straight into that bucket,
and writing to S3 from inside its region costs no data transfer. Reading
`eotarchive` (us-east-1) is billed to its owner, not to us.

- A public subnet, so the instance reaches S3 and `eotarchive` through an internet
  gateway (free). Through a NAT gateway every GB is billed in both directions;
  the scripts warn when the instance has no public IP.
- 32 vCPU and 128 GiB RAM (e.g. `m7i.8xlarge`). Extract holds the task list for
  8.5M files in memory (~9 GB) plus a few hundred MB per worker, at 4 workers per
  vCPU by default (`NUM_WORKERS`). Each worker's DuckDB parse is capped at 1 GB;
  files that need more are retried with 8 GB, one worker at a time.
- 300 GB of disk. The index is streamed, not downloaded, and the candidates take
  ~1 GB. Extracted files are deleted once uploaded, so only a few parts (~6 GB each)
  and in-flight files are on disk at a time. The largest single file is 43.5 GB.
- `scripts/setup_instance.sh`, or `poetry install`, then check out this branch.

### 2. Route and credentials

Uploads take the **direct** route by default: S3 in the product's bucket, keys
under `govscape/eota-tabular-archive/`, with AWS credentials that Source Coop has
granted write access to that prefix. Before anything else, the runner (and every
script that writes) checks the instance's region through the EC2 metadata service
and stops if writing from there would be billed as data transfer: a machine
outside us-west-2, a machine off EC2, or the Source data proxy
(`ROUTE=proxy`, which is reached over the internet). `ALLOW_EGRESS=1`
(`--allow_egress`) overrides that, for small tests only.

Credentials only ever come from an explicit source, never boto3's automatic lookup
(see `source_coop.py`):

- `PROFILE` empty (default): the EC2 instance's own role
  (`--instance_credentials`), refreshed automatically for the whole run. Use this
  when Source Coop granted the instance's role.
- `PROFILE=name`: an AWS profile, e.g. one that assumes the granted role:

  ```ini
  # ~/.aws/config
  [profile source-coop-write]
  role_arn = arn:aws:iam::<account>:role/<granted role>
  credential_source = Ec2InstanceMetadata
  ```

Check route and credentials on their own (nothing is written):

```bash
poetry run python -m scripts.data_prep.source_coop \
  --bucket_name govscape/eota-tabular-archive --instance_credentials
aws s3 ls s3://us-west-2.opendata.source.coop/govscape/eota-tabular-archive/
```

### 3. Trial runs

A local trial streams one index shard and publishes 500 files to
`$WORK_DIR/destination`, with nothing uploaded:

```bash
WORK_DIR=/data/trial BACKEND=local MAX_SHARDS=1 MAX_FILES=500 \
  scripts/data_prep/run_tabular_archive.sh
```

The same with `BACKEND=s3 REMOTE_DATA_DIR=upload-test` and a fresh `WORK_DIR` uploads
the trial under `upload-test/` in the product. Objects are publicly readable as soon
as they are uploaded, so clear the test folder afterwards, e.g.
`aws s3 rm --recursive s3://us-west-2.opendata.source.coop/govscape/eota-tabular-archive/upload-test/`.

`upload_tabular_sample.py` needs the extracted files on disk, which `extract --upload`
deletes, so run its input as a local trial with `KEEP_LOCAL=1` and pass
`--archive_dir $WORK_DIR/export/archive`. It takes the same route, egress check and
credential flags as the export:

```bash
poetry run python -m scripts.data_prep.upload_tabular_sample \
  --archive_dir /data/trial/export/archive \
  --bucket_name govscape/eota-tabular-archive --instance_credentials --dry_run
```

Its report fails if an anonymous read of an uploaded object is refused
(`publicly_readable`). Objects written by our account into Source Coop's bucket can
stay private to the public, depending on the bucket's ownership settings; if so,
ask Source Coop before the full run.

Each `WORK_DIR` belongs to one run: the script records its settings and refuses to
continue a directory with different `BACKEND`, `BUCKET_NAME`, `ROUTE`, `REGION`,
`REMOTE_DATA_DIR`, `MAX_SHARDS` or `MAX_FILES`, so use a new `WORK_DIR` for the full run.

### 4. Full run

```bash
tmux new -s tabular
WORK_DIR=/data/eot-tabular scripts/data_prep/run_tabular_archive.sh
```

| Stage | Expected time | Output |
|---|---|---|
| candidates | ~1 h | `candidates/`: ~13.1M candidate captures |
| select | minutes | `export/selection.parquet`: ~8.5M distinct files to fetch |
| extract (with upload) | ~1.5–3.5 days | `export/extract/`, `export/upload/`, objects in the product: ~7.98M files, ~8.6 TB |
| cdx | minutes | `export/archive/cdx/{complete,unparsable}_cdx.parquet`: ~12.5M rows in all |
| validate | ~1 h, mostly listing the product | `export/validation.json` |
| upload | minutes | both CDX files in the product |

Extract fetches every selected file once and keeps about 94% of them; the rest are
mostly GRIB inventories served as CSV. Times are estimates from runs in us-east-2.
Extract alone reached ~175 files/s and ~140 MB/s with 64 workers, about 14–17 h for
the whole archive. A 1,000-file upload test through the proxy (files up to 64 MB,
32 upload workers) reached 65 objects/s and 30 MB/s: ~1.4 days by object count,
~3.3 days by bytes. Direct writes to S3 from inside its region should be faster,
so the upload may no longer set the pace; a direct sample upload will tell. Per-stage logs are in
`$WORK_DIR/logs/`. Progress: `ls $WORK_DIR/export/extract | wc -l` and
`ls $WORK_DIR/export/upload/extract | wc -l` count finished parts of 5,000 files each.

### 5. If it stops

Run the script again with the same settings; every stage skips finished work.

- `Refusing to continue: ...`: writing from this machine or route would be billed
  as data transfer; see step 2.
- `UploadError ... failed`: usually missing write access (`AccessDenied`: the
  credentials are not the ones Source Coop granted) or expired credentials. Files
  that were not uploaded stay on local disk and are retried. A file rejected every
  time stops each re-run at the same part; the failing path and error are in
  `export/upload/*/part-*.parquet`.
- `... holds results for a different task list`: a stage's inputs changed after it
  started (for example a `WORK_DIR` reused from a trial). Start a new
  `WORK_DIR`.
- `ExtractIncomplete: N files failed to download`: network errors that outlasted
  one retry. Run the script again; only the failed files are fetched again, and
  held-back partial copies are settled once none are left.
- Validation failed: read `export/validation.json`. Files whose index entry points
  at no readable record are `unreadable` and listed in `extract_status`; they are
  permanent and do not fail validation. The CDX files are only uploaded after a
  validation of the same destination and folder passes, and only if they have not
  changed since.

## Decision log

Entries are in the order the work happened. Earlier entries use the names the
scripts had then: `scripts/eot_csv_stats.py` (the census; its index scan is now
`tabular_candidates.py` and its file checks moved into the export),
`scripts/eot_tabular_export.py` (now `export_tabular_archive.py`) and
`scripts/eot_source_coop_upload_test.py` (now `upload_tabular_sample.py`), with
hyphenated flags. Output paths under `/tmp/` refer to the original working machine.

Goal: summary statistics for CSV files in the raw End of Term 2024 web archive —
how many there are, how many rows and columns they have, their total size, and how
sizes are distributed.

### Initial decisions (2026-10-26)

| Topic | Decision |
|---|---|
| What counts as a CSV | **Verified by content.** Index records are candidates if declared MIME, detected MIME, or URL extension says CSV; a file only counts if its downloaded body parses as a delimited table. |
| Unit of counting | **Distinct files (by payload digest)**, with capture counts kept so capture-weighted figures can be derived. |
| Rollout | Pilot ~20k distinct files → 100k → 1M → all, checking correctness between stages. Run autonomously. |

### Why not reuse the earlier Copilot census

Findings from reviewing `eot_streaming_analysis.py` and its 1B-record output
(`/tmp/eot-1b-archive/output`):

1. **Biased subset.** CDXJ shards are sorted by SURT (reversed domain), so the
   "first 17 shards" run covered IPs, `.com`, `.edu` and only `gov,a…`–`gov,c…`.
   Most `.gov` hosts live in shards 12–55.
2. **Status mixing.** MIME/extension/format counts include all statuses, but
   `share_of_successful` divides by status-200 captures only (hence values > 1).
   In a sampled `.gov` shard, 70% of CSV-looking captures were 404s.
3. **`length` is not file size.** It is the compressed WARC record length,
   including WARC and HTTP headers.
4. **No dedup.** 23,654 successful CSV captures in shard 30 were 16,505 distinct
   digests.
5. **MIME alone misses CSVs.** ~30% of successful CSVs in shard 30 were served as
   `text/plain` but detected as `text/csv`.

Rather than patch a general-purpose census, the CSV question gets its own
pipeline. The old scripts are untouched.

### Pipeline design

1. **`candidates`** — parallel scan of all 62 locally staged CDXJ shards
   (`/tmp/eot-full`, sizes verified against `s3://eotarchive/eot-index/...`; the
   63rd remote object is `cluster.summary`, not a shard).
   A line is a candidate when status is 200 (or it is a `warc/revisit`) **and** any
   of: declared MIME ∈ CSV family, `mime-detected` ∈ CSV family, URL extension
   `csv`. A cheap regex (`csv|comma-separated`) prefilters lines before JSON parsing.
2. **`measure`** — group candidates by digest; fetch one non-revisit capture per
   digest via HTTP byte range from the public `eotarchive` bucket (same approach
   as `scripts/data_prep/retrieve_pdfs.py`); stream-profile the payload.
3. **`report`** — DuckDB aggregation into `report/*.csv` and `summary.json`.

#### Specific choices

- **Revisits** count towards a digest's `capture_count` but are never fetched; a
  digest seen only as revisits (original outside the candidate set) is dropped.
- **Representative capture** per digest is the earliest by timestamp.
- **Sampling.** Tasks are ordered by `hash(digest)`, so the first N tasks are a
  uniform random sample of distinct files, and each larger stage is a superset of
  the previous one. Results are written in fixed-size parts, so later stages reuse
  earlier work and interrupted runs resume. A short trailing part is redone.
- **Verdicts.** `classify_prefix` rejects empty / html / xml / json / zip / gzip /
  pdf / binary bodies from the first bytes. Otherwise the body is parsed with
  Python's `csv` module using a sniffed delimiter from `, ; \t |`:
  - `csv`: modal column count ≥ 2 and ≥ 50% of non-blank rows have that width;
  - `ragged`: modal ≥ 2 but < 50% consistent;
  - `single_column`: modal width 1.
  Headline stats use `verdict = 'csv'` only; other verdicts are reported in
  `verdicts.csv`.
- **Rows** = non-blank parsed records including the header (quoted newlines
  handled by the csv module). **Columns** reported as header width, modal width
  and max width.
- **Size** = decoded HTTP payload bytes (after chunked/content-encoding decoding
  by warcio), not WARC record length. `WARC-Truncated` is recorded, because a
  crawler-truncated body under-reports size and rows.
- **Encoding**: BOM check, then UTF-8 strict on the first 64 KiB, else latin-1.
- **Out of scope**: compressed CSVs (`.csv.gz`, zip) are classified `gzip`/`zip`
  and not opened; sha1 vs sha256 digests of the same file are counted as distinct
  (minor overcount).

### Run log

- 2026-10-26 08:29 UTC — `candidates` started on 62 shards, 15 workers.
  Smoke test of `measure` on 300 shard-30 files: 299 csv, 1 single_column; one
  file verified by hand (265 bytes, 4 rows, 5 columns).
- 2026-10-26 09:20 UTC — `candidates` finished in 51 min: 3,688,514,985 index
  records (62 × ~60M lines), **12,489,272 candidate captures**, **7,911,692
  distinct fetchable digests** (243 revisits). Sum of WARC record lengths over
  distinct digests: 1.29 TiB (median 2.2 KB, p99 1.0 MB, max 13.1 GB).
  Far more than the ~1M estimated from shard 30, because CSVs cluster by host.

### Candidate composition and what to do about it

- **www.osti.gov: 6.57M captures / ~3.57M distinct files.** Almost all are
  `/etdeweb/api/record-export/<id>[?format=csv]` — a generated one-record
  bibliographic export per ETDEWEB record (served `text/csv`, ~2 KB).
  **Decision:** keep them (they are genuine CSV responses and the agreed
  definition is content-based), but report per-host so headline numbers can be
  read with and without them (`report/by_hostname.csv`). Similar generated
  exports: `www.sciencebase.gov/catalog/items?...&format=csv`, `ceqanet.opr.ca.gov`.
- **www.ncei.noaa.gov `.inv`: ~510k captures** with no declared MIME but
  `mime-detected` text/csv or application/csv. These are GRIB inventory files
  (colon-delimited). **Decision:** leave them as candidates and let content
  verification decide; `:` is deliberately not a sniffed delimiter, so they should
  land in `single_column`. To be confirmed in the pilot.
- Remaining large contributors (noaa.gov, census.gov, nasa.gov, ca.gov, nih.gov…)
  look like real data downloads.

### Measure-stage scheduling change

With 7.9M files and a 13 GB maximum, batch-at-a-time processing would idle every
worker behind the slowest file in each batch. **Decision:** stream tasks through
a bounded window (`4 × workers` in flight) with `ProcessPoolExecutor`, writing a
part once all its results are in. Part numbering and resume semantics are
unchanged (verified: an earlier 50-row trailing part was redone as 200 rows, no
duplicate digests). Added `report/by_hostname.csv`.

### Stage 1 — 20k pilot (2026-10-26 09:24–09:28 UTC)

First pass: 19,800 / 20,000 `csv`. Checks run before accepting:

- **`.inv` files were false positives.** 1,224 NCEI rapid-refresh `.inv` files
  were scored as consistent 3-column CSV. They are wgrib inventories
  (`1:21:D=2004100700:VVEL:200 mb:kpds=39,100,200:...`): colon-delimited, with
  commas only inside the `kpds=` field, and Python's Sniffer prefers `,` whenever
  several delimiters look consistent. Adding `:` as a general delimiter was
  rejected because real CSVs often contain `hh:mm:ss` values.
  **Decision:** detect the wgrib inventory signature (`^\d+:\d+:d=\d{8,10}:`) in
  `classify_prefix` → verdict `grib_inventory`. Argo float `.inv` files on the same
  host are real headed CSVs and are correctly kept (52 in the pilot).
  The pilot was re-run from scratch after the fix.
- **Other unusual extensions checked by hand** (`*.NNm` datalogger files, Census
  `.sf2`, `.mif`, `.raw`, `.dat`, `.php` exports): all genuine comma-delimited
  data, often headerless. Kept.
- **Low-consistency `csv` verdicts** (consistent_fraction < 0.7) checked by hand:
  CSVs with title or notes preambles (Census tables, cancer.gov exports). Kept;
  this is why `header_columns` ≠ `modal_columns` for ~3.5% of files.
- `fetch_error`: 1 / 20k (`ArchiveLoadFailed` — the index offset points at a
  non-gzip byte range). Recorded, not retried.
- `WARC-Truncated: length`: 3 / 20k, all cut at exactly 1 MiB by the crawler.
  Counted as `csv` with their truncated size; reported in `summary.json`.

Re-run result: csv 18,613 · grib_inventory 1,187 · single_column 108 · ragged 58 ·
binary 14 · zip 7 · json 5 · xml 5 · html 2 · fetch_error 1.
Throughput ~209 files/s (64 workers), ~160 MB/s of decoded payload.
**Verdict: ready for 100k.**

### Parser speed — switching to pyarrow (2026-10-26 09:28–09:52 UTC)

During the first 100k run the machine was **CPU-bound** (84–94% user CPU, only
~21 MB/s network). Profiling a 116 MB real CSV: the csv-module loop ran at
~17 MB/s per core, while WARC decompression alone ran at 367 MB/s. Projected full
run: ~10–11 h.

**Decision:** count rows with pyarrow's streaming CSV reader (`engine="arrow"`,
now the default) and keep the csv module as a reference/fallback engine:

- All columns are read as `binary` with explicit names, so there is no type
  inference, no UTF-8 validation, and the header counts as a data row (as before).
- The expected width is the **modal width of the sample**, not the first row, so
  files with title preambles don't send every row through the Python callback.
  Rows of any other width go to `invalid_row_handler`, which records their width.
- One-field invalid rows are parsed with the csv module and tested with the same
  `_is_blank_row`, so `""` and form-feed (`\x0c`) lines are skipped identically.
- latin-1 files go straight to the csv module (pyarrow decodes invalid rows as
  UTF-8 before calling the handler). Any Arrow/Unicode/Value error, typically
  stray non-UTF-8 bytes after the 64 KiB sample or unterminated quotes, triggers a
  refetch parsed by the csv module; noted in `error` as `arrow fallback: …`.
- `ConnectionError` gets one retry.

Bugs found and fixed while validating (all now covered by tests for both engines):

- **Modal-width ties** depended on row order. Ties now go to the wider width.
- Sample parsing split only on `\n`, so classic-Mac `\r` files raised
  `new-line character seen in unquoted field` (40 / 100k false `fetch_error`s).
  Fixed with `newline=""` and `\r`-aware truncation of the partial last line.
- **Header rows wider than 64 KiB** (NIST files with 7k–8k columns) were
  measured from a cut-off row. The sample now extends until it holds a complete
  line (up to 16 MiB).

**Equivalence check:** the 100k stage was run once with the old csv-module code
(kept in `/tmp/eot-csv/files_python_ref/`) and again with the final arrow code.
Across all 99,987 files measured by both: identical `rows`, `payload_bytes`,
`header_columns` and `max_columns`. 154 `modal_columns` differences, all exact
ties now resolved to the wider width (18 of them change `single_column` →
`csv`/`ragged`). Two files that hit transient connection drops in the reference
run succeeded. A separate in-memory comparison on 3,527 deliberately hard files
(ragged, single-column, > 5 MB) also matched apart from the fallback cases.

Throughput: **~328 files/s** for 100k (was ~120–140) → full run ≈ 6–7 h.

### Stage 2 — 100k (final code, 2026-10-26 09:52 UTC)

csv 92,928 · grib_inventory 6,157 · single_column 449 · ragged 260 · binary 67 ·
json 58 · xml 28 · zip 27 · html 12 · fetch_error 11 (all `ArchiveLoadFailed`:
corrupt index offsets, permanent) · empty 3. Truncated by crawler: 17.

Sanity checks: verdict shares are stable vs 20k; osti.gov is 49% of verified
files but 0.1% of bytes (median 2 rows × 29 columns, as expected for one-record
exports). Size distribution: median 2.9 KB, p90 259 KB, p99 12.5 MB, max 11 GB.

Note: the **extrapolated** total payload moved from 6.2 TB (20k) to 9.0 TB
(100k). The size distribution is extremely heavy-tailed, so sample-based totals
are unstable. Only the full run gives trustworthy totals; sample stages are for
distribution shape and correctness.

**Verdict: ready for 1M.**

### Stage 3 — 1M (2026-10-26 09:52–10:39 UTC)

46 min, ~325 files/s. csv 928,619 · grib_inventory 61,821 · single_column 4,815 ·
ragged 2,613 · binary 690 · json 566 · zip 319 · xml 312 · html 144 ·
fetch_error 88 · empty 10 · gzip 2 · pdf 1. Truncated by crawler: 176.

Checks:
- Verdict shares and percentiles are within noise of the 100k stage
  (median 2.9 KB / 2 rows / 29 columns; p99 12.7 MB / 35k rows / 125 columns).
- **Largest files** checked for plausibility: FEMA `FimaNfipPolicies.csv`
  29.0 GB → 68.7M rows × 81 columns; Socrata exports (data.ny.gov,
  data.austintexas.gov, NYC, FCC) 11–23 GB. All parsed in one streaming pass.
- **Very wide files** (194 with > 1,000 columns, max 124,219) checked: genomics
  supplementary matrices (PMC), ML benchmark tables (ANL CANDLE), single-cell
  matrices, vessel data. Genuine.
- `fetch_error` 88: 86 `ArchiveLoadFailed` (corrupt index offsets), 1 HTTP 416
  (offset past end of WARC): permanent. 1 S3 HTTP 500: transient.
  **Decision:** generalized the retry to one retry on any connection error,
  timeout or 5xx (4xx stays permanent). Verified that the 500 file now measures
  (`csv`, 2 rows). The single transient error already written in the 1M parts is
  left as is (1 in 10⁶).
- Arrow fallbacks (`error LIKE 'arrow fallback%'`): rows > 4 MiB block
  ("straddling object") and stray non-UTF-8 bytes; correctly re-measured by the
  csv module.

Resources at 64 workers: ~67% user CPU, ~25% idle, ~43 MB/s network, 17 GB RAM.
**Decision:** run the full stage with 96 workers.

**Verdict: ready for the full run.**

### Stage 4 — full run (started 2026-10-26 10:40 UTC, 96 workers)

- Steady state ~330 files/s, CPU ~95% (now CPU-bound again with 96 workers).
- Main process RSS is flat at 8.76 GB across many parts (sampled 11:47–11:51):
  DuckDB holding the hash-ordered task list for 7.9M digests, not a leak.
  Workers ~220 MB each (max ~350 MB). Total ~30 GB of 62 GB.
- A watchdog alerts on every 100 parts, no new part for 15 min, < 8 GB
  available memory, or process exit.
- `fetch_error`s cluster by **archive segment**, not by host: ArchiveTeam
  megawarc segments `AT-005` (450 errors / 471k files, ~0.1%) and `AT-002`
  (217 / 1.35M). The index offsets for some records in those megawarcs point
  at the wrong bytes. This is an index defect; retrying cannot fix it.
- **Truncated partial copies count as distinct files.** Example: the largest
  file, City of Austin "Bluetooth Travel Sensors – Individual Address Files"
  (`data.austintexas.gov/api/views/qnpj-zrb9/rows.csv`), was captured twice:
  1 Nov 2024 cut off by the crawler's time limit (`WARC-Truncated: time`,
  2.4 GB / 21.8M rows) and 17 Dec 2024 in full (42.5 GB / 412.5M rows × 5 cols;
  ~103 bytes/row matches the sample rows). Different bytes give a different
  digest, so dedup by digest keeps both. **Decision:** keep the definition
  (distinct payloads), but report headline totals both with and without
  `truncated IS NOT NULL` files so the effect is visible.
- Full run finished 2026-10-26 16:16 UTC: all 7,911,692 distinct candidates
  measured exactly once (7,911,692 rows, 7,911,692 distinct digests, 1,583 parts).

### Truncated captures — final handling

1,403 verified CSVs carry `WARC-Truncated`: 932 `time` (median 805 MB, 1.54 TB in
total: large Socrata/open-data exports cut off by the crawler's time limit),
45 `disconnect`, 426 `length` (exactly 1 MiB). 981 of them share a URL with a
complete capture elsewhere in the archive; together those superseded partial
copies would add 1.04 TB and 7.3B rows of double-counted content.

**Decision:** the headline set is **verified CSVs minus superseded partial
copies** (`summary.json → verified_csv_without_superseded_partials`). The 422
partial-only files (0.51 TB) stay in, flagged, because they are all the archive
holds of those files. `verified_csv` (raw) and `verified_csv_excluding_truncated`
are also reported for comparison.

### Final results (headline set)

| | |
|---|---|
| Index records scanned | 3,688,514,985 |
| Candidate captures → distinct files | 12,489,272 → 7,911,692 |
| **Verified CSV files** | **7,344,512** (11.79M captures) |
| **Total size** | **8.02 TB** decompressed |
| **Total rows** | **44.2 billion** |
| Cells (rows × modal width) | ~1.12 trillion |
| Median file | 2.9 KB · 2 rows · 29 columns |
| Median excluding osti.gov | 10.3 KB · 89 rows · 17 columns |
| Byte concentration | top 1% of files = 79% of bytes; top 0.1% = 59%; 738 files ≥ 1 GB = 38% |

Four templated families account for ~68% of files: osti.gov record exports
(29 cols, 3.57M), NOAA Global Summary of the Day (28 cols, 593k), NOAA Local
Climatological Data (125 cols, 437k), Census QuickFacts (6 cols, 325k).
Percentile and histogram tables in `report/` are computed over all verified CSVs
(including the 981 superseded partials, < 0.02% of files, which does not move
any reported percentile).
- Correction to the shard-30 observation above: across all verified CSVs, 91%
  were served with a CSV MIME type (82% outside osti.gov), 3.7% as `text/plain`,
  3.3% with no type. Detected MIME and extension still recover ~9% (18% outside
  osti.gov) that a declared-MIME filter would miss.

### TSV extension (2026-11-02)

Goal: TSVs for a Source Coop tabular data product (`cdx/` + one folder per format,
mirroring `govscape/eota-pdf-archive`).

- **Gap found.** The candidate prefilter only matched `csv|comma-separated`, so
  TSVs were found only when served as `text/csv` (28.5k of the 29k tab-delimited
  files measured, mostly NCBI). A grep of shard 0 found 533 TSV-like captures the
  filter skipped (486 `text/tab-separated-values`, the rest `.tsv`/`.tab` URLs),
  i.e. roughly 30k captures archive-wide.
- **Candidate rule widened** to `TSV_MIMES` (`text/tab-separated-values`,
  `text/tsv`, `text/x-tsv`) and `.tsv`/`.tab` extensions. The run writes to
  `/tmp/eot-tsv/`; `measure --skip-measured '/tmp/eot-csv/files/*.parquet'`
  refetches only digests the census has not already measured.
- **Format is decided by content, not extension.** The 13.7k `.tab` files
  already measured are comma-delimited (NCBI COG tables, NASA PDS indexes).
- **TSV quoting is chosen per file.** Ignoring quotes for every tab-delimited
  file (the IANA TSV definition) was tried first and re-measured on the 29k known
  TSVs: 630 well-formed files regressed (Excel/Socrata exports quote fields with
  embedded newlines, e.g. data.cabq.gov business registrations: 100% → 49%
  consistent), 12 improved. Final rule: parse the sample both ways, keep the mode
  with the higher (modal width ≥ 2, consistent fraction); ties stay quoted.
  Re-measured: no regressions, 12 improvements (mostly PMC files with every line
  wrapped in quotes). Results in `/tmp/eot-tsv-remeasure/`.
- Not covered: tab-separated data served as `.txt`/`text/plain` with no hint in
  URL or MIME (~9.7M `text/plain` captures archive-wide would need content
  sniffing). Deferred.
- **Prefilter speed.** The widened case-insensitive regex was 6x slower (43 s vs
  7 s per 1M lines, ~3.5 h scan); replaced by substring checks on the lowercased
  line (6.4 s per 1M lines). Full scan 44 min.
- **Widened run (2026-11-02 20:05–20:59 UTC).** 13,128,601 candidate captures
  (+639k); 596,407 new distinct digests measured (`--skip-measured`):
  - 442k are `pds.nasa.gov` `.tab` files with no MIME; 437k of them are
    `single_column` = PDS fixed-width ASCII tables described by `.LBL` labels.
    Not CSV/TSV; excluded from v1 (would need a label-driven fixed-width reader).
  - 118k non-PDS + 1.3k PDS are well-formed TSVs; 743 are comma CSVs (47 GB).
- **TSV totals (re-measured known + new, verdict `csv`, delimiter tab):**
  142,228 distinct files, 164,906 captures, 424 GB, 2.80B rows; median 3.7 KB,
  p99 16 MB, max 9.1 GB. Hosts by files: fit/fast/papers.genomics.lbl.gov
  (86k), NCBI (30k), NIST TREC (7.8k); by bytes data.cdc.gov dominates
  (2k files, 193 GB). Outputs: `/tmp/eot-tsv/files/`, `/tmp/eot-tsv-remeasure/files/`.

### Source Coop export (2026-11-09)

Script: `scripts/eot_tabular_export.py` (`select` → `extract` → `cdx` → `validate`),
tests `tests/test_eot_tabular_export.py`. Layout documented in `DATA_MODEL.md`.
The census's bounded-window part writer moved to `run_in_parts` and is shared.
Nothing is uploaded.

Defaults agreed for the pilot (2026-11-09): 2024 only, originals only (no converted
copies), truncated files included and flagged in `file_stats`.

- **Selection.** Verdict `csv` only, with measurements taken in precedence order
  `/tmp/eot-tsv-remeasure` > `/tmp/eot-tsv` > `/tmp/eot-csv`. Delimiter tab goes to
  `tsv/`; comma, semicolon and pipe go to `csv/`. `capture_count` counts non-revisit
  captures from the widened candidates, so it can differ slightly from the census.
- **Stored bytes are the decoded payload** (transfer and content encoding removed),
  because a gzip-encoded body is not usable as a CSV.
- **`complete_cdx.parquet`** has the PDF archive's six columns and physical types
  (checked against the published file's parquet schema), sorted by filename and
  offset, with `crawl_date` always filled from the CDXJ timestamp and revisits left
  out.
- **sha256 index digests** (164,047 of the selected files) cannot satisfy the
  32-character digest rule, so those files and their CDX rows use the base32 SHA-1
  of the payload. A file also captured under its sha1 digest merges into one object.
- **`parquet/` is not built yet.** Parquet files were never candidates in the census
  and need their own candidate scan and content check.

#### 20k pilot (2026-11-09 04:03 UTC)

20,000 files, 16.6 GB, 31,115 CDX rows, 66 s (~260 files/s, 64 workers); 0 fetch
errors. All `validate` checks passed, stored byte counts equal the census for every
file, and 500 re-profiled files gave the same verdict and rows.

**Digest question settled:** the index digest covers the de-chunked payload. All
20,000 files were re-hashed from disk and 19,999 match their name, including the 309
chunked files whose raw record bytes do not match. The one exception has
`Content-Encoding: gzip` plus chunked transfer (stored 8,052 bytes, 2,114 raw). It
keeps its index name and is flagged by `payload_matches_digest = false`, with its
real hash in `payload_sha1`. Bodies labelled gzip whose raw bytes already match are
stored unchanged, which suggests the crawler recorded them decoded.

#### Full-run sizing

7,465,823 files (7,323,595 csv, 142,228 tsv), 9.53 TB, ~11.9M CDX rows, largest file
43.5 GB. That includes ~1.04 TB of partial copies superseded by a complete capture.
At pilot throughput the full extract is roughly 8 h, but it needs about 9.5 TB of
storage: this machine has 453 GB free, so it cannot be staged locally.

#### Superseded partial copies dropped (2026-11-09)

**Decision:** `select` drops a truncated capture when one of its URLs also has
a complete capture, the same rule as `verified_csv_without_superseded_partials`.
This replaces the pilot default of including every truncated file.

With the TSV run included there are 1,616 truncated tables (the census's 1,403 was
CSV-filter only): 1,106 superseded and dropped, 510 kept and flagged (301 `time`,
172 `length`, 37 `disconnect`; 0.64 TB).

Pilot re-run: 20,000 files, all checks passed, 1 digest mismatch as before. The 3
truncated files in the first pilot were all superseded, so the v2 sample holds no
kept partials; that path is covered by unit tests only.

**Revised sizing:** 7,464,717 files (7,322,586 csv, 142,131 tsv), 8.47 TB, ~11.9M
CDX rows.

**Scope:** v1 is CSV and TSV only; `parquet/` is deferred. No staging bucket:
the plan is to upload directly to Source Coop, hashing each file locally first.

**Region:** the product goes in us-west-2 with the other govscape products
(`eota-pdf-archive`, `eota-ocr`, `eota-derivative-data`), not next to `eotarchive`
in us-east-1. Compute region depends on the upload route. Source Coop credentials
only work against `data.source.coop`, which is served through Cloudflare, so proxy
uploads probably bill as internet egress from any region; in that case run in
us-east-1 for the free archive download. If Source Coop grants a direct write to
`us-west-2.opendata.source.coop` (their deprecated route), run in us-west-2.
Headless authentication is a service-account API key, scoped to this product.

Size context (measured 2026-11-09): `eota-pdf-archive/cdx/complete_cdx.parquet` has
94.0M distinct digests and 111.7 TB of WARC record length, so this 8.47 TB product is
about 13x smaller. `eotarchive` is believed to be sponsored by AWS Open Data (not
verified), which would remove the download cost from the compute-region choice.

#### Review of output correctness (2026-11-09)

Full selection (7,464,717 files): no null keys, no duplicate captures, and every
selected capture exists in the candidates. On the 20k pilot: `Content-Length` matched
the stored size on 19,047 of 19,055 plain responses, Python's csv module matched the
row count on 5,000 of 5,000 files, and DuckDB opened 1,978 of 2,000.

Fixed:

- `select` took each capture field from a separate `arg_min`. 5,518 digests have tied
  earliest timestamps, so a tie could have mixed two captures' filename and offset.
  No selected row was actually mixed; it now picks one capture atomically.
- **Silent truncation.** Some bodies are shorter than `Content-Length` with no
  `WARC-Truncated` header (2 of 19,072 in the pilot, e.g. an NCEI file that stops
  mid-field). Their digest still matches the bytes held. `file_stats` now has
  `http_content_length` and `short_of_content_length`.
- `validate` now fails on any failed extract; previously those dropped out silently.

Known non-tables still passing as `csv` (69,557 files, 54 MB; not yet excluded):
STEREO image captions (52,428), WPC date lists (12,019), BibTeX exports (4,089),
CSS/JS (801), TeX equations (220). Prose with one comma per line parses as a
consistent two-column table.

#### Non-tables and delimiter fixes (2026-11-09)

**Excluded in `select`:** STEREO captions, WPC date lists (`eroclimo` with
modal width 2), URLs containing `bibtex`, and source-code extensions
(`css|js|tex|bib|f|for|pro|h|m`). 69,681 files, under 100 MB in total. `extract` also
rejects bodies starting with a BibTeX entry (verdict `bibtex`) whose URL does not
say so; none occurred in the pilot, so that path is unit-tested only.

**Delimiter correction.** `csv.Sniffer` picked `,` for tab-delimited rows beginning
with a date such as "December 5, 2006", reading a 19-column table as two columns
and filing it under `csv/`. `prefer_wider_delimiter` switches when another delimiter
gives at least 3 columns, 2 more than the sniffed one, at >= 95% consistency. It is
in `profile_payload`, and `extract` applies it to each stored file and re-measures
only those that change. The pilot had 34 such files (33 tab, 1 pipe; about 12k
projected), all correct on inspection. Census outputs and report were not regenerated,
so census figures carry these small errors; `file_stats` does not.

Left as they are, stored as served: encoding is detected from the first 64 KiB
(13 of 20,000 labelled UTF-8 have invalid bytes later; 36 labelled latin-1 contain
C1 bytes, so are probably windows-1252), and files with title lines or several
record layouts stay in with a low `consistent_fraction`.

**Revised sizing:** 7,395,036 files, 8.47 TB, ~11.7M CDX rows, with roughly 12k files
expected to move from `csv/` to `tsv/` during extraction.

#### Plain tables only (2026-11-09)

**Decision:** keep v1 as simple as possible. `select` keeps a file only when
`consistent_fraction >= 0.95` and `header_columns = modal_columns`. `extract` applies
the same test to files whose delimiter it corrects.

A prototype layout classifier on 20,000 pilot and 4,000 `ragged` files estimated 96%
plain tables, 3.7% preamble (over-counted: first lines were often real headers),
0.12% multi-record and 0.14% irregular. It was not accurate enough to ship.

The rule removes 318,362 files (4.3%) and 272 GB (3.2%) from the previous selection.
Real tables are lost with it, such as SOCAT (first line a comment, up to 5.8 GB) and
regular files whose header has a trailing comma (57k off by one column). Because
originals are stored as served, these and the 20,578 `ragged` files can be added
later without changing anything already published. A 5 GB `.h5` file that had been
counted as CSV also goes.

**Revised sizing:** 7,076,674 files, 8.20 TB, ~11.2M CDX rows.

#### Code review fixes (2026-11-09)

- `extract` refuses to resume from a different `selection.parquet`
  (`extract/selection.sha256`), since parts are only matched by row count. A rebuilt
  selection needs a new `--output-dir`.
- `validate` now also fails on selected files with no extract row, extract rows that
  are no longer selected, and stored sizes that differ from the census.
- sha256 records are named by the SHA-1 of the stored payload, not of the raw record
  (which includes chunk markers).
- `validate` and delimiter re-measurement fall back to the csv module when Arrow
  fails. A corrected file whose full profile is not a plain table is rejected.
- A partial copy is superseded only by a complete copy that is itself exported.
  This changed no totals.
- `file_stats` takes every per-file field from one index digest.
- Census: mid-read connection drops are retried, and `build_file_tasks` picks one
  capture atomically. A 500-file re-measure matched the census on 499; the other is
  a BibTeX entry now correctly classified `bibtex`.

#### First real upload and comparison with the PDF archive (2026-11-09)

`scripts/eot_source_coop_upload_test.py`, run against
`govscape/eota-tabular-archive/upload-test/`: 1,002 objects (402.8 MB, 13 multipart)
all arrived, listing and 20 re-downloaded hashes matched, and an anonymous read
returned 206, so objects are public at once. Rate with 8 workers from us-east-2: 18.4
objects/s, 7.4 MB/s, which would be 4.5 days by object count or 13 days by bytes.

Same as `eota-pdf-archive`: root layout (`cdx/` plus a flat format folder), object
names `{digest}.{ext}`, `complete_cdx.parquet` columns, physical types and Snappy
codec, `crawl-data/...` filenames, and offsets that resolve to the right record.

Differences, all kept for now:

- 1.41M PDF rows (0.75%) use the literal `sha256:<hex>` as digest and object name.
  Ours follow `DATA_MODEL.md` and use a 32-character SHA-1.
- PDF `crawl_date` disagrees with WARC-Date on 23 of 150 sampled rows, usually one
  day early, and is empty on 7; it appears to come from the WARC filename. Ours is the
  capture date.
- PDF rows are not ordered by filename and offset in the sampled tail; ours are.
- PDF objects are `binary/octet-stream`; ours are `text/csv`.

#### PDF archive is the standard (2026-11-09)

**Decision:** match `eota-pdf-archive` as closely as possible, superseding
`DATA_MODEL.md` and the differences kept above. Rules are taken from
`scripts/data_prep/process_cdxs.py`, which built that CDX:

- `crawl_date = regexp_extract(filename, '[0-9]{8}')`; empty when there is no match.
  Confirmed on 4,000 of 4,000 sampled PDF rows.
- `digest` only loses a `sha1:` prefix, so sha256 records (139,372 selected files) are
  named `sha256:{hex}`, and the sha1/sha256 merge no longer applies.
- CDX rows are status 200 captures, including 73 revisit records with status 200 in
  the candidates, in index order (shard, then line).
- Folders are `csvs/` and `tsvs/`; objects are uploaded with the default content type.

This corrects the earlier reading that the PDF CDX is sorted by crawl and filename.
**`file_stats.parquet` is not published:** it has no PDF counterpart, so it is
now a local working file beside `archive/`, used by `validate` and the upload test.
Row counts and the truncation flags therefore do not ship. The five shards with
no candidates (00004, 00005, 00006, 00008, 00042) were checked: 00004 and 00042 had no
CSV signals in their first 3M lines.

#### Parsable and unparsable files (2026-11-16)

**Decision:** export every file whose contents are text in rows, and split the CDX by
whether DuckDB's default CSV reader loads the file. Parsable files are listed in
`cdx/complete_cdx.parquet` with `rows` and `columns` added; the rest in
`cdx/unparsable_cdx.parquet` with the six PDF archive columns. Files stay in `csvs/` and
`tsvs/` either way. This replaces the plain-tables-only rule.

- **Included:** census verdicts `csv`, `ragged` and `single_column` (including the
  ~437k NASA PDS fixed-width `.tab` tables), plus the STEREO captions and WPC date
  lists excluded earlier. Still left out: source code and BibTeX served as CSV, and
  content that is not delimited text (HTML, JSON, XML, zip, gzip, PDF, binary, GRIB
  inventories, empty bodies).
- **Parse check:** `extract` runs `SELECT * FROM read_csv(path)` with default options
  on each stored file, one DuckDB thread per worker, and records the rows and columns
  it reads, or the error. Any error counts as unparsable, including type errors that
  DuckDB raises far into a file when a later value does not fit the type it sniffed
  from the first rows (these surface as `OSError` from the Arrow stream).
- **20k pilot:** 19,809 parsable (10.8 GB), 191 unparsable (4.8 GB: mostly sniffing
  failures, late type errors and non-UTF-8 text). 407 parsable files (2%) load as a
  single column although the census found several, because DuckDB falls back to one
  column when it cannot settle on a delimiter. Extraction ran at 215 files/s, about
  as fast as before the parse check. Validation re-parses 500 objects from the
  destination and compares their shape.
- **Full-run sizing:** 7,984,782 files (7.46M `csv`, 505k `single_column`, 20k
  `ragged`), 8.58 TB, 12.5M capture rows across the two CDX files.

#### Review fixes before the full run (2026-11-16)

- **Single-column reads (decision):** a file DuckDB reads as one column goes to
  `unparsable_cdx.parquet` when the census measured two or more columns (407 of the
  20k pilot files). Real single-column files stay parsable.
- **Restarts:** local copies are deleted only after the part's upload manifest is
  written, and a file missing locally but present at the destination counts as
  uploaded, so a crash mid-part can be resumed. Every resumable stage (census measure
  and extract) records a fingerprint of its task list and refuses to resume a
  different one; the runner also refuses a `WORK_DIR` started with other settings.
  This closes a trial-then-full run in one `WORK_DIR` silently publishing the trial.
- **CDX gate:** the CDX files are uploaded only after a passed validation of the same
  destination and folder that is newer than the CDX files.
- **Memory:** DuckDB out-of-memory errors are retried with an 8 GB limit and then
  raised as `ParseResourceError` (a failed extract), not recorded as unparsable.
  Batches are 8,192 rows.
- **Speed:** sha1 records hash each byte once instead of twice, and the upload
  connection pool allows for boto3's 10 threads per multipart file.
- **Shared code:** the census and export use one range-fetch helper and one retry
  policy; the sample upload reuses the shared listing and hash helpers.

#### Single pass instead of a separate census (2026-11-23)

**Decision:** drop the census measure and report stages, which downloaded every
candidate file once to measure it before extract downloaded the selected ones again.
Extract now fetches each distinct file once and decides from its first bytes.

- **Index scan:** `tabular_candidates.py` keeps the census's candidate scan unchanged;
  the CDX files are built from it.
- **Selection:** every fetchable digest among the candidates, minus source code and
  BibTeX by URL. Census verdicts are no longer available up front.
- **Content checks:** extract rejects bodies whose first bytes are empty, HTML, JSON,
  XML, archives, PDF, binary, GRIB inventories or BibTeX (the census's
  `classify_prefix`), and takes encoding, delimiter (and so the folder) and the
  modal row width from the first 64 KiB. The full-file row profile is gone; DuckDB's
  shape replaces it.
- **Partial copies:** the superseded-partial rule needed truncation up front. Extract
  now holds back a truncated copy whose URL was also captured under another digest,
  without downloading its body. After the main pass, copies with an exported
  complete copy of one of their URLs are listed in `superseded.parquet`; the rest are
  fetched into `extract-partials/` and published.
- **Unreadable records:** an index entry that points at no readable record
  (`ArchiveLoadFailed`, 4xx, no response record) is `unreadable`, permanent, and no
  longer fails validation; transient failures stay `fetch_error`.
- **20k pilot:** 18,847 exported (15.1 GB), 1,152 rejected (1,106 GRIB inventories),
  1 unreadable; 18,278 parsable. Validation against the destination passed. Extract
  ran at 174 files/s with 64 workers, against ~330 files/s for the census measure
  plus ~210 for the old extract.

#### Review fixes for the single pass (2026-11-23)

- **Retries:** a re-run of `extract` fetches again only the rows of a finished part
  whose status is `fetch_error` and merges them into the part, so no part is
  deleted or downloaded twice. Held-back partials are settled only when the main
  pass has no `fetch_error` left, so the list of partials to fetch cannot change
  after it has started.
- **Permanent failures:** only network errors (connection, timeout, truncated
  stream, 5xx) are `fetch_error`. Everything else that fails the same way every
  time (a bad offset, a malformed record, a 4xx) is `unreadable`.
- **Memory:** running out of memory even with the 8 GB cap makes the file
  unparsable, with that reason in `parse_error`, instead of failing the extract.
  The 8 GB retry holds a machine-wide lock, so only one worker uses it at a time.
- **Early rejection:** content is rejected from its first bytes as they arrive, so
  a large zip, binary or GRIB inventory is not downloaded in full.
- **Encoding:** a sample ending in what could be a cut-off UTF-8 character counts as
  UTF-8 only if the body continues past the sample.
- **Smaller fixes:** HTML is recognised only at the start of a body; URLs that
  `urlsplit` rejects no longer stop the index scan; the sample upload refuses an
  empty `--remote_data_dir`, which would overwrite the published CDX files.

#### Direct writes to S3 (2026-11-30)

- **Route:** Source Coop granted direct write access to the product's bucket, so
  uploads default to S3 itself (`us-west-2.opendata.source.coop`, keys under
  `govscape/eota-tabular-archive/`, path-style because the bucket name has dots)
  instead of the data proxy, whose uploads from AWS bill as internet egress
  (~$765 for 8.6 TB). The proxy stays available as `--route proxy`.
- **Egress check:** every script that writes asks the EC2 metadata service for the
  instance's region and refuses a route billed for data transfer unless
  `--allow_egress` is given; the runner checks before its first stage. An
  instance without a public IP only gets a warning, since a NAT gateway cannot be
  detected from inside.
- **Credentials:** `--instance_credentials` uses only the instance's role, through
  a botocore resolver with no other provider, so the AWS_* variables or a default
  profile cannot be picked up by accident and the credentials refresh during a
  multi-day run.
