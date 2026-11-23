#!/usr/bin/env bash
# Build the EOT-2024 tabular archive (CSV/TSV) and publish it to Source Coop.
#
# Run it on an EC2 instance in the product bucket's region (us-west-2): files go
# straight into that bucket, which costs no data transfer. It stops at once if
# writing from this machine would be billed as data transfer.
#
# Every stage resumes where it stopped, so after an interruption (expired
# credentials, a reboot) run this script again with the same settings. A WORK_DIR
# belongs to one run: the script refuses to continue it with other settings.
# See scripts/data_prep/tabular_archive.md for setup and what each stage does.
#
#   WORK_DIR=/data/eot-tabular scripts/data_prep/run_tabular_archive.sh
#
# A trial run into a local directory, with nothing uploaded:
#
#   WORK_DIR=/data/trial BACKEND=local MAX_SHARDS=1 MAX_FILES=500 \
#     scripts/data_prep/run_tabular_archive.sh
set -euo pipefail

WORK_DIR="${WORK_DIR:?set WORK_DIR to a directory with ~300 GB free}"
BACKEND="${BACKEND:-s3}"                      # s3 (Source Coop) or local
BUCKET_NAME="${BUCKET_NAME:-govscape/eota-tabular-archive}"
ROUTE="${ROUTE:-direct}"                      # direct (S3) or proxy (billed egress)
REGION="${REGION:-us-west-2}"                 # region of the product's bucket
PROFILE="${PROFILE:-}"                        # AWS profile; empty = instance role
ALLOW_EGRESS="${ALLOW_EGRESS:-}"              # 1 allows a route billed for transfer
REMOTE_DATA_DIR="${REMOTE_DATA_DIR:-}"        # e.g. upload-test; empty = root
MAX_SHARDS="${MAX_SHARDS:-}"                  # trial runs only
MAX_FILES="${MAX_FILES:-}"                    # trial runs only
NUM_WORKERS="${NUM_WORKERS:-$(($(nproc) * 4))}"
UPLOAD_WORKERS="${UPLOAD_WORKERS:-32}"
KEEP_LOCAL="${KEEP_LOCAL:-}"                  # 1 keeps files on disk after upload

EXPORT_DIR="$WORK_DIR/export"
CANDIDATES="$WORK_DIR/candidates/*.parquet"
LOG_DIR="$WORK_DIR/logs"
mkdir -p "$LOG_DIR"

export_archive=(poetry run python -m scripts.data_prep.export_tabular_archive
  --output_dir "$EXPORT_DIR")

if [[ "$BACKEND" == "s3" ]]; then
  source_coop=(--bucket_name "$BUCKET_NAME" --route "$ROUTE" --region "$REGION"
    --upload_workers "$UPLOAD_WORKERS")
  if [[ -n "$PROFILE" ]]; then
    source_coop+=(--profile "$PROFILE")
  else
    source_coop+=(--instance_credentials)
  fi
  [[ -n "$ALLOW_EGRESS" ]] && source_coop+=(--allow_egress)
  # Stop now, not after hours of work, if writing would be billed as data
  # transfer or the credentials are missing.
  poetry run python -m scripts.data_prep.source_coop "${source_coop[@]}"
  destination=(--backend s3 "${source_coop[@]}")
else
  destination=(--backend local --local_base_dir "$WORK_DIR/destination"
    --upload_workers "$UPLOAD_WORKERS")
fi
destination+=(--remote_data_dir "$REMOTE_DATA_DIR")

# Resuming with other limits or another destination would reuse this run's
# candidates, selection and parts, e.g. publish a 500-file trial as the full archive.
settings="BACKEND=$BACKEND BUCKET_NAME=$BUCKET_NAME ROUTE=$ROUTE REGION=$REGION"
settings+=" REMOTE_DATA_DIR=$REMOTE_DATA_DIR MAX_SHARDS=$MAX_SHARDS MAX_FILES=$MAX_FILES"
if [[ -f "$WORK_DIR/run_settings" && "$(cat "$WORK_DIR/run_settings")" != "$settings" ]]; then
  echo "$WORK_DIR was started with: $(cat "$WORK_DIR/run_settings")" >&2
  echo "not: $settings. Use a new WORK_DIR." >&2
  exit 1
fi
echo "$settings" >"$WORK_DIR/run_settings"

max_shards=()
[[ -n "$MAX_SHARDS" ]] && max_shards=(--max_shards "$MAX_SHARDS")
max_files=()
[[ -n "$MAX_FILES" ]] && max_files=(--max_files "$MAX_FILES")
keep_local=()
[[ -n "$KEEP_LOCAL" ]] && keep_local=(--keep_local)

step() {
  local name="$1"
  shift
  echo "$(date -u '+%Y-%m-%d %H:%M:%S') - $name (log: $LOG_DIR/$name.log)"
  "$@" 2>&1 | tee -a "$LOG_DIR/$name.log"
}

# 1. Find every CSV/TSV capture in the index.
step candidates poetry run python -m scripts.data_prep.tabular_candidates \
  --output_dir "$WORK_DIR" "${max_shards[@]}"

# 2. Fetch each distinct file once, check it, and upload it. A rebuilt selection
#    cannot resume an extract, so select runs once.
if [[ ! -f "$EXPORT_DIR/selection.parquet" ]]; then
  step select "${export_archive[@]}" select --candidates "$CANDIDATES" \
    "${max_files[@]}"
fi
#    Files whose download keeps failing stop extract; a later attempt retries them.
for attempt in 1 2 3; do
  step extract "${export_archive[@]}" extract --candidates "$CANDIDATES" \
    --num_workers "$NUM_WORKERS" --upload "${keep_local[@]}" "${destination[@]}" \
    && break
  if [[ "$attempt" == 3 ]]; then
    echo "extract failed 3 times; see $LOG_DIR/extract.log" >&2
    exit 1
  fi
  echo "extract stopped; retrying in 10 minutes" >&2
  sleep 600
done
step cdx "${export_archive[@]}" cdx --candidates "$CANDIDATES"

# 3. Check what reached the destination, then publish the CDX last.
step validate "${export_archive[@]}" validate "${destination[@]}"
step upload "${export_archive[@]}" upload --include_cdx "${keep_local[@]}" \
  "${destination[@]}"
echo "$(date -u '+%Y-%m-%d %H:%M:%S') - done"
