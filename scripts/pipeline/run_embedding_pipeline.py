import json
import logging
import math
import os
import shutil
import time

from govscape.config import PDF_ARCHIVE_PDF_DIR, DataModel, digest_shards
from govscape.data_loader import (
    DigestListIterator,
    RemoteDirectoryIterator,
    build_data_loader,
)
from govscape.pdf_processing_pipeline import PDFProcessingPipeline
from govscape.processing.ocr_processing_stage import OCRProcessingStage
from govscape.processing.page_image_embedding_stage import PageImageEmbeddingStage
from govscape.processing.pdf_extraction_stage import PDFExtractionStage
from govscape.processing.processing_stage import ProcessingStage
from govscape.processing.text_embedding_stage import TextEmbeddingStage
from govscape.processing.utils import Download, PageBatch, PageBatcher, Upload
from govscape.utils import base_argument_parser, str2bool

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)


# overall method that gets the files in batches and runs them through the
# pipeline
def main():
    # FIELDS TO SET --------------------------------------------------------
    parser = base_argument_parser(description="S3 EC2 Embedding Pipeline")
    parser.add_argument(
        "--text_model_type",
        type=str,
        help="The model type to use for text embedding",
        default="ST",
    )
    parser.add_argument(
        "--visual_model_type",
        type=str,
        help="The model type to use for visual embedding",
        default="CLIP",
    )
    parser.add_argument(
        "--num_servers",
        type=int,
        help="The number of servers to use for embedding",
        default=1,
    )
    parser.add_argument(
        "--server_id", type=int, help="The ID of the current server", default=0
    )
    parser.add_argument(
        "--shard_prefix_length",
        type=int,
        default=2,
        help="PDFs are split into shards by this many leading digest characters "
        "(32 ** length shards), which are dealt out across servers; each shard is "
        "checkpointed separately, so --num_servers can change between runs",
    )
    parser.add_argument(
        "--do_text_embedding",
        type=str2bool,
        help="Whether to do text embedding",
        default=True,
    )
    parser.add_argument(
        "--do_img_embedding",
        type=str2bool,
        help="Whether to do image embedding",
        default=True,
    )
    parser.add_argument(
        "--do_metadata_collection",
        type=str2bool,
        help="Whether to do metadata collection",
        default=True,
    )
    parser.add_argument(
        "--do_ocr",
        type=str2bool,
        help="Whether to run OCR extraction on page images",
        default=False,
    )
    parser.add_argument(
        "--ocr_type",
        type=str,
        help="OCR engine type (easyocr, olmocr, tesseract)",
        default="easyocr",
    )
    parser.add_argument(
        "--ocr_languages",
        type=str,
        help="Comma-separated list of languages for OCR (e.g., 'en,fr')",
        default="en",
    )
    parser.add_argument(
        "--ocr_gpu",
        type=str2bool,
        help="Whether to use GPU for OCR processing",
        default=False,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Worker processes for PDF extraction and OCR, and threads for "
        "preparing page images; by default one per CPU. Fewer use less memory.",
    )
    parser.add_argument(
        "--extraction_stall_seconds",
        type=float,
        default=600,
        help="Give up on a download's unfinished PDFs if extraction finishes no "
        "task for this long",
    )
    parser.add_argument(
        "--digests_file",
        type=str,
        default=None,
        help="Process the PDF digests listed in this file (one per line; a local "
        "path, or else a key in the output bucket) instead of the shards. The list "
        "is dealt out across servers and checkpointed per server.",
    )
    parser.add_argument(
        "--pdf_dir",
        type=str,
        default=PDF_ARCHIVE_PDF_DIR,
        help="Directory containing PDFs within the PDF archive",
    )
    parser.add_argument(
        "--max_pdfs",
        type=int,
        default=None,
        help="Stop after this many PDFs (overrides --num_pages_to_process, which "
        "caps at 1000 PDFs per unit); by default all of this server's shards",
    )
    parser.add_argument(
        "--pages_per_batch",
        type=int,
        default=15000,
        help="Pages to OCR, embed and upload together, at least. PDFs are "
        "downloaded and extracted --batch_size at a time, then regrouped by page "
        "count, since PDFs range from 1 to over 10,000 pages: whole downloads are "
        "grouped until they have this many pages. A smaller --batch_size makes "
        "the page batches closer to this size.",
    )
    # No cap unless --num_pages_to_process or --max_pdfs is given.
    parser.set_defaults(num_pages_to_process=None)
    args = parser.parse_args()

    # ---------------------------------------------------------------------------
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    work_dir = os.path.join(project_root, "data", "prod")
    # Anything left from an interrupted run is redone from the shard checkpoints.
    shutil.rmtree(work_dir, ignore_errors=True)
    local_dm = DataModel(work_dir)
    remote_dm = DataModel(args.remote_data_dir)
    local_perf_path = local_dm.performance_file_path(
        f"embedding_pipeline_{args.server_id}"
    )
    remote_perf_path = remote_dm.performance_file_path(
        f"embedding_pipeline_{args.server_id}"
    )

    os.makedirs(local_dm.data_dir, exist_ok=True)
    os.makedirs(local_dm.checkpoints_directory, exist_ok=True)
    os.makedirs(local_dm.performance_directory, exist_ok=True)

    # Totals not kept by the pipeline's stages, reported with their times.
    totals: dict[str, float] = {"download": 0.0, "pdfs_processed": 0}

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
    ocr_kwargs: dict = {}
    if args.ocr_type in ("easyocr", "olmocr"):
        ocr_kwargs["languages"] = args.ocr_languages.split(",")
        ocr_kwargs["gpu"] = args.ocr_gpu

    num_workers = args.num_workers or os.cpu_count() or 1

    overall_start_time = time.time()

    if args.max_pdfs is not None:
        max_files_to_process = args.max_pdfs
    elif args.num_pages_to_process is not None:
        max_files_to_process = args.num_pages_to_process * 1000
    else:
        max_files_to_process = math.inf
    shards = digest_shards(args.shard_prefix_length)[args.server_id :: args.num_servers]
    digests: list[str] | None = None
    if args.digests_file:
        digests_path = args.digests_file
        if not os.path.exists(digests_path):
            digests_path = os.path.join(work_dir, os.path.basename(args.digests_file))
            data_loader.download_file(args.digests_file, digests_path)
        with open(digests_path) as f:
            lines = (line.strip() for line in f)
            all_digests = sorted({line for line in lines if line})
        digests = all_digests[args.server_id :: args.num_servers]
        logging.info(f"{len(digests)} of {len(all_digests)} listed PDFs to process")
    run_extraction = (
        args.do_text_embedding
        or args.do_img_embedding
        or args.do_metadata_collection
        or args.do_ocr
    )

    def pdf_iters():
        """Yields (name, iterator) for each checkpointed source of PDFs."""
        if digests is not None:
            stem = os.path.splitext(os.path.basename(args.digests_file))[0]
            job_name = f"embedding_pipeline_list_{stem}_{args.server_id}"
            yield (
                stem,
                DigestListIterator(
                    pdf_data_loader,
                    digests,
                    prefix=args.pdf_dir,
                    remote_checkpoint_path=remote_dm.checkpoint_file_path(job_name),
                    local_checkpoint_path=local_dm.checkpoint_file_path(job_name),
                    local_dir=work_dir,
                    use_multiprocessing=False,
                    checkpoint_loader=data_loader,
                ),
            )
            return
        for shard in shards:
            job_name = f"embedding_pipeline_shard_{shard}"
            # Threads, not processes: the other stages run in threads, and
            # forking a multi-threaded process can deadlock the children.
            yield (
                f"shard {shard}",
                RemoteDirectoryIterator(
                    pdf_data_loader,
                    args.pdf_dir,
                    remote_checkpoint_path=remote_dm.checkpoint_file_path(job_name),
                    local_checkpoint_path=local_dm.checkpoint_file_path(job_name),
                    local_dir=work_dir,
                    use_multiprocessing=False,
                    checkpoint_loader=data_loader,
                    name_prefix=shard,
                ),
            )

    def downloads():
        downloaded = 0
        number = 0
        for source, pdf_iter in pdf_iters():
            if downloaded >= max_files_to_process:
                return
            while downloaded < max_files_to_process:
                download_dm = DataModel(os.path.join(work_dir, f"download_{number}"))
                start = time.time()
                pdf_files = pdf_iter.download_batch(
                    max_keys=min(args.batch_size, max_files_to_process - downloaded),
                    filter_fn=lambda key: key.endswith(".pdf"),
                    local_dir=download_dm.pdf_directory,
                )
                totals["download"] += time.time() - start
                if not pdf_files:
                    break
                downloaded += len(pdf_files)
                logging.info(f"Download {number}: {len(pdf_files)} PDFs from {source}")
                yield Download(
                    download_dm,
                    pdf_files,
                    pdf_iter=pdf_iter,
                    checkpoint=pdf_iter.checkpoint_state(),
                )
                number += 1

    def report(batch: PageBatch) -> None:
        totals["pdfs_processed"] += batch.num_pdfs
        times = totals | pipeline.times
        logging.info(f"Pipeline times: {times}")
        with open(local_perf_path, "w") as f:
            json.dump(times, f, indent=2)
        data_loader.upload_file(local_perf_path, remote_perf_path)

    # PDFs are downloaded and extracted --batch_size at a time, then regrouped
    # into batches of pages for the stages whose work goes with the page count.
    # Each stage has its own thread: while the GPU embeds page batch k, k+1 is
    # OCR'd (with --do_ocr), the next PDFs are extracted and downloaded, and k-1
    # is uploaded.
    stages: list[ProcessingStage] = []
    if run_extraction:
        # The PDFs are deleted once extracted, to free the disk: several batches
        # can wait behind the GPU.
        stages.append(
            PDFExtractionStage(
                num_workers,
                render_ocr_pages=args.do_ocr,
                remove_pdfs=True,
                stall_seconds=args.extraction_stall_seconds,
            )
        )
    stages.append(PageBatcher(work_dir, args.pages_per_batch))
    if args.do_ocr:
        stages.append(
            OCRProcessingStage(
                args.ocr_type, num_processes=args.num_workers, **ocr_kwargs
            )
        )
    if args.do_text_embedding:
        stages.append(TextEmbeddingStage(args.text_model_type))
    if args.do_img_embedding:
        stages.append(
            PageImageEmbeddingStage(args.visual_model_type, cpu_count=num_workers)
        )
    stages.append(
        Upload(
            data_loader,
            remote_dm,
            pages=run_extraction,
            text_embeddings=args.do_text_embedding,
            image_embeddings=args.do_img_embedding,
            on_uploaded=report,
        )
    )
    pipeline = PDFProcessingPipeline(stages)
    pipeline.run(downloads())

    # After all batches are processed, clean up the directories
    if os.path.exists(local_dm.data_dir):
        shutil.rmtree(local_dm.data_dir)
        os.makedirs(local_dm.data_dir, exist_ok=True)

    logging.info(f"Pipeline times: {totals | pipeline.times}")
    print("TOTAL TIME TO LOAD IS ", (time.time() - overall_start_time))


if __name__ == "__main__":
    main()
