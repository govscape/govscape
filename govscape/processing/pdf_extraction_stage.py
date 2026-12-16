import errno
import json
import logging
import os
import queue
import shutil
from collections.abc import Callable
from multiprocessing import get_context
from typing import Any

import pypdfium2

from ..config import DataModel
from .ocr_processing_stage import needs_ocr, ocr_render_scale
from .processing_stage import Batch, ProcessingStage

# Long PDFs are extracted in tasks of this many pages, so one 10,000-page PDF
# doesn't keep a single process busy while the others sit idle.
PAGES_PER_TASK = 100

# Once no task has finished for this long, the tasks still running are given up
# on, and their PDFs are treated as unparseable: a page with enormous vector
# content can take pdfium hours to render, and it would hold up the whole batch.
STALL_SECONDS = 600

DISK_FULL_ERRNOS = (errno.ENOSPC, errno.EDQUOT)


def extracted_pdfs(data_model: DataModel) -> list[tuple[str, int]]:
    """(digest, page count) of each PDF fully extracted into data_model, in
    digest order."""
    if not os.path.isdir(data_model.metadata_directory):
        return []
    pdfs = []
    for digest in sorted(os.listdir(data_model.metadata_directory)):
        with open(data_model.metadata_file_path(digest)) as f:
            pdfs.append((digest, json.load(f)["num_pages"]))
    return pdfs


def _pdf_name(pdf_file: str) -> str:
    return os.path.splitext(os.path.basename(pdf_file))[0]


def _remove_pdf(data_model: DataModel, pdf_name: str) -> None:
    """Remove everything extracted from a PDF that couldn't be fully extracted,
    so that it isn't one of the extracted_pdfs."""
    for directory in data_model.extracted_pdf_directories(pdf_name):
        shutil.rmtree(directory, ignore_errors=True)


def _page_count(pdf_file: str) -> int | None:
    try:
        return len(pypdfium2.PdfDocument(pdf_file))
    except Exception:
        return None


def _convert_pages(
    data_model: DataModel,
    pdf_file: str,
    first_page: int,
    end_page: int,
    render_ocr_pages: bool,
) -> bool:
    """Extract pages [first_page, end_page) of pdf_file; the task that starts at
    page 0 also writes the PDF's metadata.json. Returns whether they could all be
    parsed; on failure the caller removes the PDF."""
    pdf_name = _pdf_name(pdf_file)
    os.makedirs(data_model.txt_pdf_directory(pdf_name), exist_ok=True)
    os.makedirs(data_model.img_pdf_directory(pdf_name), exist_ok=True)
    try:
        pdf = pypdfium2.PdfDocument(pdf_file)
        num_pages = len(pdf)
        if first_page == 0:
            metadata = {
                "pretty_name": pdf.get_metadata_value("Title").strip(),
                "digest": pdf_name,
                "creation_date": pdf.get_metadata_value("CreationDate") or "Unknown",
                "num_pages": num_pages,
            }
            os.makedirs(data_model.metadata_pdf_directory(pdf_name), exist_ok=True)
            with open(data_model.metadata_file_path(pdf_name), "w") as json_file:
                json.dump(metadata, json_file, indent=4)
    except Exception:
        return False

    # Write each page as soon as it is rendered: holding every rendered page of a
    # long PDF (or of a large-format one) in memory can use gigabytes.
    for page_num in range(first_page, end_page):
        try:
            page = pdf[page_num]
            page_text = page.get_textpage().get_text_bounded()
            image = page.render(scale=1.0).to_pil()
            ocr_image = None
            if render_ocr_pages and needs_ocr(page_text, image):
                scale = ocr_render_scale(*page.get_size())
                ocr_image = page.render(scale=scale, grayscale=True).to_pil()
        except Exception:
            return False
        # A full disk isn't the PDF's fault, so it fails the batch; any other error
        # while writing (e.g. a page too large for JPEG) fails just the PDF.
        try:
            if page_text:
                with open(
                    data_model.txt_page_path(pdf_name, page_num), "w", encoding="utf-8"
                ) as text_file:
                    text_file.write(page_text)
            image.save(data_model.img_page_path(pdf_name, page_num), format="JPEG")
            if ocr_image is not None:
                ocr_path = data_model.ocr_img_page_path(pdf_name, page_num)
                os.makedirs(os.path.dirname(ocr_path), exist_ok=True)
                # PNG: JPEG artifacts around glyphs cost OCR accuracy. The render
                # is read once and deleted, so favour fast compression over size.
                ocr_image.save(ocr_path, format="PNG", compress_level=1)
        except OSError as error:
            if error.errno in DISK_FULL_ERRNOS:
                raise
            return False
        except Exception:
            return False
    return True


def _work(func: Callable, tasks, finished) -> None:
    for i, args in iter(tasks.get, None):
        try:
            finished.put((i, True, func(*args)))
        except BaseException as error:
            finished.put((i, False, error))


def _run_tasks(
    func: Callable,
    args: list[tuple],
    processes: int,
    abandoned: Any,
    stall_seconds: float = STALL_SECONDS,
) -> list:
    """[func(*a) for a in args], run by spawned processes in order. If no task
    finishes for stall_seconds, the processes are killed and the unfinished tasks'
    results are `abandoned`; an exception in a task is raised here.

    (multiprocessing.Pool can't do this: killing its processes can leave one
    holding the lock on its task queue, and Pool.terminate() then waits forever.)
    """
    ctx = get_context("spawn")
    tasks, finished = ctx.Queue(), ctx.Queue()
    for task in enumerate(args):
        tasks.put(task)
    for _ in range(processes):
        tasks.put(None)
    workers = [
        ctx.Process(target=_work, args=(func, tasks, finished), daemon=True)
        for _ in range(processes)
    ]
    for worker in workers:
        worker.start()
    results = [abandoned] * len(args)
    done = 0
    try:
        while done < len(args):
            i, ok, result = finished.get(timeout=stall_seconds)
            if not ok:
                raise result
            results[i] = result
            done += 1
    except queue.Empty:
        logging.warning(
            f"Gave up on {len(args) - done} task(s) after {stall_seconds} s "
            "without any task finishing"
        )
    finally:
        if done < len(args):  # Stalled, or a task raised.
            # Killed outright: some native libs' SIGTERM handlers can deadlock.
            for worker in workers:
                worker.kill()
            # The queue's feeder thread can't flush to dead readers; don't wait
            # for it at exit.
            tasks.cancel_join_thread()
        for worker in workers:
            worker.join()
    return results


def _convert_single_pdf(data_model, pdf_file, render_ocr_pages=False):
    num_pages = _page_count(pdf_file) or 0
    if _convert_pages(data_model, pdf_file, 0, num_pages, render_ocr_pages):
        return True
    _remove_pdf(data_model, _pdf_name(pdf_file))
    return False


class PDFExtractionStage(ProcessingStage):
    """Extracts each PDF's metadata, and each page's text and 72 dpi image.

    With render_ocr_pages, the pages that need OCR are also rendered at OCR_DPI
    (lower for large-format pages) into data_model.ocr_image_directory, for
    OCRProcessingStage. Long PDFs are split into tasks of PAGES_PER_TASK pages,
    longest PDFs first, so the processes finish together.
    """

    name = "extract"

    def __init__(
        self,
        cpu_count: int,
        render_ocr_pages: bool = False,
        remove_pdfs: bool = False,
        stall_seconds: float = STALL_SECONDS,
    ):
        """With remove_pdfs, each batch's PDF files are deleted once extracted. If
        no task finishes for stall_seconds, the unfinished PDFs are given up on."""
        self.cpu_count = cpu_count
        self.render_ocr_pages = render_ocr_pages
        self.remove_pdfs = remove_pdfs
        self.stall_seconds = stall_seconds

    def process(self, batch: Batch) -> Batch:
        data_model, pdf_files = batch.data_model, batch.pdf_files
        missing = [f for f in pdf_files if not os.path.isfile(f)]
        if missing:
            raise ValueError(
                f"{len(missing)} PDF file(s) not found, e.g.: {missing[0]}"
            )
        tasks: list[tuple[str, int, int]] = []  # Longest PDFs first.
        for pdf_file, num_pages in sorted(
            ((f, _page_count(f)) for f in pdf_files),
            key=lambda pdf: -(pdf[1] or 0),
        ):
            if num_pages is None:  # Unreadable; its task reports the failure.
                tasks.append((pdf_file, 0, 0))
                continue
            for first_page in range(0, max(num_pages, 1), PAGES_PER_TASK):
                end_page = min(first_page + PAGES_PER_TASK, num_pages)
                tasks.append((pdf_file, first_page, end_page))

        results = _run_tasks(
            _convert_pages,
            [
                (data_model, pdf_file, first, end, self.render_ocr_pages)
                for pdf_file, first, end in tasks
            ],
            self.cpu_count,
            abandoned=None,
            stall_seconds=self.stall_seconds,
        )
        given_up = {
            pdf_file
            for (pdf_file, _, _), ok in zip(tasks, results, strict=True)
            if ok is None
        }
        for pdf_file in sorted(given_up):
            logging.warning(f"Gave up on extracting {pdf_file}")
        failed = {
            pdf_file
            for (pdf_file, _, _), ok in zip(tasks, results, strict=True)
            if not ok
        }
        for pdf_file in failed:
            _remove_pdf(data_model, _pdf_name(pdf_file))
        parsed = len(pdf_files) - len(failed)
        logging.info(f"PDFs successfully parsed: {parsed} / {len(pdf_files)}")
        if self.remove_pdfs:
            for pdf_file in pdf_files:
                os.remove(pdf_file)
        return batch
