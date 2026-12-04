"""OCR Processing Stage - Extracts text from PDF pages using OCR engines."""

import importlib
import logging
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import NamedTuple

import numpy as np

from PIL import Image

from .ocr.base_ocr import BaseOCR
from .processing_stage import Batch, ProcessingStage

# PDFExtractionStage (with render_ocr_pages) decides which pages need OCR, with
# needs_ocr(), and renders them at ocr_render_scale(), as it extracts them.

# A page needs OCR if its PDF text layer is missing or nearly empty (e.g. a bare
# page number)...
MAX_TEXT_LAYER_CHARS = 20
# ...and it isn't blank: at least MIN_INK_FRACTION of its pixels are darker than
# INK_LEVEL. On a sample of the archive's pages without a text layer, this
# excluded only truly blank pages (~9% of them).
INK_LEVEL = 160
MIN_INK_FRACTION = 0.002

# pdfium renders at 72 dpi (one pixel per PDF point) at scale 1.
PDF_POINTS_PER_INCH = 72
# Tesseract is most accurate on text rendered at about 300 dpi.
OCR_DPI = 300
# Tesseract's time grows much faster than a page's pixels: a 43x35 in drawing at
# 300 dpi (114 MP) takes ~160 s against ~1 s for a letter page (8 MP). Larger
# pages are rendered for OCR at a lower dpi, to about this many pixels.
MAX_OCR_PIXELS = 40_000_000


def needs_ocr(page_text: str, page_image: Image.Image) -> bool:
    """Whether a page, given its text layer and its 72 dpi render, needs OCR."""
    if len(page_text.strip()) > MAX_TEXT_LAYER_CHARS:
        return False
    gray = np.asarray(page_image.convert("L"))
    return bool((gray < INK_LEVEL).mean() >= MIN_INK_FRACTION)


def ocr_render_scale(width: float, height: float) -> float:
    """The pdfium render scale for OCR of a page width x height points: OCR_DPI,
    lowered for large-format pages (drawings, maps) to stay within
    MAX_OCR_PIXELS."""
    return min(
        OCR_DPI / PDF_POINTS_PER_INCH, (MAX_OCR_PIXELS / (width * height)) ** 0.5
    )


# ocr_type -> (module in govscape.processing.ocr, class)
_OCR_ENGINES = {
    "easyocr": ("easyocr_impl", "EasyOCRImpl"),
    "olmocr": ("olmocr_impl", "OLMOcrImpl"),
    "tesseract": ("tesseract_impl", "TesseractImpl"),
}


def _ocr_engine_class(ocr_type: str) -> type[BaseOCR]:
    if ocr_type not in _OCR_ENGINES:
        raise ValueError(
            f"Unsupported OCR type: {ocr_type}. Must be one of: {list(_OCR_ENGINES)}",
        )
    # Imported by name so that only the chosen engine's module, and its
    # dependencies, are loaded.
    module, name = _OCR_ENGINES[ocr_type]
    return getattr(importlib.import_module(f".ocr.{module}", __package__), name)


class _Page(NamedTuple):
    digest: str
    page_num: int
    path: str


class OCRProcessingStage(ProcessingStage):
    """Processing stage that OCRs the pages PDFExtractionStage rendered for it.

    With render_ocr_pages, PDFExtractionStage renders each page whose PDF text
    layer is missing or nearly empty, and that isn't blank, at high resolution to
    {ocr_image_directory}/{digest}/{digest}_{pg_no}.png. This stage writes their
    text to {txt_directory}/{digest}/{digest}_{pg_no}.txt, then deletes every
    render, including those of pages that failed.

    Pages are OCR'd in batches of pages_per_batch, each batch in one of
    num_processes worker processes; engine_kwargs go to the engine.
    """

    def __init__(
        self,
        ocr_type: str = "easyocr",
        num_processes: int | None = None,
        pages_per_batch: int | None = None,
        **engine_kwargs,
    ):
        cpus = os.cpu_count() or 1
        if ocr_type == "tesseract":
            # One single-threaded Tesseract per CPU, each handed a few pages at a
            # time as it finishes, so no CPU waits on another's slowest page.
            default_processes, default_pages_per_batch = cpus, 4
            engine_kwargs.setdefault("max_workers", 1)
        else:
            # A worker holds its batch's renders in memory, a few MB each.
            default_processes, default_pages_per_batch = min(4, cpus), 32
        self.ocr_type = ocr_type
        self.name = f"ocr ({ocr_type})"
        self.num_processes = num_processes or default_processes
        self.pages_per_batch = pages_per_batch or default_pages_per_batch
        self.engine_kwargs = engine_kwargs
        self.logger = logging.getLogger(__name__)
        # Resolve the name now so a typo fails here. The engine itself is only ever
        # instantiated inside the worker processes (see _init_ocr_worker), so the
        # parent never loads an OCR model it wouldn't use.
        _ocr_engine_class(ocr_type)

    def process(self, batch: Batch) -> Batch:
        data_model = batch.data_model
        pages: list[_Page] = []
        if os.path.isdir(data_model.ocr_image_directory):
            for digest_dir in os.scandir(data_model.ocr_image_directory):
                for page_file in os.listdir(digest_dir.path):
                    stem, extension = os.path.splitext(page_file)
                    if extension == ".png":
                        page_num = int(stem.rsplit("_", 1)[1])
                        path = os.path.join(digest_dir.path, page_file)
                        pages.append(_Page(digest_dir.name, page_num, path))
        pages.sort()
        self.logger.info(f"OCR needed for {len(pages)} pages")
        page_groups = [
            pages[start : start + self.pages_per_batch]
            for start in range(0, len(pages), self.pages_per_batch)
        ]

        processed_count = error_count = 0
        with ProcessPoolExecutor(
            max_workers=self.num_processes,
            mp_context=get_context("spawn"),
            initializer=_init_ocr_worker,
            initargs=(self.ocr_type, self.engine_kwargs),
        ) as executor:
            results = executor.map(
                _process_batch_in_process,
                [[page.path for page in group] for group in page_groups],
            )
            for group, texts in zip(page_groups, results, strict=True):
                for page, text in zip(group, texts, strict=True):
                    if text is None:
                        error_count += 1
                        continue
                    txt_path = data_model.txt_page_path(page.digest, page.page_num)
                    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
                    with open(txt_path, "w", encoding="utf-8") as f:
                        f.write(text)
                    processed_count += 1
        shutil.rmtree(data_model.ocr_image_directory, ignore_errors=True)

        self.logger.info(
            f"OCR processing complete. Processed: {processed_count}, "
            f"Errors: {error_count}",
        )
        return batch


# Per-worker OCR engine, built once by the process pool initializer and reused
# across every batch that worker handles (avoids reloading the model per batch).
_WORKER_OCR_ENGINE: BaseOCR | None = None


def _init_ocr_worker(ocr_type: str, engine_kwargs: dict) -> None:
    global _WORKER_OCR_ENGINE
    _WORKER_OCR_ENGINE = _ocr_engine_class(ocr_type)(**engine_kwargs)


def _process_batch_in_process(image_paths: list[str]) -> list[str | None]:
    """OCR a batch of page renders; None for each page that failed."""
    logger = logging.getLogger(__name__)
    assert _WORKER_OCR_ENGINE is not None  # Built by the pool initializer.
    texts: list[str | None] = [None] * len(image_paths)
    loaded: list[tuple[int, np.ndarray]] = []
    for i, path in enumerate(image_paths):
        try:
            with Image.open(path) as image:
                loaded.append((i, np.asarray(image.convert("L"))))
        except Exception as e:
            logger.error(f"Failed to read OCR render {path}: {e}")
    try:
        results = _WORKER_OCR_ENGINE.extract_text([image for _, image in loaded])
    except Exception as e:
        logger.error(f"OCR failed for batch with {len(loaded)} images: {e}")
        return texts
    for (i, _), text in zip(loaded, results, strict=True):
        texts[i] = text
    return texts
