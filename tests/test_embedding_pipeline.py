import errno
import json
import os
import shutil
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from PIL import Image

from govscape.config import DataModel
from govscape.pdf_processing_pipeline import PDFProcessingPipeline
from govscape.processing import pdf_extraction_stage
from govscape.processing.page_image_embedding_stage import PageImageEmbeddingStage
from govscape.processing.pdf_extraction_stage import PDFExtractionStage
from govscape.processing.processing_stage import Batch
from govscape.processing.text_embedding_stage import TextEmbeddingStage
from govscape.processing.utils import Download, PageBatcher


@pytest.fixture()
def sample_pdfs(tmp_path):
    """(data_model, pdf_files): copies of the small sample PDFs, and an empty
    data directory."""
    source_pdfs = (
        Path(__file__).resolve().parent
        / "test_data"
        / "old_Test_Data"
        / "small"
        / "PDFs"
    )
    pdf_dir = tmp_path / "pdfs"
    shutil.copytree(source_pdfs, pdf_dir)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pdf_files = sorted(str(f) for f in pdf_dir.glob("*.pdf"))
    return DataModel(str(data_dir)), pdf_files


def test_pdf_extraction_stage_raises_on_missing_file(tmp_path):
    batch = Batch(DataModel(str(tmp_path)), [str(tmp_path / "nonexistent.pdf")])
    with pytest.raises(ValueError, match="PDF file"):
        PDFExtractionStage(cpu_count=1).process(batch)


def test_embedding_stages_skip_batches_without_pages(tmp_path):
    batch = Batch(DataModel(str(tmp_path / "nonexistent")))
    assert TextEmbeddingStage(model_type="Dummy").process(batch) is batch
    assert PageImageEmbeddingStage(model_type="Dummy").process(batch) is batch
    assert not (tmp_path / "nonexistent").exists()


def _stems(directory: Path, pattern: str) -> set[str]:
    return {f.stem for f in directory.glob(pattern)}


def test_pipeline_extracts_and_embeds_pages(sample_pdfs):
    data_model, pdf_files = sample_pdfs
    pipeline = PDFProcessingPipeline(
        [
            PDFExtractionStage(cpu_count=2, remove_pdfs=True),
            TextEmbeddingStage(model_type="Dummy"),
            PageImageEmbeddingStage(model_type="Dummy"),
        ]
    )
    pipeline.run([Batch(data_model, pdf_files)])

    assert set(pipeline.times) == {"extract", "text embedding", "image embedding"}
    assert not any(Path(pdf_file).exists() for pdf_file in pdf_files)

    # One text embedding per page with text, one image embedding per page.
    for pdf_file in pdf_files:
        digest = Path(pdf_file).stem
        image_pages = _stems(Path(data_model.img_pdf_directory(digest)), "*.jpeg")
        assert image_pages
        assert (
            _stems(Path(data_model.embedding_img_pg_pdf_directory(digest)), "*.npy")
            == image_pages
        )
        assert _stems(
            Path(data_model.embedding_pdf_directory(digest)), "*.npy"
        ) == _stems(Path(data_model.txt_pdf_directory(digest)), "*.txt")


def test_long_pdfs_are_extracted_in_page_ranges_with_the_same_result(
    sample_pdfs, tmp_path, monkeypatch
):
    _, pdf_files = sample_pdfs

    def extract(directory):
        data_model = DataModel(str(directory))
        PDFExtractionStage(cpu_count=2).process(Batch(data_model, pdf_files))
        return {
            str(path.relative_to(directory)): path.read_bytes()
            for path in Path(directory).rglob("*")
            if path.is_file()
        }

    whole = extract(tmp_path / "whole")
    monkeypatch.setattr(pdf_extraction_stage, "PAGES_PER_TASK", 1)
    in_ranges = extract(tmp_path / "in_ranges")
    assert in_ranges.keys() == whole.keys()
    assert in_ranges == whole


def _download(work_dir: Path, number: int, page_counts: list[int]) -> Download:
    """A Download of extracted PDFs with these page counts."""
    data_model = DataModel(str(work_dir / f"download_{number}"))
    for i, num_pages in enumerate(page_counts):
        digest = f"D{number}P{i}"
        os.makedirs(data_model.metadata_pdf_directory(digest))
        with open(data_model.metadata_file_path(digest), "w") as f:
            json.dump({"num_pages": num_pages}, f)
    return Download(data_model, pdf_iter=MagicMock(), checkpoint={"after": number})


def test_write_errors_fail_the_pdf_unless_the_disk_is_full(sample_pdfs, monkeypatch):
    data_model, pdf_files = sample_pdfs
    args = (data_model, pdf_files[0], 0, 1, False)

    def save(error):
        def raise_error(*args, **kwargs):
            raise error

        return raise_error

    # e.g. a page too large for JPEG: the PDF fails, the batch goes on.
    monkeypatch.setattr(
        Image.Image, "save", save(OSError("broken data stream when writing image file"))
    )
    assert not pdf_extraction_stage._convert_pages(*args)
    monkeypatch.setattr(Image.Image, "save", save(ValueError("bad image")))
    assert not pdf_extraction_stage._convert_pages(*args)
    # A full disk fails the batch.
    monkeypatch.setattr(
        Image.Image, "save", save(OSError(errno.ENOSPC, "No space left on device"))
    )
    with pytest.raises(OSError):
        pdf_extraction_stage._convert_pages(*args)


def test_extraction_tasks_give_up_once_stalled():
    start = time.time()
    results = pdf_extraction_stage._run_tasks(
        time.sleep,
        [(0,), (600,), (0,)],
        processes=2,
        abandoned="abandoned",
        stall_seconds=5,
    )
    # The finished tasks keep their results; the stuck one is killed, not waited on.
    assert results == [None, "abandoned", None]
    assert time.time() - start < 60
    assert pdf_extraction_stage._run_tasks(
        pow, [(2, 3), (3, 2)], processes=2, abandoned=None
    ) == [8, 9]
    # Errors in a task (e.g. a full disk) aren't treated as stalls: they're raised.
    with pytest.raises(ValueError):
        pdf_extraction_stage._run_tasks(
            int, [("1",), ("x",)], processes=2, abandoned=None
        )


def test_page_batches_hold_whole_downloads(tmp_path):
    """Each page batch carries the checkpoints of exactly the downloads whose
    PDFs it holds, so a run resumed from a saved checkpoint never redoes a PDF
    that was already uploaded."""
    downloads = [
        _download(tmp_path, n, pages)
        for n, pages in enumerate([[6, 6], [3], [10, 1], [2]])
    ]
    batcher = PageBatcher(str(tmp_path), pages_per_batch=10)

    batches = [
        (
            sorted(os.listdir(batch.data_model.metadata_directory)),
            [checkpoint for _, checkpoint in batch.checkpoints],
            batch.num_pages,
        )
        for batch in batcher.process_stream(iter(downloads))
    ]

    assert batches == [
        (["D0P0", "D0P1"], [{"after": 0}], 12),
        (["D1P0", "D2P0", "D2P1"], [{"after": 1}, {"after": 2}], 14),
        (["D3P0"], [{"after": 3}], 2),
    ]
