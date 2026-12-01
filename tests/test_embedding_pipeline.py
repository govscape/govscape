import shutil
from pathlib import Path

import pytest

from govscape.config import DataModel
from govscape.pdf_processing_pipeline import PDFProcessingPipeline
from govscape.processing import pdf_extraction_stage
from govscape.processing.page_image_embedding_stage import PageImageEmbeddingStage
from govscape.processing.pdf_extraction_stage import (
    PDFExtractionStage,
    _convert_single_pdf,
)
from govscape.processing.processing_stage import Batch
from govscape.processing.text_embedding_stage import TextEmbeddingStage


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


def test_convert_pdf_to_txt_img_and_metadata(sample_pdfs):
    data_model, pdf_files = sample_pdfs
    pdf_file = next(f for f in pdf_files if Path(f).name == "govscape_intro.pdf")
    _convert_single_pdf(data_model, pdf_file)

    pdf_stem = "govscape_intro"
    text_path = Path(data_model.txt_directory) / pdf_stem / f"{pdf_stem}_0.txt"
    image_path = Path(data_model.image_directory) / pdf_stem / f"{pdf_stem}_0.jpeg"

    assert text_path.exists()
    assert image_path.exists()

    text_content = text_path.read_text(encoding="utf-8").strip().lower()
    assert "govscape" in text_content


def test_convert_pdfs_to_txt_and_img_creates_outputs(sample_pdfs):
    data_model, pdf_files = sample_pdfs
    PDFExtractionStage(cpu_count=2).process(Batch(data_model, pdf_files))

    txt_base = Path(data_model.txt_directory)
    img_base = Path(data_model.image_directory)

    expected_dirs = {Path(pdf).stem for pdf in pdf_files}
    txt_dirs = {p.name for p in txt_base.iterdir() if p.is_dir()}
    img_dirs = {p.name for p in img_base.iterdir() if p.is_dir()}

    assert txt_dirs == expected_dirs
    assert img_dirs == expected_dirs

    total_txt_files = 0
    total_img_files = 0

    for stem in expected_dirs:
        txt_files = list((txt_base / stem).glob("*.txt"))
        img_files = list((img_base / stem).glob("*.jpeg"))
        total_txt_files += len(txt_files)
        total_img_files += len(img_files)

    assert total_txt_files > 0
    assert total_img_files > 0


def test_pdf_extraction_stage_raises_on_missing_file(tmp_path):
    batch = Batch(DataModel(str(tmp_path)), [str(tmp_path / "nonexistent.pdf")])
    with pytest.raises(ValueError, match="PDF file"):
        PDFExtractionStage(cpu_count=1).process(batch)


def test_embedding_stages_skip_batches_without_pages(tmp_path):
    batch = Batch(DataModel(str(tmp_path / "nonexistent")))
    assert TextEmbeddingStage(model_type="Dummy").process(batch) is batch
    assert PageImageEmbeddingStage(model_type="Dummy").process(batch) is batch
    assert not (tmp_path / "nonexistent").exists()


def test_pipeline_extracts_and_embeds_text(sample_pdfs):
    data_model, pdf_files = sample_pdfs
    pipeline = PDFProcessingPipeline(
        [
            PDFExtractionStage(cpu_count=2, remove_pdfs=True),
            TextEmbeddingStage(model_type="Dummy"),
        ]
    )
    pipeline.run([Batch(data_model, pdf_files)])

    assert set(pipeline.times) == {"extract", "text embedding"}
    assert not any(Path(pdf_file).exists() for pdf_file in pdf_files)

    txt_base = Path(data_model.txt_directory)
    img_base = Path(data_model.image_directory)

    embedding_base = Path(data_model.embedding_directory)
    for pdf_file in pdf_files:
        stem = Path(pdf_file).stem
        assert (txt_base / stem).exists()
        assert (img_base / stem).exists()
        txt_pages = {f.stem for f in (txt_base / stem).glob("*.txt")}
        assert {f.stem for f in (embedding_base / stem).glob("*.npy")} == txt_pages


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
