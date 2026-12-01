import logging
import os
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from ..config import DataModel
from ..data_loader import DataLoader, RemoteDirectoryIterator
from ..page_image_packs import pack_page_images
from .pdf_extraction_stage import extracted_pdfs
from .processing_stage import Batch, ProcessingStage


@dataclass(kw_only=True)
class Download(Batch):
    """A batch of PDFs downloaded from a shard of the PDF archive."""

    pdf_iter: RemoteDirectoryIterator
    # The shard's position after these PDFs, saved once they're all uploaded.
    checkpoint: dict


@dataclass(kw_only=True)
class PageBatch(Batch):
    """Whole downloads of extracted PDFs, OCR'd, embedded and uploaded
    together."""

    number: int
    num_pdfs: int = 0
    num_pages: int = 0
    # Saved once this batch is uploaded: the checkpoints of the downloads in it.
    # (A download with no PDFs that could be extracted still has one.)
    checkpoints: list[tuple[RemoteDirectoryIterator, dict]] = field(
        default_factory=list
    )


class PageBatcher(ProcessingStage):
    """Regroups extracted Downloads into PageBatches of at least pages_per_batch
    pages (except the last), in directories work_dir/pages_<number>.

    PDFs range from 1 to over 10,000 pages, so the stages whose work goes with the
    page count get batches of pages rather than of PDFs. A batch holds whole
    downloads, so the checkpoint saved after it's uploaded covers exactly its
    PDFs: a restarted run never redoes, and uploads again, a PDF already
    uploaded. Each PDF's extracted files are moved, not copied, and each
    download's directory is deleted once its PDFs are moved.
    """

    name = "page batching"

    def __init__(self, work_dir: str, pages_per_batch: int):
        self.work_dir = work_dir
        self.pages_per_batch = pages_per_batch

    def _new_batch(self, number: int) -> PageBatch:
        data_model = DataModel(os.path.join(self.work_dir, f"pages_{number}"))
        os.makedirs(data_model.data_dir)
        return PageBatch(data_model, number=number)

    def process_stream(self, downloads: Iterator[Download]) -> Iterator[PageBatch]:
        batch = self._new_batch(0)
        for download in downloads:
            for digest, num_pages in extracted_pdfs(download.data_model):
                for source, destination in zip(
                    download.data_model.extracted_pdf_directories(digest),
                    batch.data_model.extracted_pdf_directories(digest),
                    strict=True,
                ):
                    if os.path.isdir(source):
                        os.makedirs(os.path.dirname(destination), exist_ok=True)
                        os.rename(source, destination)
                batch.num_pdfs += 1
                batch.num_pages += num_pages
            shutil.rmtree(download.data_model.data_dir)
            batch.checkpoints.append((download.pdf_iter, download.checkpoint))
            if batch.num_pages >= self.pages_per_batch:
                yield batch
                batch = self._new_batch(batch.number + 1)
        if batch.num_pdfs or batch.checkpoints:
            yield batch


class Upload(ProcessingStage):
    """Uploads each PageBatch's results to remote_dm, then saves its checkpoints,
    deletes its directory and calls on_uploaded(batch).

    The pipeline passes batches in order, so a checkpoint only ever moves past
    PDFs whose results are on the remote. With pages, a batch's page text, page
    images and metadata are uploaded; with text_embeddings or image_embeddings,
    those embeddings.
    """

    name = "upload"

    def __init__(
        self,
        data_loader: DataLoader,
        remote_dm: DataModel,
        pages: bool = True,
        text_embeddings: bool = True,
        image_embeddings: bool = True,
        on_uploaded: Callable[[PageBatch], None] | None = None,
    ):
        self.data_loader = data_loader
        self.remote_dm = remote_dm
        self.pages = pages
        self.text_embeddings = text_embeddings
        self.image_embeddings = image_embeddings
        self.on_uploaded = on_uploaded

    def process(self, batch: PageBatch) -> PageBatch:
        local_dm, remote_dm = batch.data_model, self.remote_dm
        if batch.num_pdfs and self.pages:
            self.data_loader.upload_directory(
                local_dm.txt_directory, remote_dm.txt_directory, compress=True
            )
            # The pages' images go up as one pack, and before the metadata, which
            # records where in the pack each PDF's pages are.
            pack_name = pack_page_images(local_dm)
            if pack_name:
                self.data_loader.upload_file(
                    local_dm.img_pack_path(pack_name),
                    remote_dm.img_pack_path(pack_name),
                )
            self.data_loader.upload_directory(
                local_dm.metadata_directory, remote_dm.metadata_directory, compress=True
            )
        if batch.num_pdfs and self.text_embeddings:
            self.data_loader.upload_directory(
                local_dm.embedding_directory,
                remote_dm.embedding_directory,
                compress=True,
            )
        if batch.num_pdfs and self.image_embeddings:
            self.data_loader.upload_directory(
                local_dm.embedding_img_pg_directory,
                remote_dm.embedding_img_pg_directory,
                compress=True,
            )
        for pdf_iter, checkpoint in batch.checkpoints:
            pdf_iter.save_checkpoint(checkpoint)
        shutil.rmtree(local_dm.data_dir)
        logging.info(
            f"Batch {batch.number} uploaded ({batch.num_pdfs} PDFs, "
            f"{batch.num_pages} pages)"
        )
        if self.on_uploaded:
            self.on_uploaded(batch)
        return batch
