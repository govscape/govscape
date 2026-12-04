import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from ..config import DataModel


@dataclass
class Batch:
    """What a pipeline passes between its stages: a working directory in the
    DATA_MODEL.md layout, which the stages read and write in place, and the PDFs
    to extract into it, if any."""

    data_model: DataModel
    pdf_files: list[str] = field(default_factory=list)


class ProcessingStage:
    """One step of a PDFProcessingPipeline. Stages are configured once (e.g. with
    a loaded model) and then process every batch."""

    name = "stage"
    # Time spent in process(), over all batches.
    seconds = 0.0

    def process(self, batch: Any) -> Any:
        """Process one batch (a Batch, or a subclass a stage expects) and return
        what to pass to the next stage."""
        raise NotImplementedError

    def process_stream(self, batches: Iterator) -> Iterator:
        """Map the stream of input batches to the stream of output batches: by
        default one output per input, from process(). Override this instead of
        process() to regroup batches."""
        for batch in batches:
            start = time.time()
            result = self.process(batch)
            elapsed = time.time() - start
            self.seconds += elapsed
            logging.info(f"{self.name}: {elapsed:.1f} s")
            yield result
