import queue
import threading
from collections.abc import Iterable, Iterator

from .processing.processing_stage import ProcessingStage

_DONE = object()


class PDFProcessingPipeline:
    """Passes batches through stages in order, each stage in its own thread, so
    stage i works on batch k while stage i + 1 works on batch k - 1.

    Batches are produced by iterating `batches` in its own thread too, and at most
    `depth` batches wait between neighbouring stages. Each stage gets its batches
    in order. The first exception stops every stage and is re-raised by run().
    """

    def __init__(self, stages: list[ProcessingStage], depth: int = 1):
        self.stages = stages
        self.depth = depth

    @property
    def times(self) -> dict[str, float]:
        """Seconds each stage has spent processing, by stage name."""
        return {stage.name: stage.seconds for stage in self.stages}

    def run(self, batches: Iterable) -> None:
        queues: list[queue.Queue] = [
            queue.Queue(maxsize=self.depth) for _ in self.stages
        ]
        stop = threading.Event()
        errors: list[BaseException] = []

        # put() and get() give up once another thread has failed, so no thread
        # waits forever on a neighbour that has stopped.
        def put(q: queue.Queue, item) -> bool:
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.5)
                    return True
                except queue.Full:
                    pass
            return False

        def get(q: queue.Queue):
            while not stop.is_set():
                try:
                    return q.get(timeout=0.5)
                except queue.Empty:
                    pass
            return _DONE

        def fail(error: BaseException) -> None:
            errors.append(error)
            stop.set()

        def produce() -> None:
            try:
                for batch in batches:
                    if not put(queues[0], batch):
                        return
                put(queues[0], _DONE)
            except BaseException as error:
                fail(error)

        def inputs(i: int) -> Iterator:
            while (batch := get(queues[i])) is not _DONE:
                yield batch

        def work(i: int) -> None:
            is_last = i + 1 == len(self.stages)
            try:
                for result in self.stages[i].process_stream(inputs(i)):
                    if not is_last and not put(queues[i + 1], result):
                        return
                if not is_last:
                    put(queues[i + 1], _DONE)
            except BaseException as error:
                fail(error)

        threads = [threading.Thread(target=produce, name="pipeline-source")]
        threads += [
            threading.Thread(target=work, args=(i,), name=f"pipeline-{stage.name}")
            for i, stage in enumerate(self.stages)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
