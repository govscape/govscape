import threading
import time

import pytest

from govscape.pdf_processing_pipeline import PDFProcessingPipeline
from govscape.processing.processing_stage import ProcessingStage


class Map(ProcessingStage):
    def __init__(self, fn, name="map"):
        self.fn = fn
        self.name = name

    def process(self, batch):
        return self.fn(batch)


def run(items, stages):
    PDFProcessingPipeline(stages).run(items)


def test_items_pass_through_stages_in_order():
    seen = []
    run(range(5), [Map(lambda x: x * 10), Map(lambda x: x + 1), Map(seen.append)])
    assert seen == [1, 11, 21, 31, 41]


def test_stages_overlap():
    running = set()
    overlapped = threading.Event()

    def stage(name):
        def process(item):
            running.add(name)
            if len(running) > 1:
                overlapped.set()
            time.sleep(0.2)
            running.discard(name)
            return item

        return Map(process, name)

    run(range(3), [stage("a"), stage("b")])
    assert overlapped.is_set()


def test_error_in_a_stage_stops_the_pipeline_and_is_raised():
    produced = []

    def items():
        for i in range(1000):
            produced.append(i)
            yield i

    def fail_on_two(x):
        if x == 2:
            raise ValueError("bad item")
        return x

    with pytest.raises(ValueError, match="bad item"):
        run(items(), [Map(fail_on_two), Map(lambda x: x)])
    # The source stops soon after the failure instead of producing everything.
    assert len(produced) < 10


def test_a_stage_can_regroup_items():
    class Pairs(ProcessingStage):
        def process_stream(self, items):
            pair = []
            for item in items:
                pair.append(item)
                if len(pair) == 2:
                    yield pair
                    pair = []
            if pair:
                yield pair

    seen = []
    run(range(5), [Map(lambda x: x * 10), Pairs(), Map(seen.append)])
    assert seen == [[0, 10], [20, 30], [40]]


def test_times_are_kept_per_stage():
    pipeline = PDFProcessingPipeline(
        [Map(lambda x: time.sleep(0.05) or x, "slow"), Map(lambda x: x, "fast")]
    )
    pipeline.run(range(3))
    assert pipeline.times["slow"] >= 0.15
    assert pipeline.times["fast"] < pipeline.times["slow"]
