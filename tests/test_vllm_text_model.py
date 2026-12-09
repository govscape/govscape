import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import numpy as np

from transformers import AutoTokenizer

from govscape.text_embedding_models import Qwen3VLLM_TextEmbeddingModel

MODEL = Qwen3VLLM_TextEmbeddingModel.MODEL
MAX_TOKENS = Qwen3VLLM_TextEmbeddingModel.MAX_TOKENS


class FakeVLLM:
    """Answers /health (unhealthy for the first few checks, like a server that's
    still loading) and /v1/embeddings, embedding each token id list as
    [len(ids), ids[-1]]."""

    def __init__(self, unhealthy_checks=0):
        self.requests: list[dict] = []
        self.unhealthy_checks = unhealthy_checks
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                healthy = fake.unhealthy_checks <= 0
                fake.unhealthy_checks -= 1
                self.send_response(200 if self.path == "/health" and healthy else 503)
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                # Out of order, to check the client sorts by index.
                data = [
                    {"index": i, "embedding": [float(len(ids)), float(ids[-1])]}
                    for i, ids in enumerate(body["input"])
                ][::-1]
                payload = json.dumps({"data": data}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture
def fake_vllm():
    # Still loading for the first couple of health checks.
    fake = FakeVLLM(unhealthy_checks=2)
    yield fake
    fake.server.shutdown()


def test_embeds_batches_in_order_once_the_server_is_up(fake_vllm, monkeypatch):
    monkeypatch.setattr("govscape.text_embedding_models.time.sleep", lambda s: None)
    monkeypatch.setattr(Qwen3VLLM_TextEmbeddingModel, "TEXTS_PER_REQUEST", 3)
    model = Qwen3VLLM_TextEmbeddingModel(url=fake_vllm.url)
    # n words are n tokens, plus the end-of-text token.
    texts = [" ".join(["word"] * n) for n in range(1, 11)]

    embeddings = model.encode_text_batch(texts)

    assert fake_vllm.unhealthy_checks < 0
    assert embeddings.dtype == np.float32
    assert embeddings[:, 0].tolist() == list(range(2, 12))
    assert sorted(len(r["input"]) for r in fake_vllm.requests) == [1, 3, 3, 3]
    for request in fake_vllm.requests:
        assert request["model"] == MODEL


@pytest.mark.parametrize(
    "prefix_chars", [100, Qwen3VLLM_TextEmbeddingModel.PREFIX_CHARS]
)
def test_long_texts_keep_their_start_and_the_end_of_text_token(
    fake_vllm, tokenizer, monkeypatch, prefix_chars
):
    # With 100 characters, the prefix is too short and the full text is tokenized.
    monkeypatch.setattr(Qwen3VLLM_TextEmbeddingModel, "PREFIX_CHARS", prefix_chars)
    model = Qwen3VLLM_TextEmbeddingModel(url=fake_vllm.url)
    long_text = "The agency's report covers section 2019. " * 8000
    end_of_text = tokenizer.convert_tokens_to_ids("<|endoftext|>")

    model.encode_text_batch(["short page", long_text])

    short_ids, long_ids = fake_vllm.requests[0]["input"]
    assert short_ids == tokenizer("short page", add_special_tokens=False)[
        "input_ids"
    ] + [end_of_text]
    content = tokenizer(long_text, add_special_tokens=False)["input_ids"]
    assert long_ids == content[: MAX_TOKENS - 1] + [end_of_text]


def test_queries_get_the_instruction_prefix(fake_vllm, tokenizer):
    model = Qwen3VLLM_TextEmbeddingModel(url=fake_vllm.url)

    model.encode_text("clean water rules", is_query=True)

    expected = tokenizer(
        Qwen3VLLM_TextEmbeddingModel.QUERY_PREFIX + "clean water rules"
    )["input_ids"]
    assert fake_vllm.requests[0]["input"] == [expected]
