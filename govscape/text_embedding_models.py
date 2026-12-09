# global vars
import os
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import requests
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from .model_device import LazyDeviceModel

GPU_BATCH_SIZE = 16
BATCH_SIZE = 128


class TextEmbeddingModel(ABC):
    # Whether the model runs in another process (a server), leaving this process
    # free to use the GPU while it waits for embeddings.
    SERVED_REMOTELY = False

    @property
    @abstractmethod
    def d(self):
        pass

    @abstractmethod
    def encode_text(self, text):
        pass

    @abstractmethod
    def encode_text_batch(self, texts):
        pass


class _SentenceTransformerModel(LazyDeviceModel, TextEmbeddingModel):
    def __init__(self, model_name):
        # Loaded on the CPU; LazyDeviceModel moves it on first use.
        self.model = SentenceTransformer(model_name, device="cpu")

    @property
    def d(self):
        return self.model.get_sentence_embedding_dimension()

    def _move_model_to(self, device):
        # fp16 is a GPU-only optimization; converting to half precision on CPU
        # is unsupported/unoptimized in PyTorch and makes inference an order
        # of magnitude slower rather than faster.
        if device.type != "cpu":
            self.model.half()
        self.model.to(device)

    def encode_image(self, jpg_path):
        raise NotImplementedError("TextEmbeddingModel does not support image encoding.")


class ST_TextEmbeddingModel(_SentenceTransformerModel):
    def __init__(self):
        super().__init__("sentence-transformers/all-mpnet-base-v2")

    def encode_text(self, text, is_query=False):
        with torch.no_grad():
            return self.model.encode(
                text, batch_size=GPU_BATCH_SIZE, device=self.device
            )

    def encode_text_batch(self, texts, is_query=False):
        with torch.no_grad():
            return self.model.encode(
                texts, batch_size=GPU_BATCH_SIZE, device=self.device
            )


class BGE_TextEmbeddingModel(_SentenceTransformerModel):
    def __init__(self):
        super().__init__("BAAI/bge-base-en-v1.5")

    def encode_text(self, text, is_query=False):
        if is_query:
            text = "Represent this sentence for searching relevant passages:" + text
        with torch.no_grad():
            return self.model.encode(text, batch_size=256, device=self.device)

    def encode_text_batch(self, texts, is_query=False):
        if is_query:
            texts = [
                "Represent this sentence for searching relevant passages:" + text
                for text in texts
            ]
        with torch.no_grad():
            return self.model.encode(
                texts, batch_size=GPU_BATCH_SIZE, device=self.device
            )


class BGESmall_TextEmbeddingModel(_SentenceTransformerModel):
    def __init__(self):
        super().__init__("BAAI/bge-small-en-v1.5")

    def encode_text(self, text, is_query=False):
        if is_query:
            text = "Represent this sentence for searching relevant passages:" + text
        with torch.no_grad():
            return self.model.encode(text, batch_size=512, device=self.device)

    def encode_text_batch(self, texts, is_query=False):
        if is_query:
            texts = [
                "Represent this sentence for searching relevant passages:" + text
                for text in texts
            ]
        with torch.no_grad():
            return self.model.encode(
                texts, batch_size=GPU_BATCH_SIZE, device=self.device
            )


class Qwen3_TextEmbeddingModel(_SentenceTransformerModel):
    QUERY_PREFIX = (
        "Instruct: Given a web search query, retrieve relevant passages that "
        "answer the query\nQuery:"
    )

    # Qwen3 accepts 32k tokens, but the rare very long pages then dominate
    # runtime and GPU memory; few pages exceed this.
    MAX_SEQ_LENGTH = 2048
    FLASH_ATTENTION = "kernels-community/flash-attn2"

    def __init__(self):
        super().__init__("Qwen/Qwen3-Embedding-0.6B")
        self.model.max_seq_length = self.MAX_SEQ_LENGTH

    def _move_model_to(self, device):
        # Qwen3 is trained in bf16 and can overflow in fp16.
        if device.type != "cpu":
            self.model.to(torch.bfloat16)
        self.model.to(device)
        # Prebuilt FlashAttention-2 kernel from the HF Hub (needs Ampere or
        # newer). Switched only once the model is on the GPU, so a CPU
        # fallback keeps SDPA; transformers also falls back to SDPA itself if
        # the kernel can't be loaded.
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
            self.model[0].auto_model.set_attn_implementation(self.FLASH_ATTENTION)

    def encode_text(self, text, is_query=False):
        if is_query:
            text = self.QUERY_PREFIX + text
        with torch.no_grad():
            return self.model.encode(text, device=self.device)

    def encode_text_batch(self, texts, is_query=False):
        if is_query:
            texts = [self.QUERY_PREFIX + text for text in texts]
        with torch.no_grad():
            return self.model.encode(
                texts, batch_size=GPU_BATCH_SIZE, device=self.device
            )


class Qwen3VLLM_TextEmbeddingModel(TextEmbeddingModel):
    """Qwen3-Embedding-0.6B served by a separate vLLM server at $VLLM_URL, e.g.
    `vllm serve Qwen/Qwen3-Embedding-0.6B --runner pooling --max-model-len 8192`.

    Texts are tokenized and truncated here, the same way Qwen3_TextEmbeddingModel
    does but to MAX_TOKENS, and the token ids go to its OpenAI-compatible
    embeddings API, which
    batches them and returns normalized embeddings. Letting vLLM truncate would
    cut the end-of-text token that Qwen3's last-token pooling reads, leaving long
    pages with embeddings of an arbitrary mid-text token.
    """

    SERVED_REMOTELY = True
    MODEL = "Qwen/Qwen3-Embedding-0.6B"
    QUERY_PREFIX = Qwen3_TextEmbeddingModel.QUERY_PREFIX
    # Must equal the server's --max-model-len. vLLM batches by tokens, so unlike
    # Qwen3_TextEmbeddingModel the few long pages don't slow the rest; 8192 keeps
    # 96% of the pages over 2048 tokens whole (Qwen3 accepts 32k).
    MAX_TOKENS = 8192
    # Tokenizing a multi-MB page takes seconds, so texts are first cut to a prefix
    # far longer than MAX_TOKENS tokens normally span.
    PREFIX_CHARS = MAX_TOKENS * 32
    # Requests run concurrently so vLLM's scheduler always has work queued.
    TEXTS_PER_REQUEST = 64
    CONCURRENT_REQUESTS = 8
    # The server may still be downloading or compiling the model.
    STARTUP_TIMEOUT_S = 1800

    def __init__(self, url: str | None = None):
        self.url = (url or os.environ.get("VLLM_URL", "http://localhost:8000")).rstrip(
            "/"
        )
        self._ready = False
        self._tokenizer = None

    @property
    def d(self):
        return 1024

    def _token_ids(self, texts):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.MODEL)

        # Keeps the first MAX_TOKENS - 1 tokens and appends the end-of-text token.
        def tokenize(texts):
            return self._tokenizer(texts, truncation=True, max_length=self.MAX_TOKENS)[
                "input_ids"
            ]

        ids = tokenize([text[: self.PREFIX_CHARS] for text in texts])
        short = [
            i
            for i, text in enumerate(texts)
            if len(text) > self.PREFIX_CHARS and len(ids[i]) < self.MAX_TOKENS
        ]
        if short:
            for i, full in zip(short, tokenize([texts[i] for i in short]), strict=True):
                ids[i] = full
        return ids

    def _embed(self, token_ids):
        response = requests.post(
            f"{self.url}/v1/embeddings",
            json={"model": self.MODEL, "input": token_ids},
            timeout=600,
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        return np.array([item["embedding"] for item in data], dtype=np.float32)

    def encode_text(self, text, is_query=False):
        return self.encode_text_batch([text], is_query=is_query)[0]

    def encode_text_batch(self, texts, is_query=False):
        if is_query:
            texts = [self.QUERY_PREFIX + text for text in texts]
        if not texts:
            return np.zeros((0, self.d), dtype=np.float32)
        if not self._ready:
            deadline = time.monotonic() + self.STARTUP_TIMEOUT_S
            while True:
                try:
                    if requests.get(f"{self.url}/health", timeout=5).ok:
                        break
                except requests.ConnectionError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError(f"vLLM server at {self.url} isn't ready")
                time.sleep(5)
            self._ready = True
        token_ids = self._token_ids(texts)
        chunks = [
            token_ids[i : i + self.TEXTS_PER_REQUEST]
            for i in range(0, len(token_ids), self.TEXTS_PER_REQUEST)
        ]
        with ThreadPoolExecutor(self.CONCURRENT_REQUESTS) as executor:
            return np.concatenate(list(executor.map(self._embed, chunks)))


class Dummy_TextEmbeddingModel(TextEmbeddingModel):
    @property
    def d(self):
        return 128

    def __init__(self):
        self._rng = np.random.default_rng()

    def encode_text(self, texts, is_query=False):
        return self._rng.random(
            self.d
        )  # Return a random embedding for testing purposes

    def encode_text_batch(self, texts, is_query=False):
        return self._rng.random(
            (len(texts), self.d)
        )  # Return a random embedding for testing purposes

    def encode_image(self, jpg_path):
        raise NotImplementedError("TextEmbeddingModel does not support image encoding.")
