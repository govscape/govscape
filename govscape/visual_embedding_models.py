import logging
from abc import ABC, abstractmethod

import numpy as np

import torch
from PIL import Image
from torchvision.io import ImageReadMode, decode_image, decode_jpeg, read_file
from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor

from .model_device import LazyDeviceModel


class VisualEmbeddingModel(ABC):
    @property
    @abstractmethod
    def d(self):
        pass

    @abstractmethod
    def encode_text(self, text):
        pass

    @abstractmethod
    def encode_texts(self, texts):
        pass

    @abstractmethod
    def encode_image(self, jpg_path):
        pass

    @abstractmethod
    def encode_images(self, jpg_paths):
        pass


class Dummy_VisualEmbeddingModel(VisualEmbeddingModel):
    @property
    def d(self):
        return 128

    def __init__(self):
        self._rng = np.random.default_rng()

    def encode_text(self, text):
        return self._rng.random(128).astype(np.float32)

    def encode_texts(self, texts):
        return self._rng.random((len(texts), 128)).astype(np.float32)

    def encode_image(self, jpg_path):
        return self._rng.random(128).astype(np.float32)

    def encode_images(self, jpg_paths):
        return self._rng.random((len(jpg_paths), 128)).astype(np.float32)


class CLIP_VisualEmbeddingModel(LazyDeviceModel, VisualEmbeddingModel):
    @property
    def d(self):
        return 512

    def __init__(self):
        self.processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32", backend="torchvision"
        )
        # Loaded on the CPU; LazyDeviceModel moves it on first use.
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.model.eval()

    def _move_model_to(self, device):
        # Half precision on the GPU, as for the text models; it's an order of
        # magnitude slower on the CPU, which keeps float32.
        if device.type != "cpu":
            self.model.half()
        self.model.to(device)

    def encode_text(
        self, text
    ):  # note: not doing encode_texts version of this yet because currently not in use.
        # tokenize text
        inputs = self.processor(text=text, return_tensors="pt").to(self.device)
        tokenized_text = inputs["input_ids"][0]

        # CLIP token limit = 77 so we have to divide into chunks and get
        # embeddings for each of those
        max_chunk_len = 77
        text_chunks = []
        for i in range(0, len(tokenized_text), max_chunk_len):
            if (
                len(tokenized_text[i : i + max_chunk_len]) == max_chunk_len
                or len(text_chunks) == 0
            ):
                text_chunks.append(tokenized_text[i : i + max_chunk_len])

        # stack them all into a single batch so we can compute them all at the same time
        chunk_tensors = [chunk.unsqueeze(0) for chunk in text_chunks]
        batch_input_ids = torch.cat(chunk_tensors, dim=0)
        batch_attention_mask = torch.ones_like(batch_input_ids)

        # Since transformers 5 the get_*_features methods return model outputs;
        # pooler_output holds the projected embeddings. Embeddings are normalized
        # in float32: in half precision their norms come out ~0.9997.
        with torch.no_grad():
            batch_embeddings = self.model.get_text_features(
                input_ids=batch_input_ids, attention_mask=batch_attention_mask
            ).pooler_output.float()
        batch_embeddings = batch_embeddings / batch_embeddings.norm(
            dim=-1, keepdim=True
        )

        embeddings = batch_embeddings.split(1, dim=0)
        # decision: average embedding to create one embedding per PDF
        return torch.mean(torch.stack(embeddings), dim=0).float().cpu().numpy()

    def encode_texts(self, texts):
        return [self.encode_text(txt) for txt in texts]

    def encode_image(self, jpg_path):
        image = Image.open(jpg_path).convert("RGB")

        # preprocess image
        inputs = self.processor(images=image, return_tensors="pt").to(
            self.device, self.model.dtype
        )

        with torch.no_grad():
            image_embedding = self.model.get_image_features(
                **inputs
            ).pooler_output.float()

        image_embedding = image_embedding / image_embedding.norm(dim=-1, keepdim=True)

        return image_embedding[0].float().cpu().numpy()

    # Most images, and most pixels, per batch for decoding, preprocessing and the
    # forward pass. The processor stacks same-size images and resizes them as
    # float32, so a batch of 128M pixels takes about 1.5 GB of GPU memory however
    # large its pages are; 256 full-size scans would take over 10 GB.
    IMAGE_BATCH_SIZE = 256
    IMAGE_BATCH_PIXELS = 128_000_000
    # Images with a longer side are first shrunk to it by area averaging: shrinking
    # a large-format page to the model's size in one antialiased resize can need
    # more GPU shared memory than the kernel has. Ordinary 72 dpi pages are smaller.
    MAX_IMAGE_SIDE = 1024

    def encode_images(self, jpg_paths):
        """Embed page images, one row per path, in order; images that can't be
        read, decoded or embedded get a zero vector.

        The JPEGs are decoded (nvJPEG), resized and normalized on the model's
        device, so on a GPU the CPU only reads the files.
        """
        embeddings = np.zeros((len(jpg_paths), self.d), dtype=np.float32)
        failed = 0
        for batch in self._image_batches(jpg_paths):
            rows, images = self._decode_images([jpg_paths[i] for i in batch])
            images = [self._shrink(image) for image in images]
            try:
                features = self._embed(images)
            except torch.OutOfMemoryError:
                raise
            except RuntimeError:
                # Embed them one at a time, so that one image the GPU kernels
                # can't handle doesn't fail the others.
                logging.exception(
                    "Embedding %d images failed; retrying singly", len(images)
                )
                singles = []
                for row, image in zip(rows, images, strict=True):
                    try:
                        singles.append((row, self._embed([image])))
                    except torch.OutOfMemoryError:
                        raise
                    except RuntimeError:
                        pass
                rows = [row for row, _ in singles]
                features = torch.cat([f for _, f in singles]) if singles else None
            failed += len(batch) - len(rows)
            if features is not None:
                embeddings[[batch[row] for row in rows]] = features.cpu().numpy()
        if failed:
            logging.warning(
                "%d of %d images failed to load or embed; using zero embeddings "
                "for them",
                failed,
                len(jpg_paths),
            )
        return embeddings

    def _shrink(self, image):
        """image (a CxHxW uint8 tensor), shrunk to at most MAX_IMAGE_SIDE pixels
        on its longer side."""
        height, width = image.shape[-2:]
        scale = self.MAX_IMAGE_SIDE / max(height, width)
        if scale >= 1:
            return image
        size = (max(1, round(height * scale)), max(1, round(width * scale)))
        shrunk = torch.nn.functional.interpolate(
            image[None].float(), size=size, mode="area"
        )[0]
        return shrunk.round().clamp(0, 255).to(torch.uint8)

    def _embed(self, images):
        """Unit-norm float32 embeddings of decoded images, on the model's device;
        None if there are none."""
        if not images:
            return None
        pixels = self.processor.image_processor(
            images=images, return_tensors="pt", device=self.device
        )["pixel_values"]
        with torch.no_grad():
            features = self.model.get_image_features(
                pixel_values=pixels.to(self.device, self.model.dtype)
            ).pooler_output.float()
        return features / features.norm(dim=-1, keepdim=True)

    def _image_batches(self, jpg_paths):
        """Split the indices of jpg_paths into consecutive batches of at most
        IMAGE_BATCH_SIZE images and IMAGE_BATCH_PIXELS pixels (an image larger than
        that is a batch of its own)."""
        batch: list[int] = []
        batch_pixels = 0
        for i, path in enumerate(jpg_paths):
            try:
                with Image.open(path) as image:  # Reads only the header.
                    width, height = image.size
                    pixels = width * height
            except (OSError, Image.DecompressionBombError):
                # Unreadable, or too large for PIL to open: a batch of its own.
                pixels = self.IMAGE_BATCH_PIXELS
            if batch and (
                len(batch) == self.IMAGE_BATCH_SIZE
                or batch_pixels + pixels > self.IMAGE_BATCH_PIXELS
            ):
                yield batch
                batch, batch_pixels = [], 0
            batch.append(i)
            batch_pixels += pixels
        if batch:
            yield batch

    def _decode_images(self, paths):
        """Return (indices of the decodable images in paths, decoded images)."""
        rows, data = [], []
        for i, path in enumerate(paths):
            try:
                data.append(read_file(path))
                rows.append(i)
            except (OSError, RuntimeError):
                pass
        if not data:
            return [], []
        try:
            return rows, decode_jpeg(data, device=self.device, mode=ImageReadMode.RGB)
        except RuntimeError:
            # One bad image fails the whole batch; decode them one at a time to
            # skip just the bad ones.
            decoded_rows, images = [], []
            for row, image_data in zip(rows, data, strict=True):
                try:
                    image = decode_image(image_data, mode=ImageReadMode.RGB)
                except RuntimeError:
                    continue
                images.append(image.to(self.device))
                decoded_rows.append(row)
            return decoded_rows, images


class SigLIP_VisualEmbeddingModel(CLIP_VisualEmbeddingModel):
    """Google SigLIP image/text embeddings; SigLIP 2 by default.

    Image encoding reuses the batched CLIP implementation; only model loading
    and text encoding differ.
    """

    DEFAULT_MODEL_NAME = "google/siglip2-base-patch16-224"

    @property
    def d(self):
        return self.model.config.vision_config.hidden_size

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        self.model_name = model_name
        self.processor = AutoProcessor.from_pretrained(
            model_name, backend="torchvision"
        )
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.max_text_len = self.model.config.text_config.max_position_embeddings
        # SigLIP 2 was trained on lowercased text, but its checkpoints load a
        # Gemma tokenizer that keeps case (SigLIP's own tokenizer lowercases).
        self.lowercase_text = "siglip2" in model_name.lower()

    def encode_text(self, text):
        # SigLIP was trained on text padded to a fixed length, so each chunk is
        # padded to max_text_len rather than masked. Long text is split into
        # chunks whose embeddings are averaged, as for CLIP.
        if self.lowercase_text:
            text = text.lower()
        tokenizer = self.processor.tokenizer
        token_ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        chunks = [
            token_ids[i : i + self.max_text_len]
            for i in range(0, max(len(token_ids), 1), self.max_text_len)
        ]
        batch = tokenizer.pad(
            {"input_ids": chunks},
            padding="max_length",
            max_length=self.max_text_len,
            return_tensors="pt",
        )["input_ids"].to(self.device)

        with torch.no_grad():
            batch_embeddings = self.model.get_text_features(
                input_ids=batch
            ).pooler_output.float()
        batch_embeddings = batch_embeddings / batch_embeddings.norm(
            dim=-1, keepdim=True
        )
        return torch.mean(batch_embeddings, dim=0, keepdim=True).float().cpu().numpy()
