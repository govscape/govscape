from pathlib import Path
from types import SimpleNamespace

import numpy as np

import torch
from PIL import Image

from govscape.visual_embedding_models import (
    CLIP_VisualEmbeddingModel,
)


class FakeImageProcessor:
    def __call__(self, images, return_tensors, device):
        # Like the real processor, it takes images of any size; it averages each.
        return {
            "pixel_values": torch.stack(
                [image.float().mean(dim=(1, 2), keepdim=True) for image in images]
            )
        }


class FakeModel:
    dtype = torch.float32

    def get_image_features(self, pixel_values):
        means = pixel_values.mean(dim=(2, 3))
        features = torch.cat(
            [means + 1, torch.ones(means.shape[0], 512 - means.shape[1])], dim=1
        )
        return SimpleNamespace(pooler_output=features)


def _fake_clip() -> CLIP_VisualEmbeddingModel:
    model = object.__new__(CLIP_VisualEmbeddingModel)
    model.processor = SimpleNamespace(image_processor=FakeImageProcessor())
    model.model = FakeModel()
    model._device = torch.device("cpu")
    return model


def _image(path: Path, color: tuple[int, int, int]) -> str:
    Image.new("RGB", (4, 4), color).save(path)
    return str(path)


def test_encode_images_keeps_rows_aligned_with_failed_images(tmp_path: Path) -> None:
    red = _image(tmp_path / "red.jpeg", (255, 0, 0))
    blue = _image(tmp_path / "blue.jpeg", (0, 0, 255))
    corrupt = tmp_path / "corrupt.jpeg"
    corrupt.write_bytes(b"not an image")
    paths = [red, str(tmp_path / "missing.jpeg"), blue, str(corrupt), red]

    embeddings = _fake_clip().encode_images(paths)

    assert embeddings.shape == (5, 512)
    assert not embeddings[[1, 3]].any()
    assert embeddings[[0, 2, 4]].any(axis=1).all()
    assert np.allclose(embeddings[0], embeddings[4])
    assert not np.allclose(embeddings[0], embeddings[2])


def test_encode_images_all_failed(tmp_path: Path) -> None:
    embeddings = _fake_clip().encode_images([str(tmp_path / "missing.jpeg")])

    assert embeddings.shape == (1, 512)
    assert not embeddings.any()


def test_image_batches_are_bounded_by_count_and_pixels(tmp_path: Path) -> None:
    model = _fake_clip()
    model.IMAGE_BATCH_SIZE = 3
    model.IMAGE_BATCH_PIXELS = 100
    small = _image(tmp_path / "small.jpeg", (255, 0, 0))  # 16 pixels
    large = str(tmp_path / "large.jpeg")
    Image.new("RGB", (8, 8), (0, 0, 255)).save(large)  # 64 pixels
    huge = str(tmp_path / "huge.jpeg")
    Image.new("RGB", (20, 20), (0, 255, 0)).save(huge)  # 400 pixels
    missing = str(tmp_path / "missing.jpeg")
    paths = [small, small, small, small, large, large, huge, small, missing, small]

    batches = list(model._image_batches(paths))

    # At most 3 images, and at most 100 pixels unless one image is larger; an
    # unreadable image is a batch of its own.
    assert batches == [[0, 1, 2], [3, 4], [5], [6], [7], [8], [9]]
    embeddings = model.encode_images(paths)
    assert np.allclose(embeddings[[0, 1, 2, 3, 7, 9]], embeddings[0])
    assert np.allclose(embeddings[4], embeddings[5])
    assert not embeddings[8].any()


def test_large_images_are_shrunk_before_preprocessing() -> None:
    model = _fake_clip()
    model.MAX_IMAGE_SIDE = 10
    tall = torch.full((3, 40, 5), 200, dtype=torch.uint8)

    shrunk = model._shrink(tall)

    assert shrunk.shape == (3, 10, 1) and shrunk.dtype == torch.uint8
    assert (shrunk == 200).all()
    small = torch.zeros((3, 8, 8), dtype=torch.uint8)
    assert model._shrink(small) is small


class PickyImageProcessor(FakeImageProcessor):
    """Fails on any batch holding an 8x8 image, like a GPU kernel that can't
    resize one particular image."""

    def __call__(self, images, return_tensors, device):
        if any(image.shape[-1] == 8 for image in images):
            raise RuntimeError("Too much shared memory required")
        return super().__call__(images, return_tensors, device)


def test_a_batch_that_fails_is_embedded_one_image_at_a_time(tmp_path: Path) -> None:
    model = _fake_clip()
    model.processor = SimpleNamespace(image_processor=PickyImageProcessor())
    red = _image(tmp_path / "red.jpeg", (255, 0, 0))
    bad = str(tmp_path / "bad.jpeg")
    Image.new("RGB", (8, 8), (0, 0, 255)).save(bad)

    embeddings = model.encode_images([red, bad, red])

    assert embeddings[[0, 2]].any(axis=1).all()
    assert not embeddings[1].any()
