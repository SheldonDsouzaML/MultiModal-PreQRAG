"""Optional OpenCLIP shared image/text embedding space for native visual retrieval."""
from pathlib import Path
from typing import Protocol

import numpy as np


class VisualEmbedder(Protocol):
    def embed_images(self, paths: list[Path]) -> np.ndarray: ...
    def embed_text(self, text: str) -> np.ndarray: ...


class OpenCLIPEmbedder:
    """Lazy OpenCLIP encoder; image and text vectors share one semantic space."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        self.model_name = model_name
        self.pretrained = pretrained
        self._model = self._preprocess = self._tokenizer = self._torch = None
        self._device = "cpu"

    def _load(self):
        if self._model is None:
            try:
                import open_clip
                import torch
            except ImportError as exc:
                raise RuntimeError(
                    'Install native visual retrieval with: pip install -e ".[visual]"'
                ) from exc
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained
            )
            self._model = model.eval().to(self._device)
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(self.model_name)
            self._torch = torch
        return self._model

    def embed_images(self, paths: list[Path]) -> np.ndarray:
        if not paths:
            return np.empty((0, 512), dtype=np.float32)
        model = self._load()
        from PIL import Image
        torch = self._torch
        tensors = []
        for path in paths:
            with Image.open(path) as image:
                tensors.append(self._preprocess(image.convert("RGB")))
        batch = torch.stack(tensors).to(self._device)
        with torch.inference_mode():
            vectors = model.encode_image(batch)
            vectors = vectors / vectors.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return vectors.cpu().numpy().astype(np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        model = self._load()
        tokens = self._tokenizer([text]).to(self._device)
        with self._torch.inference_mode():
            vector = model.encode_text(tokens)
            vector = vector / vector.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return vector[0].cpu().numpy().astype(np.float32)


class FakeVisualEmbedder:
    """Deterministic visual-space test double; never use for real retrieval."""
    def embed_images(self, paths: list[Path]) -> np.ndarray:
        vectors = []
        for path in paths:
            raw = path.read_bytes()
            vector = np.zeros(32, dtype=np.float32)
            for index, value in enumerate(raw):
                vector[(index + value) % len(vector)] += 1
            norm = np.linalg.norm(vector)
            vectors.append(vector / norm if norm else vector)
        return np.vstack(vectors) if vectors else np.empty((0, 32), dtype=np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        vector = np.zeros(32, dtype=np.float32)
        for token in text.lower().split():
            vector[sum(token.encode()) % len(vector)] += 1
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector
