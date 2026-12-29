import numpy as np

from rag_compass.services import _cosine_rank
from rag_compass.visual_embeddings import FakeVisualEmbedder


def test_fake_visual_encoder_produces_shared_space_vectors(tmp_path):
    path = tmp_path / "figure.png"
    path.write_bytes(b"small test image bytes")
    encoder = FakeVisualEmbedder()
    image_vector = encoder.embed_images([path])[0]
    text_vector = encoder.embed_text("small test image")
    assert image_vector.shape == text_vector.shape
    assert np.isfinite(image_vector).all()


def test_cosine_visual_ranking_uses_native_visual_vectors():
    items = [
        {"chunk_id": "image-a", "visual_embedding": [1.0, 0.0]},
        {"chunk_id": "image-b", "visual_embedding": [0.0, 1.0]},
    ]
    assert _cosine_rank(np.array([0.9, 0.1]), items, "visual_embedding")[0] == "image-a"
