"""Step 4: sentence embeddings (same model for documents and queries)."""
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts) -> np.ndarray:
    """Return L2-normalised float32 embeddings (so inner product = cosine similarity)."""
    vectors = get_model().encode(
        list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )
    return vectors.astype("float32")
