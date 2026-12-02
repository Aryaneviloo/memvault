# was getting hf token warning without this
import os

from memvault.embeddings.base import BaseEmbedder

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import numpy as np  # noqa: E402

# this prefix yields better results with the bge model
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class LocalEmbedder(BaseEmbedder):
    """
    Local embedding provider using BGE-small via fastembed (ONNX, no PyTorch).

    Downloads the model on first use, cached locally.
    Runs on CPU.

    Install the optional dependency:
        pip install 'eviloomemvault'
    """

    MODEL_NAME = "BAAI/bge-small-en-v1.5"

    def __init__(self) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as e:
            raise ImportError(
                "Local embeddings need fastembed. "
                "Install it with: pip install 'eviloomemvault'"
            ) from e
        self._model = TextEmbedding(model_name=self.MODEL_NAME)

    def _encode(self, text: str) -> list[float]:
        """Embed one string and return a unit-length list of floats."""
        vector = next(iter(self._model.embed([text])))
        vector = vector / np.linalg.norm(vector)
        return vector.tolist()

    def embed(self, text: str) -> list[float]:
        """Embed content text for storage."""
        return self._encode(text)

    def embed_query(self, query: str) -> list[float]:
        """Embed the query with the BGE prefix for better retrieval."""
        return self._encode(BGE_QUERY_PREFIX + query)

    @property
    def dimensions(self) -> int:
        return 384