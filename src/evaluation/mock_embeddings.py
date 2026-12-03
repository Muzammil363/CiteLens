import json
import logging
from pathlib import Path
from typing import Sequence

from langchain_core.embeddings import Embeddings

DEFAULT_FIXTURE_PATH = Path("data/eval/cached_embeddings.json")
logger = logging.getLogger(__name__)


class CachedEmbeddings(Embeddings):
    """
    Mock Embeddings implementation that resolves vectors instantly from
    a local pre-computed JSON cache without making any external API calls.
    Used for 100% deterministic, zero-cost CI testing and local regression suites.
    """

    def __init__(
        self,
        cache_file: str | Path = DEFAULT_FIXTURE_PATH,
        fallback_to_zeros: bool = True
    ):
        path = Path(cache_file)
        if not path.exists():
            raise FileNotFoundError(
                f"Cached embeddings fixture not found at {path}. "
                f"Run 'python scripts/generate_fixtures.py' to generate it."
            )
        with open(path, "r", encoding="utf-8") as f:
            self._cache: dict[str, list[float]] = json.load(f)

        # Infer embedding dimension from the first vector
        first_vec = next(iter(self._cache.values()), None)
        self.embedding_dim = len(first_vec) if first_vec else 3072
        self.fallback_to_zeros = fallback_to_zeros

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._get_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._get_vector(text)

    def _get_vector(self, text: str) -> list[float]:
        if text in self._cache:
            return self._cache[text]

        stripped = text.strip()
        if stripped in self._cache:
            return self._cache[stripped]

        if self.fallback_to_zeros:
            logger.warning(
                f"[CachedEmbeddings] Cache miss for '{text[:40]}...'. Falling back to zero-vector."
            )
            return [0.0] * self.embedding_dim

        raise KeyError(
            f"String not found in cached embeddings fixture: '{text[:60]}...'. "
            f"Ensure the test string is included in data/eval/golden_dataset.json"
        )
