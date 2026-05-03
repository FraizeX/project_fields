"""
Featurization: turn windows of log lines into numeric vectors for the AE.

EDUCATIONAL NOTE
----------------
Each window becomes a "document" of template-id tokens (e.g. "t12 t7 t12 t3").
TF-IDF up-weights templates that are unusual within the corpus, helping the
autoencoder learn the SHAPE of normal traffic instead of just its volume.
"""
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def windows_by_count(template_ids: List[int], window_size: int) -> List[List[int]]:
    """Chop the stream into fixed-size windows of consecutive template ids."""
    return [template_ids[i:i + window_size]
            for i in range(0, len(template_ids), window_size)
            if len(template_ids[i:i + window_size]) == window_size]


class TemplateVectorizer:
    """Wraps sklearn's TfidfVectorizer treating template_ids as words."""
    def __init__(self):
        self._vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)

    def fit_transform(self, windows: List[List[int]]) -> np.ndarray:
        docs = [" ".join(f"t{tid}" for tid in w) for w in windows]
        return self._vec.fit_transform(docs).toarray().astype(np.float32)

    def transform(self, windows: List[List[int]]) -> np.ndarray:
        # Unseen template ids are silently dropped — that's fine for MVP.
        docs = [" ".join(f"t{tid}" for tid in w) for w in windows]
        return self._vec.transform(docs).toarray().astype(np.float32)

    @property
    def n_features(self) -> int:
        return len(self._vec.vocabulary_) if hasattr(self._vec, "vocabulary_") else 0
