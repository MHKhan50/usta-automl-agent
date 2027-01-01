"""Text and image columns turned into numbers a model can use.

- Text (free-text notes, descriptions, reviews): TF-IDF of words and word pairs, reduced to 64 numbers with
  truncated SVD. Set USTA_TEXT_EMBEDDER to a sentence-transformers model (e.g. all-MiniLM-L6-v2) to use sentence
  embeddings instead.
- Images (a column of file paths to .jpg/.png/.webp): colour histograms, brightness, contrast and size, which need
  no download. Set USTA_IMAGE_EMBEDDER=clip-ViT-B-32 to use CLIP image embeddings through sentence-transformers.

A column counts as text when its values average at least 4 words and most values are different; as images when at
least 80% of its values are paths ending in an image extension.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def is_image(s: pd.Series) -> bool:
    v = s.dropna().astype(str)
    return len(v) > 0 and v.str.lower().str.endswith(IMAGE_EXT).mean() >= 0.8


def is_text(s: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(s) or is_image(s):
        return False
    v = s.dropna().astype(str)
    if len(v) < 10:
        return False
    return v.str.split().str.len().mean() >= 4 and v.nunique() / len(v) >= 0.5


def _flat(X) -> list[str]:
    arr = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else pd.Series(np.asarray(X).ravel())
    return arr.fillna("").astype(str).tolist()


class TextEmbedder(BaseEstimator, TransformerMixin):
    def __init__(self, dims: int = 64, model: str | None = None):
        self.dims = dims
        self.model = model

    def fit(self, X, y=None):
        texts = _flat(X)
        name = self.model or os.environ.get("USTA_TEXT_EMBEDDER")
        if name:
            from sentence_transformers import SentenceTransformer
            self.st_ = SentenceTransformer(name)
            return self
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
        n = min(self.dims, max(1, len(set(texts)) - 1))
        self.pipe_ = Pipeline([("tfidf", vec), ("svd", TruncatedSVD(n_components=n, random_state=0))])
        try:
            self.pipe_.fit(texts)
        except ValueError:                           # too few repeated words: fall back to single occurrences
            self.pipe_.set_params(tfidf__min_df=1)
            self.pipe_.fit(texts)
        return self

    def transform(self, X):
        texts = _flat(X)
        if getattr(self, "st_", None) is not None:
            return np.asarray(self.st_.encode(texts, show_progress_bar=False))
        return self.pipe_.transform(texts)


def image_stats(path: str) -> list[float]:
    """24 colour-histogram bins, brightness, contrast, width, height and aspect; zeros if the file is unreadable."""
    try:
        from PIL import Image
        im = Image.open(path).convert("RGB")
    except (OSError, ValueError):
        return [0.0] * 29
    w, h = im.size
    small = np.asarray(im.resize((64, 64)), dtype=np.float32) / 255.0
    hist = [np.histogram(small[:, :, c], bins=8, range=(0, 1))[0] / (64 * 64) for c in range(3)]
    grey = small.mean(axis=2)
    return [*np.concatenate(hist), float(grey.mean()), float(grey.std()), w / 1000, h / 1000, w / max(h, 1)]


class ImageEmbedder(BaseEstimator, TransformerMixin):
    def __init__(self, root: str = "", model: str | None = None):
        self.root = root
        self.model = model

    def fit(self, X, y=None):
        name = self.model or os.environ.get("USTA_IMAGE_EMBEDDER")
        if name:
            from sentence_transformers import SentenceTransformer
            self.st_ = SentenceTransformer(name)
        return self

    def _paths(self, X) -> list[str]:
        return [str(Path(self.root) / p) if self.root and p else p for p in _flat(X)]

    def transform(self, X):
        paths = self._paths(X)
        if getattr(self, "st_", None) is not None:
            from PIL import Image
            return np.asarray(self.st_.encode([Image.open(p).convert("RGB") for p in paths], show_progress_bar=False))
        return np.asarray([image_stats(p) for p in paths], dtype=np.float32)
