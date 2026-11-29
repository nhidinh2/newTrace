"""Dimensionality reduction: identity, truncated SVD, Gaussian RP, sparse RP.

All projectors share one interface so retrieval and clustering never need to
know which representation they are running on.  Fits are seeded and saved with
version metadata so an experiment can be replayed exactly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import isqrt
from numbers import Integral
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import TruncatedSVD
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

from newstrace.representations.embedder import l2_normalize
from newstrace.utils import sha256_obj

Matrix = NDArray[np.float32]

METHODS = ("full", "svd", "gaussian_rp", "sparse_rp")


class Projector(Protocol):
    """Interface required by the README."""

    method: str
    dimension: int

    def fit(self, x: Matrix) -> Projector: ...
    def transform(self, x: Matrix) -> Matrix: ...
    def save(self, path: Path) -> None: ...


@dataclass
class BaseProjector:
    method: str = "full"
    dimension: int = 0
    random_seed: int = 549
    fitted: bool = False
    normalize_output: bool = True
    meta: dict[str, Any] = field(default_factory=dict)

    def _post_transform(self, x: Matrix) -> Matrix:
        out = np.asarray(x, dtype=np.float32)
        return l2_normalize(out) if self.normalize_output else out

    def fit_version(self, source_model: str, fit_article_count: int) -> str:
        """Stable identifier for this fit, used as the embedding ``fit_version``."""
        return sha256_obj(
            {
                "method": self.method,
                "dimension": self.dimension,
                "seed": self.random_seed,
                "model": source_model,
                "n_fit": fit_article_count,
                "meta": self.meta,
            }
        )[:16]

    def save(self, path: Path) -> None:
        raise NotImplementedError

    def fit(self, x: Matrix) -> BaseProjector:
        raise NotImplementedError

    def transform(self, x: Matrix) -> Matrix:
        raise NotImplementedError


@dataclass
class IdentityProjector(BaseProjector):
    """Full-dimensional baseline: passes embeddings through unchanged."""

    method: str = "full"

    def fit(self, x: Matrix) -> IdentityProjector:
        self.dimension = int(np.asarray(x).shape[1])
        self.fitted = True
        return self

    def transform(self, x: Matrix) -> Matrix:
        return self._post_transform(x)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"method": self.method, "dimension": self.dimension}), encoding="utf-8"
        )


@dataclass
class SklearnProjector(BaseProjector):
    """Shared implementation for the scikit-learn backed projectors."""

    model: Any = None

    def _build(self) -> Any:  # pragma: no cover - overridden
        raise NotImplementedError

    def fit(self, x: Matrix) -> SklearnProjector:
        data = np.asarray(x, dtype=np.float32)
        if data.ndim != 2 or data.shape[0] == 0:
            raise ValueError("projector fit requires a non-empty 2-D matrix")
        max_dim = min(self.dimension, data.shape[1] - 1 if self.method == "svd" else data.shape[1])
        max_dim = min(max_dim, max(1, data.shape[0] - 1)) if self.method == "svd" else max_dim
        if max_dim < 1:
            raise ValueError("target dimension must be >= 1")
        if max_dim != self.dimension:
            self.meta["requested_dimension"] = self.dimension
            self.dimension = int(max_dim)
        self.model = self._build()
        self.model.fit(data)
        self.fitted = True
        return self

    def transform(self, x: Matrix) -> Matrix:
        if not self.fitted or self.model is None:
            raise RuntimeError(f"{self.method} projector must be fitted before transform")
        data = np.asarray(x, dtype=np.float32)
        return self._post_transform(self.model.transform(data))

    def save(self, path: Path) -> None:
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "method": self.method,
                "dimension": self.dimension,
                "random_seed": self.random_seed,
                "meta": self.meta,
                "model": self.model,
            },
            path,
        )


@dataclass
class SvdProjector(SklearnProjector):
    method: str = "svd"

    def _build(self) -> Any:
        return TruncatedSVD(
            n_components=self.dimension, random_state=self.random_seed, algorithm="randomized"
        )


@dataclass
class GaussianRpProjector(SklearnProjector):
    method: str = "gaussian_rp"

    def _build(self) -> Any:
        return GaussianRandomProjection(n_components=self.dimension, random_state=self.random_seed)


@dataclass
class SparseRpProjector(SklearnProjector):
    method: str = "sparse_rp"

    def _build(self) -> Any:
        return SparseRandomProjection(
            n_components=self.dimension, random_state=self.random_seed, dense_output=True
        )


def make_projector(method: str, dimension: int, *, random_seed: int = 549) -> BaseProjector:
    """Factory used by the experiment runner and the retrieval registry."""
    if method not in METHODS:
        raise ValueError(f"unknown projection method {method!r}; expected one of {METHODS}")
    if method == "full":
        return IdentityProjector(random_seed=random_seed)
    if dimension < 1:
        raise ValueError("dimension must be >= 1 for compressed methods")
    cls = {
        "svd": SvdProjector,
        "gaussian_rp": GaussianRpProjector,
        "sparse_rp": SparseRpProjector,
    }[method]
    return cls(dimension=int(dimension), random_seed=random_seed)


def load_projector(path: Path) -> BaseProjector:
    """Load a projector previously written by :meth:`BaseProjector.save`."""
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        proj = IdentityProjector(dimension=int(payload["dimension"]))
        proj.fitted = True
        return proj
    import joblib

    payload = joblib.load(path)
    projector = make_projector(payload["method"], int(payload["dimension"]))
    assert isinstance(projector, SklearnProjector)
    projector.model = payload["model"]
    projector.random_seed = int(payload.get("random_seed", 549))
    projector.meta = dict(payload.get("meta") or {})
    projector.fitted = True
    return projector


def _sample_pairs(
    n: int, sample_pairs: int, rng: np.random.Generator
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Uniform unordered pairs without replacement; O(budget) storage, no n² array."""
    if isinstance(sample_pairs, bool) or not isinstance(sample_pairs, Integral) or sample_pairs < 1:
        raise ValueError("sample_pairs must be a positive integer")
    total = n * (n - 1) // 2
    count = min(int(sample_pairs), total)
    # Floyd's algorithm selects unique triangular indices without retry loops.
    selected: set[int] = set()
    for upper in range(total - count, total):
        candidate = int(rng.integers(0, upper + 1))
        selected.add(upper if candidate in selected else candidate)
    ranks = sorted(selected)
    i = np.array([(1 + isqrt(1 + 8 * rank)) // 2 for rank in ranks], dtype=np.int64)
    j = np.array(
        [rank - row * (row - 1) // 2 for rank, row in zip(ranks, i.tolist(), strict=True)],
        dtype=np.int64,
    )
    return i, j


def _diagnostic_inputs(original: Matrix, projected: Matrix) -> tuple[Matrix, Matrix]:
    original, projected = np.asarray(original), np.asarray(projected)
    for data in (original, projected):
        if (
            data.ndim != 2
            or data.shape[1] == 0
            or data.dtype.kind not in "fiu"
            or not np.isfinite(data).all()
        ):
            raise ValueError("distortion requires finite real 2-D matrices with nonempty features")
    if original.shape[0] != projected.shape[0]:
        raise ValueError("distortion matrices must have aligned row counts")
    return original, projected


def pairwise_distortion(
    original: Matrix, projected: Matrix, *, rng: np.random.Generator, sample_pairs: int = 2000
) -> dict[str, float]:
    """Relative distance error over unique pairs; disclose undefined zero-distance ratios."""
    original, projected = _diagnostic_inputs(original, projected)
    i, j = _sample_pairs(original.shape[0], sample_pairs, rng)
    # Convert only sampled rows; avoid float32 overflow in subtraction/norms.
    d_orig = np.linalg.norm(original[i].astype(np.float64) - original[j], axis=1)
    d_proj = np.linalg.norm(projected[i].astype(np.float64) - projected[j], axis=1)
    safe = d_orig > 0
    ratio = d_proj[safe] / d_orig[safe]
    distortion = np.abs(ratio - 1.0)
    return {
        "mean_abs_distortion": float(distortion.mean()) if distortion.size else 0.0,
        "p95_abs_distortion": float(np.percentile(distortion, 95)) if distortion.size else 0.0,
        "max_abs_distortion": float(distortion.max()) if distortion.size else 0.0,
        "mean_ratio": float(ratio.mean()) if ratio.size else 0.0,
        "pairs_sampled": int(i.size),
        "pairs_evaluated": int(safe.sum()),
        "zero_distance_pairs": int((~safe).sum()),
        "max_zero_distance_projected_distance": float(d_proj[~safe].max())
        if (~safe).any()
        else 0.0,
    }


def cosine_distortion(
    original: Matrix, projected: Matrix, *, rng: np.random.Generator, sample_pairs: int = 2000
) -> dict[str, float]:
    """Absolute cosine error over unique pairs; zero vectors retain zero similarity."""
    original, projected = _diagnostic_inputs(original, projected)
    i, j = _sample_pairs(original.shape[0], sample_pairs, rng)

    def similarities(data: Matrix) -> NDArray[np.float64]:
        a, b = data[i].astype(np.float64), data[j].astype(np.float64)
        for rows in (a, b):
            norms = np.linalg.norm(rows, axis=1, keepdims=True)
            rows /= np.where(norms == 0, 1, norms)
        return np.sum(a * b, axis=1)

    err = np.abs(similarities(original) - similarities(projected))
    return {
        "mean_abs_cosine_error": float(err.mean()) if err.size else 0.0,
        "p95_abs_cosine_error": float(np.percentile(err, 95)) if err.size else 0.0,
        "cosine_pairs_sampled": int(i.size),
    }
