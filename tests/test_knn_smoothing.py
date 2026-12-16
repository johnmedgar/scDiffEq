# tests/test_knn_smoothing.py

"""kNN smoothing must query the neighbor index once, not once per iteration.

The cells being smoothed are the indexed cells themselves, so their neighbors
never change between iterations; re-querying only repeated the expensive search.
"""

# -- import packages: ---------------------------------------------------------
import anndata
import numpy as np
import pandas as pd
import pytest

from scdiffeq.tools import kNN, kNNSmoothing


# -- fixtures: ----------------------------------------------------------------
@pytest.fixture
def adata() -> anndata.AnnData:
    """Small embedding with a noisy score to smooth."""
    rng = np.random.default_rng(0)
    n, d = 60, 5
    X = rng.normal(size=(n, d)).astype(np.float32)
    obs = pd.DataFrame({"score": rng.normal(size=n)}, index=[str(i) for i in range(n)])
    adata = anndata.AnnData(X=X, obs=obs)
    adata.obsm["X_pca"] = X
    return adata


# -- tests: -------------------------------------------------------------------
def test_smoothing_queries_index_once(adata: anndata.AnnData) -> None:
    """Every iteration reuses the first query's neighbors."""
    graph = kNN(adata, use_key="X_pca", n_neighbors=10)
    calls = []
    original_query = graph.query

    def counting_query(*args, **kwargs) -> np.ndarray:
        calls.append(1)
        return original_query(*args, **kwargs)

    graph.query = counting_query

    smoothing = kNNSmoothing(adata, kNN=graph, n_iters=5, use_key="X_pca")
    smoothing("score")

    assert len(calls) == 1


def test_smoothing_matches_repeated_neighbor_averaging(
    adata: anndata.AnnData,
) -> None:
    """Caching the neighbors does not change the smoothed values."""
    n_iters = 5
    graph = kNN(adata, use_key="X_pca", n_neighbors=10)
    neighbors = graph.query(X_query=adata.obsm["X_pca"], exclude_self=True)

    expected = adata.obs["score"].to_numpy()
    for _ in range(n_iters):
        expected = expected[neighbors].mean(1)

    smoothing = kNNSmoothing(adata, kNN=graph, n_iters=n_iters, use_key="X_pca")
    np.testing.assert_allclose(smoothing("score"), expected)
