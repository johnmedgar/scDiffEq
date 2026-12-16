# tests/test_knn.py

"""The voyager-backed kNN index must build in one batch and keep true neighbors.

Regressions for upstream cell_neighbors behavior: the index was built one cell
at a time, and every query dropped its first neighbor, which for points not in
the index (simulated cells) is the true nearest neighbor.

HNSW search is approximate, so most checks compare against the raw voyager
result; exact brute-force comparisons use a dataset small enough to be exact.
"""

# -- import packages: ---------------------------------------------------------
import anndata
import numpy as np
import pandas as pd
import pytest
import sklearn.decomposition
import voyager

from scdiffeq.tools import ManifoldOutlierDetection, kNN

N_CELLS, N_DIM, N_NEIGHBORS = 200, 8, 10


# -- helpers: -----------------------------------------------------------------
def _make_adata(n_cells: int, n_dim: int, seed: int = 0) -> anndata.AnnData:
    """Random embedding in obsm['X_pca'] with a categorical annotation."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_cells, n_dim)).astype(np.float32)
    obs = pd.DataFrame(
        {"state": rng.choice(["a", "b", "c"], size=n_cells)},
        index=[str(i) for i in range(n_cells)],
    )
    adata = anndata.AnnData(X=X, obs=obs)
    adata.obsm["X_pca"] = X
    return adata


def _raw_query(graph: kNN, X_query: np.ndarray, k: int) -> np.ndarray:
    """Neighbor ids straight from voyager at the same depth, nothing dropped."""
    X_query = X_query.astype(np.float32)
    query_ef = max(graph.query_ef, k)
    return graph.index.query(X_query, k, query_ef=query_ef)[0].astype(int)


# -- fixtures: ----------------------------------------------------------------
@pytest.fixture
def adata() -> anndata.AnnData:
    """Small random embedding with a categorical annotation."""
    return _make_adata(N_CELLS, N_DIM)


@pytest.fixture
def graph(adata: anndata.AnnData) -> kNN:
    """kNN index over the fixture embedding."""
    return kNN(adata, use_key="X_pca", n_neighbors=N_NEIGHBORS)


# -- build: -------------------------------------------------------------------
def test_build_ids_are_row_positions() -> None:
    """Index id i holds cell i, also when add_items runs multithreaded."""
    adata = _make_adata(5000, N_DIM)
    graph = kNN(adata, use_key="X_pca")
    assert graph.n_obs == 5000
    np.testing.assert_array_equal(
        graph.index.get_vectors(list(range(5000))), adata.obsm["X_pca"]
    )


def test_build_adds_cells_in_one_batch(
    adata: anndata.AnnData, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cells are added with a single add_items call, not one add_item per cell."""
    calls = []
    real_index_cls = voyager.Index

    class SpyIndex:
        def __init__(self, *args, **kwargs) -> None:
            self._index = real_index_cls(*args, **kwargs)

        def add_items(self, *args, **kwargs) -> list:
            calls.append("add_items")
            return self._index.add_items(*args, **kwargs)

        def add_item(self, *args, **kwargs) -> int:
            calls.append("add_item")
            return self._index.add_item(*args, **kwargs)

        def __len__(self) -> int:
            return len(self._index)

    monkeypatch.setattr("scdiffeq.tools._knn.voyager.Index", SpyIndex)
    graph = kNN(adata, use_key="X_pca")
    assert calls == ["add_items"]
    assert graph.n_obs == N_CELLS


# -- query: -------------------------------------------------------------------
def test_query_new_points_drops_no_neighbor(graph: kNN) -> None:
    """New points get the first k neighbors voyager finds, nearest included."""
    rng = np.random.default_rng(1)
    X_query = rng.normal(size=(50, N_DIM)).astype(np.float32)
    neighbors, distances = graph.query(X_query, include_distances=True)
    assert neighbors.shape == distances.shape == (50, N_NEIGHBORS)
    np.testing.assert_array_equal(neighbors, _raw_query(graph, X_query, N_NEIGHBORS))
    assert np.all(np.diff(distances, axis=1) >= 0)


def test_query_new_points_returns_true_nearest_neighbor() -> None:
    """On data small enough for exact search, neighbor 1 is the true nearest."""
    adata = _make_adata(30, N_DIM)
    graph = kNN(adata, use_key="X_pca", n_neighbors=5)
    rng = np.random.default_rng(1)
    X_query = graph.X + rng.normal(scale=1e-3, size=graph.X.shape)
    neighbors = graph.query(X_query.astype(np.float32))
    np.testing.assert_array_equal(neighbors[:, 0], np.arange(30))


def test_query_exclude_self_drops_only_the_cell_itself(graph: kNN) -> None:
    """Indexed cells get voyager's k+1 neighbors minus themselves."""
    neighbors = graph.query(graph.X, exclude_self=True)
    raw = _raw_query(graph, graph.X, N_NEIGHBORS + 1)
    assert neighbors.shape == (N_CELLS, N_NEIGHBORS)
    assert not np.any(neighbors == np.arange(N_CELLS)[:, None])
    for i, row in enumerate(raw):
        expected = row[row != i][:N_NEIGHBORS]
        np.testing.assert_array_equal(neighbors[i], expected)


def test_query_exclude_self_with_duplicate_cells(adata: anndata.AnnData) -> None:
    """With duplicates the cell itself is dropped, never its identical twin."""
    X = np.vstack([adata.obsm["X_pca"], adata.obsm["X_pca"][:5]])
    dup = anndata.AnnData(X=X)
    dup.obsm["X_pca"] = X
    graph = kNN(dup, use_key="X_pca", n_neighbors=3)
    neighbors, distances = graph.query(X, include_distances=True, exclude_self=True)
    assert neighbors.shape == (len(X), 3)
    assert not np.any(neighbors == np.arange(len(X))[:, None])
    for i in range(5):
        assert N_CELLS + i in neighbors[i]
        assert i in neighbors[N_CELLS + i]
    np.testing.assert_allclose(distances[:5, 0], 0, atol=1e-6)


def test_query_passes_search_depth_to_voyager(graph: kNN) -> None:
    """query_ef reaches voyager, raised to k when lower (voyager requires it)."""
    seen = []
    real_index = graph.index

    class SpyIndex:
        def query(self, *args, **kwargs) -> tuple:
            seen.append(kwargs["query_ef"])
            return real_index.query(*args, **kwargs)

    graph._index = SpyIndex()
    graph.query(graph.X[:5])
    graph.query_ef = 3
    graph.query(graph.X[:5], exclude_self=True)
    assert seen == [100, N_NEIGHBORS + 1]


def test_default_search_depth_gives_high_recall() -> None:
    """The default depth finds most true neighbors where voyager's does not.

    On 5,000 random 50-dim cells voyager's default depth finds ~60% of the
    true 20 neighbors; depth 100 finds ~95%.
    """
    adata = _make_adata(5000, 50)
    graph = kNN(adata, use_key="X_pca", n_neighbors=20)
    X_query = np.random.default_rng(3).normal(size=(200, 50)).astype(np.float32)
    dist = ((X_query[:, None, :] - graph.X[None, :, :]) ** 2).sum(-1)
    exact = np.argsort(dist, axis=1)[:, :20]
    neighbors = graph.query(X_query)
    recall = np.mean([len(set(a) & set(b)) / 20 for a, b in zip(neighbors, exact)])
    assert recall > 0.85


# -- annotation: --------------------------------------------------------------
def test_aggregate_labels_new_points_by_majority(graph: kNN) -> None:
    """Annotation of new points is the majority label of their k neighbors."""
    X_query = graph.X[:20] + 1e-3
    result = graph.aggregate(X_query, obs_key="state", max_only=True)
    labels = graph.adata.obs["state"].to_numpy()[graph.query(X_query)]
    expected = [pd.Series(row).value_counts().idxmax() for row in labels]
    assert list(result["state"]) == expected


# -- manifold outliers: -------------------------------------------------------
def test_outlier_distances_include_nearest_for_simulated_cells(
    adata: anndata.AnnData,
) -> None:
    """Reference distances exclude the cell itself; simulated ones keep the nearest."""
    detection = ManifoldOutlierDetection(
        adata=adata, PCA=sklearn.decomposition.PCA(), k=5
    )
    assert np.all(detection._ref_k_dist > 0)

    X_sim = adata.obsm["X_pca"][:10].copy()
    query_ef = detection.knn.query_ef
    _, raw_distances = detection.knn.index.query(X_sim, 5, query_ef=query_ef)
    np.testing.assert_allclose(raw_distances[:, 0], 0, atol=1e-6)
    np.testing.assert_allclose(
        detection._compute_simulation_distances(anndata.AnnData(X=X_sim)),
        raw_distances.mean(1),
    )
