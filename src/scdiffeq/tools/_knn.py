# -- import packages: ---------------------------------------------------------
import logging

# -- set type hints: ----------------------------------------------------------
import adata_query
import anndata
import numpy as np
import pandas as pd
import voyager

# -- configure logger: --------------------------------------------------------
logger = logging.getLogger(__name__)

# -- metric mapping: ----------------------------------------------------------
METRIC_TO_SPACE = {
    "euclidean": voyager.Space.Euclidean,
    "cosine": voyager.Space.Cosine,
    "inner_product": voyager.Space.InnerProduct,
}

# -- query search depth: ------------------------------------------------------
# voyager's default depth (~k) found ~90% of true neighbors on LARRY X_pca;
# 100 finds ~99% at ~2-3x a still negligible query cost.
QUERY_EF = 100


# -- operational class: -------------------------------------------------------
class kNN:
    """k-nearest neighbor index over an AnnData representation (voyager HNSW).

    Args:
        adata: AnnData object containing the indexed cells.
        use_key: Key to fetch data from adata (e.g., "X_pca").
        n_neighbors: Number of neighbors to return in queries.
        metric: One of "euclidean", "cosine", "inner_product".
        space: voyager.Space to use directly; overrides ``metric``.
        query_ef: Search depth for queries; higher is more accurate and
            slower. Raised to the number of requested neighbors if lower.

    Note:
        For the euclidean metric voyager returns squared distances.
    """

    def __init__(
        self,
        adata: anndata.AnnData,
        use_key: str = "X_pca",
        n_neighbors: int = 20,
        metric: str = "euclidean",
        space: voyager.Space | None = None,
        query_ef: int = QUERY_EF,
    ) -> None:
        self.adata = adata
        self.use_key = use_key
        self.n_neighbors = n_neighbors
        self.query_ef = query_ef
        if space is None:
            space = METRIC_TO_SPACE.get(metric, voyager.Space.Euclidean)
        self.space = space
        self._build()

    @property
    def X(self) -> np.ndarray:
        """Indexed data array, fetched from adata."""
        if not hasattr(self, "_X"):
            self._X = adata_query.fetch(self.adata, self.use_key, torch=False)
        return self._X

    @property
    def n_dim(self) -> int:
        """Number of dimensions in the data."""
        return self.X.shape[1]

    @property
    def n_obs(self) -> int:
        """Number of observations (cells) in the index."""
        return len(self.index)

    @property
    def index(self) -> voyager.Index:
        """The voyager Index object."""
        if not hasattr(self, "_index"):
            self._index = voyager.Index(space=self.space, num_dimensions=self.n_dim)
        return self._index

    def _build(self) -> None:
        """Add all cells to the index in one batch; ids are row positions.

        Ids are passed explicitly: without them, multithreaded ``add_items``
        assigns ids in thread completion order, not row order.
        """
        X = np.asarray(self.X, dtype=np.float32)
        self.index.add_items(X, ids=np.arange(len(X)))
        logger.info(f"Built kNN index with {self.n_obs} items")

    def query(
        self,
        X_query: np.ndarray,
        n_neighbors: int | None = None,
        include_distances: bool = False,
        exclude_self: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Query the index for the nearest neighbors of each row of ``X_query``.

        Args:
            X_query: Query points of shape (n_queries, n_dim).
            n_neighbors: Neighbors per query. Defaults to ``self.n_neighbors``.
            include_distances: If True, also return distances.
            exclude_self: Set when ``X_query`` are the indexed cells in index
                order; each cell is then removed from its own neighbors.

        Returns:
            Neighbor indices of shape (n_queries, n_neighbors), and the
            matching distances if ``include_distances`` is True.
        """
        k = int(n_neighbors or self.n_neighbors) + int(exclude_self)
        neighbors, distances = self.index.query(
            np.asarray(X_query, dtype=np.float32),
            k,
            query_ef=max(self.query_ef, k),
        )
        neighbors = neighbors.astype(int)
        if exclude_self:
            neighbors, distances = _drop_self(neighbors, distances)
        if include_distances:
            return neighbors, distances
        return neighbors

    def count(
        self,
        query_result: np.ndarray,
        obs_key: str,
        max_only: bool = False,
        n_neighbors: int | None = None,
    ) -> list[dict] | list[str]:
        """Count neighbor annotations from query results.

        Args:
            query_result: Array of neighbor indices from ``query``.
            obs_key: Key in adata.obs to count.
            max_only: If True, return only the most frequent annotation.
            n_neighbors: Neighbors per query. Defaults to ``self.n_neighbors``.

        Returns:
            Per query, a dict of annotation counts, or the most frequent
            annotation if ``max_only`` is True.
        """
        n_neighbors = n_neighbors or self.n_neighbors
        labels = self.adata.obs[obs_key].to_numpy()[query_result.flatten()]
        query_df = pd.DataFrame(labels.reshape(-1, n_neighbors).T)
        if max_only:
            return [query_df[i].value_counts().idxmax() for i in query_df.columns]
        return [query_df[i].value_counts().to_dict() for i in query_df.columns]

    def aggregate(
        self,
        X_query: np.ndarray,
        obs_key: str,
        max_only: bool = False,
        n_neighbors: int | None = None,
    ) -> pd.DataFrame:
        """Query neighbors of new points and aggregate their annotations.

        Args:
            X_query: Query points of shape (n_queries, n_dim).
            obs_key: Key in adata.obs to aggregate.
            max_only: If True, return only the most frequent annotation.
            n_neighbors: Neighbors per query. Defaults to ``self.n_neighbors``.

        Returns:
            DataFrame of annotation counts, or of the most frequent annotation
            (column ``obs_key``) if ``max_only`` is True.
        """
        counts = self.count(
            query_result=self.query(X_query=X_query, n_neighbors=n_neighbors),
            obs_key=obs_key,
            max_only=max_only,
            n_neighbors=n_neighbors,
        )
        df = pd.DataFrame(counts).fillna(0).sort_index(axis=1)
        if not max_only:
            return df
        return df.rename({0: obs_key}, axis=1)

    def multi_aggregate(
        self,
        X_query: np.ndarray,
        obs_key: str,
        max_only: bool = False,
        n_neighbors: int | None = None,
    ) -> list[pd.DataFrame] | pd.DataFrame:
        """Aggregate annotations for several query sets.

        Args:
            X_query: Query sets of shape (n_sets, n_queries, n_dim).
            obs_key: Key in adata.obs to aggregate.
            max_only: If True, return only the most frequent annotation.
            n_neighbors: Neighbors per query. Defaults to ``self.n_neighbors``.

        Returns:
            One DataFrame per query set, or a single DataFrame with one column
            per query set if ``max_only`` is True.
        """
        dfs = [
            self.aggregate(
                X_query=X,
                obs_key=obs_key,
                max_only=max_only,
                n_neighbors=n_neighbors,
            )
            for X in X_query
        ]
        if not max_only:
            return dfs
        concat_df = pd.concat(dfs, axis=1)
        concat_df.columns = range(len(X_query))
        return concat_df

    def __repr__(self) -> str:
        """String representation of the kNN instance."""
        attrs = {
            "n_obs": self.n_obs,
            "n_dim": self.n_dim,
            "n_neighbors": self.n_neighbors,
            "use_key": self.use_key,
        }
        lines = [f"\n  {key}: {val}" for key, val in attrs.items()]
        return "k-nearest neighbor graph\n" + "".join(lines)


def _drop_self(
    neighbors: np.ndarray, distances: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Remove each row's own index from k+1 neighbors, keeping k.

    Row ``i`` is assumed to be indexed cell ``i``. Rows where the cell is not
    among its own neighbors (duplicates, approximate search) drop the farthest.
    """
    is_self = neighbors == np.arange(len(neighbors))[:, None]
    is_self[~is_self.any(axis=1), -1] = True
    keep = ~is_self
    shape = (len(neighbors), neighbors.shape[1] - 1)
    return neighbors[keep].reshape(shape), distances[keep].reshape(shape)
