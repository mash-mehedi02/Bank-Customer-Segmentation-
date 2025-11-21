"""
Clustering module for Customer Segmentation project.

This module provides functions for KMeans clustering analysis including
SSE computation, silhouette score analysis, and model training.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from typing import Tuple, Dict, Optional
import warnings
import matplotlib.pyplot as plt

from .config import (
    DEFAULT_K_RANGE,
    DEFAULT_N_CLUSTERS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_N_INIT,
    DEFAULT_MAX_ITER,
    MIN_CLUSTERS,
    OUTPUT_ELBOW_PLOT,
    DEFAULT_DPI,
    DEFAULT_FIGSIZE_ELBOW
)


def _validate_input_array(X: np.ndarray) -> None:
    """Validate input array for clustering functions."""
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a numpy array")
    
    if len(X.shape) != 2:
        raise ValueError("X must be a 2D array (n_samples, n_features)")


def _validate_k_value(k: int, n_samples: int) -> bool:
    """Validate k value for clustering."""
    if k < MIN_CLUSTERS:
        warnings.warn(f"K={k} is less than {MIN_CLUSTERS}, skipping...", UserWarning)
        return False
    
    if k >= n_samples:
        warnings.warn(
            f"K={k} is greater than or equal to number of samples ({n_samples}), skipping...",
            UserWarning
        )
        return False
    
    return True


def _create_kmeans_model(
    n_clusters: int,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_init: int = DEFAULT_N_INIT,
    max_iter: int = DEFAULT_MAX_ITER
) -> KMeans:
    """Create and return a KMeans model with default parameters."""
    return KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init,
        max_iter=max_iter,
        init='k-means++'
    )


def compute_sse(
    X: np.ndarray,
    k_range: range = DEFAULT_K_RANGE,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_init: int = DEFAULT_N_INIT,
    verbose: bool = True
) -> Dict[int, float]:
    """
    Compute Sum of Squared Errors (SSE) / Inertia for different K values.
    
    Args:
        X: Preprocessed feature matrix (n_samples, n_features).
        k_range: Range of k values to test.
        random_state: Random state for reproducibility.
        n_init: Number of times KMeans will be run with different centroid seeds.
        verbose: Whether to print progress information.
    
    Returns:
        Dictionary mapping k values to SSE (inertia) scores.
    """
    _validate_input_array(X)
    sse_scores = {}
    n_samples = len(X)
    
    if verbose:
        print("Computing SSE (Inertia) for different K values...")
    
    for k in k_range:
        if not _validate_k_value(k, n_samples):
            continue
        
        kmeans = _create_kmeans_model(k, random_state, n_init)
        kmeans.fit(X)
        sse_scores[k] = kmeans.inertia_
        
        if verbose:
            print(f"  K={k}: SSE={sse_scores[k]:.2f}")
    
    return sse_scores


def compute_silhouette_scores(
    X: np.ndarray,
    k_range: range = DEFAULT_K_RANGE,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_init: int = DEFAULT_N_INIT,
    verbose: bool = True
) -> Dict[int, float]:
    """
    Compute Silhouette Scores for different K values.
    
    Args:
        X: Preprocessed feature matrix (n_samples, n_features).
        k_range: Range of k values to test.
        random_state: Random state for reproducibility.
        n_init: Number of times KMeans will be run with different centroid seeds.
        verbose: Whether to print progress information.
    
    Returns:
        Dictionary mapping k values to silhouette scores.
    """
    _validate_input_array(X)
    silhouette_scores = {}
    n_samples = len(X)
    
    if verbose:
        print("Computing Silhouette Scores for different K values...")
    
    for k in k_range:
        if not _validate_k_value(k, n_samples):
            continue
        
        kmeans = _create_kmeans_model(k, random_state, n_init)
        labels = kmeans.fit_predict(X)
        score = silhouette_score(X, labels)
        silhouette_scores[k] = score
        
        if verbose:
            print(f"  K={k}: Silhouette Score={score:.4f}")
    
    return silhouette_scores


def train_kmeans(
    X: np.ndarray,
    n_clusters: int = DEFAULT_N_CLUSTERS,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_init: int = DEFAULT_N_INIT,
    max_iter: int = DEFAULT_MAX_ITER,
    verbose: bool = True
) -> Tuple[KMeans, np.ndarray, float]:
    """
    Train a final KMeans clustering model.
    
    Args:
        X: Preprocessed feature matrix (n_samples, n_features).
        n_clusters: Number of clusters to form.
        random_state: Random state for reproducibility.
        n_init: Number of times KMeans will be run with different centroid seeds.
        max_iter: Maximum number of iterations for a single run.
        verbose: Whether to print training information.
    
    Returns:
        Tuple of (fitted KMeans model, cluster labels, silhouette score).
    """
    _validate_input_array(X)
    
    if n_clusters < MIN_CLUSTERS:
        raise ValueError(f"n_clusters must be at least {MIN_CLUSTERS}")
    
    if n_clusters >= len(X):
        raise ValueError(
            f"n_clusters ({n_clusters}) must be less than number of samples ({len(X)})"
        )
    
    if verbose:
        print(f"Training KMeans with {n_clusters} clusters...")
    
    kmeans = _create_kmeans_model(n_clusters, random_state, n_init, max_iter)
    labels = kmeans.fit_predict(X)
    silhouette = silhouette_score(X, labels)
    
    if verbose:
        print(f"Training completed!")
        print(f"  Silhouette Score: {silhouette:.4f}")
        print(f"  Inertia (SSE): {kmeans.inertia_:.2f}")
        print(f"  Cluster distribution: {np.bincount(labels)}")
    
    return kmeans, labels, silhouette


def add_cluster_labels(
    df: pd.DataFrame,
    labels: np.ndarray,
    cluster_col: str = 'cluster'
) -> pd.DataFrame:
    """
    Add cluster labels to the original DataFrame.
    
    Args:
        df: Original DataFrame.
        labels: Cluster labels array (must match DataFrame length).
        cluster_col: Name for the cluster column.
    
    Returns:
        DataFrame with cluster labels added.
    
    Raises:
        ValueError: If labels length doesn't match DataFrame length.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    
    if not isinstance(labels, np.ndarray):
        labels = np.array(labels)
    
    if len(labels) != len(df):
        raise ValueError(
            f"Labels length ({len(labels)}) must match DataFrame length ({len(df)})"
        )
    
    df_labeled = df.copy()
    df_labeled[cluster_col] = labels
    return df_labeled


def get_optimal_k(
    silhouette_scores: Dict[int, float],
    method: str = 'max'
) -> int:
    """
    Determine optimal number of clusters from silhouette scores.
    
    Args:
        silhouette_scores: Dictionary mapping k values to silhouette scores.
        method: Method to select optimal k ('max' for maximum score).
    
    Returns:
        Optimal k value.
    
    Raises:
        ValueError: If silhouette_scores is empty or method is unknown.
    """
    if not silhouette_scores:
        raise ValueError("silhouette_scores dictionary is empty")
    
    if method == 'max':
        return max(silhouette_scores, key=silhouette_scores.get)
    
    raise ValueError(f"Unknown method: {method}. Use 'max'.")


# Backward compatibility aliases
def elbow_method(X: np.ndarray, k_range: range = DEFAULT_K_RANGE) -> Dict[int, float]:
    """Alias for compute_sse (backward compatibility)."""
    return compute_sse(X, k_range=k_range)


def silhouette_analysis(X: np.ndarray, k_range: range = DEFAULT_K_RANGE) -> Dict[int, float]:
    """Alias for compute_silhouette_scores (backward compatibility)."""
    return compute_silhouette_scores(X, k_range=k_range)


def fit_kmeans(
    X: np.ndarray,
    n_clusters: int = DEFAULT_N_CLUSTERS,
    random_state: int = DEFAULT_RANDOM_STATE
) -> Tuple[KMeans, np.ndarray]:
    """
    Alias for train_kmeans (backward compatibility).
    
    Returns:
        Tuple of (fitted KMeans model, cluster labels).
    """
    kmeans, labels, _ = train_kmeans(X, n_clusters=n_clusters, random_state=random_state)
    return kmeans, labels


def plot_elbow_and_silhouette(
    inertias: Dict[int, float],
    silhouette_scores: Dict[int, float],
    save_path: Optional[str] = None
) -> None:
    """
    Plot elbow method and silhouette score results (backward compatibility).
    
    Args:
        inertias: Dictionary of k values to SSE (inertia) scores.
        silhouette_scores: Dictionary of k values to silhouette scores.
        save_path: Optional path to save the plot.
    """
    if save_path is None:
        save_path = OUTPUT_ELBOW_PLOT
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=DEFAULT_FIGSIZE_ELBOW)
    
    # Elbow plot
    k_values = sorted(inertias.keys())
    inertia_values = [inertias[k] for k in k_values]
    ax1.plot(k_values, inertia_values, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Number of Clusters (k)', fontsize=12)
    ax1.set_ylabel('Inertia', fontsize=12)
    ax1.set_title('Elbow Method', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Silhouette plot
    k_values_sil = sorted(silhouette_scores.keys())
    sil_values = [silhouette_scores[k] for k in k_values_sil]
    ax2.plot(k_values_sil, sil_values, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('Number of Clusters (k)', fontsize=12)
    ax2.set_ylabel('Silhouette Score', fontsize=12)
    ax2.set_title('Silhouette Score Analysis', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DEFAULT_DPI, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()
