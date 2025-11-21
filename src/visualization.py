"""
Visualization module for Customer Segmentation project.

This module provides functions for dimensionality reduction (PCA) and
high-quality cluster visualization with professional styling.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from typing import Optional, Tuple
import warnings

from .config import (
    DEFAULT_N_COMPONENTS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_FIGSIZE_CLUSTER,
    DEFAULT_FIGSIZE_ELBOW,
    DEFAULT_FIGSIZE_PER_PLOT,
    DEFAULT_DPI,
    DEFAULT_ALPHA,
    DEFAULT_POINT_SIZE,
    DEFAULT_MAX_COLS,
    DEFAULT_SEABORN_STYLE,
    DEFAULT_PALETTE,
    DEFAULT_GRID_ALPHA,
    DEFAULT_EDGE_LINEWIDTH,
    OUTPUT_CLUSTER_PLOT,
    OUTPUT_CAT_DIST_PLOT
)

# Try to import seaborn for enhanced styling
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    warnings.warn(
        "Seaborn not available. Install with 'pip install seaborn' for enhanced styling.",
        UserWarning
    )


def _validate_pca_input(X: np.ndarray, n_components: int) -> None:
    """Validate input for PCA transformation."""
    if not isinstance(X, np.ndarray):
        raise TypeError("X must be a numpy array")
    
    if len(X.shape) != 2:
        raise ValueError("X must be a 2D array (n_samples, n_features)")
    
    if n_components < 1:
        raise ValueError("n_components must be at least 1")
    
    if n_components > min(X.shape):
        raise ValueError(
            f"n_components ({n_components}) cannot be greater than "
            f"min(n_samples, n_features) = {min(X.shape)}"
        )


def _validate_cluster_plot_input(X_pca: np.ndarray, labels: np.ndarray) -> None:
    """Validate input for cluster plotting."""
    if not isinstance(X_pca, np.ndarray):
        raise TypeError("X_pca must be a numpy array")
    
    if not isinstance(labels, np.ndarray):
        labels = np.array(labels)
    
    if len(X_pca.shape) != 2 or X_pca.shape[1] != 2:
        raise ValueError("X_pca must be a 2D array with 2 columns (n_samples, 2)")
    
    if len(labels) != len(X_pca):
        raise ValueError(
            f"Labels length ({len(labels)}) must match X_pca length ({len(X_pca)})"
        )


def _apply_seaborn_style(use_seaborn: bool, style: str) -> None:
    """Apply seaborn styling if available and requested."""
    if use_seaborn and SEABORN_AVAILABLE:
        sns.set_style(style)
        plt.rcParams['figure.dpi'] = 100
    else:
        plt.style.use('default')


def _reset_style(use_seaborn: bool) -> None:
    """Reset matplotlib style after plotting."""
    if use_seaborn and SEABORN_AVAILABLE:
        plt.style.use('default')


def apply_pca(
    X: np.ndarray,
    n_components: int = DEFAULT_N_COMPONENTS,
    random_state: int = DEFAULT_RANDOM_STATE,
    verbose: bool = True
) -> Tuple[np.ndarray, PCA]:
    """
    Apply Principal Component Analysis (PCA) for dimensionality reduction to 2D.
    
    Args:
        X: Preprocessed feature matrix (n_samples, n_features).
        n_components: Number of PCA components. Default: 2 for 2D visualization.
        random_state: Random state for reproducibility.
        verbose: Whether to print explained variance information.
    
    Returns:
        Tuple of (transformed 2D array, fitted PCA model).
    """
    _validate_pca_input(X, n_components)
    
    pca = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca.fit_transform(X)
    
    if verbose:
        explained_variance = pca.explained_variance_ratio_
        total_variance = explained_variance.sum()
        
        print(f"PCA Transformation Complete:")
        print(f"  Original dimensions: {X.shape}")
        print(f"  Reduced dimensions: {X_pca.shape}")
        print(f"  Explained variance per component: {explained_variance}")
        print(f"  Total explained variance: {total_variance:.4f} ({total_variance:.2%})")
    
    return X_pca, pca


def plot_clusters(
    X_pca: np.ndarray,
    labels: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "Customer Segmentation - Cluster Visualization",
    xlabel: str = "First Principal Component",
    ylabel: str = "Second Principal Component",
    figsize: Tuple[int, int] = DEFAULT_FIGSIZE_CLUSTER,
    alpha: float = DEFAULT_ALPHA,
    s: int = DEFAULT_POINT_SIZE,
    use_seaborn: bool = True,
    style: str = DEFAULT_SEABORN_STYLE,
    palette: str = DEFAULT_PALETTE,
    show_legend: bool = True,
    grid: bool = True,
    dpi: int = DEFAULT_DPI
) -> None:
    """
    Create high-quality scatter plot of clusters in 2D PCA space.
    
    Args:
        X_pca: 2D PCA-transformed data (n_samples, 2).
        labels: Cluster labels array (n_samples,).
        save_path: Optional path to save the plot. If None, uses default.
        title: Plot title.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        figsize: Figure size (width, height) in inches.
        alpha: Transparency of scatter points (0-1).
        s: Size of scatter points.
        use_seaborn: Whether to use seaborn styling (if available).
        style: Seaborn style.
        palette: Color palette name or list of colors.
        show_legend: Whether to display legend.
        grid: Whether to show grid.
        dpi: Resolution for saved figure.
    """
    _validate_cluster_plot_input(X_pca, labels)
    
    if save_path is None:
        save_path = OUTPUT_CLUSTER_PLOT
    
    _apply_seaborn_style(use_seaborn, style)
    
    try:
        fig, ax = plt.subplots(figsize=figsize)
        
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels)
        
        # Generate colors
        if use_seaborn and SEABORN_AVAILABLE:
            colors = sns.color_palette(palette, n_clusters)
        else:
            colors = plt.cm.get_cmap(palette)(np.linspace(0, 1, n_clusters))
        
        # Plot each cluster
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(
                X_pca[mask, 0],
                X_pca[mask, 1],
                c=[colors[i]],
                label=f'Cluster {label}',
                alpha=alpha,
                s=s,
                edgecolors='black',
                linewidths=DEFAULT_EDGE_LINEWIDTH
            )
        
        # Customize plot
        ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        
        if show_legend:
            ax.legend(
                title='Clusters',
                fontsize=10,
                title_fontsize=12,
                loc='best',
                frameon=True,
                fancybox=True,
                shadow=True
            )
        
        if grid:
            ax.grid(True, alpha=DEFAULT_GRID_ALPHA, linestyle='--', linewidth=DEFAULT_EDGE_LINEWIDTH)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
            print(f"Plot saved to '{save_path}'")
        
        plt.show()
    finally:
        _reset_style(use_seaborn)


def plot_elbow_and_silhouette(
    sse_scores: dict,
    silhouette_scores: dict,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = DEFAULT_FIGSIZE_ELBOW,
    use_seaborn: bool = True,
    style: str = DEFAULT_SEABORN_STYLE,
    dpi: int = DEFAULT_DPI
) -> None:
    """
    Plot elbow method (SSE) and silhouette score results side by side.
    
    Args:
        sse_scores: Dictionary mapping k values to SSE (inertia) scores.
        silhouette_scores: Dictionary mapping k values to silhouette scores.
        save_path: Optional path to save the plot.
        figsize: Figure size (width, height) in inches.
        use_seaborn: Whether to use seaborn styling (if available).
        style: Seaborn style.
        dpi: Resolution for saved figure.
    """
    _apply_seaborn_style(use_seaborn, style)
    
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Elbow plot (SSE)
        k_values = sorted(sse_scores.keys())
        sse_values = [sse_scores[k] for k in k_values]
        
        ax1.plot(k_values, sse_values, 'bo-', linewidth=2.5, markersize=10, markerfacecolor='lightblue')
        ax1.set_xlabel('Number of Clusters (k)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('SSE (Sum of Squared Errors)', fontsize=12, fontweight='bold')
        ax1.set_title('Elbow Method', fontsize=14, fontweight='bold', pad=15)
        ax1.grid(True, alpha=DEFAULT_GRID_ALPHA, linestyle='--', linewidth=DEFAULT_EDGE_LINEWIDTH)
        ax1.set_xticks(k_values)
        
        # Silhouette plot
        k_values_sil = sorted(silhouette_scores.keys())
        sil_values = [silhouette_scores[k] for k in k_values_sil]
        
        ax2.plot(k_values_sil, sil_values, 'ro-', linewidth=2.5, markersize=10, markerfacecolor='lightcoral')
        ax2.set_xlabel('Number of Clusters (k)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Silhouette Score', fontsize=12, fontweight='bold')
        ax2.set_title('Silhouette Score Analysis', fontsize=14, fontweight='bold', pad=15)
        ax2.grid(True, alpha=DEFAULT_GRID_ALPHA, linestyle='--', linewidth=DEFAULT_EDGE_LINEWIDTH)
        ax2.set_xticks(k_values_sil)
        ax2.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
            print(f"Plot saved to '{save_path}'")
        
        plt.show()
    finally:
        _reset_style(use_seaborn)


def plot_categorical_distribution(
    distributions: dict,
    save_path: Optional[str] = None,
    figsize_per_plot: Tuple[int, int] = DEFAULT_FIGSIZE_PER_PLOT,
    max_cols: int = DEFAULT_MAX_COLS,
    use_seaborn: bool = True,
    style: str = DEFAULT_SEABORN_STYLE,
    palette: str = DEFAULT_PALETTE,
    dpi: int = DEFAULT_DPI
) -> None:
    """
    Plot categorical feature distributions across clusters.
    
    Args:
        distributions: Dictionary mapping feature names to crosstab DataFrames.
        save_path: Optional path to save the plot.
        figsize_per_plot: Figure size per subplot (width, height).
        max_cols: Maximum number of columns in subplot grid.
        use_seaborn: Whether to use seaborn styling (if available).
        style: Seaborn style.
        palette: Color palette name.
        dpi: Resolution for saved figure.
    """
    if not distributions:
        warnings.warn("No distributions provided. Nothing to plot.", UserWarning)
        return
    
    if save_path is None:
        save_path = OUTPUT_CAT_DIST_PLOT
    
    _apply_seaborn_style(use_seaborn, style)
    
    try:
        n_features = len(distributions)
        cols = min(max_cols, n_features)
        rows = (n_features + cols - 1) // cols
        
        fig, axes = plt.subplots(
            rows, cols,
            figsize=(figsize_per_plot[0] * cols, figsize_per_plot[1] * rows)
        )
        
        if n_features == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for idx, (feature_name, crosstab) in enumerate(distributions.items()):
            ax = axes[idx]
            
            crosstab.plot(
                kind='bar',
                ax=ax,
                stacked=True,
                colormap=palette,
                edgecolor='black',
                linewidth=DEFAULT_EDGE_LINEWIDTH
            )
            
            ax.set_title(f'{feature_name} Distribution', fontsize=12, fontweight='bold', pad=10)
            ax.set_xlabel('Cluster', fontsize=10, fontweight='bold')
            ax.set_ylabel('Percentage (%)', fontsize=10, fontweight='bold')
            ax.legend(
                title=feature_name,
                bbox_to_anchor=(1.05, 1),
                loc='upper left',
                fontsize=8,
                frameon=True,
                fancybox=True
            )
            ax.grid(True, alpha=DEFAULT_GRID_ALPHA, axis='y', linestyle='--', linewidth=DEFAULT_EDGE_LINEWIDTH)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        
        # Hide unused subplots
        for idx in range(n_features, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
            print(f"Plot saved to '{save_path}'")
        
        plt.show()
    finally:
        _reset_style(use_seaborn)
