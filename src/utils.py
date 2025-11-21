"""
Utility functions for Customer Segmentation project.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional
import os

from .config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_SEPARATOR,
    DEFAULT_TARGET_COL,
    DEFAULT_CLUSTER_COL
)


def download_uci_bank_dataset(
    url: Optional[str] = None,
    save_path: str = DEFAULT_DATASET_PATH
) -> pd.DataFrame:
    """
    Download Bank Marketing Dataset from UCI repository.
    
    Uses the official ucimlrepo package to fetch the dataset.
    Reference: https://archive.ics.uci.edu/dataset/222/bank+marketing
    
    Args:
        url: URL parameter (ignored, kept for backward compatibility).
        save_path: Path to save the downloaded file.
    
    Returns:
        DataFrame containing the bank marketing data.
    """
    _ensure_directory_exists(save_path)
    
    # Check if file already exists
    if os.path.exists(save_path):
        print(f"Dataset already exists at {save_path}")
        df = pd.read_csv(save_path, sep=DEFAULT_SEPARATOR)
        print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    try:
        # Use official UCI ML Repository Python package
        from ucimlrepo import fetch_ucirepo
        
        print("Fetching Bank Marketing dataset from UCI ML Repository...")
        print("Dataset ID: 222 (Bank Marketing)")
        print("Reference: https://archive.ics.uci.edu/dataset/222/bank+marketing")
        
        # Fetch the dataset
        bank_marketing = fetch_ucirepo(id=222)
        
        # Combine features and target
        X = bank_marketing.data.features
        y = bank_marketing.data.targets
        
        # Merge features and target
        df = pd.concat([X, y], axis=1)
        
        # Save to CSV with semicolon separator (as per original format)
        df.to_csv(save_path, sep=DEFAULT_SEPARATOR, index=False)
        
        print(f"Dataset downloaded successfully!")
        print(f"Saved to: {save_path}")
        print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f"Features: {list(X.columns)}")
        print(f"Target: {list(y.columns)}")
        
        return df
        
    except ImportError:
        print("\n" + "="*60)
        print("ERROR: ucimlrepo package not found.")
        print("="*60)
        print("Installing ucimlrepo package...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ucimlrepo"])
        
        # Retry after installation
        from ucimlrepo import fetch_ucirepo
        print("Fetching Bank Marketing dataset from UCI ML Repository...")
        bank_marketing = fetch_ucirepo(id=222)
        X = bank_marketing.data.features
        y = bank_marketing.data.targets
        df = pd.concat([X, y], axis=1)
        df.to_csv(save_path, sep=DEFAULT_SEPARATOR, index=False)
        print(f"Dataset downloaded successfully to {save_path}")
        print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
        
    except Exception as e:
        print(f"\nError fetching dataset: {str(e)}")
        print("\n" + "="*60)
        print("ALTERNATIVE: Manual Download Instructions")
        print("="*60)
        print("1. Visit: https://archive.ics.uci.edu/dataset/222/bank+marketing")
        print("2. Download 'bank-additional.zip' or 'bank.zip'")
        print("3. Extract the CSV file")
        print(f"4. Place it at: {save_path}")
        print("5. Ensure the file uses semicolon (;) as separator")
        print("="*60)
        raise FileNotFoundError(
            f"Could not download dataset automatically. "
            f"Please download manually from: https://archive.ics.uci.edu/dataset/222/bank+marketing"
        )


def _ensure_directory_exists(file_path: str) -> None:
    """Ensure the directory for the file path exists."""
    directory = os.path.dirname(file_path) if os.path.dirname(file_path) else '.'
    os.makedirs(directory, exist_ok=True)


def identify_feature_types(
    df: pd.DataFrame,
    target_col: str = DEFAULT_TARGET_COL
) -> Tuple[List[str], List[str]]:
    """
    Identify categorical and numerical features in the dataset.
    
    Args:
        df: Input DataFrame.
        target_col: Name of the target column to exclude.
    
    Returns:
        Tuple of (categorical_features, numerical_features) lists.
    """
    categorical_features = []
    numerical_features = []
    
    for col in df.columns:
        if col == target_col:
            continue
        
        if _is_categorical_column(df[col]):
            categorical_features.append(col)
        else:
            numerical_features.append(col)
    
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")
    print(f"Numerical features ({len(numerical_features)}): {numerical_features}")
    
    return categorical_features, numerical_features


def _is_categorical_column(series: pd.Series) -> bool:
    """Check if a pandas Series is categorical."""
    return series.dtype == 'object' or series.dtype.name == 'category'


def get_cluster_summary(
    df: pd.DataFrame,
    cluster_col: str = DEFAULT_CLUSTER_COL,
    categorical_cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Generate statistical summary for each cluster.
    
    Args:
        df: DataFrame with cluster labels.
        cluster_col: Name of the cluster column.
        categorical_cols: List of categorical column names.
    
    Returns:
        DataFrame with cluster-wise summary statistics.
    """
    summary_list = []
    
    for cluster_id in sorted(df[cluster_col].unique()):
        cluster_data = df[df[cluster_col] == cluster_id]
        
        summary = {
            'cluster': cluster_id,
            'count': len(cluster_data),
            'percentage': len(cluster_data) / len(df) * 100
        }
        
        _add_numerical_summary(summary, cluster_data, df, cluster_col)
        
        if categorical_cols:
            _add_categorical_summary(summary, cluster_data, categorical_cols)
        
        summary_list.append(summary)
    
    return pd.DataFrame(summary_list)


def _add_numerical_summary(
    summary: dict,
    cluster_data: pd.DataFrame,
    df: pd.DataFrame,
    cluster_col: str
) -> None:
    """Add numerical feature summary to the summary dictionary."""
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    numerical_cols = [col for col in numerical_cols if col != cluster_col]
    
    for col in numerical_cols:
        summary[f'{col}_mean'] = cluster_data[col].mean()
        summary[f'{col}_median'] = cluster_data[col].median()


def _add_categorical_summary(
    summary: dict,
    cluster_data: pd.DataFrame,
    categorical_cols: List[str]
) -> None:
    """Add categorical feature summary to the summary dictionary."""
    for col in categorical_cols:
        if col in cluster_data.columns:
            mode_value = cluster_data[col].mode()
            if len(mode_value) > 0:
                summary[f'{col}_mode'] = mode_value.iloc[0]
                summary[f'{col}_mode_pct'] = (
                    (cluster_data[col] == mode_value.iloc[0]).sum() / len(cluster_data) * 100
                )


def get_categorical_distribution(
    df: pd.DataFrame,
    cluster_col: str = DEFAULT_CLUSTER_COL,
    categorical_cols: Optional[List[str]] = None
) -> dict:
    """
    Get distribution of categorical features across clusters.
    
    Args:
        df: DataFrame with cluster labels.
        cluster_col: Name of the cluster column.
        categorical_cols: List of categorical column names.
    
    Returns:
        Dictionary with categorical distributions per cluster.
    """
    if categorical_cols is None:
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        categorical_cols = [col for col in categorical_cols if col != cluster_col]
    
    distributions = {}
    
    for col in categorical_cols:
        if col in df.columns:
            crosstab = pd.crosstab(df[cluster_col], df[col], normalize='index') * 100
            distributions[col] = crosstab
    
    return distributions
