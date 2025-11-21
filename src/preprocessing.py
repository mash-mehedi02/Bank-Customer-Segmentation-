"""
Data preprocessing module for Customer Segmentation project.

This module provides an object-oriented approach to data preprocessing with
automatic feature type identification, encoding, and scaling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from typing import Tuple, List, Optional
import warnings

from .config import (
    DEFAULT_TARGET_COL,
    DEFAULT_COLUMNS_TO_DROP,
    DEFAULT_DROP_FIRST,
    DEFAULT_HANDLE_UNKNOWN,
    DEFAULT_SPARSE_OUTPUT
)


class DataPreprocessor:
    """
    A comprehensive data preprocessor for customer segmentation.
    
    Automatically identifies numerical and categorical features, applies
    appropriate transformations, and provides a reusable preprocessing pipeline.
    """
    
    def __init__(
        self,
        target_col: str = DEFAULT_TARGET_COL,
        categorical_encoder: Optional[OneHotEncoder] = None,
        numerical_scaler: Optional[StandardScaler] = None,
        drop_first: bool = DEFAULT_DROP_FIRST,
        handle_unknown: str = DEFAULT_HANDLE_UNKNOWN
    ):
        """
        Initialize the DataPreprocessor.
        
        Args:
            target_col: Name of the target column to exclude from preprocessing.
            categorical_encoder: Custom OneHotEncoder instance. If None, creates default.
            numerical_scaler: Custom StandardScaler instance. If None, creates default.
            drop_first: Whether to drop first category in OneHotEncoder.
            handle_unknown: How to handle unknown categories ('ignore' or 'error').
        """
        self.target_col = target_col
        self.categorical_features: List[str] = []
        self.numerical_features: List[str] = []
        self.preprocessor: Optional[ColumnTransformer] = None
        self.is_fitted: bool = False
        
        self._initialize_encoders(categorical_encoder, numerical_scaler, drop_first, handle_unknown)
    
    def _initialize_encoders(
        self,
        categorical_encoder: Optional[OneHotEncoder],
        numerical_scaler: Optional[StandardScaler],
        drop_first: bool,
        handle_unknown: str
    ) -> None:
        """Initialize encoder instances."""
        if categorical_encoder is None:
            self.categorical_encoder = OneHotEncoder(
                drop='first' if drop_first else None,
                sparse_output=DEFAULT_SPARSE_OUTPUT,
                handle_unknown=handle_unknown
            )
        else:
            self.categorical_encoder = categorical_encoder
        
        self.numerical_scaler = numerical_scaler if numerical_scaler is not None else StandardScaler()
    
    def identify_features(self, df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """
        Identify categorical and numerical features in the dataset.
        
        Args:
            df: Input DataFrame.
        
        Returns:
            Tuple of (categorical_features, numerical_features) lists.
        """
        categorical_features = []
        numerical_features = []
        
        for col in df.columns:
            if col == self.target_col:
                continue
            
            if self._is_categorical(df[col]):
                categorical_features.append(col)
            elif pd.api.types.is_numeric_dtype(df[col]):
                numerical_features.append(col)
            else:
                self._warn_skipped_column(col, df[col].dtype)
        
        self.categorical_features = categorical_features
        self.numerical_features = numerical_features
        
        return categorical_features, numerical_features
    
    @staticmethod
    def _is_categorical(series: pd.Series) -> bool:
        """Check if a series is categorical."""
        return series.dtype == 'object' or series.dtype.name == 'category'
    
    @staticmethod
    def _warn_skipped_column(col: str, dtype) -> None:
        """Warn about skipped columns."""
        warnings.warn(
            f"Column '{col}' has dtype '{dtype}' and was skipped. "
            "Consider converting to numeric or object type.",
            UserWarning
        )
    
    def build_transformer(self) -> ColumnTransformer:
        """
        Build a ColumnTransformer pipeline for preprocessing.
        
        Returns:
            Configured ColumnTransformer instance.
        
        Raises:
            ValueError: If no features are found to transform.
        """
        transformers = self._create_transformers()
        
        if not transformers:
            raise ValueError(
                "No features found to transform. "
                "Ensure the dataset has categorical or numerical columns."
            )
        
        self.preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='drop',
            verbose_feature_names_out=False
        )
        
        return self.preprocessor
    
    def _create_transformers(self) -> List[Tuple]:
        """Create list of transformers for ColumnTransformer."""
        transformers = []
        
        if self.categorical_features:
            transformers.append(
                ('cat', self.categorical_encoder, self.categorical_features)
            )
        
        if self.numerical_features:
            transformers.append(
                ('num', self.numerical_scaler, self.numerical_features)
            )
        
        return transformers
    
    def fit(self, df: pd.DataFrame) -> 'DataPreprocessor':
        """
        Fit the preprocessor on the training data.
        
        Args:
            df: Training DataFrame.
        
        Returns:
            Self for method chaining.
        """
        self.identify_features(df)
        self.build_transformer()
        
        X = self._prepare_features(df)
        self.preprocessor.fit(X)
        self.is_fitted = True
        
        return self
    
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform the data using the fitted preprocessor.
        
        Args:
            df: DataFrame to transform.
        
        Returns:
            Transformed numpy array.
        
        Raises:
            ValueError: If preprocessor is not fitted.
        """
        if not self.is_fitted:
            raise ValueError(
                "Preprocessor must be fitted before transformation. "
                "Call fit() or fit_transform() first."
            )
        
        X = self._prepare_features(df)
        return self.preprocessor.transform(X)
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, ColumnTransformer]:
        """
        Fit the preprocessor and transform the data in one step.
        
        Args:
            df: DataFrame to fit and transform.
        
        Returns:
            Tuple of (transformed_data, fitted_transformer).
        """
        self.fit(df)
        X_transformed = self.transform(df)
        return X_transformed, self.preprocessor
    
    def get_feature_names(self) -> List[str]:
        """
        Get the names of transformed features.
        
        Returns:
            List of feature names after transformation.
        
        Raises:
            ValueError: If preprocessor is not fitted.
        """
        if not self.is_fitted or self.preprocessor is None:
            raise ValueError("Preprocessor must be fitted first.")
        
        return list(self.preprocessor.get_feature_names_out())
    
    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features by excluding target column."""
        if self.target_col in df.columns:
            return df.drop(columns=[self.target_col])
        return df
    
    def get_feature_info(self) -> dict:
        """Get information about identified features."""
        return {
            'categorical_features': self.categorical_features,
            'numerical_features': self.numerical_features,
            'n_categorical': len(self.categorical_features),
            'n_numerical': len(self.numerical_features),
            'target_column': self.target_col,
            'is_fitted': self.is_fitted
        }


def clean_dataset(
    df: pd.DataFrame,
    columns_to_drop: Optional[List[str]] = None,
    target_col: str = DEFAULT_TARGET_COL
) -> pd.DataFrame:
    """
    Clean the dataset by removing leakage and irrelevant columns.
    
    Args:
        df: Input DataFrame.
        columns_to_drop: List of column names to drop. If None, uses defaults.
        target_col: Name of the target column (for backward compatibility).
    
    Returns:
        Cleaned DataFrame.
    """
    if columns_to_drop is None:
        columns_to_drop = DEFAULT_COLUMNS_TO_DROP.copy()
    
    df_clean = df.copy()
    columns_to_drop = [col for col in columns_to_drop if col in df_clean.columns]
    
    if columns_to_drop:
        df_clean = df_clean.drop(columns=columns_to_drop)
        print(f"Dropped columns: {columns_to_drop}")
    
    print(f"Cleaned dataset shape: {df_clean.shape}")
    return df_clean


def create_preprocessing_pipeline(
    categorical_features: List[str],
    numerical_features: List[str]
) -> ColumnTransformer:
    """
    Create a preprocessing pipeline using ColumnTransformer (backward compatibility).
    
    Args:
        categorical_features: List of categorical feature names.
        numerical_features: List of numerical feature names.
    
    Returns:
        ColumnTransformer pipeline (not fitted).
    """
    transformers = []
    
    if categorical_features:
        transformers.append(
            (
                'cat',
                OneHotEncoder(
                    drop='first' if DEFAULT_DROP_FIRST else None,
                    sparse_output=DEFAULT_SPARSE_OUTPUT,
                    handle_unknown=DEFAULT_HANDLE_UNKNOWN
                ),
                categorical_features
            )
        )
    
    if numerical_features:
        transformers.append(
            ('num', StandardScaler(), numerical_features)
        )
    
    return ColumnTransformer(transformers=transformers, remainder='drop')


def preprocess_data(
    df: pd.DataFrame,
    preprocessor: ColumnTransformer,
    target_col: str = DEFAULT_TARGET_COL
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Preprocess the data using the fitted preprocessor (backward compatibility).
    
    Args:
        df: Input DataFrame.
        preprocessor: ColumnTransformer (will be fitted).
        target_col: Name of the target column to exclude.
    
    Returns:
        Tuple of (transformed_array, original_dataframe).
    """
    X = df.drop(columns=[target_col] if target_col in df.columns else [])
    X_transformed = preprocessor.fit_transform(X)
    
    print(f"Preprocessed data shape: {X_transformed.shape}")
    print(f"Feature names: {len(preprocessor.get_feature_names_out())} features")
    
    return X_transformed, df
