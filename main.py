"""
Main script for Customer Segmentation project using Bank Marketing Dataset.
"""

import pandas as pd
import numpy as np

from src.utils import (
    download_uci_bank_dataset,
    identify_feature_types,
    get_cluster_summary,
    get_categorical_distribution
)
from src.preprocessing import (
    clean_dataset,
    create_preprocessing_pipeline,
    preprocess_data
)
from src.clustering import (
    elbow_method,
    silhouette_analysis,
    plot_elbow_and_silhouette,
    fit_kmeans,
    add_cluster_labels,
    get_optimal_k
)
from src.visualization import (
    apply_pca,
    plot_clusters,
    plot_categorical_distribution
)
from src.config import (
    DEFAULT_TARGET_COL,
    DEFAULT_CLUSTER_COL,
    DEFAULT_K_RANGE,
    DEFAULT_RANDOM_STATE,
    DEFAULT_N_COMPONENTS,
    OUTPUT_CLUSTER_SUMMARY,
    OUTPUT_SEGMENTED_DATA,
    OUTPUT_ELBOW_PLOT,
    OUTPUT_CLUSTER_PLOT,
    OUTPUT_CAT_DIST_PLOT
)


def print_section_header(title: str, width: int = 60) -> None:
    """Print a formatted section header."""
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def main():
    """Main execution function."""
    
    # Step 1: Download dataset
    print_section_header("STEP 1: Downloading Dataset")
    df = download_uci_bank_dataset()
    
    # Step 2: Clean dataset
    print_section_header("STEP 2: Cleaning Dataset")
    df_clean = clean_dataset(df, target_col=DEFAULT_TARGET_COL)
    
    # Step 3: Identify feature types
    print_section_header("STEP 3: Identifying Feature Types")
    categorical_features, numerical_features = identify_feature_types(
        df_clean, target_col=DEFAULT_TARGET_COL
    )
    
    # Step 4: Create preprocessing pipeline
    print_section_header("STEP 4: Creating Preprocessing Pipeline")
    preprocessor = create_preprocessing_pipeline(
        categorical_features, numerical_features
    )
    
    # Step 5: Preprocess data
    print_section_header("STEP 5: Preprocessing Data")
    X_transformed, df_processed = preprocess_data(
        df_clean, preprocessor, target_col=DEFAULT_TARGET_COL
    )
    
    # Step 6: Clustering - Elbow Method
    print_section_header("STEP 6: Clustering Analysis - Elbow Method")
    inertias = elbow_method(X_transformed, k_range=DEFAULT_K_RANGE)
    
    # Step 7: Clustering - Silhouette Analysis
    print_section_header("STEP 7: Clustering Analysis - Silhouette Score")
    silhouette_scores = silhouette_analysis(X_transformed, k_range=DEFAULT_K_RANGE)
    
    # Plot elbow and silhouette
    plot_elbow_and_silhouette(inertias, silhouette_scores, save_path=OUTPUT_ELBOW_PLOT)
    
    # Determine optimal k (using silhouette score)
    optimal_k = get_optimal_k(silhouette_scores)
    print(f"\nOptimal number of clusters (based on silhouette score): {optimal_k}")
    
    # Step 8: Fit final KMeans model
    print_section_header("STEP 8: Fitting Final KMeans Model")
    kmeans_model, cluster_labels = fit_kmeans(
        X_transformed,
        n_clusters=optimal_k,
        random_state=DEFAULT_RANDOM_STATE
    )
    
    # Add cluster labels to dataframe
    df_labeled = add_cluster_labels(
        df_processed, cluster_labels, cluster_col=DEFAULT_CLUSTER_COL
    )
    
    # Step 9: Visualization - PCA and Cluster Plot
    print_section_header("STEP 9: Visualization - PCA and Cluster Plot")
    X_pca, pca_model = apply_pca(
        X_transformed,
        n_components=DEFAULT_N_COMPONENTS,
        random_state=DEFAULT_RANDOM_STATE
    )
    plot_clusters(X_pca, cluster_labels, save_path=OUTPUT_CLUSTER_PLOT)
    
    # Step 10: Cluster Summary
    print_section_header("STEP 10: Cluster-wise Statistical Summary")
    cluster_summary = get_cluster_summary(
        df_labeled,
        cluster_col=DEFAULT_CLUSTER_COL,
        categorical_cols=categorical_features
    )
    print("\nCluster Summary:")
    print(cluster_summary.to_string(index=False))
    cluster_summary.to_csv(OUTPUT_CLUSTER_SUMMARY, index=False)
    print(f"\nCluster summary saved to '{OUTPUT_CLUSTER_SUMMARY}'")
    
    # Step 11: Categorical Distribution
    print_section_header("STEP 11: Categorical Distribution Summary")
    categorical_dist = get_categorical_distribution(
        df_labeled,
        cluster_col=DEFAULT_CLUSTER_COL,
        categorical_cols=categorical_features
    )
    
    for feature_name, crosstab in categorical_dist.items():
        print(f"\n{feature_name} Distribution:")
        print(crosstab.round(2))
    
    plot_categorical_distribution(
        categorical_dist, save_path=OUTPUT_CAT_DIST_PLOT
    )
    
    # Step 12: Business Interpretation
    print_section_header("STEP 12: Business Interpretation")
    print_business_interpretation(
        df_labeled, categorical_features, numerical_features
    )
    
    # Save final dataset
    df_labeled.to_csv(OUTPUT_SEGMENTED_DATA, index=False)
    print(f"\nFinal dataset with cluster labels saved to '{OUTPUT_SEGMENTED_DATA}'")
    
    print_section_header("PROJECT COMPLETE!")


def print_business_interpretation(
    df: pd.DataFrame,
    categorical_features: list,
    numerical_features: list
) -> None:
    """
    Print business interpretation of each cluster.
    
    Args:
        df: DataFrame with cluster labels.
        categorical_features: List of categorical feature names.
        numerical_features: List of numerical feature names.
    """
    for cluster_id in sorted(df[DEFAULT_CLUSTER_COL].unique()):
        cluster_data = df[df[DEFAULT_CLUSTER_COL] == cluster_id]
        cluster_size = len(cluster_data)
        cluster_pct = cluster_size / len(df) * 100
        
        print(f"\n{'='*60}")
        print(f"CLUSTER {cluster_id} - {cluster_size} customers ({cluster_pct:.1f}%)")
        print(f"{'='*60}")
        
        _print_numerical_characteristics(cluster_data, numerical_features)
        _print_categorical_characteristics(cluster_data, categorical_features, cluster_size)
        
        print("\nBusiness Interpretation:")
        interpret_cluster(cluster_data, cluster_id)


def _print_numerical_characteristics(
    cluster_data: pd.DataFrame,
    numerical_features: list
) -> None:
    """Print numerical characteristics for a cluster."""
    print("\nNumerical Characteristics:")
    for col in numerical_features:
        if col in cluster_data.columns:
            mean_val = cluster_data[col].mean()
            median_val = cluster_data[col].median()
            print(f"  {col}: Mean={mean_val:.2f}, Median={median_val:.2f}")


def _print_categorical_characteristics(
    cluster_data: pd.DataFrame,
    categorical_features: list,
    cluster_size: int
) -> None:
    """Print categorical characteristics for a cluster."""
    print("\nCategorical Characteristics:")
    for col in categorical_features:
        if col in cluster_data.columns:
            mode_value = cluster_data[col].mode()
            if len(mode_value) > 0:
                mode_pct = (
                    (cluster_data[col] == mode_value.iloc[0]).sum() / cluster_size * 100
                )
                print(f"  {col}: {mode_value.iloc[0]} ({mode_pct:.1f}%)")


def interpret_cluster(cluster_data: pd.DataFrame, cluster_id: int) -> None:
    """
    Provide business interpretation for a cluster.
    
    Args:
        cluster_data: DataFrame containing data for one cluster.
        cluster_id: Cluster identifier.
    """
    characteristics = _extract_cluster_characteristics(cluster_data)
    
    if characteristics:
        interpretation = (
            f"Cluster {cluster_id} represents customers who are: "
            + ", ".join(characteristics)
        )
        print(f"  {interpretation}")


def _extract_cluster_characteristics(cluster_data: pd.DataFrame) -> list:
    """Extract key characteristics from cluster data."""
    characteristics = []
    
    # Age characteristics
    if 'age' in cluster_data.columns:
        age_mean = cluster_data['age'].mean()
        if age_mean < 35:
            characteristics.append("Young customers")
        elif age_mean < 50:
            characteristics.append("Middle-aged customers")
        else:
            characteristics.append("Mature customers")
    
    # Job characteristics
    if 'job' in cluster_data.columns:
        job_mode = cluster_data['job'].mode()
        if len(job_mode) > 0:
            characteristics.append(f"Primarily {job_mode.iloc[0].lower()} professionals")
    
    # Education characteristics
    if 'education' in cluster_data.columns:
        education_mode = cluster_data['education'].mode()
        if len(education_mode) > 0:
            characteristics.append(f"Mostly {education_mode.iloc[0].lower()} education")
    
    # Balance characteristics
    if 'balance' in cluster_data.columns:
        balance_mean = cluster_data['balance'].mean()
        if balance_mean > 0:
            characteristics.append("Positive average balance")
        else:
            characteristics.append("Low/negative balance")
    
    # Housing loan characteristics
    if 'housing' in cluster_data.columns:
        housing_mode = cluster_data['housing'].mode()
        if len(housing_mode) > 0:
            housing_val = housing_mode.iloc[0]
            if housing_val == 'yes':
                characteristics.append("Most have housing loans")
            elif housing_val == 'no':
                characteristics.append("Most without housing loans")
    
    # Personal loan characteristics
    if 'loan' in cluster_data.columns:
        loan_mode = cluster_data['loan'].mode()
        if len(loan_mode) > 0:
            loan_val = loan_mode.iloc[0]
            if loan_val == 'yes':
                characteristics.append("Most have personal loans")
            elif loan_val == 'no':
                characteristics.append("Most without personal loans")
    
    # Campaign characteristics
    if 'campaign' in cluster_data.columns:
        campaign_mean = cluster_data['campaign'].mean()
        if campaign_mean > 3:
            characteristics.append("High campaign contact frequency")
    
    # Contact recency characteristics
    if 'pdays' in cluster_data.columns:
        pdays_mean = cluster_data['pdays'].mean()
        if pdays_mean < 180:
            characteristics.append("Recently contacted")
    
    return characteristics


if __name__ == "__main__":
    main()
