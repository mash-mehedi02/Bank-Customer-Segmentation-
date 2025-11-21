"""
Configuration constants for Customer Segmentation project.

This module centralizes all configuration values to reduce hard-coding
and improve maintainability.
"""

from typing import List, Tuple

# Dataset Configuration
# Alternative URLs if primary fails:
# https://archive.ics.uci.edu/static/public/222/bank+marketing.zip
# https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
DEFAULT_DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional-full.csv"
DEFAULT_DATASET_PATH = "data/bank.csv"
DEFAULT_SEPARATOR = ';'

# Column Configuration
DEFAULT_TARGET_COL = 'y'
DEFAULT_CLUSTER_COL = 'cluster'

# Columns to drop during cleaning
DEFAULT_COLUMNS_TO_DROP = ['duration', 'contact', 'day', 'month', 'default']

# Clustering Configuration
DEFAULT_K_RANGE = range(2, 11)
DEFAULT_N_CLUSTERS = 4
DEFAULT_RANDOM_STATE = 42
DEFAULT_N_INIT = 10
DEFAULT_MAX_ITER = 300
MIN_CLUSTERS = 2

# PCA Configuration
DEFAULT_N_COMPONENTS = 2

# Visualization Configuration
DEFAULT_FIGSIZE_CLUSTER = (12, 8)
DEFAULT_FIGSIZE_ELBOW = (14, 5)
DEFAULT_FIGSIZE_PER_PLOT = (5, 4)
DEFAULT_DPI = 300
DEFAULT_ALPHA = 0.6
DEFAULT_POINT_SIZE = 50
DEFAULT_MAX_COLS = 3

# Plot Styling
DEFAULT_SEABORN_STYLE = 'whitegrid'
DEFAULT_PALETTE = 'tab10'
DEFAULT_GRID_ALPHA = 0.3
DEFAULT_EDGE_LINEWIDTH = 0.5

# Output Paths
OUTPUT_CLUSTER_SUMMARY = 'cluster_summary.csv'
OUTPUT_SEGMENTED_DATA = 'data/bank_segmented.csv'
OUTPUT_ELBOW_PLOT = 'elbow_silhouette.png'
OUTPUT_CLUSTER_PLOT = 'cluster_visualization.png'
OUTPUT_CAT_DIST_PLOT = 'categorical_distribution.png'

# Preprocessing Configuration
DEFAULT_DROP_FIRST = True
DEFAULT_HANDLE_UNKNOWN = 'ignore'
DEFAULT_SPARSE_OUTPUT = False

# Age Categories (for interpretation)
AGE_YOUNG_THRESHOLD = 35
AGE_MATURE_THRESHOLD = 50

# Balance Categories (for interpretation)
BALANCE_HIGH_THRESHOLD = 1000
BALANCE_PREMIUM_THRESHOLD = 2000

# Campaign Categories (for interpretation)
CAMPAIGN_HIGH_THRESHOLD = 3
CAMPAIGN_LOW_THRESHOLD = 1.5

# Days Since Contact Categories
PDAYS_RECENT_THRESHOLD = 180
PDAYS_LONG_THRESHOLD = 400

# Percentage Thresholds
PERCENTAGE_LARGE_SEGMENT = 30.0
PERCENTAGE_MEDIUM_SEGMENT = 15.0
PERCENTAGE_SMALL_SEGMENT = 5.0
PERCENTAGE_HOMOGENEOUS = 60.0
PERCENTAGE_DIVERSE = 40.0
PERCENTAGE_SIGNIFICANT_DIFF = 15.0
PERCENTAGE_NOTABLE_DIFF = 10.0

# Housing/Loan Distribution Thresholds
HOUSING_HIGH_THRESHOLD = 60.0
HOUSING_LOW_THRESHOLD = 30.0
LOAN_LOW_THRESHOLD = 40.0

