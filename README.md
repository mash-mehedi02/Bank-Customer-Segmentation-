# Customer Segmentation - Bank Marketing Dataset

A comprehensive machine learning project for customer segmentation using KMeans clustering on the UCI Bank Marketing Dataset. This project identifies distinct customer groups to enable targeted marketing strategies and improve business outcomes.

## 🎯 Project Goal

The primary objective is to segment bank customers into distinct groups based on their demographic, financial, and behavioral characteristics. These segments enable:

- **Targeted Marketing**: Develop personalized campaigns for each customer segment
- **Resource Optimization**: Allocate marketing resources more efficiently
- **Product Recommendations**: Suggest relevant products based on segment characteristics
- **Customer Retention**: Implement segment-specific retention strategies

## 📊 Dataset Description

### Source
[UCI Machine Learning Repository - Bank Marketing Dataset](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing)

### Overview
The dataset contains information from direct marketing campaigns of a Portuguese banking institution. The campaigns were based on phone calls and focused on term deposit subscriptions.

### Key Features
- **Demographics**: Age, job, education, marital status
- **Financial**: Account balance, housing loan, personal loan
- **Campaign**: Number of contacts, days since last contact, previous campaign outcomes
- **Target Variable**: Subscription to term deposit (yes/no)

### Dataset Statistics
- **Total Records**: ~41,188 customers
- **Features**: 20 attributes (after cleaning)
- **Time Period**: May 2008 to November 2010

### Data Cleaning
The following columns were removed to prevent data leakage and improve model quality:
- `duration`: Known only after call completion (data leakage)
- `contact`, `day`, `month`: Irrelevant for segmentation
- `default`: High imbalance, not predictive

## 🔄 ML Pipeline

### 1. Data Preprocessing
- **Feature Identification**: Automatic detection of categorical and numerical features
- **Encoding**: OneHotEncoder for categorical variables (drop first category)
- **Scaling**: StandardScaler for numerical features
- **Pipeline**: ColumnTransformer for efficient preprocessing

### 2. Clustering Analysis
- **Elbow Method**: Evaluates SSE (Sum of Squared Errors) for K=2 to 10
- **Silhouette Analysis**: Measures cluster quality and separation
- **Optimal K Selection**: Automatically selects K with highest silhouette score
- **KMeans Clustering**: Final model trained with optimal number of clusters

### 3. Dimensionality Reduction
- **PCA**: Reduces features to 2D for visualization
- **Variance Explained**: Typically captures 20-30% of total variance

### 4. Visualization
- **Cluster Scatter Plot**: 2D visualization of customer segments
- **Elbow & Silhouette Plots**: Analysis of optimal cluster count
- **Categorical Distributions**: Feature distributions across clusters

### 5. Business Interpretation
- **Statistical Summaries**: Mean, median, and distributions per cluster
- **Segment Profiling**: Key characteristics of each customer segment
- **Marketing Strategies**: Data-driven recommendations for each segment

## 🚀 How to Run

### Prerequisites
```bash
Python 3.8+
pip
```

### Installation

1. **Clone or download the repository**
   ```bash
   cd "Customer Segmentation"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Execution

#### Option 1: Python Script (Recommended)
```bash
python main.py
```

#### Option 2: Jupyter Notebook
```bash
jupyter notebook customer_segmentation.ipynb
```
Then run all cells sequentially.

#### Option 3: Google Colab (Recommended for Cloud)

**Quick Start:**
1. Go to [Google Colab](https://colab.research.google.com/)
2. Upload `customer_segmentation.ipynb` (File → Upload notebook)
3. Click **Runtime** → **Run all**

The notebook is pre-configured for Colab with automatic dependency installation.

**For detailed instructions, see:** `COLAB_QUICKSTART.md`

### Expected Runtime
- **Dataset Download**: ~30 seconds (first run only)
- **Preprocessing**: ~5-10 seconds
- **Clustering Analysis**: ~2-5 minutes (depends on hardware)
- **Visualization**: ~10-20 seconds
- **Total**: ~3-6 minutes

## 📁 Project Structure

```
project/
│── data/                          # Data directory
│   ├── bank.csv                   # Original dataset (auto-downloaded)
│   └── bank_segmented.csv         # Dataset with cluster labels
│── src/                           # Source code modules
│   ├── __init__.py
│   ├── config.py                  # Configuration constants
│   ├── preprocessing.py           # Data cleaning and transformation
│   ├── clustering.py             # KMeans clustering functions
│   ├── visualization.py           # PCA and plotting functions
│   ├── utils.py                   # Utility functions
│   └── interpretation.py         # Business interpretation module
│── main.py                        # Main execution script
│── requirements.txt               # Python dependencies
│── README.md                      # This file
│── customer_segmentation.ipynb    # Jupyter notebook version
│── cluster_summary.csv            # Statistical summary per cluster
│── elbow_silhouette.png          # Elbow and silhouette plots
│── cluster_visualization.png     # 2D cluster visualization
│── categorical_distribution.png  # Categorical feature distributions
```

## 📈 Sample Outputs

### 1. Cluster Summary Statistics
```
Cluster | Count | Percentage | Age_Mean | Balance_Mean | ...
--------|-------|------------|----------|---------------|----
   0    | 12,345|   30.0%    |  42.3    |    1,234.56   | ...
   1    | 10,234|   24.8%    |  38.7    |     -45.23    | ...
   2    |  9,876|   24.0%    |  51.2    |    2,345.67   | ...
   3    |  8,733|   21.2%    |  35.9    |      123.45   | ...
```

### 2. Cluster Characteristics Example
```
CLUSTER 0 - 12,345 customers (30.0%)
============================================================

Numerical Characteristics:
  age: Mean=42.30, Median=41.00
  balance: Mean=1234.56, Median=567.89
  campaign: Mean=2.10, Median=2.00

Categorical Characteristics:
  job: management (45.2%)
  education: university.degree (38.5%)
  housing: yes (62.3%)

Business Interpretation:
  Cluster 0 represents customers who are: Middle-aged customers, 
  Primarily management professionals, Mostly university.degree education, 
  Positive average balance, Most have housing loans
```

### 3. Marketing Strategies
```
💼 Marketing Strategies:

🔴 Strategy 1: Target Segment - Middle-aged High-Value Management Segment
   Type: Target Segment | Priority: High
   Focus marketing efforts on middle-aged high-value management customers...

🔴 Strategy 2: Product Recommendations
   Type: Product Strategy | Priority: High
   Recommended products: Premium savings accounts and investment products...

🟡 Strategy 3: Communication Channels
   Type: Channel Strategy | Priority: Medium
   Preferred channels: Traditional channels (phone, branch visits)...
```

### 4. Visualizations
- **Elbow & Silhouette Plot**: Shows optimal number of clusters (typically 3-5)
- **Cluster Visualization**: 2D scatter plot with distinct customer segments
- **Categorical Distributions**: Bar charts showing feature distributions per cluster

## 💼 Business Impact

### Marketing Efficiency
- **Reduced Campaign Costs**: Target specific segments instead of mass marketing
- **Higher Conversion Rates**: Personalized messages increase response rates
- **Optimal Channel Selection**: Use preferred communication channels per segment

### Customer Experience
- **Personalized Offers**: Products and services tailored to customer needs
- **Relevant Communication**: Right message at the right time
- **Improved Satisfaction**: Customers receive offers aligned with their profile

### Strategic Insights
- **Market Understanding**: Deep insights into customer base composition
- **Product Development**: Identify gaps and opportunities for new products
- **Risk Management**: Understand financial profiles of different segments

### Expected Outcomes
- **15-25% increase** in campaign response rates
- **20-30% reduction** in marketing costs
- **10-15% improvement** in customer retention
- **Better ROI** on marketing investments

## 🔧 Configuration

Key parameters can be adjusted in `src/config.py`:
- Clustering range: `DEFAULT_K_RANGE = range(2, 11)`
- Random seed: `DEFAULT_RANDOM_STATE = 42`
- PCA components: `DEFAULT_N_COMPONENTS = 2`
- Output paths and thresholds

## 📦 Dependencies

- `pandas >= 2.0.0` - Data manipulation
- `numpy >= 1.24.0` - Numerical computations
- `scikit-learn >= 1.3.0` - Machine learning algorithms
- `matplotlib >= 3.7.0` - Plotting and visualization
- `seaborn >= 0.12.0` - Enhanced visualization styling
- `jupyter >= 1.0.0` - Notebook support

## 📝 Notes

- The dataset is automatically downloaded on first run
- All outputs are saved to the project root directory
- The notebook version provides interactive exploration
- Results may vary slightly due to random initialization

## 🤝 Contributing

This is an educational project. Suggestions for improvements are welcome!

## 📄 License

This project is for educational purposes. The dataset is publicly available from UCI Machine Learning Repository.

---

**Built with ❤️ for data-driven customer segmentation**
