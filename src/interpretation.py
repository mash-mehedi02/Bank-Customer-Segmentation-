"""
Cluster interpretation module for Customer Segmentation project.

This module provides data-driven analysis and marketing strategy recommendations
based on cluster characteristics.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple

from .config import (
    DEFAULT_TARGET_COL,
    DEFAULT_CLUSTER_COL,
    AGE_YOUNG_THRESHOLD,
    AGE_MATURE_THRESHOLD,
    BALANCE_HIGH_THRESHOLD,
    BALANCE_PREMIUM_THRESHOLD,
    CAMPAIGN_HIGH_THRESHOLD,
    CAMPAIGN_LOW_THRESHOLD,
    PDAYS_RECENT_THRESHOLD,
    PDAYS_LONG_THRESHOLD,
    PERCENTAGE_LARGE_SEGMENT,
    PERCENTAGE_MEDIUM_SEGMENT,
    PERCENTAGE_SMALL_SEGMENT,
    PERCENTAGE_HOMOGENEOUS,
    PERCENTAGE_DIVERSE,
    PERCENTAGE_SIGNIFICANT_DIFF,
    PERCENTAGE_NOTABLE_DIFF,
    HOUSING_HIGH_THRESHOLD,
    HOUSING_LOW_THRESHOLD,
    LOAN_LOW_THRESHOLD
)


def analyze_cluster_statistics(
    df: pd.DataFrame,
    cluster_col: str = DEFAULT_CLUSTER_COL,
    numerical_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None
) -> Dict[int, Dict]:
    """
    Analyze cluster-wise statistics for numerical and categorical features.
    
    Args:
        df: DataFrame with cluster labels.
        cluster_col: Name of the cluster column.
        numerical_cols: List of numerical column names. If None, auto-detects.
        categorical_cols: List of categorical column names. If None, auto-detects.
    
    Returns:
        Dictionary mapping cluster IDs to their statistics.
    """
    if cluster_col not in df.columns:
        raise ValueError(f"Cluster column '{cluster_col}' not found in DataFrame")
    
    # Auto-detect feature types if not provided
    if numerical_cols is None:
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numerical_cols = [col for col in numerical_cols if col != cluster_col]
    
    if categorical_cols is None:
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        categorical_cols = [col for col in categorical_cols if col != cluster_col]
    
    cluster_stats = {}
    
    for cluster_id in sorted(df[cluster_col].unique()):
        cluster_data = df[df[cluster_col] == cluster_id]
        cluster_size = len(cluster_data)
        cluster_pct = cluster_size / len(df) * 100
        
        stats = {
            'cluster_id': cluster_id,
            'size': cluster_size,
            'percentage': cluster_pct,
            'numerical_stats': {},
            'categorical_distributions': {}
        }
        
        # Numerical statistics
        for col in numerical_cols:
            if col in cluster_data.columns:
                stats['numerical_stats'][col] = {
                    'mean': float(cluster_data[col].mean()),
                    'median': float(cluster_data[col].median()),
                    'std': float(cluster_data[col].std()),
                    'min': float(cluster_data[col].min()),
                    'max': float(cluster_data[col].max()),
                    'q25': float(cluster_data[col].quantile(0.25)),
                    'q75': float(cluster_data[col].quantile(0.75))
                }
        
        # Categorical distributions
        for col in categorical_cols:
            if col in cluster_data.columns:
                value_counts = cluster_data[col].value_counts(normalize=True) * 100
                stats['categorical_distributions'][col] = {
                    'top_value': value_counts.index[0] if len(value_counts) > 0 else None,
                    'top_percentage': float(value_counts.iloc[0]) if len(value_counts) > 0 else 0.0,
                    'distribution': value_counts.to_dict()
                }
        
        cluster_stats[cluster_id] = stats
    
    return cluster_stats


def interpret_cluster(
    cluster_stats: Dict,
    cluster_id: int,
    overall_stats: Optional[Dict] = None
) -> Dict[str, any]:
    """
    Generate data-driven insights for a specific cluster.
    
    Args:
        cluster_stats: Statistics dictionary for the cluster.
        cluster_id: Cluster identifier.
        overall_stats: Overall dataset statistics for comparison.
    
    Returns:
        Dictionary containing cluster insights.
    """
    if cluster_id not in cluster_stats:
        raise ValueError(f"Cluster {cluster_id} not found in cluster_stats")
    
    stats = cluster_stats[cluster_id]
    insights = {
        'cluster_id': cluster_id,
        'size_info': {
            'count': stats['size'],
            'percentage': stats['percentage'],
            'size_category': _categorize_size(stats['percentage'])
        },
        'key_characteristics': [],
        'comparative_insights': [],
        'risk_factors': [],
        'opportunities': []
    }
    
    # Analyze numerical features
    for col, col_stats in stats['numerical_stats'].items():
        characteristic = _analyze_numerical_feature(col, col_stats, overall_stats)
        if characteristic:
            insights['key_characteristics'].append(characteristic)
    
    # Analyze categorical features
    for col, dist in stats['categorical_distributions'].items():
        characteristic = _analyze_categorical_feature(col, dist)
        if characteristic:
            insights['key_characteristics'].append(characteristic)
    
    # Generate comparative insights
    if overall_stats:
        insights['comparative_insights'] = _generate_comparative_insights(
            stats, overall_stats
        )
    
    return insights


def generate_marketing_strategies(
    cluster_stats: Dict,
    cluster_id: int,
    overall_stats: Optional[Dict] = None
) -> List[Dict[str, str]]:
    """
    Generate realistic marketing strategies based on cluster characteristics.
    
    Args:
        cluster_stats: Statistics dictionary for all clusters.
        cluster_id: Cluster identifier.
        overall_stats: Overall dataset statistics for comparison.
    
    Returns:
        List of marketing strategy recommendations.
    """
    if cluster_id not in cluster_stats:
        raise ValueError(f"Cluster {cluster_id} not found in cluster_stats")
    
    stats = cluster_stats[cluster_id]
    strategies = []
    
    # Extract key characteristics (with safe defaults)
    age_mean = stats['numerical_stats'].get('age', {}).get('mean', None) if 'age' in stats['numerical_stats'] else None
    balance_mean = stats['numerical_stats'].get('balance', {}).get('mean', None) if 'balance' in stats['numerical_stats'] else None
    campaign_mean = stats['numerical_stats'].get('campaign', {}).get('mean', None) if 'campaign' in stats['numerical_stats'] else None
    pdays_mean = stats['numerical_stats'].get('pdays', {}).get('mean', None) if 'pdays' in stats['numerical_stats'] else None
    
    job_dist = stats['categorical_distributions'].get('job', {}) if 'job' in stats['categorical_distributions'] else {}
    education_dist = stats['categorical_distributions'].get('education', {}) if 'education' in stats['categorical_distributions'] else {}
    marital_dist = stats['categorical_distributions'].get('marital', {}) if 'marital' in stats['categorical_distributions'] else {}
    housing_dist = stats['categorical_distributions'].get('housing', {}) if 'housing' in stats['categorical_distributions'] else {}
    loan_dist = stats['categorical_distributions'].get('loan', {}) if 'loan' in stats['categorical_distributions'] else {}
    
    # Strategy 1: Target Segment Identification
    segment_name = _identify_segment_name(stats)
    strategies.append({
        'type': 'Target Segment',
        'title': f'Target Segment: {segment_name}',
        'description': f'Focus marketing efforts on {segment_name.lower()} customers. '
                     f'This segment represents {stats["percentage"]:.1f}% of the customer base '
                     f'({stats["size"]:,} customers).',
        'priority': 'High'
    })
    
    # Strategy 2: Product Recommendations
    product_strategy = _recommend_products(stats)
    if product_strategy:
        strategies.append({
            'type': 'Product Strategy',
            'title': 'Product Recommendations',
            'description': product_strategy,
            'priority': 'High'
        })
    
    # Strategy 3: Communication Channel
    channel_strategy = _recommend_channels(stats)
    if channel_strategy:
        strategies.append({
            'type': 'Channel Strategy',
            'title': 'Communication Channels',
            'description': channel_strategy,
            'priority': 'Medium'
        })
    
    # Strategy 4: Pricing Strategy
    pricing_strategy = _recommend_pricing(stats, overall_stats)
    if pricing_strategy:
        strategies.append({
            'type': 'Pricing Strategy',
            'title': 'Pricing Approach',
            'description': pricing_strategy,
            'priority': 'High'
        })
    
    # Strategy 5: Campaign Frequency
    campaign_strategy = _recommend_campaign_frequency(stats)
    if campaign_strategy:
        strategies.append({
            'type': 'Campaign Strategy',
            'title': 'Campaign Frequency',
            'description': campaign_strategy,
            'priority': 'Medium'
        })
    
    # Strategy 6: Retention Strategy
    retention_strategy = _recommend_retention(stats)
    if retention_strategy:
        strategies.append({
            'type': 'Retention Strategy',
            'title': 'Customer Retention',
            'description': retention_strategy,
            'priority': 'High'
        })
    
    return strategies


def print_cluster_interpretation(
    df: pd.DataFrame,
    cluster_col: str = DEFAULT_CLUSTER_COL,
    numerical_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
    include_strategies: bool = True
) -> None:
    """
    Print comprehensive cluster interpretation with insights and marketing strategies.
    
    Args:
        df: DataFrame with cluster labels.
        cluster_col: Name of the cluster column.
        numerical_cols: List of numerical column names.
        categorical_cols: List of categorical column names.
        include_strategies: Whether to include marketing strategies.
    """
    # Calculate overall statistics for comparison
    overall_stats = {}
    # Auto-detect numerical columns if not provided
    if numerical_cols is None:
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numerical_cols = [col for col in numerical_cols if col != cluster_col]
    
    for col in numerical_cols:
        if col in df.columns:
            overall_stats[col] = {
                'mean': float(df[col].mean()),
                'median': float(df[col].median())
            }
    
    # Analyze clusters
    cluster_stats = analyze_cluster_statistics(df, cluster_col, numerical_cols, categorical_cols)
    
    # Print interpretation for each cluster
    for cluster_id in sorted(cluster_stats.keys()):
        stats = cluster_stats[cluster_id]
        
        print("\n" + "=" * 80)
        print(f"CLUSTER {cluster_id} ANALYSIS")
        print("=" * 80)
        
        # Size information
        print(f"\n📊 Segment Size:")
        print(f"   • Customers: {stats['size']:,} ({stats['percentage']:.1f}% of total)")
        print(f"   • Size Category: {_categorize_size(stats['percentage'])}")
        
        # Numerical characteristics
        if stats['numerical_stats']:
            print(f"\n📈 Numerical Characteristics:")
            for col, col_stats in stats['numerical_stats'].items():
                mean_val = col_stats['mean']
                median_val = col_stats['median']
                overall_mean = overall_stats.get(col, {}).get('mean', None)
                
                if overall_mean is not None:
                    diff = mean_val - overall_mean
                    diff_pct = (diff / overall_mean * 100) if overall_mean != 0 else 0
                    direction = "above" if diff > 0 else "below"
                    print(f"   • {col.capitalize()}: Mean={mean_val:.2f}, Median={median_val:.2f} "
                          f"({abs(diff_pct):.1f}% {direction} average)")
                else:
                    print(f"   • {col.capitalize()}: Mean={mean_val:.2f}, Median={median_val:.2f}")
        
        # Categorical characteristics
        if stats['categorical_distributions']:
            print(f"\n📋 Categorical Characteristics:")
            for col, dist in stats['categorical_distributions'].items():
                top_value = dist['top_value']
                top_pct = dist['top_percentage']
                print(f"   • {col.capitalize()}: {top_value} ({top_pct:.1f}%)")
        
        # Generate and print insights
        insights = interpret_cluster(cluster_stats, cluster_id, overall_stats)
        
        if insights['key_characteristics']:
            print(f"\n🔍 Key Insights:")
            for i, insight in enumerate(insights['key_characteristics'], 1):
                print(f"   {i}. {insight}")
        
        # Print marketing strategies
        if include_strategies:
            strategies = generate_marketing_strategies(cluster_stats, cluster_id, overall_stats)
            
            if strategies:
                print(f"\n💼 Marketing Strategies:")
                for i, strategy in enumerate(strategies, 1):
                    priority_icon = "🔴" if strategy['priority'] == 'High' else "🟡"
                    print(f"\n   {priority_icon} Strategy {i}: {strategy['title']}")
                    print(f"      Type: {strategy['type']} | Priority: {strategy['priority']}")
                    print(f"      {strategy['description']}")
        
        print("\n" + "-" * 80)


# Helper functions

def _categorize_size(percentage: float) -> str:
    """Categorize cluster size based on percentage."""
    if percentage >= PERCENTAGE_LARGE_SEGMENT:
        return "Large Segment"
    elif percentage >= PERCENTAGE_MEDIUM_SEGMENT:
        return "Medium Segment"
    elif percentage >= PERCENTAGE_SMALL_SEGMENT:
        return "Small Segment"
    else:
        return "Niche Segment"


def _analyze_numerical_feature(
    col: str,
    col_stats: Dict,
    overall_stats: Optional[Dict] = None
) -> Optional[str]:
    """Analyze a numerical feature and return insight."""
    mean_val = col_stats['mean']
    median_val = col_stats['median']
    
    if overall_stats and col in overall_stats:
        overall_mean = overall_stats[col]['mean']
        diff_pct = ((mean_val - overall_mean) / overall_mean * 100) if overall_mean != 0 else 0
        
        if abs(diff_pct) > PERCENTAGE_NOTABLE_DIFF:
            direction = "higher" if diff_pct > 0 else "lower"
            return f"{col.capitalize()} is {abs(diff_pct):.1f}% {direction} than average ({mean_val:.2f} vs {overall_mean:.2f})"
    
    # Specific insights for common features
    if col == 'age':
        if mean_val < AGE_YOUNG_THRESHOLD:
            return f"Young customer segment (average age: {mean_val:.1f} years)"
        elif mean_val > AGE_MATURE_THRESHOLD:
            return f"Mature customer segment (average age: {mean_val:.1f} years)"
    
    elif col == 'balance':
        if mean_val < 0:
            return f"Negative average balance ({mean_val:.2f}), indicating potential financial stress"
        elif mean_val > BALANCE_HIGH_THRESHOLD:
            return f"High average balance ({mean_val:.2f}), indicating strong financial position"
    
    elif col == 'campaign':
        if mean_val > CAMPAIGN_HIGH_THRESHOLD:
            return f"High campaign contact frequency ({mean_val:.1f} contacts), may indicate lower responsiveness"
        elif mean_val < CAMPAIGN_LOW_THRESHOLD:
            return f"Low campaign contact frequency ({mean_val:.1f} contacts), potential for increased engagement"
    
    elif col == 'pdays':
        if mean_val < PDAYS_RECENT_THRESHOLD:
            return f"Recently contacted segment (average {mean_val:.0f} days since last contact)"
        elif mean_val > PDAYS_LONG_THRESHOLD:
            return f"Long time since last contact (average {mean_val:.0f} days), re-engagement opportunity"
    
    return None


def _analyze_categorical_feature(col: str, dist: Dict) -> Optional[str]:
    """Analyze a categorical feature and return insight."""
    top_value = dist['top_value']
    top_pct = dist['top_percentage']
    
    if top_pct > PERCENTAGE_HOMOGENEOUS:
        return f"Highly homogeneous in {col} ({top_value}: {top_pct:.1f}%)"
    elif top_pct < PERCENTAGE_DIVERSE:
        return f"Diverse {col} distribution (top category: {top_value} at {top_pct:.1f}%)"
    
    return None


def _generate_comparative_insights(stats: Dict, overall_stats: Dict) -> List[str]:
    """Generate comparative insights against overall statistics."""
    insights = []
    
    for col, col_stats in stats['numerical_stats'].items():
        if col in overall_stats:
            mean_val = col_stats['mean']
            overall_mean = overall_stats[col]['mean']
            diff_pct = ((mean_val - overall_mean) / overall_mean * 100) if overall_mean != 0 else 0
            
            if abs(diff_pct) > PERCENTAGE_SIGNIFICANT_DIFF:
                direction = "significantly higher" if diff_pct > 0 else "significantly lower"
                insights.append(f"{col.capitalize()} is {direction} than overall average")
    
    return insights


def _identify_segment_name(stats: Dict) -> str:
    """Identify a descriptive name for the segment."""
    age_mean = stats['numerical_stats'].get('age', {}).get('mean', 45)
    balance_mean = stats['numerical_stats'].get('balance', {}).get('mean', 0)
    
    job_dist = stats['categorical_distributions'].get('job', {})
    job_top = job_dist.get('top_value', 'unknown') if job_dist else 'unknown'
    
    if age_mean < AGE_YOUNG_THRESHOLD:
        age_desc = "Young"
    elif age_mean > AGE_MATURE_THRESHOLD:
        age_desc = "Mature"
    else:
        age_desc = "Middle-aged"
    
    if balance_mean > BALANCE_HIGH_THRESHOLD:
        financial_desc = "High-Value"
    elif balance_mean < 0:
        financial_desc = "Budget-Conscious"
    else:
        financial_desc = "Standard"
    
    return f"{age_desc} {financial_desc} {job_top.capitalize()} Segment"


def _recommend_products(stats: Dict) -> Optional[str]:
    """Recommend products based on cluster characteristics."""
    balance_mean = stats['numerical_stats'].get('balance', {}).get('mean', 0)
    housing_dist = stats['categorical_distributions'].get('housing', {})
    loan_dist = stats['categorical_distributions'].get('loan', {})
    
    housing_yes = housing_dist.get('distribution', {}).get('yes', 0) if housing_dist else 0
    loan_yes = loan_dist.get('distribution', {}).get('yes', 0) if loan_dist else 0
    
    recommendations = []
    
    if balance_mean > BALANCE_HIGH_THRESHOLD and housing_yes < 50:
        recommendations.append("Premium savings accounts and investment products")
    
    if housing_yes > HOUSING_HIGH_THRESHOLD:
        recommendations.append("Housing loan refinancing options")
    elif housing_yes < HOUSING_LOW_THRESHOLD:
        recommendations.append("First-time homebuyer mortgage products")
    
    if loan_yes < LOAN_LOW_THRESHOLD:
        recommendations.append("Personal loan products for debt consolidation")
    
    if balance_mean < 0:
        recommendations.append("Overdraft protection and financial counseling services")
    
    if recommendations:
        return "Recommended products: " + ", ".join(recommendations) + "."
    return None


def _recommend_channels(stats: Dict) -> Optional[str]:
    """Recommend communication channels."""
    age_mean = stats['numerical_stats'].get('age', {}).get('mean', 45)
    job_dist = stats['categorical_distributions'].get('job', {})
    job_top = job_dist.get('top_value', 'unknown') if job_dist else 'unknown'
    
    channels = []
    
    if age_mean < AGE_YOUNG_THRESHOLD + 5:  # Slightly above young threshold
        channels.append("Digital channels (email, SMS, mobile app)")
        channels.append("Social media marketing")
    else:
        channels.append("Traditional channels (phone, branch visits)")
        channels.append("Email campaigns")
    
    if job_top in ['management', 'admin', 'technician']:
        channels.append("Professional networking platforms")
    
    if channels:
        return "Preferred channels: " + ", ".join(channels) + "."
    return None


def _recommend_pricing(stats: Dict, overall_stats: Optional[Dict] = None) -> Optional[str]:
    """Recommend pricing strategy."""
    balance_mean = stats['numerical_stats'].get('balance', {}).get('mean', 0)
    
    if balance_mean > BALANCE_PREMIUM_THRESHOLD:
        return "Premium pricing acceptable. Focus on value-added services and exclusive benefits."
    elif balance_mean < 0:
        return "Competitive pricing essential. Emphasize low fees and flexible terms."
    else:
        return "Standard market pricing with promotional offers for new products."


def _recommend_campaign_frequency(stats: Dict) -> Optional[str]:
    """Recommend campaign frequency."""
    campaign_mean = stats['numerical_stats'].get('campaign', {}).get('mean', 2)
    pdays_mean = stats['numerical_stats'].get('pdays', {}).get('mean', 300)
    
    if campaign_mean > CAMPAIGN_HIGH_THRESHOLD:
        return "Reduce contact frequency to avoid customer fatigue. Focus on quality over quantity."
    elif campaign_mean < CAMPAIGN_LOW_THRESHOLD and pdays_mean > PDAYS_RECENT_THRESHOLD + 20:
        return "Increase contact frequency. Segment shows low engagement - re-engagement campaign recommended."
    else:
        return "Maintain current contact frequency. Monitor response rates and adjust as needed."


def _recommend_retention(stats: Dict) -> Optional[str]:
    """Recommend retention strategies."""
    balance_mean = stats['numerical_stats'].get('balance', {}).get('mean', 0)
    pdays_mean = stats['numerical_stats'].get('pdays', {}).get('mean', 300)
    
    strategies = []
    
    if balance_mean > BALANCE_HIGH_THRESHOLD:
        strategies.append("VIP customer program with exclusive benefits")
        strategies.append("Dedicated relationship manager")
    
    if pdays_mean > PDAYS_LONG_THRESHOLD:
        strategies.append("Win-back campaign with personalized offers")
        strategies.append("Re-engagement through multiple channels")
    
    if balance_mean < 0:
        strategies.append("Financial wellness programs")
        strategies.append("Flexible payment options")
    
    if strategies:
        return "Retention focus: " + ", ".join(strategies) + "."
    return None

