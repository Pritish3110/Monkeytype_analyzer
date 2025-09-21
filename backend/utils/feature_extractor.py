"""
Advanced feature extraction utilities for typing performance data.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class AdvancedFeatureExtractor:
    """Advanced feature extractor for typing performance prediction."""
    
    def __init__(self):
        self.feature_cache = {}
        
    def extract_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract advanced temporal features."""
        
        df = df.copy()
        
        # Basic time features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['day_of_month'] = df['timestamp'].dt.day
        df['week_of_year'] = df['timestamp'].dt.isocalendar().week
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Advanced time features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Time periods with more granularity
        df['time_period'] = pd.cut(
            df['hour'], 
            bins=[0, 6, 9, 12, 15, 18, 21, 24],
            labels=['night', 'early_morning', 'morning', 'midday', 'afternoon', 'evening', 'late_evening'],
            include_lowest=True
        ).astype(str)
        
        return df
        
    def extract_performance_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract performance-based features."""
        
        df = df.copy()
        
        # Basic performance features
        df['error_rate'] = df['errors'] / (df.get('duration', 60) / 60)
        df['chars_per_second'] = (df['wpm'] * 5) / 60
        
        # Performance consistency features
        windows = [3, 5, 7, 10, 14, 21]
        
        for window in windows:
            # Rolling statistics
            df[f'wpm_rolling_mean_{window}'] = df['wpm'].rolling(window=window, min_periods=1).mean()
            df[f'wpm_rolling_std_{window}'] = df['wpm'].rolling(window=window, min_periods=1).std().fillna(0)
            df[f'wpm_rolling_min_{window}'] = df['wpm'].rolling(window=window, min_periods=1).min()
            df[f'wpm_rolling_max_{window}'] = df['wpm'].rolling(window=window, min_periods=1).max()
            
            df[f'accuracy_rolling_mean_{window}'] = df['accuracy'].rolling(window=window, min_periods=1).mean()
            df[f'accuracy_rolling_std_{window}'] = df['accuracy'].rolling(window=window, min_periods=1).std().fillna(0)
            
            df[f'error_rate_rolling_mean_{window}'] = df['error_rate'].rolling(window=window, min_periods=1).mean()
            df[f'error_rate_rolling_std_{window}'] = df['error_rate'].rolling(window=window, min_periods=1).std().fillna(0)
        
        # Performance ratios
        df['wpm_to_max_ratio'] = df['wpm'] / df['wpm'].expanding().max()
        df['accuracy_to_max_ratio'] = df['accuracy'] / df['accuracy'].expanding().max()
        
        return df
        
    def extract_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract trend and momentum features."""
        
        df = df.copy()
        
        # Simple trends
        df['wpm_improvement'] = df['wpm'].diff().fillna(0)
        df['accuracy_improvement'] = df['accuracy'].diff().fillna(0)
        df['error_rate_improvement'] = df['error_rate'].diff().fillna(0)
        
        # Momentum features (rate of change)
        periods = [3, 7, 14]
        
        for period in periods:
            df[f'wpm_momentum_{period}'] = df['wpm'].diff(period) / period
            df[f'accuracy_momentum_{period}'] = df['accuracy'].diff(period) / period
            df[f'error_rate_momentum_{period}'] = df['error_rate'].diff(period) / period
            
            # Trend strength (percentage change)
            df[f'wpm_pct_change_{period}'] = df['wpm'].pct_change(period).fillna(0)
            df[f'accuracy_pct_change_{period}'] = df['accuracy'].pct_change(period).fillna(0)
            df[f'error_rate_pct_change_{period}'] = df['error_rate'].pct_change(period).fillna(0)
        
        return df
        
    def extract_session_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract session-based features."""
        
        df = df.copy()
        
        # Time between sessions
        df['time_since_last'] = df['timestamp'].diff().dt.total_seconds() / 3600  # Hours
        df['time_since_last'] = df['time_since_last'].fillna(24)  # Default to 24 hours for first session
        
        # Session patterns
        df['session_count'] = range(1, len(df) + 1)
        df['sessions_today'] = df.groupby(df['timestamp'].dt.date).cumcount() + 1
        df['session_of_day_rank'] = df['sessions_today'] / df.groupby(df['timestamp'].dt.date)['sessions_today'].transform('max')
        
        # Weekly patterns
        df['sessions_this_week'] = df.groupby([df['timestamp'].dt.isocalendar().year, df['timestamp'].dt.isocalendar().week]).cumcount() + 1
        
        # Rest patterns
        df['days_since_start'] = (df['timestamp'] - df['timestamp'].iloc[0]).dt.days
        df['avg_sessions_per_day'] = df['session_count'] / (df['days_since_start'] + 1)
        
        # Long breaks indicator
        df['long_break'] = (df['time_since_last'] > 24).astype(int)
        df['very_long_break'] = (df['time_since_last'] > 72).astype(int)
        
        return df
        
    def extract_cumulative_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract cumulative performance features."""
        
        df = df.copy()
        
        # Cumulative averages
        df['cumulative_avg_wpm'] = df['wpm'].expanding().mean()
        df['cumulative_avg_accuracy'] = df['accuracy'].expanding().mean()
        df['cumulative_avg_error_rate'] = df['error_rate'].expanding().mean()
        
        # Cumulative best/worst
        df['personal_best_wpm'] = df['wpm'].expanding().max()
        df['personal_worst_wpm'] = df['wpm'].expanding().min()
        df['personal_best_accuracy'] = df['accuracy'].expanding().max()
        
        # Distance from personal bests
        df['wpm_distance_from_best'] = df['personal_best_wpm'] - df['wpm']
        df['accuracy_distance_from_best'] = df['personal_best_accuracy'] - df['accuracy']
        
        # Performance streaks
        df['wpm_above_avg_streak'] = (df['wpm'] > df['cumulative_avg_wpm']).astype(int).groupby((df['wpm'] <= df['cumulative_avg_wpm']).cumsum()).cumsum()
        df['accuracy_above_avg_streak'] = (df['accuracy'] > df['cumulative_avg_accuracy']).astype(int).groupby((df['accuracy'] <= df['cumulative_avg_accuracy']).cumsum()).cumsum()
        
        # Improvement indicators
        df['is_improving_wpm'] = (df['wpm'] > df['cumulative_avg_wpm']).astype(int)
        df['is_improving_accuracy'] = (df['accuracy'] > df['cumulative_avg_accuracy']).astype(int)
        
        return df
        
    def extract_advanced_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract advanced statistical features."""
        
        df = df.copy()
        
        # Z-scores for outlier detection
        df['wpm_zscore'] = (df['wpm'] - df['wpm'].expanding().mean()) / (df['wpm'].expanding().std() + 1e-8)
        df['accuracy_zscore'] = (df['accuracy'] - df['accuracy'].expanding().mean()) / (df['accuracy'].expanding().std() + 1e-8)
        
        # Percentile ranks
        df['wpm_percentile'] = df['wpm'].expanding().rank(pct=True)
        df['accuracy_percentile'] = df['accuracy'].expanding().rank(pct=True)
        
        # Performance volatility
        windows = [7, 14, 30]
        for window in windows:
            df[f'wpm_volatility_{window}'] = df['wpm'].rolling(window=window, min_periods=1).std() / (df['wpm'].rolling(window=window, min_periods=1).mean() + 1e-8)
            df[f'accuracy_volatility_{window}'] = df['accuracy'].rolling(window=window, min_periods=1).std() / (df['accuracy'].rolling(window=window, min_periods=1).mean() + 1e-8)
        
        return df
        
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create feature interactions."""
        
        df = df.copy()
        
        # Time-performance interactions
        df['hour_wpm_interaction'] = df['hour'] * df['wpm']
        df['weekend_wpm_interaction'] = df['is_weekend'] * df['wpm']
        df['hour_accuracy_interaction'] = df['hour'] * df['accuracy']
        
        # Performance interactions
        df['wpm_accuracy_interaction'] = df['wpm'] * df['accuracy'] / 100
        df['wpm_error_rate_interaction'] = df['wpm'] * df['error_rate']
        
        # Time-based performance ratios
        df['morning_performance_ratio'] = np.where(df['hour'] < 12, df['wpm'] / (df['cumulative_avg_wpm'] + 1e-8), 1.0)
        df['evening_performance_ratio'] = np.where(df['hour'] >= 18, df['wpm'] / (df['cumulative_avg_wpm'] + 1e-8), 1.0)
        
        return df
        
    def extract_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract all features using all methods."""
        
        logger.info("Extracting advanced features...")
        
        # Apply all feature extraction methods
        df = self.extract_temporal_features(df)
        df = self.extract_performance_features(df)
        df = self.extract_trend_features(df)
        df = self.extract_session_features(df)
        df = self.extract_cumulative_features(df)
        df = self.extract_advanced_statistical_features(df)
        df = self.extract_interaction_features(df)
        
        # Handle any remaining NaN values
        df = df.fillna(0)
        
        # Remove infinite values
        df = df.replace([np.inf, -np.inf], 0)
        
        logger.info(f"Advanced feature extraction complete. Created {len(df.columns)} features.")
        
        return df
        
    def select_top_features(self, df: pd.DataFrame, target: str = 'wpm', n_features: int = 50) -> List[str]:
        """Select top features based on correlation with target."""
        
        # Calculate correlations with target
        correlations = df.corrwith(df[target]).abs().sort_values(ascending=False)
        
        # Remove target variable and select top features
        feature_correlations = correlations.drop(target, errors='ignore')
        top_features = feature_correlations.head(n_features).index.tolist()
        
        logger.info(f"Selected top {len(top_features)} features based on correlation with {target}")
        
        return top_features

def create_enhanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience function to create enhanced feature set."""
    
    extractor = AdvancedFeatureExtractor()
    return extractor.extract_all_features(df)