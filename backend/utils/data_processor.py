"""
Data preprocessing utilities for Monkeytype typing data.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any, List
import logging
from datetime import datetime, timedelta
import os

logger = logging.getLogger(__name__)

class DataProcessor:
    """Handles preprocessing of Monkeytype typing data."""
    
    def __init__(self):
        self.processed_data = None
        self.raw_data = None
        self.features = None
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load typing data from CSV or Excel file.
        
        Args:
            file_path: Path to the data file
            
        Returns:
            DataFrame with loaded data
        """
        try:
            logger.info(f"Loading data from {file_path}")
            
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_path}")
                
            logger.info(f"Loaded {len(df)} records from {file_path}")
            self.raw_data = df.copy()
            return df
            
        except Exception as e:
            logger.error(f"Error loading data from {file_path}: {str(e)}")
            raise
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and validate the typing data.
        
        Args:
            df: Raw data DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Cleaning data...")
        
        # Create a copy to avoid modifying original
        df_clean = df.copy()
        
        # Standardize column names (case insensitive)
        df_clean.columns = [col.lower().strip() for col in df_clean.columns]
        
        # Map common column name variations
        column_mapping = {
            'words per minute': 'wpm',
            'wordsperminute': 'wpm',
            'words_per_minute': 'wpm',
            'test_duration': 'duration',
            'test duration': 'duration',
            'testduration': 'duration',
            'error_count': 'errors',
            'error count': 'errors',
            'errorcount': 'errors',
            'time': 'timestamp',
            'date': 'timestamp',
            'datetime': 'timestamp'
        }
        
        for old_name, new_name in column_mapping.items():
            if old_name in df_clean.columns:
                df_clean = df_clean.rename(columns={old_name: new_name})
        
        # Ensure required columns exist
        required_columns = ['timestamp', 'wpm', 'accuracy', 'errors']
        missing_columns = [col for col in required_columns if col not in df_clean.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Convert timestamp to datetime
        df_clean['timestamp'] = pd.to_datetime(df_clean['timestamp'])
        
        # Remove invalid records
        initial_count = len(df_clean)
        
        # Remove records with invalid WPM
        df_clean = df_clean[df_clean['wpm'] > 0]
        df_clean = df_clean[df_clean['wpm'] <= 300]  # Reasonable upper limit
        
        # Remove records with invalid accuracy
        df_clean = df_clean[df_clean['accuracy'] >= 0]
        df_clean = df_clean[df_clean['accuracy'] <= 100]
        
        # Remove records with negative errors
        df_clean = df_clean[df_clean['errors'] >= 0]
        
        # Remove duplicates based on timestamp
        df_clean = df_clean.drop_duplicates(subset=['timestamp'])
        
        # Sort by timestamp
        df_clean = df_clean.sort_values('timestamp').reset_index(drop=True)
        
        removed_count = initial_count - len(df_clean)
        if removed_count > 0:
            logger.warning(f"Removed {removed_count} invalid records during cleaning")
        
        logger.info(f"Data cleaning complete. {len(df_clean)} valid records remaining.")
        return df_clean
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract features for machine learning model.
        
        Args:
            df: Cleaned data DataFrame
            
        Returns:
            DataFrame with extracted features
        """
        logger.info("Extracting features...")
        
        df_features = df.copy()
        
        # Time-based features
        df_features['hour'] = df_features['timestamp'].dt.hour
        df_features['day_of_week'] = df_features['timestamp'].dt.dayofweek
        df_features['month'] = df_features['timestamp'].dt.month
        df_features['is_weekend'] = df_features['day_of_week'].isin([5, 6]).astype(int)
        
        # Session-based features
        df_features['error_rate'] = df_features['errors'] / (df_features.get('duration', 60) / 60)
        df_features['chars_per_second'] = (df_features['wpm'] * 5) / 60  # Assuming 5 chars per word
        
        # Rolling statistics (past performance indicators)
        window_sizes = [3, 7, 14]  # 3, 7, 14 session windows
        
        for window in window_sizes:
            df_features[f'wpm_rolling_mean_{window}'] = df_features['wpm'].rolling(window=window, min_periods=1).mean()
            df_features[f'wpm_rolling_std_{window}'] = df_features['wpm'].rolling(window=window, min_periods=1).std().fillna(0)
            df_features[f'accuracy_rolling_mean_{window}'] = df_features['accuracy'].rolling(window=window, min_periods=1).mean()
        
        # Time since last session
        df_features['time_since_last'] = df_features['timestamp'].diff().dt.total_seconds() / 3600  # Hours
        df_features['time_since_last'] = df_features['time_since_last'].fillna(24)  # Default to 24 hours for first session
        
        # Performance trend indicators
        df_features['wpm_improvement'] = df_features['wpm'].diff().fillna(0)
        df_features['accuracy_improvement'] = df_features['accuracy'].diff().fillna(0)
        
        # Cumulative statistics
        df_features['session_count'] = range(1, len(df_features) + 1)
        df_features['cumulative_avg_wpm'] = df_features['wpm'].expanding().mean()
        df_features['cumulative_avg_accuracy'] = df_features['accuracy'].expanding().mean()
        
        # Time of day categories
        df_features['time_period'] = pd.cut(
            df_features['hour'], 
            bins=[0, 6, 12, 18, 24], 
            labels=['night', 'morning', 'afternoon', 'evening'],
            include_lowest=True
        ).astype(str)
        
        # One-hot encode time period
        time_period_dummies = pd.get_dummies(df_features['time_period'], prefix='period')
        df_features = pd.concat([df_features, time_period_dummies], axis=1)
        
        logger.info(f"Feature extraction complete. Created {len(df_features.columns)} features.")
        self.processed_data = df_features
        return df_features
    
    def prepare_sequences(self, df: pd.DataFrame, sequence_length: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequential data for LSTM model.
        
        Args:
            df: DataFrame with features
            sequence_length: Number of past sessions to use for prediction
            
        Returns:
            Tuple of (X, y) arrays for training
        """
        logger.info(f"Preparing sequences with length {sequence_length}")
        
        # Select features for model training
        feature_columns = [
            'hour', 'day_of_week', 'month', 'is_weekend', 'error_rate',
            'wpm_rolling_mean_3', 'wpm_rolling_mean_7', 'wpm_rolling_mean_14',
            'accuracy_rolling_mean_3', 'accuracy_rolling_mean_7', 'accuracy_rolling_mean_14',
            'time_since_last', 'wpm_improvement', 'accuracy_improvement',
            'session_count', 'cumulative_avg_wpm', 'cumulative_avg_accuracy',
            'period_afternoon', 'period_evening', 'period_morning', 'period_night'
        ]
        
        # Ensure all feature columns exist
        available_features = [col for col in feature_columns if col in df.columns]
        if len(available_features) != len(feature_columns):
            missing_features = set(feature_columns) - set(available_features)
            logger.warning(f"Missing features: {missing_features}")
            feature_columns = available_features
        
        # Prepare feature matrix
        X_features = df[feature_columns].values
        y_values = df['wpm'].values
        
        # Create sequences
        X_sequences = []
        y_sequences = []
        
        for i in range(sequence_length, len(X_features)):
            X_sequences.append(X_features[i-sequence_length:i])
            y_sequences.append(y_values[i])
        
        X_sequences = np.array(X_sequences)
        y_sequences = np.array(y_sequences)
        
        logger.info(f"Created {len(X_sequences)} sequences with shape {X_sequences.shape}")
        
        self.features = feature_columns
        return X_sequences, y_sequences
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics of the data.
        
        Args:
            df: Data DataFrame
            
        Returns:
            Dictionary with summary statistics
        """
        if df.empty:
            return {}
        
        summary = {
            'total_sessions': len(df),
            'avg_wpm': float(df['wpm'].mean()),
            'max_wpm': float(df['wpm'].max()),
            'min_wpm': float(df['wpm'].min()),
            'avg_accuracy': float(df['accuracy'].mean()),
            'total_errors': int(df['errors'].sum()),
            'date_range': {
                'start': df['timestamp'].min().strftime('%Y-%m-%d'),
                'end': df['timestamp'].max().strftime('%Y-%m-%d')
            },
            'sessions_per_day': df.groupby(df['timestamp'].dt.date).size().to_dict()
        }
        
        # Convert date objects to strings for JSON serialization
        summary['sessions_per_day'] = {
            str(date): count for date, count in summary['sessions_per_day'].items()
        }
        
        return summary