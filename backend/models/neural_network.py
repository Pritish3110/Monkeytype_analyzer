"""
Custom TensorFlow neural network model for typing speed (WPM) prediction.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
import joblib
import os
import logging
from typing import Tuple, Dict, Any, List, Optional
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logger = logging.getLogger(__name__)

class WPMPredictor:
    """Custom neural network for predicting typing speed (WPM)."""
    
    def __init__(self, sequence_length: int = 10):
        self.sequence_length = sequence_length
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.feature_names = []
        self.is_trained = False
        self.training_history = None
        self.model_metrics = {}
        
    def build_model(self, input_shape: Tuple[int, int]) -> keras.Model:
        """
        Build the custom neural network architecture.
        
        Args:
            input_shape: Shape of input sequences (sequence_length, n_features)
            
        Returns:
            Compiled Keras model
        """
        logger.info(f"Building neural network with input shape: {input_shape}")
        
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=input_shape),
            
            # LSTM layers for temporal pattern recognition
            layers.LSTM(
                units=128,
                return_sequences=True,
                dropout=0.2,
                recurrent_dropout=0.2,
                name="lstm_1"
            ),
            layers.LSTM(
                units=64,
                return_sequences=True,
                dropout=0.2,
                recurrent_dropout=0.2,
                name="lstm_2"
            ),
            layers.LSTM(
                units=32,
                dropout=0.2,
                recurrent_dropout=0.2,
                name="lstm_3"
            ),
            
            # Dense layers for final prediction
            layers.Dense(64, activation='relu', name="dense_1"),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu', name="dense_2"),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu', name="dense_3"),
            
            # Output layer
            layers.Dense(1, name="output")
        ])
        
        # Compile with custom optimizer and loss
        optimizer = keras.optimizers.Adam(
            learning_rate=0.001,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-8
        )
        
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        logger.info(f"Model built successfully with {model.count_params()} parameters")
        return model
    
    def prepare_data(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> Tuple:
        """
        Prepare and scale data for training.
        
        Args:
            X: Feature sequences
            y: Target WPM values
            test_size: Proportion of data for testing
            
        Returns:
            Tuple of scaled train/test splits
        """
        logger.info("Preparing and scaling data for training")
        
        # Reshape X for scaling (flatten sequences temporarily)
        n_samples, n_timesteps, n_features = X.shape
        X_reshaped = X.reshape(-1, n_features)
        
        # Fit and transform features
        X_scaled_flat = self.scaler_X.fit_transform(X_reshaped)
        X_scaled = X_scaled_flat.reshape(n_samples, n_timesteps, n_features)
        
        # Scale target values
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_scaled, test_size=test_size, random_state=42, shuffle=False
        )
        
        logger.info(f"Data split: Train={len(X_train)}, Test={len(X_test)}")
        return X_train, X_test, y_train, y_test
    
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 100, 
              batch_size: int = 32, validation_split: float = 0.2) -> Dict[str, Any]:
        """
        Train the neural network model.
        
        Args:
            X: Feature sequences
            y: Target WPM values
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Proportion of training data for validation
            
        Returns:
            Training history and metrics
        """
        logger.info(f"Training model for {epochs} epochs with batch size {batch_size}")
        
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(X, y)
        
        # Build model if not exists
        if self.model is None:
            input_shape = (X_train.shape[1], X_train.shape[2])
            self.model = self.build_model(input_shape)
        
        # Define callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                filepath='model_weights/best_weights.h5',
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=True,
                verbose=1
            )
        ]
        
        # Train the model
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        self.training_history = history.history
        
        # Evaluate on test set
        test_loss = self.model.evaluate(X_test, y_test, verbose=0)
        
        # Generate predictions for metrics
        y_pred_scaled = self.model.predict(X_test)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_test_actual = self.scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
        
        # Calculate metrics
        mse = mean_squared_error(y_test_actual, y_pred)
        mae = mean_absolute_error(y_test_actual, y_pred)
        r2 = r2_score(y_test_actual, y_pred)
        
        self.model_metrics = {
            'mse': float(mse),
            'mae': float(mae),
            'r2_score': float(r2),
            'training_samples': len(X_train),
            'test_samples': len(X_test),
            'epochs_trained': len(history.history['loss']),
            'best_val_loss': float(min(history.history['val_loss'])),
            'final_train_loss': float(history.history['loss'][-1]),
            'last_trained': datetime.now().isoformat()
        }
        
        self.is_trained = True
        
        logger.info(f"Training complete. Test MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
        
        return {
            'history': self.training_history,
            'metrics': self.model_metrics,
            'test_predictions': {
                'actual': y_test_actual.tolist(),
                'predicted': y_pred.tolist()
            }
        }
    
    def predict(self, X: np.ndarray, return_confidence: bool = True) -> Dict[str, Any]:
        """
        Make predictions using the trained model.
        
        Args:
            X: Feature sequences for prediction
            return_confidence: Whether to return confidence intervals
            
        Returns:
            Dictionary with predictions and confidence intervals
        """
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before making predictions")
        
        logger.info(f"Making predictions for {len(X)} sequences")
        
        # Scale input features
        n_samples, n_timesteps, n_features = X.shape
        X_reshaped = X.reshape(-1, n_features)
        X_scaled_flat = self.scaler_X.transform(X_reshaped)
        X_scaled = X_scaled_flat.reshape(n_samples, n_timesteps, n_features)
        
        # Make predictions
        y_pred_scaled = self.model.predict(X_scaled)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        
        results = {
            'predictions': y_pred.tolist(),
            'confidence_intervals': []
        }
        
        if return_confidence:
            # Monte Carlo Dropout for uncertainty estimation
            n_samples_mc = 100
            predictions_mc = []
            
            # Enable dropout during inference
            for layer in self.model.layers:
                if hasattr(layer, 'rate'):  # Dropout layer
                    layer.training = True
            
            for _ in range(n_samples_mc):
                y_mc_scaled = self.model.predict(X_scaled, verbose=0)
                y_mc = self.scaler_y.inverse_transform(y_mc_scaled.reshape(-1, 1)).flatten()
                predictions_mc.append(y_mc)
            
            # Disable dropout again
            for layer in self.model.layers:
                if hasattr(layer, 'rate'):
                    layer.training = False
            
            predictions_mc = np.array(predictions_mc)
            
            # Calculate confidence intervals (95%)
            confidence_intervals = []
            for i in range(len(y_pred)):
                lower = np.percentile(predictions_mc[:, i], 2.5)
                upper = np.percentile(predictions_mc[:, i], 97.5)
                confidence_intervals.append([float(lower), float(upper)])
            
            results['confidence_intervals'] = confidence_intervals
        
        return results
    
    def save_model(self, filepath: str = "saved_models/typing_wpm_predictor.h5"):
        """
        Save the trained model and scalers.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_trained or self.model is None:
            raise ValueError("Cannot save untrained model")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the model
        self.model.save(filepath)
        
        # Save scalers and metadata
        model_data = {
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'feature_names': self.feature_names,
            'sequence_length': self.sequence_length,
            'model_metrics': self.model_metrics,
            'is_trained': self.is_trained
        }
        
        scalers_path = filepath.replace('.h5', '_metadata.joblib')
        joblib.dump(model_data, scalers_path)
        
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str = "saved_models/typing_wpm_predictor.h5"):
        """
        Load a previously trained model.
        
        Args:
            filepath: Path to the saved model
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        # Load the model
        self.model = keras.models.load_model(filepath)
        
        # Load scalers and metadata
        scalers_path = filepath.replace('.h5', '_metadata.joblib')
        if os.path.exists(scalers_path):
            model_data = joblib.load(scalers_path)
            self.scaler_X = model_data['scaler_X']
            self.scaler_y = model_data['scaler_y']
            self.feature_names = model_data['feature_names']
            self.sequence_length = model_data.get('sequence_length', 10)
            self.model_metrics = model_data.get('model_metrics', {})
            self.is_trained = model_data.get('is_trained', True)
        
        logger.info(f"Model loaded from {filepath}")
    
    def get_feature_importance(self) -> List[Dict[str, Any]]:
        """
        Calculate and return feature importance (simplified version).
        
        Returns:
            List of feature importance dictionaries
        """
        if not self.feature_names:
            return []
        
        # This is a simplified feature importance calculation
        # In a real scenario, you might use techniques like LIME or SHAP
        importance_scores = []
        
        feature_descriptions = {
            'hour': 'Time of day when typing',
            'day_of_week': 'Day of the week (0=Monday)',
            'month': 'Month of the year',
            'is_weekend': 'Whether session was on weekend',
            'error_rate': 'Errors per minute',
            'wpm_rolling_mean_3': '3-session WPM average',
            'wpm_rolling_mean_7': '7-session WPM average',
            'wpm_rolling_mean_14': '14-session WPM average',
            'accuracy_rolling_mean_3': '3-session accuracy average',
            'accuracy_rolling_mean_7': '7-session accuracy average',
            'accuracy_rolling_mean_14': '14-session accuracy average',
            'time_since_last': 'Hours since last session',
            'wpm_improvement': 'WPM change from previous session',
            'accuracy_improvement': 'Accuracy change from previous session',
            'session_count': 'Total number of sessions',
            'cumulative_avg_wpm': 'Overall average WPM',
            'cumulative_avg_accuracy': 'Overall average accuracy',
            'period_afternoon': 'Afternoon session (12-18h)',
            'period_evening': 'Evening session (18-24h)',
            'period_morning': 'Morning session (6-12h)',
            'period_night': 'Night session (0-6h)'
        }
        
        # Assign relative importance scores (this is simplified)
        base_importance = {
            'wpm_rolling_mean_7': 0.15,
            'wpm_rolling_mean_14': 0.12,
            'cumulative_avg_wpm': 0.10,
            'hour': 0.08,
            'accuracy_rolling_mean_7': 0.07,
            'time_since_last': 0.06,
            'wpm_improvement': 0.06,
            'error_rate': 0.05
        }
        
        for feature in self.feature_names:
            importance_scores.append({
                'feature_name': feature,
                'importance_score': base_importance.get(feature, 0.02),
                'description': feature_descriptions.get(feature, 'Custom feature')
            })
        
        # Sort by importance
        importance_scores.sort(key=lambda x: x['importance_score'], reverse=True)
        
        return importance_scores