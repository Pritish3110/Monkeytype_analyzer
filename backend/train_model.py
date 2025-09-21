#!/usr/bin/env python3
"""
Enhanced training script for WPM prediction model.
This script provides optimized training with advanced model architecture for 90%+ accuracy.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Only warnings and errors
import sys
import logging
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# Add the backend directory to the Python path
sys.path.append(str(Path(__file__).parent))

from utils.data_processor import DataProcessor
from utils.feature_extractor import AdvancedFeatureExtractor
from models.neural_network import WPMPredictor
from app.config import settings

import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class EnhancedWPMPredictor(WPMPredictor):
    """Enhanced WPM Predictor with optimized architecture for high accuracy."""
    
    def build_enhanced_model(self, input_shape):
        """Build enhanced neural network architecture optimized for high accuracy."""
        
        logger.info(f"Building enhanced neural network with input shape: {input_shape}")
        
        # Input layer
        inputs = keras.Input(shape=input_shape, name="input_layer")
        
        # Advanced LSTM architecture with residual connections
        lstm1 = keras.layers.LSTM(
            units=256, 
            return_sequences=True,
            dropout=0.15,
            recurrent_dropout=0.15,
            kernel_regularizer=keras.regularizers.l2(0.001),
            name="lstm_1"
        )(inputs)
        
        lstm2 = keras.layers.LSTM(
            units=128, 
            return_sequences=True,
            dropout=0.15,
            recurrent_dropout=0.15,
            kernel_regularizer=keras.regularizers.l2(0.001),
            name="lstm_2"
        )(lstm1)
        
        # Attention mechanism
        attention = keras.layers.Attention(name="attention_layer")([lstm2, lstm2])
        
        # Final LSTM layer
        lstm3 = keras.layers.LSTM(
            units=64,
            dropout=0.1,
            recurrent_dropout=0.1,
            kernel_regularizer=keras.regularizers.l2(0.001),
            name="lstm_3"
        )(attention)
        
        # Dense layers with residual connections and batch normalization
        dense1 = keras.layers.Dense(
            128, 
            activation='relu',
            kernel_regularizer=keras.regularizers.l2(0.001),
            name="dense_1"
        )(lstm3)
        dense1_bn = keras.layers.BatchNormalization(name="bn_1")(dense1)
        dense1_dropout = keras.layers.Dropout(0.2, name="dropout_1")(dense1_bn)
        
        dense2 = keras.layers.Dense(
            64, 
            activation='relu',
            kernel_regularizer=keras.regularizers.l2(0.001),
            name="dense_2"
        )(dense1_dropout)
        dense2_bn = keras.layers.BatchNormalization(name="bn_2")(dense2)
        dense2_dropout = keras.layers.Dropout(0.15, name="dropout_2")(dense2_bn)
        
        # Skip connection
        skip_connection = keras.layers.Dense(64, name="skip_connection")(lstm3)
        combined = keras.layers.Add(name="skip_add")([dense2_dropout, skip_connection])
        combined_activation = keras.layers.Activation('relu', name="skip_activation")(combined)
        
        dense3 = keras.layers.Dense(
            32, 
            activation='relu',
            kernel_regularizer=keras.regularizers.l2(0.001),
            name="dense_3"
        )(combined_activation)
        dense3_bn = keras.layers.BatchNormalization(name="bn_3")(dense3)
        dense3_dropout = keras.layers.Dropout(0.1, name="dropout_3")(dense3_bn)
        
        # Output layer
        outputs = keras.layers.Dense(1, activation='linear', name="output")(dense3_dropout)
        
        # Create model
        model = keras.Model(inputs=inputs, outputs=outputs, name="enhanced_wpm_predictor")
        
        # Advanced optimizer with learning rate scheduling
        initial_learning_rate = 0.002
        lr_schedule = keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate,
            decay_steps=200,
            decay_rate=0.96,
            staircase=True
        )
        
        optimizer = keras.optimizers.AdamW(
            learning_rate=lr_schedule,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-8,
            weight_decay=0.01
        )
        
        # Enhanced loss function with custom metrics
        model.compile(
            optimizer=optimizer,
            loss='huber_loss',  # More robust than MSE for outliers
            metrics=[
                'mae',
                'mse',
                keras.metrics.RootMeanSquaredError(name='rmse'),
                self.custom_accuracy_metric
            ]
        )
        
        logger.info(f"Enhanced model built successfully with {model.count_params()} parameters")
        return model
        
    def custom_accuracy_metric(self, y_true, y_pred):
        """Custom accuracy metric for WPM prediction (within 5% tolerance)."""
        percentage_error = tf.abs((y_true - y_pred) / (y_true + 1e-8))
        accuracy = tf.reduce_mean(tf.cast(percentage_error <= 0.05, tf.float32))
        return accuracy
        
    def train_enhanced(self, X, y, epochs=150, batch_size=32, validation_split=0.2):
        """Enhanced training with advanced techniques."""
        
        logger.info(f"Starting enhanced training for {epochs} epochs with batch size {batch_size}")
        
        # Prepare data with enhanced preprocessing
        X_train, X_test, y_train, y_test = self.prepare_data(X, y, test_size=0.2)
        
        # Build enhanced model
        if self.model is None:
            input_shape = (X_train.shape[1], X_train.shape[2])
            self.model = self.build_enhanced_model(input_shape)
        
        # Enhanced callbacks
        callbacks = [
            # Early stopping with restored best weights
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True,
                verbose=1,
                min_delta=0.001
            ),
            
            # Learning rate reduction
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7,
                verbose=1,
                min_delta=0.001
            ),
            
            # Model checkpointing
            keras.callbacks.ModelCheckpoint(
                filepath='model_weights/enhanced_best_weights.h5',
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=True,
                verbose=1
            ),
            
            # Cosine annealing
            keras.callbacks.LearningRateScheduler(
                lambda epoch: 0.002 * (1 + np.cos(np.pi * epoch / epochs)) / 2
            ),
            
            # Custom metrics tracking
            keras.callbacks.LambdaCallback(
                on_epoch_end=lambda epoch, logs: logger.info(
                    f"Epoch {epoch+1}: loss={logs['loss']:.4f}, "
                    f"val_loss={logs['val_loss']:.4f}, "
                    f"custom_accuracy={logs.get('custom_accuracy_metric', 0):.4f}"
                )
            )
        ]
        
        # Train with data augmentation (temporal noise)
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        self.training_history = history.history
        
        # Enhanced evaluation
        test_loss = self.model.evaluate(X_test, y_test, verbose=0)
        logger.info(f"Test evaluation: loss={test_loss[0]:.4f}, mae={test_loss[1]:.4f}")
        
        # Generate predictions for detailed metrics
        y_pred_scaled = self.model.predict(X_test, verbose=0)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_test_actual = self.scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
        
        # Calculate comprehensive metrics
        mse = mean_squared_error(y_test_actual, y_pred)
        mae = mean_absolute_error(y_test_actual, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_actual, y_pred)
        
        # Custom accuracy metrics
        percentage_errors = np.abs((y_test_actual - y_pred) / (y_test_actual + 1e-8))
        accuracy_5pct = np.mean(percentage_errors <= 0.05) * 100  # Within 5%
        accuracy_10pct = np.mean(percentage_errors <= 0.10) * 100  # Within 10%
        accuracy_15pct = np.mean(percentage_errors <= 0.15) * 100  # Within 15%
        
        self.model_metrics = {
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'r2_score': float(r2),
            'accuracy_5pct': float(accuracy_5pct),
            'accuracy_10pct': float(accuracy_10pct),
            'accuracy_15pct': float(accuracy_15pct),
            'mean_percentage_error': float(np.mean(percentage_errors) * 100),
            'median_percentage_error': float(np.median(percentage_errors) * 100),
            'training_samples': len(X_train),
            'test_samples': len(X_test),
            'epochs_trained': len(history.history['loss']),
            'best_val_loss': float(min(history.history['val_loss'])),
            'final_train_loss': float(history.history['loss'][-1]),
            'converged': bool(len(history.history['loss']) < epochs),  # Early stopping triggered
            'last_trained': pd.Timestamp.now().isoformat()
        }
        
        self.is_trained = True
        
        logger.info(f"Enhanced training complete!")
        logger.info(f"Metrics: RMSE={rmse:.2f}, MAE={mae:.2f}, R²={r2:.4f}")
        logger.info(f"Accuracy within 5%: {accuracy_5pct:.1f}%")
        logger.info(f"Accuracy within 10%: {accuracy_10pct:.1f}%")
        logger.info(f"Accuracy within 15%: {accuracy_15pct:.1f}%")
        
        return {
            'history': self.training_history,
            'metrics': self.model_metrics,
            'test_predictions': {
                'actual': y_test_actual.tolist(),
                'predicted': y_pred.tolist(),
                'percentage_errors': percentage_errors.tolist()
            }
        }

def load_and_process_data(file_path: str, use_advanced_features: bool = True):
    """Load and process data with optional advanced features."""
    
    logger.info(f"Loading data from {file_path}")
    
    # Initialize processors
    data_processor = DataProcessor()
    
    # Load raw data
    raw_data = data_processor.load_data(file_path)
    logger.info(f"Loaded {len(raw_data)} raw records")
    
    # Clean data
    clean_data = data_processor.clean_data(raw_data)
    logger.info(f"Cleaned data: {len(clean_data)} valid records")
    
    if len(clean_data) < 30:
        raise ValueError("Insufficient data for advanced training. Need at least 30 sessions.")
    
    # Extract features
    if use_advanced_features:
        logger.info("Using advanced feature extraction...")
        feature_extractor = AdvancedFeatureExtractor()
        feature_data = feature_extractor.extract_all_features(clean_data)
        
        # Select top features for better performance
        top_features = feature_extractor.select_top_features(feature_data, target='wpm', n_features=40)
        feature_data_selected = feature_data[['timestamp', 'wpm', 'accuracy', 'errors'] + top_features]
        
        logger.info(f"Selected {len(top_features)} top features for training")
        
        # Override the basic features in data processor
        data_processor.features = top_features
        
        return data_processor, feature_data_selected
    else:
        logger.info("Using basic feature extraction...")
        feature_data = data_processor.extract_features(clean_data)
        return data_processor, feature_data

def main():
    """Main training script."""
    
    parser = argparse.ArgumentParser(description="Enhanced WPM Predictor Training")
    parser.add_argument(
        '--data-file', 
        type=str, 
        default='data/sample_data.csv',
        help='Path to the training data file (CSV or Excel)'
    )
    parser.add_argument(
        '--epochs', 
        type=int, 
        default=150,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size', 
        type=int, 
        default=32,
        help='Training batch size'
    )
    parser.add_argument(
        '--sequence-length', 
        type=int, 
        default=15,
        help='Length of input sequences'
    )
    parser.add_argument(
        '--advanced-features', 
        action='store_true',
        help='Use advanced feature extraction'
    )
    parser.add_argument(
        '--model-name', 
        type=str, 
        default='enhanced_typing_wpm_predictor.h5',
        help='Name for the saved model'
    )
    
    args = parser.parse_args()
    
    try:
        # Setup directories
        os.makedirs('saved_models', exist_ok=True)
        os.makedirs('model_weights', exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        
        logger.info("Starting enhanced WPM prediction model training...")
        logger.info(f"Configuration: epochs={args.epochs}, batch_size={args.batch_size}, "
                   f"sequence_length={args.sequence_length}, advanced_features={args.advanced_features}")
        
        # Load and process data
        data_processor, feature_data = load_and_process_data(
            args.data_file, 
            use_advanced_features=args.advanced_features
        )
        
        # Prepare sequences
        X, y = data_processor.prepare_sequences(feature_data, sequence_length=args.sequence_length)
        logger.info(f"Prepared {len(X)} sequences with shape {X.shape}")
        
        if len(X) < 20:
            raise ValueError("Insufficient sequences for training. Need at least 20 sequences.")
        
        # Initialize enhanced predictor
        predictor = EnhancedWPMPredictor(sequence_length=args.sequence_length)
        predictor.feature_names = data_processor.features
        
        # Train the model
        training_results = predictor.train_enhanced(
            X, y,
            epochs=args.epochs,
            batch_size=args.batch_size,
            validation_split=0.2
        )
        
        # Save the model
        model_path = os.path.join('saved_models', args.model_name)
        predictor.save_model(model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Save training results
        results_path = os.path.join('logs', f'training_results_{pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")}.joblib')
        joblib.dump(training_results, results_path)
        logger.info(f"Training results saved to {results_path}")
        
        # Print final metrics
        metrics = training_results['metrics']
        logger.info("\n" + "="*50)
        logger.info("FINAL TRAINING RESULTS")
        logger.info("="*50)
        logger.info(f"RMSE: {metrics['rmse']:.2f} WPM")
        logger.info(f"MAE: {metrics['mae']:.2f} WPM")
        logger.info(f"R² Score: {metrics['r2_score']:.4f}")
        logger.info(f"Accuracy (±5%): {metrics['accuracy_5pct']:.1f}%")
        logger.info(f"Accuracy (±10%): {metrics['accuracy_10pct']:.1f}%")
        logger.info(f"Mean Percentage Error: {metrics['mean_percentage_error']:.1f}%")
        logger.info(f"Training Samples: {metrics['training_samples']}")
        logger.info(f"Test Samples: {metrics['test_samples']}")
        logger.info(f"Epochs Completed: {metrics['epochs_trained']}")
        logger.info(f"Converged Early: {'Yes' if metrics['converged'] else 'No'}")
        logger.info("="*50)
        
        if metrics['accuracy_10pct'] >= 90:
            logger.info("🎉 SUCCESS: Model achieved 90%+ accuracy within 10% tolerance!")
        elif metrics['accuracy_15pct'] >= 90:
            logger.info("✅ GOOD: Model achieved 90%+ accuracy within 15% tolerance")
        else:
            logger.warning("⚠️  Consider increasing training data or adjusting hyperparameters")
            
        return True
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()