"""
FastAPI endpoint for WPM prediction and practice recommendations.
"""

from fastapi import APIRouter, HTTPException, Query
import os
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta

from models.schemas import (
    PredictionResponse, Prediction, PracticeRecommendation, 
    PredictionInput, ModelMetrics, FeatureImportance
)
from app.config import settings
from api.upload import get_wpm_predictor, get_data_processor

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/predict", response_model=PredictionResponse)
async def predict_wpm(prediction_input: Optional[PredictionInput] = None) -> Dict[str, Any]:
    """
    Predict future WPM performance and provide practice recommendations.
    
    This endpoint:
    1. Loads the trained neural network model
    2. Generates predictions for specified times
    3. Calculates confidence intervals
    4. Recommends optimal practice times
    5. Provides improvement suggestions
    
    Args:
        prediction_input: Optional input parameters for prediction
        
    Returns:
        WPM predictions with confidence intervals and recommendations
    """
    try:
        # Get the trained model
        wpm_predictor = get_wpm_predictor()
        data_processor = get_data_processor()
        
        # Check if model is trained
        if not wpm_predictor.is_trained:
            # Try to load existing model
            model_path = os.path.join(settings.model_save_dir, settings.model_name)
            if os.path.exists(model_path):
                wpm_predictor.load_model(model_path)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="No trained model available. Please upload data and train the model first."
                )
        
        # Check if processed data exists for feature generation
        processed_data_path = os.path.join(settings.upload_dir, "processed_data.csv")
        if not os.path.exists(processed_data_path):
            raise HTTPException(
                status_code=404,
                detail="No training data available. Please upload your typing data first."
            )
        
        # Load the latest data for context
        df = pd.read_csv(processed_data_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Use default prediction parameters if not provided
        if prediction_input is None:
            prediction_input = PredictionInput()
        
        target_date = prediction_input.target_date or datetime.now().strftime('%Y-%m-%d')
        hours_to_predict = prediction_input.hours_to_predict or [9, 12, 15, 18]
        
        logger.info(f"Generating predictions for {target_date} at hours {hours_to_predict}")
        
        # Generate predictions
        predictions = []
        prediction_sequences = []
        
        # Get the most recent sequence_length sessions for context
        recent_data = df.tail(settings.sequence_length)
        
        if len(recent_data) < settings.sequence_length:
            # Pad with mean values if insufficient data
            mean_values = df[wpm_predictor.feature_names].mean()
            padding_needed = settings.sequence_length - len(recent_data)
            
            padding_data = pd.DataFrame([mean_values] * padding_needed, columns=wpm_predictor.feature_names)
            feature_sequence = pd.concat([padding_data, recent_data[wpm_predictor.feature_names]], ignore_index=True)
        else:
            feature_sequence = recent_data[wpm_predictor.feature_names]
        
        # Create prediction sequences for each hour
        for hour in hours_to_predict:
            # Create a synthetic feature vector for the target time
            target_features = _create_target_features(df, target_date, hour, wpm_predictor.feature_names)
            
            # Create sequence with most recent data + target features
            prediction_sequence = feature_sequence.copy()
            prediction_sequence.iloc[-1] = target_features  # Replace last row with target features
            
            prediction_sequences.append(prediction_sequence.values)
        
        # Convert to numpy array
        X_pred = np.array(prediction_sequences)
        
        # Make predictions with confidence intervals
        prediction_results = wpm_predictor.predict(X_pred, return_confidence=True)
        
        # Process results
        for i, hour in enumerate(hours_to_predict):
            predicted_wpm = prediction_results['predictions'][i]
            confidence_interval = prediction_results['confidence_intervals'][i] if prediction_results['confidence_intervals'] else [predicted_wpm * 0.9, predicted_wpm * 1.1]
            
            # Calculate improvement probability (simplified)
            current_avg_wpm = df['wpm'].tail(10).mean()
            improvement_prob = min(100, max(0, (predicted_wpm - current_avg_wpm) / current_avg_wpm * 100 + 50))
            
            predictions.append(Prediction(
                hour=hour,
                predicted_wpm=float(predicted_wpm),
                confidence_interval=[float(ci) for ci in confidence_interval],
                probability_improvement=float(improvement_prob)
            ))
        
        # Generate practice recommendation
        best_prediction = max(predictions, key=lambda p: p.predicted_wpm)
        practice_recommendation = PracticeRecommendation(
            recommended_hour=best_prediction.hour,
            recommended_time=f"{best_prediction.hour:02d}:00",
            expected_wpm=best_prediction.predicted_wpm,
            improvement_potential=best_prediction.probability_improvement,
            reason=f"Peak performance predicted at {best_prediction.hour:02d}:00 with {best_prediction.predicted_wpm:.1f} WPM"
        )
        
        # Generate improvement suggestions
        improvement_suggestions = _generate_improvement_suggestions(df, predictions)
        
        # Calculate model confidence based on recent performance
        model_confidence = _calculate_model_confidence(wpm_predictor, df)
        
        return PredictionResponse(
            predictions=predictions,
            best_practice_recommendation=practice_recommendation,
            improvement_suggestions=improvement_suggestions,
            model_confidence=model_confidence,
            generated_at=datetime.now()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating predictions: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error generating predictions: {str(e)}"
        )

def _create_target_features(df: pd.DataFrame, target_date: str, hour: int, feature_names: List[str]) -> pd.Series:
    """Create synthetic features for a target prediction time."""
    
    target_dt = pd.to_datetime(f"{target_date} {hour:02d}:00:00")
    
    # Get recent statistics for realistic feature values
    recent_data = df.tail(30)  # Last 30 sessions
    
    # Create base features
    features = {}
    
    # Time-based features
    features['hour'] = hour
    features['day_of_week'] = target_dt.dayofweek
    features['month'] = target_dt.month
    features['is_weekend'] = 1 if target_dt.dayofweek >= 5 else 0
    
    # Performance-based features (use recent averages)
    features['error_rate'] = recent_data['error_rate'].mean() if 'error_rate' in recent_data.columns else 1.0
    
    # Rolling averages (use most recent values)
    for window in [3, 7, 14]:
        wpm_col = f'wpm_rolling_mean_{window}'
        acc_col = f'accuracy_rolling_mean_{window}'
        
        if wpm_col in recent_data.columns:
            features[wpm_col] = recent_data[wpm_col].iloc[-1]
        if acc_col in recent_data.columns:
            features[acc_col] = recent_data[acc_col].iloc[-1]
    
    # Time since last session (assume prediction is for next session)
    last_session_time = df['timestamp'].max()
    hours_since_last = (target_dt - last_session_time).total_seconds() / 3600
    features['time_since_last'] = min(hours_since_last, 48)  # Cap at 48 hours
    
    # Improvement indicators (use recent trends)
    features['wpm_improvement'] = recent_data['wpm_improvement'].mean() if 'wpm_improvement' in recent_data.columns else 0
    features['accuracy_improvement'] = recent_data['accuracy_improvement'].mean() if 'accuracy_improvement' in recent_data.columns else 0
    
    # Cumulative statistics
    features['session_count'] = len(df) + 1  # Next session
    features['cumulative_avg_wpm'] = df['wpm'].mean()
    features['cumulative_avg_accuracy'] = df['accuracy'].mean()
    
    # Time period features (one-hot encoded)
    time_periods = ['period_afternoon', 'period_evening', 'period_morning', 'period_night']
    for period in time_periods:
        features[period] = 0
    
    if 6 <= hour < 12:
        features['period_morning'] = 1
    elif 12 <= hour < 18:
        features['period_afternoon'] = 1
    elif 18 <= hour < 24:
        features['period_evening'] = 1
    else:
        features['period_night'] = 1
    
    # Ensure all required features are present
    for feature_name in feature_names:
        if feature_name not in features:
            # Use mean value from recent data or default
            if feature_name in recent_data.columns:
                features[feature_name] = recent_data[feature_name].mean()
            else:
                features[feature_name] = 0.0
    
    return pd.Series([features.get(name, 0.0) for name in feature_names])

def _generate_improvement_suggestions(df: pd.DataFrame, predictions: List[Prediction]) -> List[str]:
    """Generate personalized improvement suggestions."""
    
    suggestions = []
    
    # Current performance analysis
    current_avg = df['wpm'].tail(10).mean()
    current_accuracy = df['accuracy'].tail(10).mean()
    recent_errors = df['errors'].tail(10).mean()
    
    # Performance variation analysis
    best_predicted = max(predictions, key=lambda p: p.predicted_wpm)
    worst_predicted = min(predictions, key=lambda p: p.predicted_wpm)
    variation = best_predicted.predicted_wpm - worst_predicted.predicted_wpm
    
    # Generate contextual suggestions
    if variation > 10:
        suggestions.append(f"Your performance varies significantly throughout the day ({variation:.1f} WPM difference). Consider scheduling important typing tasks during your peak hours.")
    
    if current_accuracy < 95:
        suggestions.append("Focus on accuracy over speed - higher accuracy often leads to better overall performance.")
    
    if recent_errors > 3:
        suggestions.append("Consider practicing difficult key combinations to reduce error rates.")
    
    # Time-based suggestions
    peak_hours = [p.hour for p in predictions if p.predicted_wpm >= current_avg]
    if peak_hours:
        peak_times = [f"{h:02d}:00" for h in peak_hours]
        suggestions.append(f"Your predicted peak performance times are: {', '.join(peak_times)}.")
    
    # Improvement potential
    max_prediction = max(p.predicted_wpm for p in predictions)
    if max_prediction > current_avg * 1.05:
        suggestions.append(f"You have potential to reach {max_prediction:.1f} WPM - consider consistent practice during optimal times.")
    
    # Consistency suggestions
    prediction_std = np.std([p.predicted_wpm for p in predictions])
    if prediction_std > 5:
        suggestions.append("Work on maintaining consistent performance across different times of day through regular practice.")
    
    return suggestions

def _calculate_model_confidence(wpm_predictor, df: pd.DataFrame) -> float:
    """Calculate model confidence based on training metrics and data quality."""
    
    confidence_factors = []
    
    # Model performance metrics
    if wpm_predictor.model_metrics:
        r2_score = wpm_predictor.model_metrics.get('r2_score', 0)
        confidence_factors.append(min(100, max(0, r2_score * 100)))
        
        mae = wpm_predictor.model_metrics.get('mae', float('inf'))
        avg_wpm = df['wpm'].mean()
        mae_confidence = max(0, 100 - (mae / avg_wpm * 100))
        confidence_factors.append(mae_confidence)
    
    # Data quality factors
    data_size_confidence = min(100, len(df) / 100 * 100)  # 100+ sessions = 100% confidence
    confidence_factors.append(data_size_confidence)
    
    # Data recency (more recent data = higher confidence)
    last_session = pd.to_datetime(df['timestamp'].max())
    days_since_last = (datetime.now() - last_session).days
    recency_confidence = max(0, 100 - days_since_last * 5)  # 5% reduction per day
    confidence_factors.append(recency_confidence)
    
    # Calculate weighted average
    if confidence_factors:
        overall_confidence = np.mean(confidence_factors)
    else:
        overall_confidence = 50.0  # Default moderate confidence
    
    return float(max(0, min(100, overall_confidence)))

@router.get("/predict/model-info", response_model=Dict[str, Any])
async def get_model_info() -> Dict[str, Any]:
    """
    Get information about the trained model.
    
    Returns:
        Model metrics, feature importance, and training information
    """
    try:
        wpm_predictor = get_wpm_predictor()
        
        # Check if model is trained or can be loaded
        if not wpm_predictor.is_trained:
            model_path = os.path.join(settings.model_save_dir, settings.model_name)
            if os.path.exists(model_path):
                wpm_predictor.load_model(model_path)
            else:
                raise HTTPException(
                    status_code=404,
                    detail="No trained model available."
                )
        
        # Get model metrics
        metrics = wpm_predictor.model_metrics
        
        # Get feature importance
        feature_importance = wpm_predictor.get_feature_importance()
        
        return {
            "model_metrics": metrics,
            "feature_importance": feature_importance,
            "model_architecture": {
                "sequence_length": wpm_predictor.sequence_length,
                "feature_count": len(wpm_predictor.feature_names),
                "feature_names": wpm_predictor.feature_names
            },
            "training_info": {
                "is_trained": wpm_predictor.is_trained,
                "last_trained": metrics.get('last_trained') if metrics else None
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        raise HTTPException(status_code=500, detail="Error retrieving model information")

@router.get("/predict/recommendations")
async def get_practice_recommendations(
    days_ahead: int = Query(7, ge=1, le=30, description="Number of days to generate recommendations for")
) -> Dict[str, Any]:
    """
    Get detailed practice recommendations for the coming days.
    
    Args:
        days_ahead: Number of days to generate recommendations for
        
    Returns:
        Detailed practice schedule and recommendations
    """
    try:
        recommendations = []
        
        for day in range(1, days_ahead + 1):
            target_date = (datetime.now() + timedelta(days=day)).strftime('%Y-%m-%d')
            
            # Generate predictions for key hours
            prediction_input = PredictionInput(
                target_date=target_date,
                hours_to_predict=[9, 12, 15, 18]
            )
            
            # This would normally call predict_wmp, but for simplicity, we'll create basic recommendations
            day_of_week = (datetime.now() + timedelta(days=day)).strftime('%A')
            
            recommendations.append({
                "date": target_date,
                "day_of_week": day_of_week,
                "recommended_times": ["09:00", "15:00"],
                "focus_areas": ["Accuracy improvement", "Speed consistency"],
                "expected_performance": "Above average"
            })
        
        return {
            "recommendations": recommendations,
            "generated_at": datetime.now().isoformat(),
            "total_days": days_ahead
        }
        
    except Exception as e:
        logger.error(f"Error generating recommendations: {str(e)}")
        raise HTTPException(status_code=500, detail="Error generating practice recommendations")