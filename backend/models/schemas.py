"""
Pydantic models for request/response schemas in the Typing Performance Analyzer API.
"""

from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime
import numpy as np

class TypingSession(BaseModel):
    """Model for a single typing session data point."""
    timestamp: datetime
    wpm: float = Field(gt=0, description="Words per minute")
    accuracy: float = Field(ge=0, le=100, description="Accuracy percentage (0-100)")
    errors: int = Field(ge=0, description="Number of errors made")
    test_duration: int = Field(gt=0, description="Test duration in seconds")
    
    @validator('wpm')
    def validate_wpm(cls, v):
        if v > 300:  # Reasonable upper limit for WPM
            raise ValueError('WPM seems unreasonably high (>300)')
        return v

class UploadResponse(BaseModel):
    """Response model for file upload endpoint."""
    message: str
    filename: str
    records_processed: int
    data_summary: Dict[str, Any]
    model_trained: bool
    processing_time: float

class DataSummary(BaseModel):
    """Summary statistics of the typing data."""
    total_sessions: int
    avg_wpm: float
    max_wpm: float
    min_wpm: float
    avg_accuracy: float
    total_errors: int
    date_range: Dict[str, str]
    sessions_per_day: Dict[str, int]

class WPMTrend(BaseModel):
    """WPM trend data point for charts."""
    date: str
    wpm: float
    moving_average: Optional[float] = None

class AccuracyTrend(BaseModel):
    """Accuracy trend data point for charts."""
    date: str
    accuracy: float
    moving_average: Optional[float] = None

class TypoFrequency(BaseModel):
    """Typo frequency data for heatmap."""
    hour: int
    day_of_week: int
    error_rate: float
    session_count: int

class AnalysisResponse(BaseModel):
    """Response model for data analysis endpoint."""
    data_summary: DataSummary
    wpm_trends: List[WPMTrend]
    accuracy_trends: List[AccuracyTrend]
    typo_heatmap: List[TypoFrequency]
    performance_insights: Dict[str, Any]

class PredictionInput(BaseModel):
    """Input for WPM prediction."""
    target_date: Optional[str] = None
    hours_to_predict: Optional[List[int]] = Field(default=[9, 12, 15, 18])
    
class Prediction(BaseModel):
    """Individual prediction result."""
    hour: int
    predicted_wpm: float
    confidence_interval: List[float]
    probability_improvement: float

class PracticeRecommendation(BaseModel):
    """Practice time recommendation."""
    recommended_hour: int
    recommended_time: str
    expected_wpm: float
    improvement_potential: float
    reason: str

class PredictionResponse(BaseModel):
    """Response model for WPM prediction endpoint."""
    predictions: List[Prediction]
    best_practice_recommendation: PracticeRecommendation
    improvement_suggestions: List[str]
    model_confidence: float
    generated_at: datetime

class ErrorResponse(BaseModel):
    """Standard error response model."""
    error: str
    message: str
    details: Optional[Dict[str, Any]] = None

class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    message: str
    timestamp: datetime
    uptime: Optional[float] = None

class ModelMetrics(BaseModel):
    """Model performance metrics."""
    mse: float
    mae: float
    r2_score: float
    training_samples: int
    features_used: List[str]
    last_trained: datetime

class FeatureImportance(BaseModel):
    """Feature importance for model interpretability."""
    feature_name: str
    importance_score: float
    description: str