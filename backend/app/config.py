"""
Configuration settings for the Typing Performance Analyzer API.
"""

from pydantic_settings import BaseSettings
from typing import List
import os

class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # Application settings
    app_name: str = "Typing Performance Analyzer API"
    app_version: str = "1.0.0"
    debug: bool = False
    
    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    
    # CORS settings
    cors_origins: List[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001"
    ]
    
    # File upload settings
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    allowed_extensions: List[str] = [".csv", ".xlsx", ".xls"]
    upload_dir: str = "../data"
    
    # Model settings
    model_save_dir: str = "saved_models"
    model_weights_dir: str = "model_weights"
    model_name: str = "typing_wpm_predictor.h5"
    
    # ML/Data processing settings
    train_test_split: float = 0.8
    random_state: int = 42
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    validation_split: float = 0.2
    
    # Feature engineering settings
    sequence_length: int = 10  # Number of past sessions to consider for predictions
    prediction_days_ahead: int = 7  # How many days ahead to predict
    
    # Database settings (if needed in future)
    database_url: str = "sqlite:///./typing_analyzer.db"
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Create global settings instance
settings = Settings()

# Environment-specific configurations
if os.getenv("ENVIRONMENT") == "development":
    settings.debug = True
elif os.getenv("ENVIRONMENT") == "production":
    settings.debug = False
    settings.cors_origins = []  # Restrict CORS in production