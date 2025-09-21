"""
FastAPI endpoint for file upload and model training.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import os
import time
import logging
from typing import Dict, Any
import pandas as pd
import tempfile

from utils.data_processor import DataProcessor
from models.neural_network import WPMPredictor
from models.schemas import UploadResponse
from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# Global instances (in production, use dependency injection)
data_processor = DataProcessor()
wpm_predictor = WPMPredictor(sequence_length=settings.sequence_length)

@router.post("/upload", response_model=UploadResponse)
async def upload_typing_data(
    file: UploadFile = File(..., description="Excel or CSV file with Monkeytype data")
) -> Dict[str, Any]:
    """
    Upload Monkeytype typing data file for processing and model training.
    """
    start_time = time.time()
    try:
        # Validate file type
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")

        file_extension = os.path.splitext(file.filename)[1].lower()
        if file_extension not in settings.allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type. Allowed: {settings.allowed_extensions}"
            )

        # Read content
        file_content = await file.read()
        if len(file_content) > settings.max_file_size:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size: {settings.max_file_size / (1024*1024):.1f}MB"
            )

        # Save temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            tmp_file.write(file_content)
            tmp_file_path = tmp_file.name

        logger.info(f"Processing uploaded file: {file.filename}")

        try:
            # Process data
            raw_data = data_processor.load_data(tmp_file_path)
            if len(raw_data) < 20:
                raise HTTPException(status_code=400, detail="Provide at least 20 typing sessions.")

            clean_data = data_processor.clean_data(raw_data)
            if len(clean_data) < 10:
                raise HTTPException(status_code=400, detail="Too much invalid data.")

            feature_data = data_processor.extract_features(clean_data)

            X, y = data_processor.prepare_sequences(
                feature_data,
                sequence_length=settings.sequence_length
            )
            if len(X) < 5:
                raise HTTPException(status_code=400, detail="Not enough data for training.")

            # Train model
            wpm_predictor.feature_names = data_processor.features
            logger.info("Starting model training...")
            wpm_predictor.train(
                X, y,
                epochs=settings.epochs,
                batch_size=settings.batch_size,
                validation_split=settings.validation_split
            )

            model_path = os.path.join(settings.model_save_dir, settings.model_name)
            wpm_predictor.save_model(model_path)

            processed_data_path = os.path.join(settings.upload_dir, "processed_data.csv")
            os.makedirs(settings.upload_dir, exist_ok=True)
            feature_data.to_csv(processed_data_path, index=False)

            data_summary = data_processor.get_data_summary(clean_data)
            processing_time = time.time() - start_time

            return UploadResponse(
                message="File uploaded and processed successfully",
                filename=file.filename,
                records_processed=len(clean_data),
                data_summary=data_summary,
                model_trained=True,
                processing_time=processing_time
            )

        finally:
            if os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing upload: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@router.get("/upload/status")
async def get_upload_status():
    """Get the current status of data and model."""
    try:
        processed_data_path = os.path.join(settings.upload_dir, "processed_data.csv")
        data_available = os.path.exists(processed_data_path)

        model_path = os.path.join(settings.model_save_dir, settings.model_name)
        model_available = os.path.exists(model_path)

        status = {
            "data_uploaded": data_available,
            "model_trained": model_available,
            "model_metrics": wpm_predictor.model_metrics if wpm_predictor.is_trained else None,
            "ready_for_analysis": data_available,
            "ready_for_predictions": model_available and wpm_predictor.is_trained
        }

        if data_available:
            df = pd.read_csv(processed_data_path)
            status["data_summary"] = {
                "total_records": len(df),
                "date_range": {
                    "start": df['timestamp'].min() if 'timestamp' in df.columns else None,
                    "end": df['timestamp'].max() if 'timestamp' in df.columns else None
                }
            }
        return status

    except Exception as e:
        logger.error(f"Error getting upload status: {str(e)}")
        raise HTTPException(status_code=500, detail="Error retrieving upload status")

@router.delete("/upload/reset")
async def reset_data():
    """Reset/clear uploaded data and trained model."""
    try:
        processed_data_path = os.path.join(settings.upload_dir, "processed_data.csv")
        if os.path.exists(processed_data_path):
            os.unlink(processed_data_path)

        model_path = os.path.join(settings.model_save_dir, settings.model_name)
        metadata_path = model_path.replace('.h5', '_metadata.joblib')

        for f in [model_path, metadata_path]:
            if os.path.exists(f):
                os.unlink(f)

        global data_processor, wpm_predictor
        data_processor = DataProcessor()
        wpm_predictor = WPMPredictor(sequence_length=settings.sequence_length)

        logger.info("Data and model reset successfully")
        return {"message": "Data and model reset successfully"}

    except Exception as e:
        logger.error(f"Error resetting data: {str(e)}")
        raise HTTPException(status_code=500, detail="Error resetting data")

# ✅ Export with correct names
def get_data_processor() -> DataProcessor:
    """Return the global data processor instance."""
    return data_processor

def get_wpm_predictor() -> WPMPredictor:
    """Return the global WPM predictor instance."""
    return wpm_predictor
