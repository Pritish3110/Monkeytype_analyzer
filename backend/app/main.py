"""
Main FastAPI application for Typing Performance Analyzer.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import os
import logging
from contextlib import asynccontextmanager

# Import API routers
from api.upload import router as upload_router
from api.analysis import router as analysis_router
from api.predict import router as predict_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown events."""
    logger.info("Starting up Typing Performance Analyzer API...")
    
    # Create necessary directories
    os.makedirs("../data", exist_ok=True)
    os.makedirs("saved_models", exist_ok=True)
    os.makedirs("model_weights", exist_ok=True)
    
    yield
    
    logger.info("Shutting down Typing Performance Analyzer API...")

# Create FastAPI application
app = FastAPI(
    title="Typing Performance Analyzer API",
    description="A REST API for analyzing typing performance and predicting WPM using TensorFlow",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Health check endpoint
@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint for monitoring."""
    return {"status": "healthy", "message": "Typing Performance Analyzer API is running"}

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Welcome to Typing Performance Analyzer API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

# Include API routers
app.include_router(upload_router, prefix="/api/v1", tags=["File Upload"])
app.include_router(analysis_router, prefix="/api/v1", tags=["Data Analysis"])
app.include_router(predict_router, prefix="/api/v1", tags=["WPM Prediction"])

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for unhandled errors."""
    logger.error(f"Unhandled error: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )