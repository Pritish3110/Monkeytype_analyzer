"""
FastAPI endpoint for data analysis and visualization.
"""

from fastapi import APIRouter, HTTPException
import os
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List
from datetime import datetime, timedelta

from models.schemas import AnalysisResponse, DataSummary, WPMTrend, AccuracyTrend, TypoFrequency
from app.config import settings
from api.upload import get_data_processor

logger = logging.getLogger(__name__)

router = APIRouter()

@router.get("/analysis", response_model=AnalysisResponse)
async def get_typing_analysis() -> Dict[str, Any]:
    """
    Get comprehensive typing performance analysis.
    
    This endpoint provides:
    1. Data summary statistics
    2. WPM trends over time
    3. Accuracy trends over time
    4. Typo frequency heatmap data
    5. Performance insights and recommendations
    
    Returns:
        Comprehensive analysis of typing performance data
    """
    try:
        # Check if processed data exists
        processed_data_path = os.path.join(settings.upload_dir, "processed_data.csv")
        if not os.path.exists(processed_data_path):
            raise HTTPException(
                status_code=404,
                detail="No data available. Please upload your typing data first."
            )
        
        # Load processed data
        df = pd.read_csv(processed_data_path)
        
        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="No valid data found in uploaded file."
            )
        
        # Convert timestamp column
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        logger.info(f"Analyzing {len(df)} records for performance insights")
        
        # Generate data summary
        data_summary = _generate_data_summary(df)
        
        # Generate WPM trends
        wpm_trends = _generate_wpm_trends(df)
        
        # Generate accuracy trends
        accuracy_trends = _generate_accuracy_trends(df)
        
        # Generate typo heatmap data
        typo_heatmap = _generate_typo_heatmap(df)
        
        # Generate performance insights
        performance_insights = _generate_performance_insights(df)
        
        return AnalysisResponse(
            data_summary=data_summary,
            wpm_trends=wpm_trends,
            accuracy_trends=accuracy_trends,
            typo_heatmap=typo_heatmap,
            performance_insights=performance_insights
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating analysis: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error analyzing data: {str(e)}"
        )

def _generate_data_summary(df: pd.DataFrame) -> DataSummary:
    """Generate comprehensive data summary statistics."""
    
    # Calculate sessions per day
    daily_sessions = df.groupby(df['timestamp'].dt.date).size()
    sessions_per_day = {str(date): int(count) for date, count in daily_sessions.items()}
    
    return DataSummary(
        total_sessions=len(df),
        avg_wpm=float(df['wpm'].mean()),
        max_wpm=float(df['wpm'].max()),
        min_wpm=float(df['wpm'].min()),
        avg_accuracy=float(df['accuracy'].mean()),
        total_errors=int(df['errors'].sum()),
        date_range={
            "start": df['timestamp'].min().strftime('%Y-%m-%d'),
            "end": df['timestamp'].max().strftime('%Y-%m-%d')
        },
        sessions_per_day=sessions_per_day
    )

def _generate_wpm_trends(df: pd.DataFrame) -> List[WPMTrend]:
    """Generate WPM trend data for visualization."""
    
    # Group by date and calculate daily averages
    daily_wpm = df.groupby(df['timestamp'].dt.date)['wpm'].agg(['mean', 'count']).reset_index()
    daily_wpm['date_str'] = daily_wpm['timestamp'].astype(str)
    
    # Calculate moving averages
    daily_wpm['moving_avg_7'] = daily_wpm['mean'].rolling(window=7, min_periods=1).mean()
    
    wpm_trends = []
    for _, row in daily_wpm.iterrows():
        wpm_trends.append(WPMTrend(
            date=row['date_str'],
            wpm=float(row['mean']),
            moving_average=float(row['moving_avg_7']) if pd.notna(row['moving_avg_7']) else None
        ))
    
    return wpm_trends

def _generate_accuracy_trends(df: pd.DataFrame) -> List[AccuracyTrend]:
    """Generate accuracy trend data for visualization."""
    
    # Group by date and calculate daily averages
    daily_accuracy = df.groupby(df['timestamp'].dt.date)['accuracy'].agg(['mean', 'count']).reset_index()
    daily_accuracy['date_str'] = daily_accuracy['timestamp'].astype(str)
    
    # Calculate moving averages
    daily_accuracy['moving_avg_7'] = daily_accuracy['mean'].rolling(window=7, min_periods=1).mean()
    
    accuracy_trends = []
    for _, row in daily_accuracy.iterrows():
        accuracy_trends.append(AccuracyTrend(
            date=row['date_str'],
            accuracy=float(row['mean']),
            moving_average=float(row['moving_avg_7']) if pd.notna(row['moving_avg_7']) else None
        ))
    
    return accuracy_trends

def _generate_typo_heatmap(df: pd.DataFrame) -> List[TypoFrequency]:
    """Generate typo frequency heatmap data."""
    
    # Calculate error rate per hour per day of week
    df['error_rate'] = df['errors'] / (df.get('duration', 60) / 60)  # errors per minute
    
    # Group by hour and day of week
    heatmap_data = df.groupby(['hour', 'day_of_week']).agg({
        'error_rate': 'mean',
        'wpm': 'count'  # session count
    }).reset_index()
    
    heatmap_data.columns = ['hour', 'day_of_week', 'error_rate', 'session_count']
    
    typo_heatmap = []
    for _, row in heatmap_data.iterrows():
        typo_heatmap.append(TypoFrequency(
            hour=int(row['hour']),
            day_of_week=int(row['day_of_week']),
            error_rate=float(row['error_rate']),
            session_count=int(row['session_count'])
        ))
    
    return typo_heatmap

def _generate_performance_insights(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate performance insights and recommendations."""
    
    insights = {}
    
    # Best performance time
    hourly_performance = df.groupby('hour')['wpm'].mean()
    best_hour = hourly_performance.idxmax()
    best_wpm = hourly_performance.max()
    
    insights['best_time'] = {
        'hour': int(best_hour),
        'time': f"{best_hour:02d}:00",
        'avg_wpm': float(best_wpm),
        'description': f"You perform best at {best_hour:02d}:00 with an average of {best_wpm:.1f} WPM"
    }
    
    # Worst performance time
    worst_hour = hourly_performance.idxmin()
    worst_wpm = hourly_performance.min()
    
    insights['challenging_time'] = {
        'hour': int(worst_hour),
        'time': f"{worst_hour:02d}:00",
        'avg_wpm': float(worst_wpm),
        'description': f"Consider more practice at {worst_hour:02d}:00 (avg: {worst_wpm:.1f} WPM)"
    }
    
    # Day of week analysis
    daily_performance = df.groupby('day_of_week')['wpm'].mean()
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    best_day_idx = daily_performance.idxmax()
    worst_day_idx = daily_performance.idxmin()
    
    insights['weekly_pattern'] = {
        'best_day': {
            'day': day_names[best_day_idx],
            'avg_wpm': float(daily_performance.iloc[best_day_idx])
        },
        'challenging_day': {
            'day': day_names[worst_day_idx],
            'avg_wpm': float(daily_performance.iloc[worst_day_idx])
        }
    }
    
    # Improvement trends
    df_sorted = df.sort_values('timestamp')
    first_half = df_sorted.iloc[:len(df_sorted)//2]
    second_half = df_sorted.iloc[len(df_sorted)//2:]
    
    if len(first_half) > 0 and len(second_half) > 0:
        improvement_wpm = second_half['wpm'].mean() - first_half['wpm'].mean()
        improvement_accuracy = second_half['accuracy'].mean() - first_half['accuracy'].mean()
        
        insights['improvement_trends'] = {
            'wpm_change': float(improvement_wpm),
            'accuracy_change': float(improvement_accuracy),
            'wpm_trend': 'improving' if improvement_wpm > 0.5 else 'declining' if improvement_wpm < -0.5 else 'stable',
            'accuracy_trend': 'improving' if improvement_accuracy > 0.5 else 'declining' if improvement_accuracy < -0.5 else 'stable'
        }
    
    # Error analysis
    avg_error_rate = df['errors'].mean()
    high_error_sessions = len(df[df['errors'] > avg_error_rate * 1.5])
    
    insights['error_analysis'] = {
        'avg_errors_per_session': float(avg_error_rate),
        'high_error_sessions': int(high_error_sessions),
        'error_rate_percentage': float(high_error_sessions / len(df) * 100)
    }
    
    # Consistency analysis
    wpm_std = df['wpm'].std()
    consistency_score = max(0, 100 - (wpm_std / df['wpm'].mean() * 100))
    
    insights['consistency'] = {
        'wpm_standard_deviation': float(wpm_std),
        'consistency_score': float(consistency_score),
        'level': 'high' if consistency_score > 80 else 'medium' if consistency_score > 60 else 'low'
    }
    
    # Practice recommendations
    recommendations = []
    
    if improvement_wpm < 0:
        recommendations.append("Consider focusing on accuracy over speed to build muscle memory")
    
    if avg_error_rate > 2:
        recommendations.append("Slow down and focus on accuracy - fewer errors will improve overall efficiency")
    
    if consistency_score < 60:
        recommendations.append("Practice at consistent times to improve performance stability")
    
    if best_wpm - worst_wpm > 15:
        recommendations.append(f"Schedule important typing tasks around {best_hour:02d}:00 for best performance")
    
    insights['recommendations'] = recommendations
    
    return insights

@router.get("/analysis/export")
async def export_analysis_data():
    """
    Export processed data for external analysis.
    
    Returns:
        Raw processed data in JSON format
    """
    try:
        processed_data_path = os.path.join(settings.upload_dir, "processed_data.csv")
        if not os.path.exists(processed_data_path):
            raise HTTPException(
                status_code=404,
                detail="No data available. Please upload your typing data first."
            )
        
        df = pd.read_csv(processed_data_path)
        
        # Convert to JSON-serializable format
        data = df.to_dict('records')
        
        return {
            'data': data,
            'exported_at': datetime.now().isoformat(),
            'record_count': len(data)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error exporting data: {str(e)}")
        raise HTTPException(status_code=500, detail="Error exporting data")