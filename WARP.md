# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Common Development Commands

### Backend Development (FastAPI + TensorFlow)
```powershell
# Navigate to backend and setup virtual environment
cd backend
python -m venv venv
.\venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Start the FastAPI development server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend Development (React + TypeScript)
```powershell
# Navigate to frontend and install dependencies
cd frontend
npm install

# Start the React development server
npm start

# Run tests
npm test

# Build for production
npm run build

# Format code
npm run format

# Lint code
npm run lint
```

### Docker Development
```powershell
# Build and run all services
docker-compose up --build

# Run in detached mode
docker-compose up -d --build

# Stop services
docker-compose down

# View logs
docker-compose logs -f [service_name]
```

### Backend Testing and Code Quality
```powershell
cd backend
# Run tests
pytest

# Format code
black .
isort .

# Lint code
flake8
```

### Running Individual Tests
```powershell
# Backend - run specific test file
cd backend
pytest tests/test_neural_network.py

# Frontend - run specific test file
cd frontend
npm test -- --testPathPattern=FileUpload
```

## Code Architecture

### High-Level Architecture
This is a full-stack typing performance analyzer with ML prediction capabilities:

- **Backend**: FastAPI REST API with custom TensorFlow neural network
- **Frontend**: React SPA with TypeScript and Tailwind CSS
- **ML Pipeline**: Custom LSTM model for WPM prediction based on historical patterns
- **Data Flow**: File upload → preprocessing → feature extraction → model training → predictions

### Backend Architecture (FastAPI + TensorFlow)

#### Core Components
1. **FastAPI Application** (`app/main.py`):
   - Main entry point with lifespan management
   - CORS middleware for frontend communication
   - API router registration and global exception handling
   - Health check endpoints

2. **API Routes** (`api/`):
   - `upload.py`: File upload and data ingestion
   - `analysis.py`: Data analysis and visualization endpoints
   - `predict.py`: ML prediction endpoints

3. **Custom Neural Network** (`models/neural_network.py`):
   - **WPMPredictor class**: Custom LSTM-based model for typing speed prediction
   - **Architecture**: 3-layer LSTM (128→64→32 units) + Dense layers with dropout
   - **Features**: Monte Carlo Dropout for uncertainty estimation
   - **Training**: Early stopping, learning rate reduction, model checkpointing

4. **Data Processing** (`utils/data_processor.py`):
   - **DataProcessor class**: Handles Monkeytype data preprocessing
   - **Feature Engineering**: Time-based features, rolling statistics, performance trends
   - **Sequence Preparation**: Creates time-series sequences for LSTM training
   - **Data Validation**: Cleans and validates typing performance data

#### ML Model Details
- **Input Features**: 21 engineered features including time patterns, rolling averages, improvement trends
- **Sequence Length**: Uses past 10 sessions for prediction
- **Prediction**: Next session WPM with 95% confidence intervals
- **Training**: Automatic scaling, train/validation split, performance metrics

### Frontend Architecture (React + TypeScript)

#### Core Components
- **App.tsx**: Main application with React Router setup
- **Pages**: HomePage, DashboardPage, AnalysisPage, PredictionsPage
- **Components**: Reusable UI components including FileUpload
- **Styling**: Tailwind CSS with custom configurations

#### Key Libraries
- **React Router**: Client-side routing
- **Recharts**: Data visualization and charts
- **Framer Motion**: Animations and transitions
- **React Hot Toast**: Notification system
- **Axios**: HTTP client for API communication

### Data Pipeline
1. **Upload**: User uploads Monkeytype CSV/Excel data via drag-and-drop
2. **Preprocessing**: DataProcessor cleans and validates data
3. **Feature Engineering**: Extracts time-based and performance features
4. **Sequence Creation**: Prepares LSTM input sequences
5. **Model Training**: Custom neural network trains on sequences
6. **Predictions**: Model generates WPM predictions with confidence intervals
7. **Visualization**: Frontend displays analytics and predictions

## Development Guidelines

### Backend Development
- **Configuration**: All settings managed via `app/config.py` with environment variable support
- **Logging**: Structured logging throughout application with appropriate log levels
- **Error Handling**: Global exception handler with proper HTTP status codes
- **Model Persistence**: Models saved to `saved_models/` with metadata in joblib format
- **Data Validation**: Pydantic schemas for request/response validation

### Frontend Development
- **TypeScript**: Strict type checking enabled
- **Component Structure**: Functional components with hooks
- **State Management**: Local state with React hooks, API communication via Axios
- **Styling**: Tailwind CSS utility-first approach
- **Testing**: React Testing Library for component tests

### Data Processing Notes
- **Required Columns**: timestamp, wpm, accuracy, errors
- **Feature Engineering**: 21 features including temporal patterns and rolling statistics
- **Sequence Length**: 10 past sessions used for LSTM input
- **Data Validation**: Filters invalid WPM (0-300), accuracy (0-100%), and negative errors

### Model Training
- **Architecture**: LSTM-based neural network with dropout regularization
- **Training**: Early stopping and learning rate scheduling
- **Evaluation**: MSE, MAE, and R² metrics on test set
- **Uncertainty**: Monte Carlo Dropout for prediction confidence intervals

## File Structure Notes
- **Backend**: Modular structure with separate API routes, models, and utilities
- **Frontend**: Standard React project structure with TypeScript
- **Data**: Sample data in `data/` directory, uploaded files processed there
- **Models**: Trained models saved in `saved_models/` and `model_weights/`
- **Configuration**: Docker Compose for development environment setup