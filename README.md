# Typing Performance Analyzer & WPM Predictor

A full-stack web application that analyzes your Monkeytype typing data and uses a custom TensorFlow neural network to predict your future typing speed (WPM) and suggest optimal practice times.

## Features

### Backend (FastAPI + TensorFlow)
- **Custom Neural Network**: Built from scratch (not pre-trained) to predict WPM based on historical data
- **Data Processing**: Automatic parsing of Monkeytype Excel/CSV data with feature extraction
- **Smart Analytics**: WPM trends, accuracy tracking, and typo frequency analysis
- **ML Predictions**: Future WPM predictions with confidence intervals and practice recommendations

### Frontend (React + Tailwind CSS)
- **Interactive Dashboard**: Beautiful charts and visualizations
- **Drag & Drop Upload**: Easy file upload for Monkeytype datasets
- **Real-time Analytics**: Live updating charts and metrics
- **Responsive Design**: Works on desktop and mobile devices

## Project Structure

```
typing-model/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI application entry point
│   │   ├── config.py            # Configuration settings
│   │   └── dependencies.py      # Shared dependencies
│   ├── api/
│   │   ├── __init__.py
│   │   ├── upload.py           # File upload endpoint
│   │   ├── analysis.py         # Data analysis endpoints
│   │   └── predict.py          # ML prediction endpoints
│   ├── models/
│   │   ├── __init__.py
│   │   ├── neural_network.py   # Custom TensorFlow model
│   │   └── schemas.py          # Pydantic models
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── data_processor.py   # Data preprocessing
│   │   └── feature_extractor.py # Feature engineering
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── components/         # React components
│   │   ├── pages/             # Page components
│   │   ├── hooks/             # Custom React hooks
│   │   ├── utils/             # Utility functions
│   │   └── styles/            # Tailwind configurations
│   ├── public/
│   ├── package.json
│   └── Dockerfile
├── data/
│   ├── .gitkeep
│   └── sample_data.csv        # Example dataset format
├── docker-compose.yml
├── .gitignore
└── README.md
```

## Quick Start

### Prerequisites
- Python 3.8+
- Node.js 16+
- Docker (optional)

### Option 1: Manual Setup

#### Backend Setup
```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the backend server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

#### Frontend Setup
```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install

# Start development server
npm start
```

### Option 2: Docker Setup
```bash
# Build and run all services
docker-compose up --build

# Run in detached mode
docker-compose up -d --build
```

## Usage Instructions

### 1. Prepare Your Data
- Export your Monkeytype data as Excel (.xlsx) or CSV (.csv)
- Ensure it contains columns like: timestamp, wpm, accuracy, errors, test_duration
- Place the file in the `data/` folder or use the upload feature

### 2. Upload and Train
- Open the web application (http://localhost:3000)
- Drag and drop your Monkeytype data file
- The system will automatically:
  - Parse and clean your data
  - Extract features (hour, weekday, session length, error rate)
  - Train the neural network model
  - Save the trained model for future use

### 3. View Analytics
- **WPM Trends**: Interactive line chart showing your typing speed over time
- **Accuracy Analysis**: Track your accuracy improvements
- **Typo Heatmap**: Visualize your most common typing errors
- **Performance Insights**: Statistical analysis of your typing patterns

### 4. Get Predictions
- View predicted future WPM with confidence intervals
- Get recommendations for optimal practice times
- See personalized improvement suggestions

## API Endpoints

### `POST /upload`
Upload Monkeytype data file for processing and training.

**Request**: Multipart form with file
**Response**: Processing status and data summary

### `GET /analysis`
Get comprehensive typing performance analysis.

**Response**:
```json
{
  "wpm_trends": [...],
  "accuracy_over_time": [...],
  "typo_frequency": {...},
  "statistics": {...}
}
```

### `GET /predict`
Get WPM predictions and practice recommendations.

**Response**:
```json
{
  "predicted_wpm": 85.5,
  "confidence_interval": [82.1, 88.9],
  "best_practice_time": "10:00 AM",
  "improvement_suggestions": [...]
}
```

## Data Format

Your Monkeytype data should include these columns:
- `timestamp`: Date and time of the typing test
- `wpm`: Words per minute achieved
- `accuracy`: Accuracy percentage (0-100)
- `errors`: Number of errors made
- `test_duration`: Duration of the test in seconds

Example CSV format:
```csv
timestamp,wpm,accuracy,errors,test_duration
2023-01-01 10:30:00,75.2,95.5,3,60
2023-01-01 14:20:00,78.1,96.2,2,60
...
```

## Technology Stack

**Backend:**
- FastAPI (Web framework)
- TensorFlow (Neural network)
- Pandas (Data processing)
- NumPy (Numerical computing)
- Pydantic (Data validation)

**Frontend:**
- React (UI framework)
- Tailwind CSS (Styling)
- Framer Motion (Animations)
- Recharts (Charts and graphs)
- Axios (HTTP client)

**Infrastructure:**
- Docker (Containerization)
- Docker Compose (Multi-container orchestration)

## Model Architecture

The custom neural network includes:
- Input layer with engineered features
- Hidden layers with dropout for regularization
- Output layer for WPM prediction
- Training on temporal patterns and user behavior

Features extracted:
- Hour of day
- Day of week
- Session length
- Error rate
- Historical accuracy
- Time since last session

## Development

### Running Tests
```bash
# Backend tests
cd backend
pytest

# Frontend tests
cd frontend
npm test
```

### Code Formatting
```bash
# Backend
black backend/
isort backend/

# Frontend
npm run format
```

## License

This project is licensed under the MIT License.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Support

For support, please open an issue on GitHub or contact the development team.