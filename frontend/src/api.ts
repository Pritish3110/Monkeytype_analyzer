import axios, { AxiosResponse } from 'axios';

// Base URL for the backend API
const API_BASE_URL = 'http://localhost:8000';

// Create axios instance with default configuration
const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 10000, // 10 second timeout
  headers: {
    'Content-Type': 'application/json',
  },
});

// Interface for typing statistics data to send to backend
export interface TypingData {
  wpm: number;
  accuracy: number;
  duration: number;
  wordCount: number;
  text: string;
}

// Interface for expected response from the ML model
export interface ModelResponse {
  prediction: number;
  confidence: number;
  feedback: string;
  recommendations?: string[];
  processing_time?: number;
}

/**
 * Submit typing data to the backend for ML model analysis
 * @param typingData - The typing statistics and text data
 * @returns Promise with the model's prediction and feedback
 */
export const submitTypingData = async (
  typingData: TypingData
): Promise<AxiosResponse<ModelResponse>> => {
  try {
    console.log('Submitting typing data to backend:', typingData);
    
    // Make POST request to the /predict endpoint
    const response = await apiClient.post<ModelResponse>('/predict', {
      text: typingData.text,
      wpm: typingData.wpm,
      accuracy: typingData.accuracy,
      duration: typingData.duration,
      word_count: typingData.wordCount, // Backend might expect snake_case
      // Add any additional fields your TensorFlow model might need
      timestamp: new Date().toISOString(),
    });

    console.log('Backend response:', response.data);
    return response;
    
  } catch (error) {
    console.error('Error submitting typing data:', error);
    
    // Handle different types of errors
    if (axios.isAxiosError(error)) {
      if (error.response) {
        // Server responded with error status
        throw new Error(`Server error: ${error.response.status} - ${error.response.data?.message || error.message}`);
      } else if (error.request) {
        // Request was made but no response received
        throw new Error('No response from server. Please check if the backend is running on http://localhost:8000');
      } else {
        // Something else happened
        throw new Error(`Request error: ${error.message}`);
      }
    }
    
    // Re-throw unknown errors
    throw error;
  }
};

/**
 * Health check function to verify backend connectivity
 * @returns Promise<boolean> - true if backend is healthy
 */
export const checkBackendHealth = async (): Promise<boolean> => {
  try {
    const response = await apiClient.get('/health');
    return response.status === 200;
  } catch (error) {
    console.error('Backend health check failed:', error);
    return false;
  }
};

/**
 * Get model information and statistics
 * Optional endpoint if your backend provides model metadata
 */
export const getModelInfo = async (): Promise<AxiosResponse<any>> => {
  try {
    return await apiClient.get('/model/info');
  } catch (error) {
    console.error('Error fetching model info:', error);
    throw error;
  }
};

// Request interceptor for logging
apiClient.interceptors.request.use(
  (config) => {
    console.log(`Making ${config.method?.toUpperCase()} request to ${config.url}`);
    return config;
  },
  (error) => {
    console.error('Request interceptor error:', error);
    return Promise.reject(error);
  }
);

// Response interceptor for error handling
apiClient.interceptors.response.use(
  (response) => {
    return response;
  },
  (error) => {
    if (error.response?.status === 500) {
      console.error('Internal server error - check backend logs');
    } else if (error.response?.status === 404) {
      console.error('Endpoint not found - check API URL');
    }
    return Promise.reject(error);
  }
);

export default apiClient;