import React from 'react';
import { Link } from 'react-router-dom';

const Home: React.FC = () => {
  return (
    <div style={{ 
      maxWidth: '800px', 
      margin: '0 auto', 
      padding: '40px 20px',
      textAlign: 'center' 
    }}>
      <h1 style={{ fontSize: '2.5em', marginBottom: '20px', color: '#333' }}>
        Welcome to Typing Speed Predictor
      </h1>
      
      <p style={{ 
        fontSize: '1.2em', 
        lineHeight: '1.6', 
        marginBottom: '30px',
        color: '#666',
        maxWidth: '600px',
        margin: '0 auto 30px'
      }}>
        Test your typing speed and get AI-powered predictions about your performance. 
        Our machine learning model analyzes your typing patterns to provide 
        personalized feedback and improvement suggestions.
      </p>

      <div style={{
        backgroundColor: '#f8f9fa',
        padding: '30px',
        borderRadius: '10px',
        marginBottom: '40px'
      }}>
        <h2 style={{ color: '#007bff', marginBottom: '20px' }}>How it works:</h2>
        <div style={{ 
          display: 'grid', 
          gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
          gap: '20px',
          textAlign: 'left'
        }}>
          <div>
            <h3>1. 📝 Type</h3>
            <p>Start typing in our test area and watch your WPM in real-time</p>
          </div>
          <div>
            <h3>2. 🤖 Analyze</h3>
            <p>Our TensorFlow model analyzes your typing patterns</p>
          </div>
          <div>
            <h3>3. 📊 Results</h3>
            <p>Get detailed feedback and performance predictions</p>
          </div>
        </div>
      </div>

      <Link 
        to="/typing-test"
        style={{
          display: 'inline-block',
          padding: '15px 30px',
          backgroundColor: '#007bff',
          color: 'white',
          textDecoration: 'none',
          borderRadius: '5px',
          fontSize: '1.1em',
          transition: 'background-color 0.3s'
        }}
        onMouseOver={(e) => e.currentTarget.style.backgroundColor = '#0056b3'}
        onMouseOut={(e) => e.currentTarget.style.backgroundColor = '#007bff'}
      >
        Start Typing Test →
      </Link>
    </div>
  );
};

export default Home;