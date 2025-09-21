import React from 'react';
import { useLocation, useNavigate, Link } from 'react-router-dom';

interface TypingStats {
  wpm: number;
  accuracy: number;
  duration: number;
  wordCount: number;
  text: string;
}

interface ModelPrediction {
  prediction: number;
  confidence: number;
  feedback: string;
  recommendations?: string[];
}

interface LocationState {
  stats: TypingStats;
  prediction: ModelPrediction;
}

const Results: React.FC = () => {
  const location = useLocation();
  const navigate = useNavigate();

  const state = location.state as LocationState;

  if (!state || !state.stats) {
    return (
      <div
        style={{
          maxWidth: '600px',
          margin: '0 auto',
          padding: '40px 20px',
          textAlign: 'center',
        }}
      >
        <h1 style={{ color: '#dc3545', marginBottom: '20px' }}>
          No Results Available
        </h1>
        <p style={{ fontSize: '1.1em', marginBottom: '30px', color: '#666' }}>
          Please complete a typing test first to see your results.
        </p>
        <Link
          to="/typing-test"
          style={{
            display: 'inline-block',
            padding: '12px 24px',
            backgroundColor: '#007bff',
            color: 'white',
            textDecoration: 'none',
            borderRadius: '5px',
            fontSize: '1.1em',
          }}
        >
          Take Typing Test
        </Link>
      </div>
    );
  }

  const { stats, prediction } = state;

  const getPerformanceLevel = (
    wpm: number
  ): { level: string; color: string; emoji: string } => {
    if (wpm >= 70) return { level: 'Excellent', color: '#28a745', emoji: '🔥' };
    if (wpm >= 50) return { level: 'Good', color: '#007bff', emoji: '👍' };
    if (wpm >= 30) return { level: 'Average', color: '#ffc107', emoji: '👌' };
    if (wpm >= 15) return { level: 'Below Average', color: '#fd7e14', emoji: '📈' };
    return { level: 'Needs Practice', color: '#dc3545', emoji: '💪' };
  };

  const performance = getPerformanceLevel(stats.wpm);

  const retryTest = (): void => {
    navigate('/typing-test');
  };

  return (
    <div style={{ maxWidth: '900px', margin: '0 auto', padding: '20px' }}>
      <h1
        style={{
          textAlign: 'center',
          marginBottom: '30px',
          color: '#333',
          fontSize: '2.5em',
        }}
      >
        🎉 Your Typing Results
      </h1>

      {/* Stats Grid */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
          gap: '20px',
          marginBottom: '30px',
        }}
      >
        {/* WPM */}
        <div
          style={{
            backgroundColor: '#f8f9fa',
            padding: '25px',
            borderRadius: '10px',
            textAlign: 'center',
            border: '2px solid #e9ecef',
          }}
        >
          <h3
            style={{
              margin: '0 0 10px',
              color: performance.color,
              fontSize: '1.8em',
            }}
          >
            {performance.emoji} {stats.wpm} WPM
          </h3>
          <p style={{ margin: 0, color: '#666', fontSize: '1.1em' }}>
            {performance.level}
          </p>
        </div>

        {/* Accuracy */}
        <div
          style={{
            backgroundColor: '#f8f9fa',
            padding: '25px',
            borderRadius: '10px',
            textAlign: 'center',
            border: '2px solid #e9ecef',
          }}
        >
          <h3 style={{ margin: '0 0 10px', color: '#007bff', fontSize: '1.8em' }}>
            📊 {stats.accuracy}%
          </h3>
          <p style={{ margin: 0, color: '#666', fontSize: '1.1em' }}>Accuracy</p>
        </div>

        {/* Duration */}
        <div
          style={{
            backgroundColor: '#f8f9fa',
            padding: '25px',
            borderRadius: '10px',
            textAlign: 'center',
            border: '2px solid #e9ecef',
          }}
        >
          <h3 style={{ margin: '0 0 10px', color: '#28a745', fontSize: '1.8em' }}>
            ⏱️ {Math.floor(stats.duration / 60)}:
            {(stats.duration % 60).toString().padStart(2, '0')}
          </h3>
          <p style={{ margin: 0, color: '#666', fontSize: '1.1em' }}>Duration</p>
        </div>

        {/* Word Count */}
        <div
          style={{
            backgroundColor: '#f8f9fa',
            padding: '25px',
            borderRadius: '10px',
            textAlign: 'center',
            border: '2px solid #e9ecef',
          }}
        >
          <h3 style={{ margin: '0 0 10px', color: '#6f42c1', fontSize: '1.8em' }}>
            📝 {stats.wordCount}
          </h3>
          <p style={{ margin: 0, color: '#666', fontSize: '1.1em' }}>Words Typed</p>
        </div>
      </div>

      {/* AI Model Prediction */}
      {prediction && (
        <div
          style={{
            backgroundColor: '#e3f2fd',
            padding: '25px',
            borderRadius: '10px',
            marginBottom: '30px',
            border: '2px solid #2196f3',
          }}
        >
          <h2
            style={{
              margin: '0 0 20px',
              color: '#1976d2',
              textAlign: 'center',
              fontSize: '1.8em',
            }}
          >
            🤖 AI Model Analysis
          </h2>
          <div style={{ marginBottom: '20px' }}>
            <h3 style={{ color: '#1565c0', marginBottom: '10px' }}>
              Prediction Score: {prediction.prediction || 'N/A'}
            </h3>
            <p style={{ color: '#424242', fontSize: '1.1em', marginBottom: '15px' }}>
              <strong>Confidence:</strong>{' '}
              {prediction.confidence ? `${prediction.confidence}%` : 'N/A'}
            </p>
            <p style={{ color: '#424242', fontSize: '1.1em', lineHeight: '1.6' }}>
              <strong>Feedback:</strong>{' '}
              {prediction.feedback ||
                'Analysis complete! Keep practicing to improve your typing speed and accuracy.'}
            </p>
          </div>
          {prediction.recommendations && prediction.recommendations.length > 0 && (
            <div>
              <h4 style={{ color: '#1565c0', marginBottom: '10px' }}>
                💡 Recommendations:
              </h4>
              <ul style={{ color: '#424242', paddingLeft: '20px' }}>
                {prediction.recommendations.map((rec, index) => (
                  <li key={index} style={{ marginBottom: '5px' }}>
                    {rec}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {/* Performance Insights */}
      <div
        style={{
          backgroundColor: '#fff3cd',
          padding: '25px',
          borderRadius: '10px',
          marginBottom: '30px',
          border: '2px solid #ffc107',
        }}
      >
        <h3 style={{ color: '#856404', margin: '0 0 15px' }}>📈 Performance Insights</h3>
        <div style={{ color: '#856404' }}>
          <p>
            • <strong>Your Speed:</strong> {stats.wpm} WPM places you in the "
            {performance.level}" category
          </p>
          <p>• <strong>Global Average:</strong> Most people type between 35-40 WPM</p>
          <p>• <strong>Professional Level:</strong> 65+ WPM is considered professional typing speed</p>
          <p>
            • <strong>Next Goal:</strong>{' '}
            {stats.wpm < 30
              ? 'Aim for 30+ WPM with consistent practice'
              : stats.wpm < 50
              ? 'Work towards 50+ WPM for good typing speed'
              : stats.wpm < 70
              ? 'Push for 70+ WPM to reach excellent level'
              : 'Outstanding! Consider advanced typing techniques or new challenges'}
          </p>
        </div>
      </div>

      {/* Action Buttons */}
      <div
        style={{
          display: 'flex',
          gap: '20px',
          justifyContent: 'center',
          flexWrap: 'wrap',
          marginTop: '40px',
        }}
      >
        <button
          onClick={retryTest}
          style={{
            padding: '15px 30px',
            fontSize: '1.1em',
            backgroundColor: '#28a745',
            color: 'white',
            border: 'none',
            borderRadius: '8px',
            cursor: 'pointer',
            transition: 'background-color 0.3s',
          }}
          onMouseOver={(e) => (e.currentTarget.style.backgroundColor = '#218838')}
          onMouseOut={(e) => (e.currentTarget.style.backgroundColor = '#28a745')}
        >
          Retry Test
        </button>
      </div>
    </div>
  );
};

export default Results;
