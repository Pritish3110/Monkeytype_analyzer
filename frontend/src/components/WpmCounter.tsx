import React from 'react';

interface WpmCounterProps {
  elapsedTime: number; // Time in seconds
  wordCount: number;   // Number of words typed
  isActive: boolean;   // Whether the test is currently active
}

const WpmCounter: React.FC<WpmCounterProps> = ({ elapsedTime, wordCount, isActive }) => {
  // Calculate WPM: (words typed / elapsed time in minutes)
  // Avoid division by zero by setting minimum time to 1 second
  const calculateWPM = (): number => {
    if (elapsedTime === 0 || !isActive) return 0;
    const minutes = Math.max(elapsedTime / 60, 1/60); // Minimum 1 second = 1/60 minute
    return Math.round(wordCount / minutes);
  };

  const wpm = calculateWPM();

  return (
    <div style={{ 
      padding: '10px', 
      backgroundColor: '#f0f0f0', 
      borderRadius: '5px',
      textAlign: 'center',
      margin: '10px 0'
    }}>
      <h3 style={{ margin: '5px 0', color: '#333' }}>
        Current WPM: <span style={{ color: '#007bff', fontSize: '1.2em' }}>{wpm}</span>
      </h3>
      <p style={{ margin: '5px 0', fontSize: '0.9em', color: '#666' }}>
        Words: {wordCount} | Time: {Math.floor(elapsedTime)}s
      </p>
    </div>
  );
};

export default WpmCounter;