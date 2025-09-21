import React, { useState, useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import WpmCounter from '../components/WpmCounter';
import { submitTypingData } from '../api';

interface TypingStats {
  wpm: number;
  accuracy: number;
  duration: number;
  wordCount: number;
  text: string;
}

const TypingTest: React.FC = () => {
  const [text, setText] = useState<string>('');
  const [isTestActive, setIsTestActive] = useState<boolean>(false);
  const [startTime, setStartTime] = useState<number | null>(null);
  const [elapsedTime, setElapsedTime] = useState<number>(0);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const navigate = useNavigate();

  // Sample text for typing practice
  const sampleText = "The quick brown fox jumps over the lazy dog. This pangram contains every letter of the alphabet at least once. It is commonly used for testing typewriters, computer keyboards, and font displays. The phrase has been used since the late 19th century and remains popular today for typing exercises and speed tests.";

  // Count words in text (split by whitespace and filter empty strings)
  const getWordCount = (inputText: string): number => {
    return inputText.trim().split(/\s+/).filter(word => word.length > 0).length;
  };

  // Start the typing test
  const startTest = (): void => {
    setIsTestActive(true);
    setStartTime(Date.now());
    setElapsedTime(0);
    setText('');
    
    // Focus on textarea
    if (textareaRef.current) {
      textareaRef.current.focus();
    }
    
    // Start timer
    timerRef.current = setInterval(() => {
      setElapsedTime(prev => prev + 1);
    }, 1000);
  };

  // Stop the test
  const stopTest = (): void => {
    setIsTestActive(false);
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  // Handle text input
  const handleTextChange = (e: React.ChangeEvent<HTMLTextAreaElement>): void => {
    if (isTestActive) {
      setText(e.target.value);
    }
  };

  // Submit typing data to backend
  const handleSubmit = async (): Promise<void> => {
    if (!text.trim() || !startTime) {
      alert('Please complete some typing before submitting!');
      return;
    }

    stopTest();
    setIsSubmitting(true);

    try {
      const wordCount = getWordCount(text);
      const duration = elapsedTime;
      const wpm = duration > 0 ? Math.round((wordCount / duration) * 60) : 0;
      
      // Calculate accuracy (simplified - comparing with sample text)
      const accuracy = Math.min(100, (text.length / sampleText.length) * 100);

      const typingStats: TypingStats = {
        wpm,
        accuracy: Math.round(accuracy),
        duration,
        wordCount,
        text
      };

      // Call API
      const response = await submitTypingData(typingStats);
      
      // Navigate to results page with data
      navigate('/results', { 
        state: { 
          stats: typingStats, 
          prediction: response.data 
        } 
      });
    } catch (error) {
      console.error('Error submitting typing data:', error);
      alert('Failed to submit data. Please try again.');
    } finally {
      setIsSubmitting(false);
    }
  };

  // Cleanup timer on component unmount
  useEffect(() => {
    return () => {
      if (timerRef.current) {
        clearInterval(timerRef.current);
      }
    };
  }, []);

  return (
    <div style={{ maxWidth: '900px', margin: '0 auto', padding: '20px' }}>
      <h1 style={{ textAlign: 'center', marginBottom: '30px', color: '#333' }}>
        Typing Speed Test
      </h1>

      {/* Sample text to type */}
      <div style={{
        backgroundColor: '#f8f9fa',
        padding: '20px',
        borderRadius: '10px',
        marginBottom: '20px',
        border: '2px solid #e9ecef'
      }}>
        <h3 style={{ marginTop: 0, color: '#495057' }}>Sample Text:</h3>
        <p style={{ 
          fontSize: '1.1em', 
          lineHeight: '1.6', 
          margin: '10px 0 0',
          color: '#212529'
        }}>
          {sampleText}
        </p>
      </div>

      {/* WPM Counter - only show when test is active */}
      {isTestActive && (
        <WpmCounter 
          elapsedTime={elapsedTime}
          wordCount={getWordCount(text)}
          isActive={isTestActive}
        />
      )}

      {/* Typing area */}
      <div style={{ marginBottom: '20px' }}>
        <textarea
          ref={textareaRef}
          value={text}
          onChange={handleTextChange}
          placeholder={isTestActive ? "Start typing here..." : "Click 'Start Test' to begin typing"}
          disabled={!isTestActive}
          style={{
            width: '100%',
            height: '200px',
            padding: '15px',
            fontSize: '1.1em',
            lineHeight: '1.5',
            border: '2px solid #ced4da',
            borderRadius: '8px',
            resize: 'vertical',
            fontFamily: 'monospace',
            backgroundColor: isTestActive ? 'white' : '#f8f9fa'
          }}
        />
      </div>

      {/* Control buttons */}
      <div style={{ 
        display: 'flex', 
        gap: '15px', 
        justifyContent: 'center',
        flexWrap: 'wrap'
      }}>
        {!isTestActive ? (
          <button
            onClick={startTest}
            style={{
              padding: '12px 24px',
              fontSize: '1.1em',
              backgroundColor: '#28a745',
              color: 'white',
              border: 'none',
              borderRadius: '5px',
              cursor: 'pointer',
              transition: 'background-color 0.3s'
            }}
            onMouseOver={(e) => e.currentTarget.style.backgroundColor = '#218838'}
            onMouseOut={(e) => e.currentTarget.style.backgroundColor = '#28a745'}
          >
            🚀 Start Test
          </button>
        ) : (
          <>
            <button
              onClick={stopTest}
              style={{
                padding: '12px 24px',
                fontSize: '1.1em',
                backgroundColor: '#dc3545',
                color: 'white',
                border: 'none',
                borderRadius: '5px',
                cursor: 'pointer'
              }}
            >
              ⏹️ Stop Test
            </button>
            
            <button
              onClick={handleSubmit}
              disabled={isSubmitting || !text.trim()}
              style={{
                padding: '12px 24px',
                fontSize: '1.1em',
                backgroundColor: isSubmitting ? '#6c757d' : '#007bff',
                color: 'white',
                border: 'none',
                borderRadius: '5px',
                cursor: isSubmitting ? 'not-allowed' : 'pointer',
                opacity: isSubmitting || !text.trim() ? 0.6 : 1
              }}
            >
              {isSubmitting ? '📤 Submitting...' : '📊 Submit for Analysis'}
            </button>
          </>
        )}
      </div>

      {/* Instructions */}
      <div style={{
        marginTop: '30px',
        padding: '20px',
        backgroundColor: '#e3f2fd',
        borderRadius: '8px',
        borderLeft: '4px solid #2196f3'
      }}>
        <h4 style={{ margin: '0 0 10px', color: '#1976d2' }}>Instructions:</h4>
        <ul style={{ margin: 0, paddingLeft: '20px', color: '#424242' }}>
          <li>Click "Start Test" to begin the typing test</li>
          <li>Type the sample text as accurately as possible</li>
          <li>Your WPM will be calculated in real-time</li>
          <li>Click "Submit for Analysis" when ready for AI feedback</li>
        </ul>
      </div>
    </div>
  );
};

export default TypingTest;