import React from 'react';
import { Routes, Route } from 'react-router-dom';
import Navbar from './components/Navbar';
import Home from './pages/Home';
import TypingTest from './pages/TypingTest';
import Results from './pages/Results';
import styles from './styles/App.module.css';

const App: React.FC = () => (
  <div className={styles.app}>
    <Navbar />
    <main className={styles.main}>
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/typing-test" element={<TypingTest />} />
        <Route path="/results" element={<Results />} />
      </Routes>
    </main>
  </div>
);
export default App;
