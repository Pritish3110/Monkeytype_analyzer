import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import styles from '../styles/Navbar.module.css';

const Navbar: React.FC = () => {
  const location = useLocation();
  const isActive = (path: string) => location.pathname === path;

  return (
    <nav className={styles.navbar}>
      <div className={styles.navContainer}>
        <h1 className={styles.logo}>⚡ Typing Speed Predictor</h1>
        <ul className={styles.navLinks}>
          <li>
            <Link to="/" className={`${styles.navLink} ${isActive('/') ? styles.active : ''}`}>Home</Link>
          </li>
          <li>
            <Link to="/typing-test" className={`${styles.navLink} ${isActive('/typing-test') ? styles.active : ''}`}>Typing Test</Link>
          </li>
          <li>
            <Link to="/results" className={`${styles.navLink} ${isActive('/results') ? styles.active : ''}`}>Results</Link>
          </li>
        </ul>
      </div>
    </nav>
  );
};
export default Navbar;
