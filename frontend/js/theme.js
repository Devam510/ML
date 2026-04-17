// frontend/js/theme.js
// Dark / Light mode — persisted in localStorage

const THEME_KEY = 'oncoscan_theme';

export const Theme = {
  current: () => document.documentElement.getAttribute('data-theme') || 'light',

  apply(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(THEME_KEY, theme);
    const btn = document.getElementById('theme-btn');
    if (btn) btn.textContent = theme === 'dark' ? '☀️' : '🌙';
  },

  init() {
    const saved = localStorage.getItem(THEME_KEY) || 'light';
    this.apply(saved);
  },

  toggle() {
    this.apply(this.current() === 'dark' ? 'light' : 'dark');
  },
};
