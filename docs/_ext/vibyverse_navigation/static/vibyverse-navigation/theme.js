/* Shared preference for the website and Furo manuals; no network requests. */
(() => {
  'use strict';
  const root = document.documentElement;
  const media = window.matchMedia('(prefers-color-scheme: dark)');
  const valid = value => value === 'light' || value === 'dark';
  let preference;
  const read = () => {
    try { preference = localStorage.getItem('theme'); } catch { /* Keep this tab's choice. */ }
  };
  const current = () => valid(preference) ? preference : (media.matches ? 'dark' : 'light');
  const apply = () => {
    const mode = current();
    root.dataset.theme = mode;
    root.style.colorScheme = mode;
    if (document.body) document.body.dataset.theme = mode;
    document.querySelectorAll('.vv-theme-toggle').forEach(button => {
      const next = mode === 'dark' ? 'light' : 'dark';
      button.setAttribute('aria-label', `Switch to ${next} theme`);
      button.setAttribute('title', `Switch to ${next} theme`);
      button.querySelector('[data-theme-label]').textContent = next === 'dark' ? 'Dark' : 'Light';
      button.hidden = false;
    });
    document.querySelectorAll('meta[name="theme-color"]').forEach(meta => {
      meta.content = mode === 'dark' ? '#0B1120' : '#FFFFFF';
    });
  };
  read();
  apply(); // Runs in the head, before first paint.
  window.VibyverseTheme = { apply };
  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('.vv-theme-toggle').forEach(button => {
      button.addEventListener('click', () => {
        preference = current() === 'dark' ? 'light' : 'dark';
        try { localStorage.setItem('theme', preference); } catch { /* Storage may be blocked. */ }
        apply();
      });
    });
    root.classList.add('vv-theme-ready');
    apply();
  }, { once: true });
  media.addEventListener('change', () => { if (!valid(preference)) apply(); });
  window.addEventListener('storage', event => {
    if (event.key === 'theme' || event.key === null) { read(); apply(); }
  });
  window.addEventListener('pageshow', () => { read(); apply(); });
})();
