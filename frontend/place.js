/* The place chosen on the dashboard, remembered in this browser so every page shows live data for it. */
window.FirelinePlace = (() => {
  const KEY = 'fireline.scenario';
  let current = null;
  try {
    const saved = JSON.parse(localStorage.getItem(KEY));
    if (saved && saved.id && Number.isFinite(saved.lat) && Number.isFinite(saved.lon)) current = saved;
  } catch (_) { /* storage blocked or damaged: the default region is used */ }

  // Endpoints that take a location. Map tiles are worldwide, so they do not.
  const LOCAL = /^\/api\/(environment\/(?!ml\/schema)|satellite\/imagery\/(status|products|metadata))/;

  function showName() {
    document.querySelectorAll('[data-place]').forEach((node) => {
      node.textContent = current ? current.place || current.name : 'Nilgiris';
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', showName); else showName();

  return {
    get: () => current,
    set(scenario) {
      current = scenario;
      try { localStorage.setItem(KEY, JSON.stringify(scenario)); } catch (_) { /* works until the page closes */ }
      showName();
    },
    name: () => (current ? current.place || current.name : 'Nilgiris'),
    url(path) {
      if (!current || !LOCAL.test(path)) return path;
      return `${path}${path.includes('?') ? '&' : '?'}lat=${current.lat.toFixed(3)}&lon=${current.lon.toFixed(3)}`;
    },
  };
})();
