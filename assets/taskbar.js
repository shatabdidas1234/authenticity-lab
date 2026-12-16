(function() {
  const doc = window.parent.document;
  const win = window.parent;
  function updateScroll() {
    const bar = doc.querySelector('.st-key-floating_taskbar');
    if (!bar) return;
    const scroller = doc.querySelector('[data-testid="stMain"]') || doc.querySelector('[data-testid="stAppViewContainer"]');
    const y = Math.max(win.scrollY || 0, doc.documentElement.scrollTop || 0, scroller ? scroller.scrollTop : 0);
    bar.classList.toggle('scrolled', y > 20);
  }
  win.addEventListener('scroll', updateScroll, { passive: true });
  const scroller = doc.querySelector('[data-testid="stMain"]') || doc.querySelector('[data-testid="stAppViewContainer"]');
  if (scroller) scroller.addEventListener('scroll', updateScroll, { passive: true });
  updateScroll();
})();
