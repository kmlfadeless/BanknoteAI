// Every page: the fixed header's real height (it wraps on small screens), for what sticks below it (style.css).
(() => {
  const header = document.querySelector(".site-header");
  if (!header) return;
  const set = () => document.documentElement.style.setProperty("--header-h", `${header.offsetHeight}px`);
  set();
  new ResizeObserver(set).observe(header);
})();
