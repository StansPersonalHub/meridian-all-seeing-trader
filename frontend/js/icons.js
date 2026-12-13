/**
 * Meridian Quantitative Trading Desk — Crisp 16px stroke-1.5 inline SVG icon system.
 * Zero emojis anywhere in the interface.
 */

const BASE_ATTRS =
  'viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"';

const PATHS = {
  activity: '<polyline points="1.5 8 4.2 8 6 3 9.2 13 11.2 8 14.5 8"/>',
  trendingUp: '<polyline points="14.5 4.5 9.2 9.8 6.2 6.8 1.5 11.5"/><polyline points="10.8 4.5 14.5 4.5 14.5 8.2"/>',
  trendingDown: '<polyline points="14.5 11.5 9.2 6.2 6.2 9.2 1.5 4.5"/><polyline points="10.8 11.5 14.5 11.5 14.5 7.8"/>',
  newspaper:
    '<path d="M2.5 3h9a1 1 0 0 1 1 1v8a1.5 1.5 0 0 1-1.5 1.5h-7A1.5 1.5 0 0 1 2.5 12V3z"/><path d="M12.5 6h1a1 1 0 0 1 1 1v4.5a2 2 0 0 1-2 2"/><line x1="5" y1="6" x2="10" y2="6"/><line x1="5" y1="8.7" x2="10" y2="8.7"/><line x1="5" y1="11.2" x2="8" y2="11.2"/>',
  layers:
    '<polygon points="8 2 14 5.2 8 8.4 2 5.2 8 2"/><polyline points="2 8.2 8 11.4 14 8.2"/><polyline points="2 11.1 8 14.3 14 11.1"/>',
  flask:
    '<path d="M6 2h4"/><path d="M6.8 2v4.1L3.1 12.2A1.2 1.2 0 0 0 4.1 14h7.8a1.2 1.2 0 0 0 1-1.8L9.2 6.1V2"/><line x1="4.8" y1="10.2" x2="11.2" y2="10.2"/>',
  bookOpen:
    '<path d="M1.5 3.5h4.3a2.2 2.2 0 0 1 2.2 2.2v7.8a1.6 1.6 0 0 0-1.6-1.6H1.5V3.5z"/><path d="M14.5 3.5h-4.3A2.2 2.2 0 0 0 8 5.7v7.8a1.6 1.6 0 0 1 1.6-1.6h4.9V3.5z"/>',
  shield: '<path d="M8 1.8L2.8 4v3.8c0 3.2 2.2 5.4 5.2 6.4 3-1 5.2-3.2 5.2-6.4V4L8 1.8z"/>',
  power: '<path d="M8 2v5.5"/><path d="M11.6 4.2a5.5 5.5 0 1 1-7.2 0"/>',
  alertTriangle:
    '<path d="M7.13 2.5a1 1 0 0 1 1.74 0l5.2 9A1 1 0 0 1 13.2 13H2.8a1 1 0 0 1-.87-1.5l5.2-9z"/><line x1="8" y1="6.3" x2="8" y2="9.1"/><circle cx="8" cy="11.1" r="0.5" fill="currentColor" stroke="none"/>',
  x: '<line x1="4" y1="4" x2="12" y2="12"/><line x1="12" y1="4" x2="4" y2="12"/>',
  refresh:
    '<path d="M13.5 8a5.5 5.5 0 1 1-1.4-3.7"/><polyline points="13.5 2.5 13.5 5.8 10.2 5.8"/>',
  download:
    '<path d="M8 2.2v7.6"/><polyline points="4.8 7 8 10.2 11.2 7"/><path d="M2.5 11.8v1.2a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-1.2"/>',
  sliders:
    '<line x1="2.5" y1="4.5" x2="13.5" y2="4.5"/><circle cx="5.5" cy="4.5" r="1.4" fill="#111317"/><line x1="2.5" y1="8" x2="13.5" y2="8"/><circle cx="10.5" cy="8" r="1.4" fill="#111317"/><line x1="2.5" y1="11.5" x2="13.5" y2="11.5"/><circle cx="6.8" cy="11.5" r="1.4" fill="#111317"/>',
  arrowUpRight: '<line x1="4.2" y1="11.8" x2="11.8" y2="4.2"/><polyline points="6 4.2 11.8 4.2 11.8 10"/>',
  check: '<polyline points="3 8.3 6.3 11.6 13 4.6"/>',
  pause: '<rect x="3.8" y="3" width="3" height="10" rx="0.6"/><rect x="9.2" y="3" width="3" height="10" rx="0.6"/>',
  play: '<polygon points="4.5 3 13 8 4.5 13 4.5 3"/>',
  search: '<circle cx="7.2" cy="7.2" r="4.5"/><line x1="10.6" y1="10.6" x2="13.8" y2="13.8"/>',
  chevronDown: '<polyline points="4 6.2 8 10.2 12 6.2"/>',
  chevronUp: '<polyline points="4 9.8 8 5.8 12 9.8"/>',
  eye: '<path d="M1.5 8s2.4-4.2 6.5-4.2S14.5 8 14.5 8s-2.4 4.2-6.5 4.2S1.5 8 1.5 8z"/><circle cx="8" cy="8" r="2.1"/>',
  clock: '<circle cx="8" cy="8" r="5.8"/><polyline points="8 4.8 8 8 10.3 9.4"/>',
  shieldCheck:
    '<path d="M8 1.8L2.8 4v3.8c0 3.2 2.2 5.4 5.2 6.4 3-1 5.2-3.2 5.2-6.4V4L8 1.8z"/><polyline points="5.6 8.1 7.2 9.7 10.6 6.3"/>',
  cpu: '<rect x="4" y="4" width="8" height="8" rx="1.2"/><rect x="6.3" y="6.3" width="3.4" height="3.4" rx="0.4"/><line x1="6" y1="1.8" x2="6" y2="4"/><line x1="10" y1="1.8" x2="10" y2="4"/><line x1="6" y1="12" x2="6" y2="14.2"/><line x1="10" y1="12" x2="10" y2="14.2"/><line x1="1.8" y1="6" x2="4" y2="6"/><line x1="1.8" y1="10" x2="4" y2="10"/><line x1="12" y1="6" x2="14.2" y2="6"/><line x1="12" y1="10" x2="14.2" y2="10"/>',
  fileText:
    '<path d="M4 2h5.2L12.5 5.3V13a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V3a1 1 0 0 1 1-1z"/><polyline points="9 2 9 5.5 12.5 5.5"/><line x1="5.5" y1="8.2" x2="10.5" y2="8.2"/><line x1="5.5" y1="10.8" x2="9" y2="10.8"/>',
  checkCircle: '<circle cx="8" cy="8" r="5.8"/><polyline points="5.4 8.2 7.2 10 10.8 6.2"/>',
  lock: '<rect x="3.2" y="7.2" width="9.6" height="6.5" rx="1.2"/><path d="M5.2 7.2V5.2a2.8 2.8 0 0 1 5.6 0v2"/>',
  fileSearch:
    '<path d="M4 2h5.2L12.5 5.3V7.5"/><path d="M9 2v3.5h3.5"/><path d="M8.5 14H4a1 1 0 0 1-1-1V3a1 1 0 0 1 1-1"/><circle cx="10.8" cy="11.2" r="2.2"/><line x1="12.4" y1="12.8" x2="14.2" y2="14.6"/>',
  building:
    '<rect x="3" y="2.2" width="10" height="11.6" rx="1"/><line x1="6" y1="5.2" x2="7.2" y2="5.2"/><line x1="8.8" y1="5.2" x2="10" y2="5.2"/><line x1="6" y1="8" x2="7.2" y2="8"/><line x1="8.8" y1="8" x2="10" y2="8"/><path d="M6.8 13.8V11h2.4v2.8"/>',
  target:
    '<circle cx="8" cy="8" r="5.8"/><circle cx="8" cy="8" r="3.1"/><circle cx="8" cy="8" r="0.8" fill="currentColor" stroke="none"/>',
  network:
    '<circle cx="8" cy="3.2" r="1.6"/><circle cx="3.2" cy="12.2" r="1.6"/><circle cx="12.8" cy="12.2" r="1.6"/><line x1="7.1" y1="4.6" x2="4.1" y2="10.8"/><line x1="8.9" y1="4.6" x2="11.9" y2="10.8"/><line x1="4.8" y1="12.2" x2="11.2" y2="12.2"/>',
  externalLink:
    '<path d="M12.5 8.8v3.7a1 1 0 0 1-1 1h-8a1 1 0 0 1-1-1v-8a1 1 0 0 1 1-1h3.7"/><polyline points="9.8 2.5 13.5 2.5 13.5 6.2"/><line x1="7.2" y1="8.8" x2="13.5" y2="2.5"/>',
  radar:
    '<circle cx="8" cy="8" r="6"/><circle cx="8" cy="8" r="3.2"/><line x1="8" y1="8" x2="12.2" y2="3.8"/><circle cx="8" cy="8" r="0.8" fill="currentColor" stroke="none"/>',
  gitBranch:
    '<circle cx="4.2" cy="3.5" r="1.5"/><circle cx="4.2" cy="12.5" r="1.5"/><circle cx="11.8" cy="6" r="1.5"/><line x1="4.2" y1="5" x2="4.2" y2="11"/><path d="M11.8 7.5c0 2.5-2 3.5-7.6 3.5"/>',
  plus: '<line x1="8" y1="3.2" x2="8" y2="12.8"/><line x1="3.2" y1="8" x2="12.8" y2="8"/>',
};

/**
 * Returns an inline SVG markup string for the requested icon.
 * @param {keyof typeof PATHS} name
 * @param {number} [size=16]
 * @param {string} [className='']
 * @returns {string}
 */
export function icon(name, size = 16, className = '') {
  const body = PATHS[name] || '';
  const cls = className ? ` class="m-icon ${className}"` : ' class="m-icon"';
  return `<svg width="${size}" height="${size}" ${BASE_ATTRS}${cls}>${body}</svg>`;
}

export const ICONS = Object.fromEntries(
  Object.keys(PATHS).map((key) => [key, icon(key, 16)])
);
