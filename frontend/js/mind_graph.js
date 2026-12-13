/**
 * Meridian All-Seeing Eye — Interactive HiDPI Live Knowledge Graph Canvas
 * Renders the real SQLite TemporalMemoryGraph (News -> Themes -> Stocks -> Lessons)
 * in a Swiss-horology concentric astrolabe constellation with animated causal pulses,
 * hover spotlighting, and click-to-inspect node selection.
 */

export class OculusGraphCanvas {
  constructor(canvas, onSelectNode) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onSelectNode = onSelectNode || (() => {});
    this.topology = { nodes: [], edges: [] };
    this.signals = {};
    this.dynamicSet = new Set();
    this.filter = 'all';
    this.layoutNodes = [];
    this.layoutById = new Map();
    this.layoutEdges = [];
    this.hoveredId = null;
    this.selectedId = null;
    this.width = 0;
    this.height = 0;
    this.dpr = window.devicePixelRatio || 1;
    this._raf = null;
    this._t = 0;
    this._visible = false;

    this._bindEvents();
    this._resizeObserver = new ResizeObserver(() => {
      this.resize();
      this._computeLayout();
    });
    if (canvas.parentElement) {
      this._resizeObserver.observe(canvas.parentElement);
    }
    this.resize();
  }

  setVisible(isVisible) {
    this._visible = Boolean(isVisible);
    if (this._visible) {
      this.resize();
      this._computeLayout();
      if (!this._raf) this._loop();
    } else if (this._raf) {
      cancelAnimationFrame(this._raf);
      this._raf = null;
    }
  }

  setFilter(filterMode) {
    this.filter = filterMode || 'all';
    this._computeLayout();
  }

  updateData(topology, signals = {}, dynamicSymbols = []) {
    this.topology = topology && Array.isArray(topology.nodes) ? topology : { nodes: [], edges: [] };
    this.signals = signals || {};
    this.dynamicSet = new Set((dynamicSymbols || []).map((d) => d.symbol));
    this._computeLayout();
  }

  resize() {
    const rect = this.canvas.parentElement
      ? this.canvas.parentElement.getBoundingClientRect()
      : this.canvas.getBoundingClientRect();
    const w = Math.max(320, Math.floor(rect.width));
    const h = Math.max(380, Math.floor(rect.height || 490));
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this.width = w;
    this.height = h;
    this.canvas.width = Math.floor(w * this.dpr);
    this.canvas.height = Math.floor(h * this.dpr);
    this.canvas.style.width = `${w}px`;
    this.canvas.style.height = `${h}px`;
  }

  _bindEvents() {
    this.canvas.addEventListener('mousemove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const hit = this._hitTest(x, y);
      this.hoveredId = hit ? hit.id : null;
      this.canvas.style.cursor = hit ? 'pointer' : 'default';
    });

    this.canvas.addEventListener('mouseleave', () => {
      this.hoveredId = null;
      this.canvas.style.cursor = 'default';
    });

    this.canvas.addEventListener('click', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const hit = this._hitTest(x, y);
      this.selectedId = hit ? hit.id : null;
      if (hit) {
        const connectedEdges = this.layoutEdges.filter((ed) => ed.src === hit.id || ed.dst === hit.id);
        const neighborIds = new Set();
        for (const ed of connectedEdges) {
          neighborIds.add(ed.src === hit.id ? ed.dst : ed.src);
        }
        const neighbors = [...neighborIds]
          .map((id) => this.layoutById.get(id))
          .filter(Boolean);
        this.onSelectNode(hit, neighbors, connectedEdges);
      } else {
        this.onSelectNode(null, [], []);
      }
    });
  }

  _hitTest(x, y) {
    let best = null;
    let bestDist = Infinity;
    for (const n of this.layoutNodes) {
      const dx = x - n.x;
      const dy = y - n.y;
      const dist = Math.hypot(dx, dy);
      const hitR = Math.max(13, n.r + 6);
      if (dist <= hitR && dist < bestDist) {
        best = n;
        bestDist = dist;
      }
    }
    return best;
  }

  _computeLayout() {
    const W = this.width || 720;
    const H = this.height || 490;
    const cx = W * 0.5;
    const cy = H * 0.5;
    const minDim = Math.min(W, H);

    const rawNodes = this.topology.nodes || [];
    const rawEdges = this.topology.edges || [];

    // Filter edges by mode
    let edges = rawEdges;
    if (this.filter === 'causal') {
      edges = rawEdges.filter((e) => e.rel === 'CAUSAL_RIPPLE');
    } else if (this.filter === 'news') {
      edges = rawEdges.filter((e) => e.rel === 'AFFECTS' || e.rel === 'CATEGORY');
    } else if (this.filter === 'trades') {
      edges = rawEdges.filter((e) =>
        ['ON_SYMBOL', 'IN_REGIME', 'DRIVEN_BY', 'APPLIES_TO'].includes(e.rel)
      );
    }

    const activeIds = new Set();
    for (const e of edges) {
      activeIds.add(e.src);
      activeIds.add(e.dst);
    }

    const filteredNodes =
      this.filter === 'all'
        ? rawNodes
        : rawNodes.filter((n) => activeIds.has(n.id));

    // Group nodes into semantic concentric rings
    const themes = filteredNodes.filter((n) => n.type === 'Theme' || n.type === 'Catalyst').slice(0, 12);
    const symbols = filteredNodes.filter((n) => n.type === 'Symbol').slice(0, 22);
    const lessons = filteredNodes
      .filter((n) => n.type === 'Lesson' || n.type === 'TradeEpisode' || n.type === 'Regime')
      .slice(0, 14);
    const news = filteredNodes.filter((n) => n.type === 'NewsEvent').slice(0, 20);

    const placed = [];
    const byId = new Map();

    // Center Oculus Core
    const core = {
      id: '__oculus__',
      type: 'Core',
      label: 'Meridian Oculus',
      props: { total_nodes: this.topology.total_nodes || rawNodes.length, total_edges: this.topology.total_edges || rawEdges.length },
      x: cx,
      y: cy,
      r: 22,
      color: '#D4A853',
      ring: 0,
    };
    placed.push(core);
    byId.set(core.id, core);

    const placeRing = (items, radiusX, radiusY, baseRadius, angleOffset, colorFn) => {
      const count = items.length;
      if (!count) return;
      for (let i = 0; i < count; i++) {
        const item = items[i];
        const angle = angleOffset + (i / count) * Math.PI * 2;
        const x = cx + Math.cos(angle) * radiusX;
        const y = cy + Math.sin(angle) * radiusY;
        const degBoost = Math.min(5, (item.degree || 0) * 0.65);
        const node = {
          ...item,
          x,
          y,
          angle,
          r: baseRadius + degBoost,
          color: colorFn(item),
        };
        placed.push(node);
        byId.set(node.id, node);
      }
    };

    const rx1 = minDim * 0.21;
    const ry1 = minDim * 0.21;
    const rx2 = Math.min(W * 0.36, minDim * 0.37);
    const ry2 = minDim * 0.35;
    const rx3 = Math.min(W * 0.45, minDim * 0.46);
    const ry3 = minDim * 0.44;

    placeRing(themes, rx1, ry1, 8.5, -Math.PI / 2, (n) =>
      n.type === 'Theme' ? '#D4A853' : '#9AA4B2'
    );

    placeRing(symbols, rx2, ry2, 9.5, -Math.PI / 2 + 0.24, (n) => {
      const sym = n.label;
      const sig = this.signals[sym];
      if (sig && sig.composite_score > 10) return '#2EB872';
      if (sig && sig.composite_score < -10) return '#E05252';
      if (this.dynamicSet.has(sym)) return '#D4A853';
      return '#C7CED9';
    });

    const outerItems = [...lessons, ...news].slice(0, 26);
    placeRing(outerItems, rx3, ry3, 5.5, -Math.PI / 2 + 0.12, (n) => {
      if (n.type === 'Lesson') return '#D4A853';
      if (n.type === 'TradeEpisode') return n.props?.won ? '#2EB872' : '#E05252';
      if (n.type === 'NewsEvent') {
        const s = Number(n.props?.sentiment || 0);
        if (s > 0.12) return '#2EB872';
        if (s < -0.12) return '#E05252';
      }
      return '#6B7485';
    });

    // Build visible edges + core-to-theme anchor spokes
    const visibleEdges = [];
    for (const t of themes) {
      visibleEdges.push({
        src: '__oculus__',
        dst: t.id,
        rel: 'OCULUS_LINK',
        weight: 0.7,
        isAnchor: true,
      });
    }
    for (const e of edges) {
      if (byId.has(e.src) && byId.has(e.dst)) {
        visibleEdges.push(e);
      }
    }

    this.layoutNodes = placed;
    this.layoutById = byId;
    this.layoutEdges = visibleEdges;
  }

  _loop() {
    if (!this._visible) return;
    this._t += 0.012;
    this.draw();
    this._raf = requestAnimationFrame(() => this._loop());
  }

  draw() {
    const ctx = this.ctx;
    const W = this.width;
    const H = this.height;
    if (!W || !H) return;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    // 1. Matte obsidian canvas backdrop
    ctx.fillStyle = '#0A0B0D';
    ctx.fillRect(0, 0, W, H);

    const cx = W * 0.5;
    const cy = H * 0.5;
    const minDim = Math.min(W, H);

    // 2. Subtle Swiss-horology concentric astrolabe rings
    const rings = [minDim * 0.21, minDim * 0.35, minDim * 0.44];
    ctx.lineWidth = 1;
    for (let i = 0; i < rings.length; i++) {
      ctx.beginPath();
      ctx.strokeStyle = i === 0 ? 'rgba(212, 168, 83, 0.10)' : 'rgba(255, 255, 255, 0.045)';
      ctx.setLineDash(i === 2 ? [3, 6] : []);
      ctx.ellipse(
        cx,
        cy,
        i === 0 ? minDim * 0.21 : i === 1 ? Math.min(W * 0.36, minDim * 0.37) : Math.min(W * 0.45, minDim * 0.46),
        rings[i],
        0,
        0,
        Math.PI * 2
      );
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Active spotlight set
    const focusId = this.hoveredId || this.selectedId;
    const focusNeighbors = new Set();
    if (focusId) {
      focusNeighbors.add(focusId);
      for (const e of this.layoutEdges) {
        if (e.src === focusId) focusNeighbors.add(e.dst);
        if (e.dst === focusId) focusNeighbors.add(e.src);
      }
    }

    // 3. Draw curved causal edges + animated light pulses
    for (let idx = 0; idx < this.layoutEdges.length; idx++) {
      const e = this.layoutEdges[idx];
      const a = this.layoutById.get(e.src);
      const b = this.layoutById.get(e.dst);
      if (!a || !b) continue;

      const isFocused = !focusId || e.src === focusId || e.dst === focusId;
      const isCausal = e.rel === 'CAUSAL_RIPPLE';
      const isNews = e.rel === 'AFFECTS';
      const isTrade = e.rel === 'ON_SYMBOL' || e.rel === 'APPLIES_TO';

      // Slight curvature toward center for architectural clarity
      const mx = (a.x + b.x) * 0.5 + (cx - (a.x + b.x) * 0.5) * 0.14;
      const my = (a.y + b.y) * 0.5 + (cy - (a.y + b.y) * 0.5) * 0.14;

      let stroke = 'rgba(255, 255, 255, 0.08)';
      if (isCausal) stroke = isFocused ? 'rgba(212, 168, 83, 0.44)' : 'rgba(212, 168, 83, 0.07)';
      else if (isTrade) stroke = isFocused ? 'rgba(46, 184, 114, 0.48)' : 'rgba(46, 184, 114, 0.08)';
      else if (isNews) stroke = isFocused ? 'rgba(156, 163, 175, 0.24)' : 'rgba(156, 163, 175, 0.04)';
      else if (e.isAnchor) stroke = isFocused ? 'rgba(212, 168, 83, 0.18)' : 'rgba(212, 168, 83, 0.04)';
      else if (!isFocused) stroke = 'rgba(255, 255, 255, 0.025)';

      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.quadraticCurveTo(mx, my, b.x, b.y);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = isFocused && (isCausal || isTrade) ? 1.5 : 1;
      ctx.stroke();

      // Animated subtle light pulse along active causal & news edges
      if (isFocused && (isCausal || isTrade || (isNews && idx % 2 === 0))) {
        const speed = isCausal ? 0.42 : 0.28;
        const p = (this._t * speed + idx * 0.17) % 1;
        const inv = 1 - p;
        const px = inv * inv * a.x + 2 * inv * p * mx + p * p * b.x;
        const py = inv * inv * a.y + 2 * inv * p * my + p * p * b.y;
        ctx.beginPath();
        ctx.arc(px, py, isCausal ? 2.4 : 1.9, 0, Math.PI * 2);
        ctx.fillStyle = isCausal ? '#E5BF6E' : isTrade ? '#2EB872' : '#9CA3AF';
        ctx.fill();
      }
    }

    // 4. Draw nodes & crisp labels
    ctx.textBaseline = 'middle';
    for (const n of this.layoutNodes) {
      const isFocused = !focusId || focusNeighbors.has(n.id);
      const isDirect = n.id === this.hoveredId || n.id === this.selectedId;
      const alpha = isFocused ? 1.0 : 0.18;

      ctx.save();
      ctx.globalAlpha = alpha;

      if (n.type === 'Core') {
        // Precision Swiss astrolabe core ring
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r + 5, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(212, 168, 83, 0.30)';
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = '#14171E';
        ctx.fill();
        ctx.strokeStyle = '#D4A853';
        ctx.lineWidth = 1.6;
        ctx.stroke();

        // Inner aperture dot
        ctx.beginPath();
        ctx.arc(n.x, n.y, 5, 0, Math.PI * 2);
        ctx.fillStyle = '#D4A853';
        ctx.fill();
      } else {
        // Promoted hidden-gem gold halo ring
        if (n.type === 'Symbol' && this.dynamicSet.has(n.label)) {
          ctx.beginPath();
          ctx.arc(n.x, n.y, n.r + 4, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(212, 168, 83, 0.65)';
          ctx.lineWidth = 1.25;
          ctx.stroke();
        }
        if (isDirect) {
          ctx.beginPath();
          ctx.arc(n.x, n.y, n.r + 6, 0, Math.PI * 2);
          ctx.strokeStyle = '#F1F3F5';
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = n.type === 'Symbol' ? '#141821' : n.color;
        ctx.fill();
        ctx.strokeStyle = n.color;
        ctx.lineWidth = n.type === 'Symbol' ? 2 : 1;
        ctx.stroke();
      }

      // Crisp labels for Symbols, Themes, Lessons, and hovered nodes
      const showLabel =
        n.type === 'Core' ||
        n.type === 'Symbol' ||
        n.type === 'Theme' ||
        n.type === 'Lesson' ||
        isDirect ||
        (focusId && isFocused && n.type !== 'NewsEvent');

      if (showLabel) {
        let rawText = String(n.label || '');
        if (n.type === 'Theme') {
          rawText = rawText
            .replace(/^Breaking News\s*\(/i, 'News: ')
            .replace(/\)$/, '')
            .replace(/& Enterprise Zero-Trust/i, '')
            .replace(/, Private Credit & FinTech/i, '')
            .trim();
        }
        const text =
          n.type === 'Core'
            ? 'OCULUS'
            : n.type === 'NewsEvent'
              ? rawText.slice(0, 32) + (rawText.length > 32 ? '…' : '')
              : n.type === 'Theme'
                ? rawText.length > 15
                  ? rawText.slice(0, 14) + '…'
                  : rawText
                : rawText.length > 18
                  ? rawText.slice(0, 17) + '…'
                  : rawText;

        ctx.font =
          n.type === 'Symbol' || n.type === 'Core'
            ? '600 10.5px "IBM Plex Mono", monospace'
            : '500 10px "IBM Plex Sans", sans-serif';
        ctx.textAlign = 'center';
        const ly = n.type === 'Core' ? n.y + n.r + 14 : n.y + n.r + 11;

        // Quiet dark backing pill for readability
        const tw = ctx.measureText(text).width + 8;
        ctx.fillStyle = 'rgba(10, 11, 13, 0.82)';
        ctx.fillRect(n.x - tw * 0.5, ly - 7, tw, 14);
        ctx.fillStyle =
          n.type === 'Theme' || n.type === 'Core'
            ? '#E5BF6E'
            : n.type === 'Symbol'
              ? '#F1F3F5'
              : '#9CA3AF';
        ctx.fillText(text, n.x, ly);
      }

      ctx.restore();
    }

    // 5. Subtle legend bottom-left
    const legendY = H - 16;
    const legendItems = [
      { label: 'Causal theme', color: '#D4A853' },
      { label: 'Bullish stock', color: '#2EB872' },
      { label: 'Bearish stock', color: '#E05252' },
      { label: 'News catalyst', color: '#6B7485' },
    ];
    let lx = 14;
    ctx.font = '500 10.5px "IBM Plex Sans", sans-serif';
    ctx.textAlign = 'left';
    for (const li of legendItems) {
      ctx.beginPath();
      ctx.arc(lx + 4, legendY, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = li.color;
      ctx.fill();
      ctx.fillStyle = '#9CA3AF';
      ctx.fillText(li.label, lx + 12, legendY);
      lx += ctx.measureText(li.label).width + 26;
    }

    ctx.restore();
  }
}
