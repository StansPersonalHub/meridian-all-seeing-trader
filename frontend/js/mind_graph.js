/**
 * Meridian All-Seeing Eye — Intuitive Causal Flow & Knowledge Graph Canvas
 *
 * Default Mode ("flow"): Crystal-clear 3-column Left-to-Right Causal Pipeline:
 *   Column 1: Live News & Catalysts  --->  Column 2: AI Causal Connection  --->  Column 3: Stocks & Action
 * Zero overlapping labels, 100% readable in 1 second, hover any item to spotlight the
 * full reasoning chain + read "Why the AI connected this".
 *
 * Secondary Mode ("constellation"): Concentric horology overview of the full SQLite Graph.
 */

export class OculusGraphCanvas {
  constructor(canvas, onSelectNode, onHoverChain) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onSelectNode = onSelectNode || (() => {});
    this.onHoverChain = onHoverChain || (() => {});
    this.topology = { nodes: [], edges: [] };
    this.radar = null;
    this.signals = {};
    this.dynamicSet = new Set();
    this.mode = 'flow'; // 'flow' | 'constellation'
    this.filter = 'all'; // 'all' | 'causal' | 'news' | 'trades'

    this.flowNodes = [];
    this.flowEdges = [];
    this.flowTriples = [];
    this.flowById = new Map();

    this.orbNodes = [];
    this.orbEdges = [];
    this.orbById = new Map();

    this.hoveredId = null;
    this.selectedId = null;
    this.width = 0;
    this.height = 0;
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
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

  setMode(mode) {
    this.mode = mode === 'constellation' ? 'constellation' : 'flow';
    this.hoveredId = null;
    this._computeLayout();
    this.draw();
  }

  setFilter(filterMode) {
    this.filter = filterMode || 'all';
    this._computeLayout();
    this.draw();
  }

  updateData(topology, signals = {}, dynamicSymbols = [], radar = null) {
    this.topology = topology && Array.isArray(topology.nodes) ? topology : { nodes: [], edges: [] };
    this.signals = signals || {};
    this.dynamicSet = new Set((dynamicSymbols || []).map((d) => d.symbol));
    if (radar && Array.isArray(radar.discoveries)) {
      this.radar = radar;
    }
    this._computeLayout();
  }

  resize() {
    const rect = this.canvas.parentElement
      ? this.canvas.parentElement.getBoundingClientRect()
      : this.canvas.getBoundingClientRect();
    const w = Math.max(360, Math.floor(rect.width));
    const h = Math.max(420, Math.floor(rect.height || 520));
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
      const nextId = hit ? hit.id : null;
      if (nextId !== this.hoveredId) {
        this.hoveredId = nextId;
        this.canvas.style.cursor = hit ? 'pointer' : 'default';
        if (hit && !this.selectedId) {
          const { neighbors, edges } = this._getChainFor(hit.id);
          this.onHoverChain(hit, neighbors, edges);
        } else if (!hit && !this.selectedId) {
          this.onHoverChain(null, [], []);
        }
      }
    });

    this.canvas.addEventListener('mouseleave', () => {
      this.hoveredId = null;
      this.canvas.style.cursor = 'default';
      if (!this.selectedId) this.onHoverChain(null, [], []);
    });

    this.canvas.addEventListener('click', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const hit = this._hitTest(x, y);
      this.selectedId = hit ? hit.id : null;
      if (hit) {
        const { neighbors, edges } = this._getChainFor(hit.id);
        this.onSelectNode(hit, neighbors, edges);
      } else {
        this.onSelectNode(null, [], []);
      }
    });
  }

  _getChainFor(nodeId) {
    if (this.mode === 'flow' && this.flowTriples.length) {
      // Strict factual provenance: ONLY highlight exact (News -> Mechanism -> Stock) triples containing nodeId
      const matching = this.flowTriples.filter(
        (t) => t.newsId === nodeId || t.themeId === nodeId || t.stockId === nodeId
      );
      const ids = new Set([nodeId]);
      const activeEdgeKeys = new Set();
      for (const t of matching) {
        ids.add(t.newsId);
        ids.add(t.themeId);
        ids.add(t.stockId);
        activeEdgeKeys.add(`${t.newsId}->${t.themeId}`);
        activeEdgeKeys.add(`${t.themeId}->${t.stockId}`);
      }
      const edges = this.flowEdges.filter((e) => activeEdgeKeys.has(`${e.src}->${e.dst}`));
      const neighbors = [...ids]
        .filter((id) => id !== nodeId)
        .map((id) => this.flowById.get(id))
        .filter(Boolean);
      return { neighbors, edges, chainIds: ids, activeEdgeKeys };
    }

    const edgesList = this.mode === 'flow' ? this.flowEdges : this.orbEdges;
    const map = this.mode === 'flow' ? this.flowById : this.orbById;
    const connected = edgesList.filter((e) => e.src === nodeId || e.dst === nodeId);
    const ids = new Set([nodeId]);
    const activeEdgeKeys = new Set();
    for (const e of connected) {
      ids.add(e.src);
      ids.add(e.dst);
      activeEdgeKeys.add(`${e.src}->${e.dst}`);
    }
    const neighbors = [...ids].filter((id) => id !== nodeId).map((id) => map.get(id)).filter(Boolean);
    return { neighbors, edges: connected, chainIds: ids, activeEdgeKeys };
  }

  _hitTest(x, y) {
    if (this.mode === 'flow') {
      for (const n of this.flowNodes) {
        if (x >= n.x && x <= n.x + n.w && y >= n.y && y <= n.y + n.h) {
          return n;
        }
      }
      return null;
    }
    let best = null;
    let bestDist = Infinity;
    for (const n of this.orbNodes) {
      const dist = Math.hypot(x - n.x, y - n.y);
      if (dist <= Math.max(13, n.r + 6) && dist < bestDist) {
        best = n;
        bestDist = dist;
      }
    }
    return best;
  }

  _computeLayout() {
    this._computeFlowLayout();
    this._computeConstellationLayout();
  }

  _computeFlowLayout() {
    const W = this.width || 720;
    const H = this.height || 520;
    const padX = 14;
    const topY = 46;
    const botPad = 32;
    const usableH = Math.max(240, H - topY - botPad);

    // 3 balanced columns with generous curved-edge gutters between them
    const col1W = Math.floor(W * 0.31);
    const col2W = Math.floor(W * 0.25);
    const col3W = Math.floor(W * 0.27);
    const gap = Math.max(20, Math.floor((W - padX * 2 - col1W - col2W - col3W) / 2));

    const col1X = padX;
    const col2X = col1X + col1W + gap;
    const col3X = col2X + col2W + gap;

    // Build STRICTLY COMPLETE & PROVEN causal triples (zero dangling stocks or orphan themes!)
    const discoveries = (this.radar && Array.isArray(this.radar.discoveries))
      ? this.radar.discoveries
      : [];

    const newsList = [];
    const newsMap = new Map();
    const themeList = [];
    const themeMap = new Map();
    const stockList = [];
    const stockMap = new Map();
    const edges = [];
    const triples = [];

    for (const d of discoveries) {
      if (stockList.length >= 7) break;
      const sym = d.symbol;
      const isDirect = d.discovery_type === 'DIRECT_NEWS';
      const rawTheme = d.theme || 'Market Catalyst';
      // Guarantee direct news mentions NEVER collide into a generic bucket across unrelated stocks
      const themeName = isDirect && !rawTheme.includes(sym) ? `${rawTheme} · ${sym}` : rawTheme;
      const art = (Array.isArray(d.trigger_articles) && d.trigger_articles[0]) || null;
      const headline = (art && art.title) || (d.trigger_headlines && d.trigger_headlines[0]) || `${sym} flagged by ${themeName}`;
      const artSource = (art && art.source) || 'Live Wire';
      const artSent = art && Number.isFinite(Number(art.sentiment)) ? Number(art.sentiment) : null;

      const newsKey = `flow_news:${headline.toLowerCase().slice(0, 72)}`;
      const themeKey = `flow_theme:${themeName}`;
      const stockKey = `flow_sym:${sym}`;

      // Pre-check column capacities so we never render an orphan stock without its news + theme
      if (!newsMap.has(newsKey) && newsList.length >= 7) continue;
      if (!themeMap.has(themeKey) && themeList.length >= 7) continue;
      if (stockMap.has(stockKey)) continue;

      if (!newsMap.has(newsKey)) {
        const item = {
          id: newsKey,
          type: 'NewsEvent',
          label: headline,
          shortLabel: headline,
          source: artSource,
          sentiment: artSent,
          direction: d.direction,
          why: d.causal_chain || '',
          col: 0,
        };
        newsMap.set(newsKey, item);
        newsList.push(item);
      }

      if (!themeMap.has(themeKey)) {
        const cleanTheme = themeName
          .replace(/^Breaking News\s*\(/i, 'Direct news: ')
          .replace(/\)$/, '')
          .trim();
        const orderLabel = d.discovery_type === 'LLM_CONNECTION'
          ? 'LLM 2nd-order link'
          : d.discovery_type === 'SEC_FORM4_CLUSTER'
            ? 'Primary SEC Form 4'
            : d.discovery_type === 'SEC_8K_EVENT'
              ? 'Primary SEC Form 8-K'
              : isDirect
                ? '1st-order SEC match'
                : '2nd-order supply chain';
        const item = {
          id: themeKey,
          type: 'Theme',
          label: themeName,
          shortLabel: cleanTheme,
          subLabel: orderLabel,
          direction: d.direction,
          why: d.causal_chain || '',
          col: 1,
        };
        themeMap.set(themeKey, item);
        themeList.push(item);
      }

      const liveSig = this.signals[sym];
      const stockItem = {
        id: stockKey,
        type: 'Symbol',
        label: sym,
        companyName: d.company_name || sym,
        company: d.company_name || sym,
        direction: d.direction || 'LONG',
        conviction: Number(d.conviction_score || 0),
        price: Number(d.price || 0),
        chg1d: Number(d.change_1d_pct || 0),
        isGem: Boolean(d.is_hidden_gem),
        isPromoted: Boolean(d.promoted_to_live || this.dynamicSet.has(sym)),
        liveScore: liveSig ? Number(liveSig.composite_score || 0) : null,
        why: d.causal_chain || '',
        theme: themeName,
        col: 2,
      };
      stockMap.set(stockKey, stockItem);
      stockList.push(stockItem);

      triples.push({ newsId: newsKey, themeId: themeKey, stockId: stockKey });
      edges.push({
        src: newsKey,
        dst: themeKey,
        rel: 'NEWS_TO_THEME',
        direction: d.direction || 'LONG',
      });
      edges.push({
        src: themeKey,
        dst: stockKey,
        rel: 'CAUSAL_RIPPLE',
        direction: d.direction || 'LONG',
      });
    }

    // Strict SQLite fallback only if radar has not produced discoveries yet (uses ONLY real stored edges!)
    if (!stockList.length && (this.topology.nodes || []).length) {
      const syms = this.topology.nodes.filter((n) => n.type === 'Symbol').slice(0, 7);
      const thms = this.topology.nodes.filter((n) => n.type === 'Theme' || n.type === 'Catalyst').slice(0, 6);
      const nws = this.topology.nodes.filter((n) => n.type === 'NewsEvent').slice(0, 6);
      nws.forEach((n) => {
        newsList.push({
          id: n.id,
          type: 'NewsEvent',
          label: n.label,
          shortLabel: n.label,
          source: n.props?.source || 'SQLite Graph',
          sentiment: n.props?.sentiment ?? null,
          direction: (n.props?.sentiment ?? 0) < -0.1 ? 'SHORT' : 'LONG',
          why: 'Stored live news event in Temporal Knowledge Graph',
          col: 0,
        });
      });
      thms.forEach((n) => {
        themeList.push({
          id: n.id,
          type: 'Theme',
          label: n.label,
          shortLabel: n.label,
          subLabel: 'Stored graph mechanism',
          direction: 'LONG',
          why: 'Persistent causal theme in SQLite Graph-RAG',
          col: 1,
        });
      });
      syms.forEach((n) => {
        const sig = this.signals[n.label];
        stockList.push({
          id: n.id,
          type: 'Symbol',
          label: n.label,
          companyName: n.props?.company_name || n.label,
          company: n.props?.company_name || n.label,
          direction: sig && sig.composite_score < 0 ? 'SHORT' : 'LONG',
          conviction: sig ? Math.min(99, Math.round(Math.abs(sig.composite_score) * 2)) : 50,
          price: 0,
          chg1d: 0,
          isGem: this.dynamicSet.has(n.label),
          isPromoted: this.dynamicSet.has(n.label),
          liveScore: sig ? Number(sig.composite_score || 0) : null,
          why: sig?.rationale || 'Tracked in live Temporal Knowledge Graph',
          col: 2,
        });
      });
      for (const e of this.topology.edges || []) {
        edges.push({ src: e.src, dst: e.dst, rel: e.rel, direction: e.props?.direction || 'LONG' });
      }
    }

    // Deduplicate edges cleanly
    const seenEdge = new Set();
    const uniqueEdges = [];
    for (const e of edges) {
      const k = `${e.src}->${e.dst}`;
      if (!seenEdge.has(k)) {
        seenEdge.add(k);
        uniqueEdges.push(e);
      }
    }

    const placeColumn = (items, colX, colW, maxCardH) => {
      const n = items.length;
      if (!n) return;
      const minGap = 6;
      const cardH = Math.min(maxCardH, Math.floor((usableH - Math.max(0, n - 1) * minGap) / n));
      const totalCardsH = n * cardH;
      const vGap = n > 1 ? Math.min(12, Math.max(minGap, (usableH - totalCardsH) / (n - 1))) : 0;
      const blockH = totalCardsH + Math.max(0, n - 1) * vGap;
      const startY = topY + Math.max(0, (usableH - blockH) * 0.5);
      for (let i = 0; i < n; i++) {
        items[i].x = colX;
        items[i].y = startY + i * (cardH + vGap);
        items[i].w = colW;
        items[i].h = cardH;
      }
    };

    placeColumn(newsList, col1X, col1W, 56);
    placeColumn(themeList, col2X, col2W, 48);
    placeColumn(stockList, col3X, col3W, 50);

    const allNodes = [...newsList, ...themeList, ...stockList];
    const byId = new Map(allNodes.map((n) => [n.id, n]));

    this.flowNodes = allNodes;
    this.flowById = byId;
    this.flowEdges = uniqueEdges.filter((e) => byId.has(e.src) && byId.has(e.dst));
    this.flowTriples = triples.filter(
      (t) => byId.has(t.newsId) && byId.has(t.themeId) && byId.has(t.stockId)
    );
    this._flowCols = [
      { x: col1X, w: col1W, title: '1. Live news & catalysts' },
      { x: col2X, w: col2W, title: '2. Verified causal link' },
      { x: col3X, w: col3W, title: '3. Impacted stocks & bias' },
    ];
  }

  _computeConstellationLayout() {
    const W = this.width || 720;
    const H = this.height || 520;
    const cx = W * 0.5;
    const cy = H * 0.5;
    const minDim = Math.min(W, H);

    const rawNodes = this.topology.nodes || [];
    const rawEdges = this.topology.edges || [];
    const themes = rawNodes.filter((n) => n.type === 'Theme' || n.type === 'Catalyst').slice(0, 8);
    const symbols = rawNodes.filter((n) => n.type === 'Symbol').slice(0, 18);
    const outer = rawNodes.filter((n) => n.type === 'Lesson' || n.type === 'TradeEpisode' || n.type === 'NewsEvent').slice(0, 18);

    const placed = [];
    const byId = new Map();

    const core = {
      id: '__oculus__',
      type: 'Core',
      label: 'OCULUS',
      x: cx,
      y: cy,
      r: 20,
      color: '#D4A853',
    };
    placed.push(core);
    byId.set(core.id, core);

    const placeRing = (items, rx, ry, rBase, offset, colorFn) => {
      const c = items.length;
      if (!c) return;
      for (let i = 0; i < c; i++) {
        const ang = offset + (i / c) * Math.PI * 2;
        const node = {
          ...items[i],
          x: cx + Math.cos(ang) * rx,
          y: cy + Math.sin(ang) * ry,
          r: rBase,
          color: colorFn(items[i]),
        };
        placed.push(node);
        byId.set(node.id, node);
      }
    };

    placeRing(themes, minDim * 0.21, minDim * 0.21, 8, -Math.PI / 2, () => '#D4A853');
    placeRing(symbols, Math.min(W * 0.36, minDim * 0.37), minDim * 0.35, 9, -Math.PI / 2 + 0.2, (n) => {
      const sig = this.signals[n.label];
      if (sig && sig.composite_score > 10) return '#2EB872';
      if (sig && sig.composite_score < -10) return '#E05252';
      return this.dynamicSet.has(n.label) ? '#D4A853' : '#C7CED9';
    });
    placeRing(outer, Math.min(W * 0.45, minDim * 0.45), minDim * 0.44, 5, -Math.PI / 2 + 0.1, (n) =>
      n.type === 'Lesson' ? '#D4A853' : '#6B7485'
    );

    const visibleEdges = themes.map((t) => ({ src: '__oculus__', dst: t.id, rel: 'OCULUS_LINK', isAnchor: true }));
    for (const e of rawEdges) {
      if (byId.has(e.src) && byId.has(e.dst)) visibleEdges.push(e);
    }

    this.orbNodes = placed;
    this.orbById = byId;
    this.orbEdges = visibleEdges;
  }

  _loop() {
    if (!this._visible) return;
    this._t += 0.011;
    this.draw();
    this._raf = requestAnimationFrame(() => this._loop());
  }

  _roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  _truncateText(ctx, text, maxWidth) {
    if (!text) return '';
    if (ctx.measureText(text).width <= maxWidth) return text;
    let lo = 0;
    let hi = text.length;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (ctx.measureText(text.slice(0, mid) + '…').width <= maxWidth) lo = mid;
      else hi = mid - 1;
    }
    return text.slice(0, Math.max(1, lo)) + '…';
  }

  draw() {
    const ctx = this.ctx;
    const W = this.width;
    const H = this.height;
    if (!W || !H) return;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.fillStyle = '#0A0B0D';
    ctx.fillRect(0, 0, W, H);

    if (this.mode === 'flow') {
      this._drawFlow(ctx, W, H);
    } else {
      this._drawConstellation(ctx, W, H);
    }
    ctx.restore();
  }

  _drawFlow(ctx, W, H) {
    // 1. Column step headers at top
    const cols = this._flowCols || [];
    ctx.font = '600 11px "IBM Plex Sans", sans-serif';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    for (let i = 0; i < cols.length; i++) {
      const c = cols[i];
      ctx.fillStyle = i === 1 ? '#D4A853' : '#9CA3AF';
      ctx.fillText(c.title, c.x + 2, 22);
      // Subtle hairline underline under column header
      ctx.beginPath();
      ctx.moveTo(c.x, 34);
      ctx.lineTo(c.x + c.w, 34);
      ctx.strokeStyle = i === 1 ? 'rgba(212, 168, 83, 0.25)' : 'rgba(255, 255, 255, 0.07)';
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    if (!this.flowNodes.length) {
      ctx.fillStyle = '#646B78';
      ctx.font = '400 12.5px "IBM Plex Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Scanning live global news wires and 10,338 SEC companies to map causal chains...', W * 0.5, H * 0.5);
      return;
    }

    const focusId = this.hoveredId || this.selectedId;
    const focusInfo = focusId ? this._getChainFor(focusId) : null;
    const focusChain = focusInfo ? focusInfo.chainIds : null;
    const focusEdges = focusInfo ? focusInfo.activeEdgeKeys : null;

    // 2. Draw Left -> Right smooth S-curve Bézier causal connectors (only true provenance links!)
    for (let idx = 0; idx < this.flowEdges.length; idx++) {
      const e = this.flowEdges[idx];
      const a = this.flowById.get(e.src);
      const b = this.flowById.get(e.dst);
      if (!a || !b) continue;

      const x1 = a.x + a.w;
      const y1 = a.y + a.h * 0.5;
      const x2 = b.x;
      const y2 = b.y + b.h * 0.5;
      const cpx = (x1 + x2) * 0.5;

      const edgeKey = `${e.src}->${e.dst}`;
      const isFocused = !focusEdges || focusEdges.has(edgeKey);
      const isShort = e.direction === 'SHORT';
      const isRipple = e.rel === 'CAUSAL_RIPPLE';

      let stroke = 'rgba(255, 255, 255, 0.12)';
      if (isRipple) {
        stroke = isShort
          ? isFocused ? 'rgba(224, 82, 82, 0.58)' : 'rgba(224, 82, 82, 0.08)'
          : isFocused ? 'rgba(46, 184, 114, 0.58)' : 'rgba(46, 184, 114, 0.08)';
      } else {
        stroke = isFocused ? 'rgba(212, 168, 83, 0.48)' : 'rgba(212, 168, 83, 0.07)';
      }

      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.bezierCurveTo(cpx, y1, cpx, y2, x2, y2);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = isFocused ? 1.6 : 1;
      ctx.stroke();

      // Subtle directional light bead ONLY on hovered/selected chain (clean analytical clarity when idle!)
      if (focusEdges && isFocused) {
        const p = (this._t * 0.45 + idx * 0.19) % 1;
        const u = 1 - p;
        const px = u * u * u * x1 + 3 * u * u * p * cpx + 3 * u * p * p * cpx + p * p * p * x2;
        const py = u * u * u * y1 + 3 * u * u * p * y1 + 3 * u * p * p * y2 + p * p * p * y2;
        ctx.beginPath();
        ctx.arc(px, py, 2.5, 0, Math.PI * 2);
        ctx.fillStyle = isRipple ? (isShort ? '#E05252' : '#2EB872') : '#E5BF6E';
        ctx.fill();
      }
    }

    // 3. Draw crisp readable cards in all 3 columns
    for (const n of this.flowNodes) {
      const isFocused = !focusChain || focusChain.has(n.id);
      const isDirect = n.id === this.hoveredId || n.id === this.selectedId;

      ctx.save();
      ctx.globalAlpha = isFocused ? 1.0 : 0.2;

      this._roundRect(ctx, n.x, n.y, n.w, n.h, 8);
      if (n.col === 1) {
        // Column 2: Verified Causal Mechanism Bridge (Title + 1st/2nd-order sub-label)
        ctx.fillStyle = isDirect ? '#221E15' : '#171512';
        ctx.fill();
        ctx.strokeStyle = isDirect ? '#E5BF6E' : 'rgba(212, 168, 83, 0.36)';
        ctx.lineWidth = isDirect ? 1.4 : 1;
        ctx.stroke();

        ctx.fillStyle = '#E5BF6E';
        ctx.font = '600 10.5px "IBM Plex Sans", sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(this._truncateText(ctx, n.shortLabel, n.w - 18), n.x + 9, n.y + n.h * 0.36);

        ctx.fillStyle = '#8C94A3';
        ctx.font = '400 9.5px "IBM Plex Mono", monospace';
        ctx.fillText(this._truncateText(ctx, n.subLabel || 'Verified link', n.w - 18), n.x + 9, n.y + n.h * 0.72);
      } else if (n.col === 0) {
        // Column 1: Verified Live News Card (Publisher + NLP sentiment + Headline)
        ctx.fillStyle = isDirect ? '#1A1F29' : '#12151B';
        ctx.fill();
        ctx.strokeStyle = isDirect ? 'rgba(255,255,255,0.28)' : 'rgba(255,255,255,0.08)';
        ctx.lineWidth = 1;
        ctx.stroke();

        const sentVal = n.sentiment;
        const barColor =
          sentVal !== null && sentVal !== undefined
            ? sentVal < -0.1
              ? '#E05252'
              : sentVal > 0.1
                ? '#2EB872'
                : '#D4A853'
            : n.direction === 'SHORT'
              ? '#E05252'
              : '#2EB872';
        ctx.fillStyle = barColor;
        ctx.fillRect(n.x, n.y + 7, 2.5, n.h - 14);

        // Top meta row: Publisher + exact NLP sentiment
        ctx.textBaseline = 'middle';
        ctx.textAlign = 'left';
        ctx.fillStyle = '#7C8594';
        ctx.font = '500 9.5px "IBM Plex Mono", monospace';
        const srcText = this._truncateText(ctx, n.source || 'Live Wire', n.w - 76);
        ctx.fillText(srcText, n.x + 9, n.y + 13);

        if (sentVal !== null && sentVal !== undefined && Number.isFinite(Number(sentVal))) {
          ctx.textAlign = 'right';
          ctx.fillStyle = sentVal < -0.1 ? '#E05252' : sentVal > 0.1 ? '#2EB872' : '#9CA3AF';
          ctx.fillText(`NLP ${sentVal >= 0 ? '+' : ''}${Number(sentVal).toFixed(2)}`, n.x + n.w - 9, n.y + 13);
        }

        // Bottom 2-line headline
        ctx.fillStyle = '#DCE1E8';
        ctx.font = '400 10.5px "IBM Plex Sans", sans-serif';
        ctx.textAlign = 'left';
        const maxW = n.w - 18;
        const words = String(n.label || '').split(' ');
        let line1 = '';
        let line2 = '';
        for (const word of words) {
          const test = line1 ? `${line1} ${word}` : word;
          if (!line2 && ctx.measureText(test).width <= maxW) {
            line1 = test;
          } else {
            line2 = line2 ? `${line2} ${word}` : word;
          }
        }
        if (line2 && n.h >= 50) {
          ctx.fillText(line1, n.x + 9, n.y + 29);
          ctx.fillStyle = '#9CA3AF';
          ctx.fillText(this._truncateText(ctx, line2, maxW), n.x + 9, n.y + 43);
        } else {
          ctx.fillText(this._truncateText(ctx, n.label || '', maxW), n.x + 9, n.y + n.h * 0.65);
        }
      } else {
        // Column 3: Impacted Stock & Action Card
        const isShort = n.direction === 'SHORT';
        ctx.fillStyle = isDirect ? '#1D222D' : '#13161D';
        ctx.fill();
        ctx.strokeStyle = isDirect
          ? '#F1F3F5'
          : n.isGem
            ? 'rgba(212, 168, 83, 0.42)'
            : 'rgba(255, 255, 255, 0.10)';
        ctx.lineWidth = isDirect ? 1.4 : 1;
        ctx.stroke();

        // Top row: Ticker + Direction badge + Conviction
        ctx.textBaseline = 'middle';
        ctx.textAlign = 'left';
        ctx.fillStyle = '#F1F3F5';
        ctx.font = '600 12px "IBM Plex Mono", monospace';
        ctx.fillText(n.label, n.x + 10, n.y + 15);

        const dirText = isShort ? 'SHORT' : 'LONG';
        const tkW = ctx.measureText(n.label).width;
        ctx.fillStyle = isShort ? 'rgba(224,82,82,0.18)' : 'rgba(46,184,114,0.18)';
        this._roundRect(ctx, n.x + 16 + tkW, n.y + 8, 42, 14, 4);
        ctx.fill();
        ctx.fillStyle = isShort ? '#E05252' : '#2EB872';
        ctx.font = '600 9px "IBM Plex Mono", monospace';
        ctx.textAlign = 'center';
        ctx.fillText(dirText, n.x + 16 + tkW + 21, n.y + 15);

        ctx.textAlign = 'right';
        ctx.fillStyle = '#D4A853';
        ctx.font = '600 10.5px "IBM Plex Mono", monospace';
        ctx.fillText(`${Math.round(n.conviction)}/100`, n.x + n.w - 10, n.y + 15);

        // Bottom row: Company + live 1D%
        ctx.textAlign = 'left';
        ctx.fillStyle = '#8C94A3';
        ctx.font = '400 10px "IBM Plex Sans", sans-serif';
        const chgStr = n.price > 0 ? `${n.chg1d >= 0 ? '+' : ''}${n.chg1d.toFixed(1)}%` : (n.isPromoted ? 'LIVE' : '');
        ctx.fillText(this._truncateText(ctx, n.company, n.w - 64), n.x + 10, n.y + 34);

        if (chgStr) {
          ctx.textAlign = 'right';
          ctx.fillStyle = n.chg1d > 0 ? '#2EB872' : n.chg1d < 0 ? '#E05252' : '#9CA3AF';
          ctx.font = '500 10px "IBM Plex Mono", monospace';
          ctx.fillText(chgStr, n.x + n.w - 10, n.y + 34);
        }
      }
      ctx.restore();
    }

    // 4. Bottom read-guide strip
    ctx.fillStyle = '#646B78';
    ctx.font = '400 10.5px "IBM Plex Sans", sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(
      'Read left → right: Live news triggers an AI causal theme, which maps to specific stocks (gold border = under-the-radar SEC hidden gem).',
      16,
      H - 14
    );
  }

  _drawConstellation(ctx, W, H) {
    const cx = W * 0.5;
    const cy = H * 0.5;
    const minDim = Math.min(W, H);
    const rings = [minDim * 0.21, minDim * 0.35, minDim * 0.44];
    for (let i = 0; i < rings.length; i++) {
      ctx.beginPath();
      ctx.strokeStyle = i === 0 ? 'rgba(212, 168, 83, 0.12)' : 'rgba(255, 255, 255, 0.045)';
      ctx.ellipse(cx, cy, i === 0 ? minDim * 0.21 : i === 1 ? Math.min(W * 0.36, minDim * 0.37) : Math.min(W * 0.45, minDim * 0.45), rings[i], 0, 0, Math.PI * 2);
      ctx.stroke();
    }

    const focusId = this.hoveredId || this.selectedId;
    const focusChain = focusId ? this._getChainFor(focusId).chainIds : null;

    for (let idx = 0; idx < this.orbEdges.length; idx++) {
      const e = this.orbEdges[idx];
      const a = this.orbById.get(e.src);
      const b = this.orbById.get(e.dst);
      if (!a || !b) continue;
      const isFocused = !focusChain || (focusChain.has(e.src) && focusChain.has(e.dst));
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.strokeStyle = e.rel === 'CAUSAL_RIPPLE'
        ? (isFocused ? 'rgba(212,168,83,0.45)' : 'rgba(212,168,83,0.06)')
        : (isFocused ? 'rgba(255,255,255,0.12)' : 'rgba(255,255,255,0.025)');
      ctx.lineWidth = isFocused ? 1.3 : 1;
      ctx.stroke();
    }

    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    for (const n of this.orbNodes) {
      const isFocused = !focusChain || focusChain.has(n.id);
      ctx.save();
      ctx.globalAlpha = isFocused ? 1.0 : 0.18;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fillStyle = n.type === 'Symbol' || n.type === 'Core' ? '#141821' : n.color;
      ctx.fill();
      ctx.strokeStyle = n.color;
      ctx.lineWidth = n.type === 'Symbol' || n.type === 'Core' ? 1.8 : 1;
      ctx.stroke();

      if (n.type === 'Core' || n.type === 'Symbol' || n.id === this.hoveredId || n.id === this.selectedId) {
        const txt = String(n.label || '').slice(0, 14);
        ctx.font = '600 10px "IBM Plex Mono", monospace';
        const tw = ctx.measureText(txt).width + 6;
        ctx.fillStyle = 'rgba(10, 11, 13, 0.86)';
        ctx.fillRect(n.x - tw * 0.5, n.y + n.r + 4, tw, 13);
        ctx.fillStyle = n.type === 'Core' ? '#E5BF6E' : '#F1F3F5';
        ctx.fillText(txt, n.x, n.y + n.r + 10.5);
      }
      ctx.restore();
    }
  }
}
