/**
 * Meridian Quantitative Trading Desk — HiDPI HTML5 Canvas Chart Renderers
 * 1. CandlestickChart (OHLCV + EMA 9/21/55 + VWAP + BB + Position SL/TP + Trade Fills + Crosshair)
 * 2. EquityCurveChart (Portfolio NAV + Drawdown shading + Mini sparkline mode)
 * 3. BacktestChart (Dual-series Strategy vs Buy & Hold + Lower Drawdown Strip + Tooltip)
 */

const COLORS = {
  bg: '#111317',
  grid: 'rgba(255, 255, 255, 0.055)',
  axisLine: 'rgba(255, 255, 255, 0.09)',
  axisText: '#646B78',
  textPrimary: '#F1F3F5',
  textSecondary: '#9CA3AF',
  gold: '#D4A853',
  goldSoft: 'rgba(212, 168, 83, 0.16)',
  goldZero: 'rgba(212, 168, 83, 0.0)',
  pos: '#2EB872',
  posVol: 'rgba(46, 184, 114, 0.24)',
  neg: '#E05252',
  negVol: 'rgba(224, 82, 82, 0.24)',
  negFill: 'rgba(224, 82, 82, 0.14)',
  ema21: '#6B9BD2',
  ema55: '#7C8594',
  vwap: 'rgba(241, 243, 245, 0.72)',
  bbLine: 'rgba(156, 163, 175, 0.34)',
  bbFill: 'rgba(156, 163, 175, 0.045)',
  crosshair: 'rgba(255, 255, 255, 0.24)',
  pillBg: '#171A21',
  pillBorder: 'rgba(255, 255, 255, 0.16)',
  benchmark: '#646B78',
};

const MONO_FONT = '11px "IBM Plex Mono", ui-monospace, monospace';
const MONO_FONT_SM = '10px "IBM Plex Mono", ui-monospace, monospace';

function fmtPrice(v, decimals = 2) {
  if (!Number.isFinite(v)) return '--';
  return v.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function fmtCompactCcy(v, sym = '€') {
  if (!Number.isFinite(v)) return '--';
  const sign = v < 0 ? '-' : '';
  const abs = Math.abs(v);
  if (abs >= 1e6) return `${sign}${sym}${(abs / 1e6).toFixed(2)}M`;
  if (abs >= 1e3) return `${sign}${sym}${(abs / 1e3).toFixed(1)}k`;
  return `${sign}${sym}${abs.toFixed(0)}`;
}

function fmtTime(epochSec, includeDate = false) {
  if (!Number.isFinite(epochSec)) return '--';
  const ms = epochSec > 1e12 ? epochSec : epochSec * 1000;
  const d = new Date(ms);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  if (!includeDate) return `${hh}:${mm}`;
  const mon = d.toLocaleString('en-US', { month: 'short' });
  const day = String(d.getDate()).padStart(2, '0');
  return `${mon} ${day} ${hh}:${mm}`;
}

function drawRoundedRect(ctx, x, y, w, h, r) {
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

/* ==========================================================================
   1. CandlestickChart
   ========================================================================== */

export class CandlestickChart {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onHover = options.onHover || null;

    this.candles = [];
    this.indicators = {};
    this.position = null;
    this.trades = [];
    this.decimals = 2;
    this.overlays = { ema: true, vwap: true, bb: false };

    this.width = 0;
    this.height = 0;
    this.hoverIdx = -1;
    this.mouseX = -1;
    this.mouseY = -1;

    this._bindEvents();
    this._observeResize();
  }

  _observeResize() {
    this._ro = new ResizeObserver(() => this.resize());
    if (this.canvas.parentElement) {
      this._ro.observe(this.canvas.parentElement);
    }
    this.resize();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = rect.width;
    this.height = rect.height;
    this.canvas.width = Math.round(rect.width * dpr);
    this.canvas.height = Math.round(rect.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  }

  _bindEvents() {
    this.canvas.addEventListener('mousemove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      this.mouseX = e.clientX - rect.left;
      this.mouseY = e.clientY - rect.top;
      this.render();
    });
    this.canvas.addEventListener('mouseleave', () => {
      this.mouseX = -1;
      this.mouseY = -1;
      this.hoverIdx = -1;
      if (this.onHover) this.onHover(null);
      this.render();
    });
  }

  setData({ candles = [], indicators = {}, position = null, trades = [], decimals = 2, overlays }) {
    this.candles = candles;
    this.indicators = indicators || {};
    this.position = position || null;
    this.trades = trades || [];
    this.decimals = decimals;
    if (overlays) this.overlays = { ...overlays };
    this.render();
  }

  setOverlays(overlays) {
    this.overlays = { ...this.overlays, ...overlays };
    this.render();
  }

  render() {
    const ctx = this.ctx;
    const W = this.width;
    const H = this.height;
    if (!W || !H) return;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, W, H);

    const visibleMax = Math.max(40, Math.min(130, Math.floor((W - 116) / 7)));
    const total = this.candles.length;
    if (!total) {
      ctx.fillStyle = COLORS.axisText;
      ctx.font = MONO_FONT;
      ctx.textAlign = 'center';
      ctx.fillText('Awaiting market candle feed...', W / 2, H / 2);
      return;
    }

    const startIdx = Math.max(0, total - visibleMax);
    const data = this.candles.slice(startIdx);
    const n = data.length;

    const padL = 12;
    const padR = 108;
    const padT = 14;
    const padB = 26;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const volH = Math.round(plotH * 0.18);
    const priceH = plotH - volH - 8;

    const sliceInd = (key) => {
      const arr = this.indicators?.[key];
      if (!Array.isArray(arr) || arr.length === 0) return [];
      return arr.slice(startIdx);
    };

    const ema9 = sliceInd('ema_9');
    const ema21 = sliceInd('ema_21');
    const ema55 = sliceInd('ema_55');
    const vwap = sliceInd('vwap');
    const bbU = sliceInd('bb_upper');
    const bbL = sliceInd('bb_lower');

    // Compute min/max price across candles, active overlays, and live position lines
    let minP = Infinity;
    let maxP = -Infinity;
    let maxVol = 0;

    for (let i = 0; i < n; i++) {
      const c = data[i];
      if (c.low < minP) minP = c.low;
      if (c.high > maxP) maxP = c.high;
      if (c.volume > maxVol) maxVol = c.volume;
      if (this.overlays.bb) {
        if (Number.isFinite(bbU[i]) && bbU[i] > maxP) maxP = bbU[i];
        if (Number.isFinite(bbL[i]) && bbL[i] < minP) minP = bbL[i];
      }
    }

    if (this.position) {
      const levels = [this.position.entry_price, this.position.stop_loss, this.position.take_profit];
      for (const lv of levels) {
        if (Number.isFinite(lv) && lv > 0) {
          // Only stretch range moderately so chart doesn't flatten
          if (lv >= minP * 0.92 && lv <= maxP * 1.08) {
            if (lv < minP) minP = lv;
            if (lv > maxP) maxP = lv;
          }
        }
      }
    }

    if (!Number.isFinite(minP) || !Number.isFinite(maxP)) return;
    if (maxP === minP) {
      maxP *= 1.005;
      minP *= 0.995;
    }
    const padRange = (maxP - minP) * 0.08;
    maxP += padRange;
    minP -= padRange;

    const yForPrice = (p) => padT + ((maxP - p) / (maxP - minP)) * priceH;
    const priceForY = (y) => maxP - ((y - padT) / priceH) * (maxP - minP);
    const stepX = plotW / Math.max(n, 1);
    const xForIdx = (i) => padL + (i + 0.5) * stepX;

    // Collect active price badge Y coordinates to prevent gray grid tick overlaps
    const lastCandle = data[n - 1];
    const activePillYs = [];
    const registerPillY = (p) => {
      if (!Number.isFinite(p) || p <= 0) return;
      const py = yForPrice(p);
      if (py >= padT && py <= padT + priceH) activePillYs.push(py);
    };
    if (lastCandle) registerPillY(lastCandle.close);
    if (this.position) {
      registerPillY(this.position.entry_price);
      registerPillY(this.position.stop_loss);
      registerPillY(this.position.take_profit);
    }
    if (
      this.mouseX >= padL &&
      this.mouseX <= W - padR &&
      this.mouseY >= padT &&
      this.mouseY <= padT + priceH
    ) {
      activePillYs.push(this.mouseY);
    }

    // Horizontal price grid + right axis labels
    const gridSteps = 5;
    ctx.font = MONO_FONT;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';

    for (let g = 0; g <= gridSteps; g++) {
      const ratio = g / gridSteps;
      const y = Math.round(padT + ratio * priceH) + 0.5;
      const priceVal = maxP - ratio * (maxP - minP);

      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(W - padR, y);
      ctx.stroke();

      const overlapsPill = activePillYs.some((py) => Math.abs(py - y) < 17);
      if (!overlapsPill) {
        ctx.fillStyle = COLORS.axisText;
        ctx.fillText(fmtPrice(priceVal, this.decimals), W - padR + 8, y);
      }
    }

    // Right price axis separator & bottom time axis separator
    ctx.strokeStyle = COLORS.axisLine;
    ctx.beginPath();
    ctx.moveTo(W - padR + 0.5, padT);
    ctx.lineTo(W - padR + 0.5, H - padB);
    ctx.moveTo(padL, H - padB + 0.5);
    ctx.lineTo(W - padR, H - padB + 0.5);
    ctx.stroke();

    // Time axis labels
    const timeTicks = Math.min(6, Math.max(2, Math.floor(plotW / 120)));
    const spanSec = n > 1 ? data[n - 1].timestamp - data[0].timestamp : 0;
    const showDate = spanSec > 86400 * 0.9;
    ctx.fillStyle = COLORS.axisText;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let t = 0; t < timeTicks; t++) {
      const idx = Math.min(n - 1, Math.round((t / Math.max(1, timeTicks - 1)) * (n - 1)));
      const x = xForIdx(idx);
      ctx.fillText(fmtTime(data[idx].timestamp, showDate), x, H - padB + 8);
    }

    // Clip to plot area for indicators, candles, volume
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // Bollinger Bands fill + strokes
    if (this.overlays.bb && bbU.length === n && bbL.length === n) {
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < n; i++) {
        if (!Number.isFinite(bbU[i]) || !Number.isFinite(bbL[i])) continue;
        const x = xForIdx(i);
        const y = yForPrice(bbU[i]);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      for (let i = n - 1; i >= 0; i--) {
        if (!Number.isFinite(bbU[i]) || !Number.isFinite(bbL[i])) continue;
        ctx.lineTo(xForIdx(i), yForPrice(bbL[i]));
      }
      ctx.closePath();
      ctx.fillStyle = COLORS.bbFill;
      ctx.fill();

      this._drawLineSeries(ctx, bbU, xForIdx, yForPrice, COLORS.bbLine, 1, []);
      this._drawLineSeries(ctx, bbL, xForIdx, yForPrice, COLORS.bbLine, 1, []);
    }

    // Volume histogram (lower 18%)
    const volBaseY = H - padB - 1;
    const bodyW = Math.max(2, Math.min(11, stepX * 0.66));
    if (maxVol > 0) {
      for (let i = 0; i < n; i++) {
        const c = data[i];
        const vh = Math.max(1, (c.volume / maxVol) * (volH - 4));
        const x = xForIdx(i) - bodyW / 2;
        ctx.fillStyle = c.close >= c.open ? COLORS.posVol : COLORS.negVol;
        ctx.fillRect(x, volBaseY - vh, bodyW, vh);
      }
    }

    // Candles
    for (let i = 0; i < n; i++) {
      const c = data[i];
      const up = c.close >= c.open;
      const color = up ? COLORS.pos : COLORS.neg;
      const x = Math.round(xForIdx(i)) + 0.5;
      const yH = yForPrice(c.high);
      const yL = yForPrice(c.low);
      const yO = yForPrice(c.open);
      const yC = yForPrice(c.close);

      // Wick
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, yH);
      ctx.lineTo(x, yL);
      ctx.stroke();

      // Body
      const top = Math.min(yO, yC);
      const h = Math.max(1.5, Math.abs(yC - yO));
      ctx.fillStyle = color;
      ctx.fillRect(x - bodyW / 2, top, bodyW, h);
    }

    // EMAs & VWAP overlays
    if (this.overlays.ema) {
      this._drawLineSeries(ctx, ema55, xForIdx, yForPrice, COLORS.ema55, 1.2, []);
      this._drawLineSeries(ctx, ema21, xForIdx, yForPrice, COLORS.ema21, 1.3, []);
      this._drawLineSeries(ctx, ema9, xForIdx, yForPrice, COLORS.gold, 1.4, []);
    }
    if (this.overlays.vwap) {
      this._drawLineSeries(ctx, vwap, xForIdx, yForPrice, COLORS.vwap, 1.2, [4, 4]);
    }

    // Historical Trade Fill Markers mapped to nearest visible candle
    if (this.trades.length && n > 1) {
      const firstTs = data[0].timestamp;
      const lastTs = data[n - 1].timestamp;
      const barInterval = Math.max(60, (lastTs - firstTs) / Math.max(1, n - 1));

      for (const tr of this.trades) {
        const ts = tr.timestamp;
        if (!Number.isFinite(ts) || ts < firstTs - barInterval || ts > lastTs + barInterval) continue;
        // Find closest candle
        let bestIdx = 0;
        let bestDiff = Infinity;
        for (let i = 0; i < n; i++) {
          const diff = Math.abs(data[i].timestamp - ts);
          if (diff < bestDiff) {
            bestDiff = diff;
            bestIdx = i;
          }
        }
        const x = xForIdx(bestIdx);
        const price = tr.fill_price || tr.entry_price || data[bestIdx].close;
        const y = Math.max(padT + 10, Math.min(padT + priceH - 10, yForPrice(price)));
        const isBuy = (tr.action === 'OPEN' && tr.side === 'LONG') || (tr.action !== 'OPEN' && tr.side === 'SHORT');

        ctx.fillStyle = isBuy ? COLORS.pos : COLORS.neg;
        ctx.strokeStyle = '#0A0B0D';
        ctx.lineWidth = 1;
        ctx.beginPath();
        if (isBuy) {
          ctx.moveTo(x, y - 5);
          ctx.lineTo(x - 4.5, y + 3.5);
          ctx.lineTo(x + 4.5, y + 3.5);
        } else {
          ctx.moveTo(x, y + 5);
          ctx.lineTo(x - 4.5, y - 3.5);
          ctx.lineTo(x + 4.5, y - 3.5);
        }
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    }

    ctx.restore();

    // Live Position Price Lines (Entry / SL / TP) + Right Axis Pill Tags
    const drawPriceLine = (price, label, color, dash = [4, 3]) => {
      if (!Number.isFinite(price) || price <= 0) return;
      const y = yForPrice(price);
      if (y < padT || y > padT + priceH) return;

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(padL, Math.round(y) + 0.5);
      ctx.lineTo(W - padR, Math.round(y) + 0.5);
      ctx.stroke();
      ctx.setLineDash([]);

      // Right axis pill with generous padding and clean right margin
      const pillX = W - padR + 4;
      const pillW = padR - 8;
      const pillH = 18;
      drawRoundedRect(ctx, pillX, y - pillH / 2, pillW, pillH, 4);
      ctx.fillStyle = color;
      ctx.fill();

      ctx.fillStyle = '#0A0B0D';
      ctx.font = '500 10px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, pillX + pillW / 2, y + 0.5);
      ctx.restore();
    };

    // Last price subtle line
    if (lastCandle) {
      const lastColor = lastCandle.close >= lastCandle.open ? COLORS.pos : COLORS.neg;
      drawPriceLine(lastCandle.close, fmtPrice(lastCandle.close, this.decimals), lastColor, [2, 3]);
    }

    if (this.position) {
      drawPriceLine(this.position.stop_loss, `SL ${fmtPrice(this.position.stop_loss, this.decimals)}`, COLORS.neg, [5, 4]);
      drawPriceLine(this.position.take_profit, `TP ${fmtPrice(this.position.take_profit, this.decimals)}`, COLORS.pos, [5, 4]);
      drawPriceLine(this.position.entry_price, `ENT ${fmtPrice(this.position.entry_price, this.decimals)}`, COLORS.gold, [4, 3]);
    }

    // Crosshair on hover
    if (this.mouseX >= padL && this.mouseX <= W - padR && this.mouseY >= padT && this.mouseY <= H - padB) {
      const idx = Math.max(0, Math.min(n - 1, Math.floor((this.mouseX - padL) / stepX)));
      const cx = Math.round(xForIdx(idx)) + 0.5;
      const cy = Math.round(this.mouseY) + 0.5;
      const hoveredCandle = data[idx];

      ctx.save();
      ctx.strokeStyle = COLORS.crosshair;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, H - padB);
      if (cy <= padT + priceH) {
        ctx.moveTo(padL, cy);
        ctx.lineTo(W - padR, cy);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Price pill on right axis
      if (cy <= padT + priceH) {
        const hoverPrice = priceForY(cy);
        const pillX = W - padR + 4;
        const pillW = padR - 8;
        drawRoundedRect(ctx, pillX, cy - 9, pillW, 18, 4);
        ctx.fillStyle = COLORS.pillBg;
        ctx.fill();
        ctx.strokeStyle = COLORS.pillBorder;
        ctx.stroke();

        ctx.fillStyle = COLORS.textPrimary;
        ctx.font = MONO_FONT_SM;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(fmtPrice(hoverPrice, this.decimals), pillX + pillW / 2, cy + 0.5);
      }

      // Time pill on bottom axis
      const tLabel = fmtTime(hoveredCandle.timestamp, true);
      const tW = Math.max(66, ctx.measureText(tLabel).width + 14);
      const tX = Math.max(padL, Math.min(W - padR - tW, cx - tW / 2));
      drawRoundedRect(ctx, tX, H - padB + 4, tW, 18, 4);
      ctx.fillStyle = COLORS.pillBg;
      ctx.fill();
      ctx.strokeStyle = COLORS.pillBorder;
      ctx.stroke();

      ctx.fillStyle = COLORS.textPrimary;
      ctx.font = MONO_FONT_SM;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(tLabel, tX + tW / 2, H - padB + 13);
      ctx.restore();

      if (this.onHover) {
        this.onHover({
          candle: hoveredCandle,
          ema9: ema9[idx],
          ema21: ema21[idx],
          vwap: vwap[idx],
        });
      }
    } else if (this.onHover && lastCandle) {
      this.onHover({
        candle: lastCandle,
        ema9: ema9[n - 1],
        ema21: ema21[n - 1],
        vwap: vwap[n - 1],
      });
    }
  }

  _drawLineSeries(ctx, arr, xForIdx, yForPrice, color, width, dash) {
    if (!arr || !arr.length) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dash.length) ctx.setLineDash(dash);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (!Number.isFinite(v) || v <= 0) continue;
      const x = xForIdx(i);
      const y = yForPrice(v);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.restore();
  }
}

/* ==========================================================================
   2. EquityCurveChart (Full + Compact Sidebar Sparkline Mode)
   ========================================================================== */

export class EquityCurveChart {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.compact = Boolean(options.compact);
    this.currency = options.currency || '€';
    this.points = [];
    this.width = 0;
    this.height = 0;
    this.mouseX = -1;

    if (!this.compact) {
      this.canvas.addEventListener('mousemove', (e) => {
        const rect = this.canvas.getBoundingClientRect();
        this.mouseX = e.clientX - rect.left;
        this.render();
      });
      this.canvas.addEventListener('mouseleave', () => {
        this.mouseX = -1;
        this.render();
      });
    }

    this._ro = new ResizeObserver(() => this.resize());
    if (this.canvas.parentElement) {
      this._ro.observe(this.canvas.parentElement);
    }
    this.resize();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = rect.width;
    this.height = rect.height;
    this.canvas.width = Math.round(rect.width * dpr);
    this.canvas.height = Math.round(rect.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  }

  setData(points = [], currency) {
    this.points = points || [];
    if (currency) this.currency = currency;
    this.render();
  }

  render() {
    const ctx = this.ctx;
    const W = this.width;
    const H = this.height;
    if (!W || !H) return;

    ctx.clearRect(0, 0, W, H);
    if (!this.compact) {
      ctx.fillStyle = COLORS.bg;
      ctx.fillRect(0, 0, W, H);
    }

    const pts = this.points;
    if (!pts.length) {
      if (!this.compact) {
        ctx.fillStyle = COLORS.axisText;
        ctx.font = MONO_FONT;
        ctx.textAlign = 'center';
        ctx.fillText('Equity curve will populate as live ticks arrive.', W / 2, H / 2);
      }
      return;
    }

    const padL = this.compact ? 2 : 12;
    const padR = this.compact ? 2 : 70;
    const padT = this.compact ? 4 : 14;
    const padB = this.compact ? 4 : 24;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    let minNav = Infinity;
    let maxNav = -Infinity;
    let maxDD = 0;

    for (const p of pts) {
      const nav = Number(p.nav);
      const dd = Math.abs(Number(p.drawdown_pct || 0));
      if (nav < minNav) minNav = nav;
      if (nav > maxNav) maxNav = nav;
      if (dd > maxDD) maxDD = dd;
    }

    if (maxNav === minNav) {
      maxNav += Math.max(100, minNav * 0.002);
      minNav -= Math.max(100, minNav * 0.002);
    } else {
      const margin = (maxNav - minNav) * 0.12;
      maxNav += margin;
      minNav -= margin;
    }

    const xFor = (i) =>
      pts.length === 1 ? padL + plotW / 2 : padL + (i / (pts.length - 1)) * plotW;
    const yForNav = (nav) => padT + ((maxNav - nav) / (maxNav - minNav)) * plotH;

    // Grid & labels in full mode
    if (!this.compact) {
      ctx.font = MONO_FONT;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      for (let g = 0; g <= 3; g++) {
        const r = g / 3;
        const y = Math.round(padT + r * plotH) + 0.5;
        const val = maxNav - r * (maxNav - minNav);
        ctx.strokeStyle = COLORS.grid;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(W - padR, y);
        ctx.stroke();

        ctx.fillStyle = COLORS.axisText;
        ctx.fillText(fmtCompactCcy(val, this.currency), W - padR + 8, y);
      }

      // Subtle drawdown shading along top edge
      if (maxDD > 0.01) {
        const ddScale = Math.max(maxDD, 1.5);
        const ddMaxPx = plotH * 0.24;
        ctx.beginPath();
        ctx.moveTo(xFor(0), padT);
        for (let i = 0; i < pts.length; i++) {
          const dd = Math.abs(Number(pts[i].drawdown_pct || 0));
          ctx.lineTo(xFor(i), padT + (dd / ddScale) * ddMaxPx);
        }
        ctx.lineTo(xFor(pts.length - 1), padT);
        ctx.closePath();
        ctx.fillStyle = COLORS.negFill;
        ctx.fill();
      }
    }

    // Area fill under NAV curve (single neutral-gold tone fade)
    const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
    grad.addColorStop(0, this.compact ? 'rgba(212, 168, 83, 0.18)' : COLORS.goldSoft);
    grad.addColorStop(1, COLORS.goldZero);

    ctx.beginPath();
    ctx.moveTo(xFor(0), yForNav(pts[0].nav));
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(xFor(i), yForNav(pts[i].nav));
    }
    ctx.lineTo(xFor(pts.length - 1), padT + plotH);
    ctx.lineTo(xFor(0), padT + plotH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // NAV stroke
    ctx.beginPath();
    ctx.moveTo(xFor(0), yForNav(pts[0].nav));
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(xFor(i), yForNav(pts[i].nav));
    }
    ctx.strokeStyle = COLORS.gold;
    ctx.lineWidth = this.compact ? 1.5 : 1.75;
    ctx.stroke();

    // Time labels in full mode
    if (!this.compact && pts.length > 1) {
      ctx.fillStyle = COLORS.axisText;
      ctx.font = MONO_FONT_SM;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      const ticks = Math.min(5, pts.length);
      for (let t = 0; t < ticks; t++) {
        const idx = Math.round((t / (ticks - 1)) * (pts.length - 1));
        ctx.fillText(fmtTime(pts[idx].timestamp, false), xFor(idx), H - padB + 6);
      }
    }

    // Interactive Hover Crosshair + Floating Tooltip (full mode)
    if (!this.compact && this.mouseX >= padL && this.mouseX <= W - padR && pts.length > 0) {
      const ratio = Math.max(0, Math.min(1, (this.mouseX - padL) / Math.max(1, plotW)));
      const idx = Math.round(ratio * (pts.length - 1));
      const p = pts[idx];
      const cx = xFor(idx);
      const cy = yForNav(p.nav);

      ctx.save();
      ctx.strokeStyle = COLORS.crosshair;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.beginPath();
      ctx.arc(cx, cy, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = COLORS.gold;
      ctx.fill();
      ctx.strokeStyle = '#0A0B0D';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Tooltip card
      const tipW = 176;
      const tipH = 62;
      const tipX = cx + 12 + tipW > W - padR ? cx - tipW - 12 : cx + 12;
      const tipY = Math.max(padT + 4, Math.min(padT + plotH - tipH - 4, cy - tipH / 2));

      drawRoundedRect(ctx, tipX, tipY, tipW, tipH, 8);
      ctx.fillStyle = COLORS.pillBg;
      ctx.fill();
      ctx.strokeStyle = COLORS.pillBorder;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.font = MONO_FONT_SM;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillStyle = COLORS.axisText;
      ctx.fillText(fmtTime(p.timestamp, true), tipX + 10, tipY + 8);
      ctx.fillStyle = COLORS.textPrimary;
      ctx.fillText(`NAV: ${this.currency}${fmtPrice(p.nav, 2)}`, tipX + 10, tipY + 25);
      ctx.fillStyle = Number(p.drawdown_pct || 0) > 0.01 ? COLORS.neg : COLORS.textSecondary;
      ctx.fillText(`DD:  -${Math.abs(Number(p.drawdown_pct || 0)).toFixed(2)}%`, tipX + 10, tipY + 41);
      ctx.restore();
    }
  }
}

/* ==========================================================================
   3. BacktestChart (Strategy vs Buy & Hold + Lower Drawdown Strip)
   ========================================================================== */

export class BacktestChart {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.currency = options.currency || '€';
    this.points = [];
    this.width = 0;
    this.height = 0;
    this.mouseX = -1;

    this.canvas.addEventListener('mousemove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      this.mouseX = e.clientX - rect.left;
      this.render();
    });
    this.canvas.addEventListener('mouseleave', () => {
      this.mouseX = -1;
      this.render();
    });

    this._ro = new ResizeObserver(() => this.resize());
    if (this.canvas.parentElement) {
      this._ro.observe(this.canvas.parentElement);
    }
    this.resize();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = rect.width;
    this.height = rect.height;
    this.canvas.width = Math.round(rect.width * dpr);
    this.canvas.height = Math.round(rect.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.render();
  }

  setData(rawCurve = [], initialCapital = 5000, currency) {
    if (currency) this.currency = currency;
    // Normalize flexible backend keys into canonical structure
    let peak = initialCapital;
    this.points = (rawCurve || []).map((pt, i) => {
      const nav = Number(pt.nav ?? pt.strategy_nav ?? pt.equity ?? initialCapital);
      const bh = Number(
        pt.buy_and_hold ??
          pt.buy_hold_nav ??
          pt.benchmark_nav ??
          pt.benchmark ??
          pt.bh_nav ??
          initialCapital
      );
      if (nav > peak) peak = nav;
      const computedDD = peak > 0 ? ((peak - nav) / peak) * 100 : 0;
      const dd = Math.abs(Number(pt.drawdown_pct ?? pt.drawdown ?? computedDD));
      const ts = Number(pt.timestamp ?? pt.time ?? i);
      return { timestamp: ts, nav, bh, drawdown_pct: dd };
    });
    this.render();
  }

  render() {
    const ctx = this.ctx;
    const W = this.width;
    const H = this.height;
    if (!W || !H) return;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, W, H);

    const pts = this.points;
    if (!pts.length) {
      ctx.fillStyle = COLORS.axisText;
      ctx.font = MONO_FONT;
      ctx.textAlign = 'center';
      ctx.fillText('Configure parameters and run a backtest to compare Strategy vs Buy & Hold.', W / 2, H / 2);
      return;
    }

    const padL = 14;
    const padR = 76;
    const padT = 16;
    const padB = 26;
    const plotW = W - padL - padR;
    const totalH = H - padT - padB;
    const eqH = Math.round(totalH * 0.72);
    const gap = 14;
    const ddTop = padT + eqH + gap;
    const ddH = totalH - eqH - gap;

    let minV = Infinity;
    let maxV = -Infinity;
    let maxDD = 1;
    for (const p of pts) {
      if (p.nav < minV) minV = p.nav;
      if (p.nav > maxV) maxV = p.nav;
      if (p.bh < minV) minV = p.bh;
      if (p.bh > maxV) maxV = p.bh;
      if (p.drawdown_pct > maxDD) maxDD = p.drawdown_pct;
    }

    if (maxV === minV) {
      maxV *= 1.01;
      minV *= 0.99;
    } else {
      const m = (maxV - minV) * 0.1;
      maxV += m;
      minV -= m;
    }

    const xFor = (i) =>
      pts.length === 1 ? padL + plotW / 2 : padL + (i / (pts.length - 1)) * plotW;
    const yForEq = (v) => padT + ((maxV - v) / (maxV - minV)) * eqH;
    const yForDD = (dd) => ddTop + (Math.min(dd, maxDD) / maxDD) * ddH;

    // Upper equity gridlines
    ctx.font = MONO_FONT;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    for (let g = 0; g <= 4; g++) {
      const r = g / 4;
      const y = Math.round(padT + r * eqH) + 0.5;
      const v = maxV - r * (maxV - minV);
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(W - padR, y);
      ctx.stroke();

      ctx.fillStyle = COLORS.axisText;
      ctx.fillText(fmtCompactCcy(v, this.currency), W - padR + 8, y);
    }

    // Lower drawdown frame & labels
    ctx.strokeStyle = COLORS.axisLine;
    ctx.beginPath();
    ctx.moveTo(padL, ddTop + 0.5);
    ctx.lineTo(W - padR, ddTop + 0.5);
    ctx.moveTo(padL, ddTop + ddH + 0.5);
    ctx.lineTo(W - padR, ddTop + ddH + 0.5);
    ctx.moveTo(W - padR + 0.5, padT);
    ctx.lineTo(W - padR + 0.5, ddTop + ddH);
    ctx.stroke();

    ctx.fillStyle = COLORS.axisText;
    ctx.font = MONO_FONT_SM;
    ctx.fillText('0.0%', W - padR + 8, ddTop + 4);
    ctx.fillText(`-${maxDD.toFixed(1)}%`, W - padR + 8, ddTop + ddH - 3);

    // Drawdown area & line
    ctx.beginPath();
    ctx.moveTo(xFor(0), ddTop);
    for (let i = 0; i < pts.length; i++) {
      ctx.lineTo(xFor(i), yForDD(pts[i].drawdown_pct));
    }
    ctx.lineTo(xFor(pts.length - 1), ddTop);
    ctx.closePath();
    ctx.fillStyle = COLORS.negFill;
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const x = xFor(i);
      const y = yForDD(pts[i].drawdown_pct);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = COLORS.neg;
    ctx.lineWidth = 1.1;
    ctx.stroke();

    // Benchmark (Buy & Hold) series — muted slate
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const x = xFor(i);
      const y = yForEq(pts[i].bh);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = COLORS.benchmark;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.restore();

    // Meridian Strategy subtle area fill + champagne gold line
    const grad = ctx.createLinearGradient(0, padT, 0, padT + eqH);
    grad.addColorStop(0, COLORS.goldSoft);
    grad.addColorStop(1, COLORS.goldZero);
    ctx.beginPath();
    ctx.moveTo(xFor(0), yForEq(pts[0].nav));
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(xFor(i), yForEq(pts[i].nav));
    }
    ctx.lineTo(xFor(pts.length - 1), padT + eqH);
    ctx.lineTo(xFor(0), padT + eqH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const x = xFor(i);
      const y = yForEq(pts[i].nav);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = COLORS.gold;
    ctx.lineWidth = 1.9;
    ctx.stroke();

    // Time axis
    if (pts.length > 1) {
      const span = pts[pts.length - 1].timestamp - pts[0].timestamp;
      const showDate = span > 86400 * 0.8;
      const ticks = Math.min(6, pts.length);
      ctx.fillStyle = COLORS.axisText;
      ctx.font = MONO_FONT_SM;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (let t = 0; t < ticks; t++) {
        const idx = Math.round((t / (ticks - 1)) * (pts.length - 1));
        ctx.fillText(fmtTime(pts[idx].timestamp, showDate), xFor(idx), ddTop + ddH + 6);
      }
    }

    // Hover crosshair & tooltip
    if (this.mouseX >= padL && this.mouseX <= W - padR && pts.length > 0) {
      const ratio = Math.max(0, Math.min(1, (this.mouseX - padL) / Math.max(1, plotW)));
      const idx = Math.round(ratio * (pts.length - 1));
      const p = pts[idx];
      const cx = xFor(idx);
      const cyNav = yForEq(p.nav);
      const cyBh = yForEq(p.bh);

      ctx.save();
      ctx.strokeStyle = COLORS.crosshair;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, ddTop + ddH);
      ctx.stroke();
      ctx.setLineDash([]);

      // Markers
      ctx.beginPath();
      ctx.arc(cx, cyBh, 3, 0, Math.PI * 2);
      ctx.fillStyle = COLORS.benchmark;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(cx, cyNav, 4, 0, Math.PI * 2);
      ctx.fillStyle = COLORS.gold;
      ctx.fill();
      ctx.strokeStyle = '#0A0B0D';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Tooltip
      const tipW = 196;
      const tipH = 82;
      const tipX = cx + 14 + tipW > W - padR ? cx - tipW - 14 : cx + 14;
      const tipY = Math.max(padT + 4, Math.min(padT + eqH - tipH - 4, cyNav - tipH / 2));

      drawRoundedRect(ctx, tipX, tipY, tipW, tipH, 8);
      ctx.fillStyle = COLORS.pillBg;
      ctx.fill();
      ctx.strokeStyle = COLORS.pillBorder;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.font = MONO_FONT_SM;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillStyle = COLORS.axisText;
      ctx.fillText(fmtTime(p.timestamp, true), tipX + 10, tipY + 8);
      ctx.fillStyle = COLORS.gold;
      ctx.fillText(`Meridian:  ${this.currency}${fmtPrice(p.nav, 2)}`, tipX + 10, tipY + 25);
      ctx.fillStyle = COLORS.textSecondary;
      ctx.fillText(`Buy&Hold:  ${this.currency}${fmtPrice(p.bh, 2)}`, tipX + 10, tipY + 41);
      ctx.fillStyle = p.drawdown_pct > 0.01 ? COLORS.neg : COLORS.textSecondary;
      ctx.fillText(`Drawdown:  -${p.drawdown_pct.toFixed(2)}%`, tipX + 10, tipY + 57);
      ctx.restore();
    }
  }
}
