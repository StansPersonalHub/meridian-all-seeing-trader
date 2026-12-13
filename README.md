# Meridian — All-Seeing Eye Quantitative Paper Trading Desk

Autonomous 24/7 multi-agent quantitative trading engine, real-time multi-source financial news NLP system, online Bayesian self-learning AI brain, SQLite Temporal Knowledge Graph (Graph-RAG unlimited memory), and cryptographically verifiable **€5.000,00 14-day paper trading experiment framework**.

> **Important / Belangrijk:** Meridian executes **100% live market data** (Coinbase Exchange L2 orderbooks & candles, Kraken cross-venue basis, Yahoo Finance equities, Coinbase live EUR/USD FX, Alternative.me Fear & Greed Index, and 4 live RSS financial news wires) inside a **realistic simulated paper-trading account** (real L2 spread crossing, orderbook slippage walking, and exchange maker/taker fees). No real money is ever at risk until *you* decide after evaluating the full scientific 14-day audit trail.

---

## Core Architecture ("The All-Seeing Eye")

1. **7-Agent Regime-Adaptive Alpha Ensemble** (`backend/strategies/ensemble.py`)
   - **MTF & Macro Oculus (`mtf_macro`)** — `1h` + `15m` multi-timeframe trend alignment, cross-market crypto breadth, and live Crypto Fear & Greed guardrails.
   - **Trend & Momentum (`trend`)** — EMA(9/21/55) ATR-normalized ribbon, MACD histogram impulse, and ADX confirmation.
   - **Statistical Mean-Reversion (`mean_reversion`)** — Z-score vs SMA(20) & VWAP, Bollinger %B, Wilder RSI(14), and Keltner squeeze release awareness.
   - **Orderbook Microstructure (`microstructure`)** — Live Coinbase L2 depth Orderbook Imbalance (`OBI`), Stoikov micro-price skew, spread quality, and Coinbase-vs-Kraken cross-venue basis.
   - **News & Catalyst NLP (`news_sentiment`)** — Live Yahoo Finance, CNBC Markets, Cointelegraph & Google Finance Wire RSS ingestion with a 220+ term financial lexicon, negation/intensifier parsing, source credibility weighting, and 4-hour exponential time decay.
   - **Volatility Breakout (`vol_breakout`)** — Prior-bar Donchian(20) channel breakout, volume surge confirmation, and ATR(7)/ATR(21) expansion.
   - **Cross-Asset Lead-Lag (`cross_asset`)** — Bitcoin macro impulse spillover into altcoins (`ETH`, `SOL`, `XRP`, `LINK`, `AVAX`) and relative strength momentum.

2. **Built-In Self-Learning AI Brain & Temporal Knowledge Graph** (`backend/ai/`)
   - **`MeridianAIBrain` (`adaptive_brain.py`)**: Online Bayesian Beta-Binomial + Exponential-Weights meta-learner updating per-`(agent, regime)` skill multipliers (`0.55x–1.75x`) after every closed trade.
   - **Expected-Value & Fee-Edge Gate**: Vetoes any trade whose calibrated net Expected Value (`p_win * TP - (1 - p_win) * SL - roundtrip_costs`) falls below `min_ev_edge_bps` (default `10 bps`) or fights a strong `1h/15m` higher-timeframe trend.
   - **`TemporalMemoryGraph` (`memory_graph.py`)**: Zero-dependency SQLite Knowledge Graph (`kg_nodes` + `kg_edges`) storing unlimited historical trades, market regimes, news catalysts, Fear & Greed buckets, and auto-distilled `(Symbol, Regime, Side)` `Lesson` nodes. Performs `< 2 ms` 2-hop Graph-RAG context retrieval so an optional LLM watcher has effectively unlimited memory in ~300 tokens.
   - **`LLMStrategist` (`llm_strategist.py`)**: Optional event-driven 24/7 CIO veto overlay supporting **Google Gemini**, **OpenAI**, or **100% local Ollama** via `.env` (strict 4s timeout, fails open cleanly).

3. **Native EUR (`€5.000,00`) Asymmetric Paper Broker & Risk Manager** (`backend/execution/`)
   - Live `EUR/USD` conversion from Coinbase while keeping exchange charts & L2 orderbooks in native quote prices.
   - **Asymmetric Partial Take-Profit**: Automatically banks 45% of winning positions at `+1.6 ATR` and moves the stop-loss to **breakeven + fee buffer** so the remaining 55% rides as a risk-free runner.
   - Volatility-targeted ATR + fractional Kelly sizing, daily drawdown circuit breaker (`3.5%`), max gross exposure guard (`80%`), and 1-click Emergency Kill Switch.

4. **Cryptographically Verifiable 14-Day Experiment Tracker** (`backend/experiment/tracker.py`)
   - Every trade entry, partial TP, exit, config change, and periodic equity snapshot is persisted in SQLite AND appended to a **SHA-256 hash-chained JSONL audit ledger** (`experiments/<experiment_id>/audit_chain.jsonl`).
   - Compares your live EUR NAV against both **Bitcoin Buy & Hold** and an **Equal-Weight 6-Crypto Basket** over the exact same timestamps.
   - Tracks **6 Institutional Live-Capital Readiness Gates** (Min 30 Closed Trades, Positive Alpha vs Basket, Sharpe >= 1.2, Max Drawdown <= 6%, Profit Factor >= 1.3, 100% Verified SHA-256 Chain).
   - 1-click **Markdown Audit Report** and **JSON Audit Bundle** export right from the `Experiment` tab.

---

## Quick Start (Lokaal op Mac / Linux / Windows)

### 1. Clone & Installeer Dependencies
```bash
git clone https://github.com/StansPersonalHub/meridian-all-seeing-trader.git
cd meridian-all-seeing-trader

python3 -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. (Optioneel) Koppel een 24/7 AI LLM Watcher (Ollama / Gemini / OpenAI)
Meridian werkt **direct out-of-the-box** met het ingebouwde zelflerende Bayesian Quant AI-brein + Knowledge Graph (geen API-key nodig).
Wil je daarnaast een extra LLM-strategist als 24/7 CIO-vetolaag (gevoed met 2-hop Graph-RAG geheugen)?

```bash
cp .env.example .env
# Vul in .env één optie in:
# - Lokaal & gratis met Ollama:  OLLAMA_URL=http://localhost:11434  +  OLLAMA_MODEL=qwen2.5:14b
# - Of Google Gemini:            GEMINI_API_KEY=...
# - Of OpenAI:                   OPENAI_API_KEY=...
```

### 3. Start Meridian & Open de Live Terminal
```bash
python3 run.py
```
Open vervolgens **`http://localhost:8000`** in je browser.

### 4. Start je Schone €5.000,00 14-Daagse Experiment
1. Klik in de bovenste balk op **`Experiment`**.
2. Klik op **`New €5,000 trial`** (tweemaal klikken ter bevestiging) om een schone `EXP-YYYYMMDD-XXXX` SHA-256 audit-keten en benchmark-snapshot te starten.
3. Laat Meridian 1–2 weken 24/7 draaien (zie hieronder).

---

## 24/7 Draaien voor je 2-Weken Experiment

### Optie A — Docker (Aanbevolen voor Mac / Linux / VPS)
```bash
touch meridian.db
docker compose up -d --build
# Logs bekijken:
docker compose logs -f
```
De SQLite-database (`meridian.db`) en de SHA-256 audit-keten (`experiments/`) worden automatisch persistent opgeslagen.

### Optie B — 24/7 Auto-Restart Script in `tmux` (VPS / Linux / Mac)
```bash
chmod +x scripts/run_24_7.sh
tmux new -s meridian './scripts/run_24_7.sh'
# Detach met Ctrl+B, daarna D. Later terugkijken met:
tmux attach -t meridian
```

### Optie C — Met Lokale Ollama als Gratis 24/7 AI Watcher
```bash
# Installeer Ollama (https://ollama.com) en download een snel, sterk model:
ollama pull qwen2.5:14b   # of llama3.2 voor lichtere laptops

# Zet in .env:
# OLLAMA_URL=http://localhost:11434
# OLLAMA_MODEL=qwen2.5:14b

python3 run.py
```

---

## Tests & Verificatie
```bash
pytest tests/ -v
```

### Belangrijke API Endpoints
- `GET /` — Live Obsidian & Champagne-Brass Terminal UI
- `WS /ws/stream` — Real-time state, orderbooks, signals, macro & AI telemetry stream
- `GET /api/experiment/status` — Live 14-day progress, EUR NAV, Alpha vs Benchmarks & Readiness Gates
- `GET /api/experiment/verify` — Cryptographic SHA-256 integrity verification of the audit chain
- `GET /api/experiment/report?format=markdown` — Downloadable scientific audit report (`.md` or `.json`)
- `GET /api/graph/stats` & `GET /api/graph/context/{symbol}` — Temporal Knowledge Graph (Graph-RAG) inspection
- `POST /api/backtest` — Zero-lookahead walk-forward historical backtesting on real exchange data
