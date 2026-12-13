# Meridian — All-Seeing Eye Quantitative Equities & Multi-Asset Desk

Autonomous **Equities-first** quantitative trading engine (`NVDA`, `AAPL`, `MSFT`, `AMZN`, `META`, `TSLA`, `AMD`, `ASML`, `SPY`, `QQQ` + 24/7 crypto companions `BTC-USD`, `ETH-USD`, `SOL-USD`, `LINK-USD`), **Official U.S. SEC EDGAR Institutional Deep Research Engine**, built-in online Bayesian self-learning AI brain, SQLite **Temporal Knowledge Graph (Graph-RAG unlimited memory)**, optional **Apple Silicon Ollama / Gemini / OpenAI 24/7 AI Watcher**, and cryptographically verifiable **€5.000,00 14-day paper-trading experiment framework**.

> **Belangrijk:** Meridian draait **100% op live echte markt-, nieuws- en SEC EDGAR-data** binnen een **realistische paper-trading omgeving** (echte spread, L2 orderboek-slippage, transactiekosten en extended-hours markturen). Je kunt het algoritme 1–2 weken volledig traceerbaar testen met `€5.000,00` nep-geld voordat je ooit beslist over echt kapitaal.

---

## Core Architecture ("The All-Seeing Eye")

1. **Equities-First Universe & Live Multi-Source Feeds**
   - **10 Primaire Aandelen & ETF's**: `NVDA`, `AAPL`, `MSFT`, `AMZN`, `META`, `TSLA`, `AMD`, `ASML` (Europese chipmachine-kampioen), `SPY` (S&P 500), `QQQ` (Nasdaq-100) met live `REGULAR` / `PRE` / `POST` / `CLOSED` marktstatus via Yahoo Finance (`1m`, `5m`, `15m`, `1h`, `1d`).
   - **4 24/7 Crypto Companions**: `BTC-USD`, `ETH-USD`, `SOL-USD`, `LINK-USD` via live Coinbase Exchange L2 orderbooks & candles + Kraken cross-venue basis.
   - **Live Macro & Nieuws**: Coinbase live `EUR/USD` FX, Alternative.me Crypto Fear & Greed Index, en 4 live RSS financiële nieuwskanalen (Yahoo Finance Equities, CNBC Markets, Google Finance Equities, Cointelegraph).

2. **Institutional Equity Deep Research Engine (`backend/research/deep_research.py`)**
   - Werkt op alle 10 aandelen én **elke willekeurige Amerikaanse ticker** die je intypt (`GOOGL`, `PLTR`, `JPM`, `NFLX`, ...).
   - **Officiële U.S. SEC EDGAR Integratie (geen API-key nodig)**:
     - Audited XBRL jaarcijfers & TTM-kwartaalcijfers (US-GAAP & IFRS-Full voor buitenlandse ADR's zoals `ASML`): Omzet + YoY-groei, Nettowinst & Nettomarge, Operationele Marge, Cash, Schuld, Verwaterde EPS, Market Cap en Trailing P/E.
     - Laatste officiële SEC filings (`10-K`, `10-Q`, `8-K`, `20-F`, `6-K`, `Form 4` insider trades) met directe klikbare `sec.gov`-links.
   - **1-Jaar Kwantitatieve Analyse**: 1D/5D/1M/3M/6M/1Y rendement, Alpha & OLS Beta t.o.v. `SPY`, 1Y Sharpe, Max Drawdown, 52-weken range, support/resistance pivots en `15m / 1h / 1d` trend-matrix.
   - **4-Pijler Research Rating (0–100) + Bull/Bear Case + €5.000 Trade Plan + Export naar Markdown (`.md`)**.

3. **7-Agent Regime-Adaptive Alpha Ensemble + Zelflerend AI-Brein (`backend/strategies/`, `backend/ai/`)**
   - **7 Alpha Agents**: `MTF & Macro Oculus`, `Trend & Momentum`, `Statistical Mean-Rev`, `Orderbook Microstructure`, `News & Catalyst NLP`, `Volatility Breakout`, en `Cross-Asset Lead-Lag` (`SPY`-benchmark voor aandelen, `BTC`-benchmark voor crypto).
   - **`MeridianAIBrain`**: Online Bayesian Beta-Binomial + Hedge meta-learner die na elke gesloten trade leert welke agents per marktregime echt edge hebben (`0.55x–1.75x`), plus een strikte **Expected-Value & Fee-Edge Gate** en **Multi-Timeframe Conflict Filter**.
   - **`TemporalMemoryGraph` (`backend/ai/memory_graph.py`)**: Zero-dependency SQLite Knowledge Graph (`kg_nodes` + `kg_edges`) voor **onbeperkt langetermijngeheugen** over weken en maanden heen. Haalt in `< 2 ms` via 2-hop Graph-RAG alleen de relevante historische `(Symbol, Regime, Side)`-lessen en nieuws-catalysts (~300 tokens) op.
   - **`LLMStrategist` (`backend/ai/llm_strategist.py`)**: Optionele 24/7 event-driven CIO-vetolaag + Deep Research memo-synthese via **lokale Ollama**, **Google Gemini**, of **OpenAI**.

4. **€5.000,00 EUR Paper Execution & SHA-256 Verifieerbare Experiment Audit Trail**
   - Native **EUR (`€`)** boekhouding met live `EUR/USD` wisselkoers, realistische spread/slippage/fees, en **Asymmetric Partial Take-Profit** (45% winst pakken op `+1.6 ATR` en stop-loss naar breakeven + fees).
   - Elke trade, AI-beslissing en equity-snapshot wordt gelogd in een **SHA-256 hash-chained JSONL audit log** (`experiments/<experiment_id>/audit_chain.jsonl`), compleet met `Verify chain` tamper-detectie, benchmark-vergelijking (`SPY`, Equities Basket, Crypto Basket) en **6 objectieve Live-Capital Readiness Gates**.

---

## Opzetten op jouw Apple M5 Pro (24 GB RAM) — Stap voor Stap

### Stap 1: Clone & Python Environment
```bash
git clone https://github.com/StansPersonalHub/meridian-all-seeing-trader.git
cd meridian-all-seeing-trader

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Stap 2: (Aanbevolen op M5 Pro 24 GB) Koppel Gratis Lokale AI Watcher via Ollama
Installeer [Ollama](https://ollama.com) op macOS en download **`qwen2.5:14b`** (ca. 9 GB RAM, ~1–2 sec responstijd op M5 Pro, ijzersterk in JSON + financieel nieuws):
```bash
ollama pull qwen2.5:14b
```
*(Alternatief voor ultra-licht achtergrondgebruik: `ollama pull gemma3:12b` of `qwen2.5:7b`.)*

Maak je `.env` bestand aan:
```bash
cp .env.example .env
```
Zet in `.env`:
```env
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:14b
```
*(Of gebruik `GEMINI_API_KEY=...` of `OPENAI_API_KEY=...` — of laat `.env` leeg om puur op het ingebouwde Bayesian Quant AI-brein + Knowledge Graph te draaien.)*

### Stap 3: Start Meridian 24/7 voor je €5.000 14-Daagse Experiment
**Direct starten:**
```bash
python3 run.py
```
**Of 24/7 met automatische herstart (aanbevolen voor 2 weken, ook met `caffeinate` tegen slaapstand op Mac):**
```bash
chmod +x scripts/run_24_7.sh
caffeinate -dimsu ./scripts/run_24_7.sh
```
**Of via Docker:**
```bash
touch meridian.db
docker compose up -d --build
```

Open daarna **`http://localhost:8000`** in je browser:
- **`Desk`** — Live aandelen (`NVDA` standaard) + crypto grafiek, 7-agent consensus, orderboek & posities.
- **`Research`** — Klik elk aandeel (of typ eender welke US-ticker zoals `GOOGL`, `PLTR`, `ASML`) voor het complete **SEC EDGAR + 1Y Quant Deep Research Dossier** & Markdown-export.
- **`Experiment`** — Klik **`New €5,000 trial`** om je schone 14-daagse SHA-256 audit-keten te starten en volg dagelijks je Alpha t.o.v. `SPY` & Basket, de AI Bayesian leermatrix, Knowledge Graph stats en de 6 Readiness Gates.

---

## Tests
```bash
pytest tests/ -v
```
