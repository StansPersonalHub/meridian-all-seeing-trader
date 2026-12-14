# Meridian v4.0 — All-Seeing Eye Institutional Quantitative Desk (PAPER TRADING ONLY)

Autonomous **Equities-first** + 24/7 Crypto quantitative paper-trading engine (`10.338` U.S. SEC-listed stocks + core large-caps `NVDA`, `AAPL`, `MSFT`, `AMZN`, `META`, `TSLA`, `AMD`, `ASML`, `SPY`, `QQQ` + `BTC-USD`, `ETH-USD`, `SOL-USD`, `LINK-USD`), **Live SEC EDGAR Form 4 Insider Cluster & Form 8-K Scanner**, **US-Equity Options Flow & IV Skew Analyzer**, **7-Agent Online Bayesian Self-Learning AI Brain**, **SQLite Temporal Knowledge Graph (Graph-RAG)**, **Transaction-Cost Analysis (TCA) & Self-Diagnostics**, **Telegram/Discord Live Phone Alerts**, and a **cryptographically verifiable SHA-256 €5.000,00 14-day paper-trading trial framework**.

> **100% PAPER TRADING ONLY:** Meridian draait uitsluitend met virtueel paper-trading kapitaal (`€5.000,00` startkapitaal) op **100% echte live markt-, nieuws-, SEC EDGAR- en optiedata**. De optionele Alpaca-koppeling blokkeert hard iedere live/echt-geld URL op codeniveau.

---

## Institutional Architecture (v4.0 Final Suite)

1. **All-Seeing Eye Universe (10.338 SEC-Aandelen + 24/7 Crypto)**
   - **Live Feeds:** Sub-seconde Coinbase Exchange WebSocket (`BTC/ETH/SOL/LINK`), Yahoo Finance real-time aandelen (`REGULAR` / `PRE` / `POST` / `CLOSED`), optionele **Alpaca Paper IEX NBBO** feed, en live macro-context (`VIX`, `US10Y`, `WTI Crude`, `Gold`, `EUR/USD`, Fear & Greed).
   - **14 Live Financiële Nieuwskanalen + Causal Supply-Chain Map:** Koppelt live macro- en bedrijfsnieuws aan 12 causale supply-chain thema's (AI chips, cloud, grid/power, cybersecurity, defense, GLP-1, reshoring, enz.) in een visuele **Left → Right Causal Flow Map** met 100% fact-checked herkomst.
   - **Live SEC EDGAR Form 4 & Form 8-K Atom Scanner:** Detecteert realtime insider buying clusters (Form 4) en materiële 8-K filings (FDA, M&A, contracten) zonder API-key.
   - **US-Equity Options Flow & IV Skew (`backend/data/options_flow.py`):** Analyseert nearest-expiry call/put volume-ratio, unusual options sweeps en ATM implied-volatility skew (15 min cache, gratis).

2. **7-Agent Bayesian AI Brain + Cross-Sectional Relative Strength**
   - **7 Alpha Agents:** `MTF & Macro Oculus`, `Trend & Momentum` (verrijkt met cross-sectionele Relative Strength vs `SPY`/`BTC`), `Statistical Mean-Rev`, `Orderbook Microstructure`, `News & Catalyst NLP`, `Volatility Breakout`, en `Cross-Asset Lead-Lag`.
   - **Online Bayesian Learning:** Past agent-gewichten automatisch aan op basis van echte gesloten trade-resultaten (`0.55x–1.75x`), gekoppeld aan een strikte **Net-EV Gate** (alleen traden als verwachte winst kosten + slippage ruim verslaat) en **MTF-Trend Filter**.
   - **Unlimited Memory (`TemporalMemoryGraph`):** Slaat elk nieuwsfeit, thema, trade-episode en geleerde les op in SQLite (`kg_nodes` / `kg_edges`) voor `< 2 ms` Graph-RAG geheugen zonder context-limiet.

3. **Institutional Risk, Execution Realism & Guards (v3.0 + v4.0)**
   - **Dynamic VIX Volatility-Targeting:** Schakelt positiegrootte automatisch terug bij marktstress (`Normal 1.0x` → `Cautious` → `Defensive` → `Crisis Cash-First 0.40x` + `+6 pt` strengere instapgrens).
   - **Opening-Bell & Closing-Auction Guard:** Blokkeert nieuwe aandeel-entries tijdens de eerste `15 min` (`09:30–09:45 ET`) en laatste `10 min` (`15:50–16:00 ET`) op US-beursdagen tegen openingschaos en slotveiling-imbalances (24/7 crypto blijft vrij).
   - **FOMC & 24h Corporate Earnings Blackout:** Voorkomt binaire overnight gap-risico's rond Federal Reserve rentebesluiten (2026–2027 kalender) en geplande kwartaalcijfers.
   - **Sector Concentration Cap (`30%`) & Pairwise Return Correlation Cap (`0.80`):** Voorkomt dat het algoritme per ongeluk 4 identieke halfgeleider- of crypto-bets tegelijk opent.
   - **Publication-Grade Realism:** Standaard alleen reguliere NYSE/Nasdaq beursuren, `$5` minimumprijs, `$5M/dag` dollar-volume liquiditeitsfilter, small-cap short-block, en pro-rata `1.5%` APR equity short-borrow fee.

4. **Verifieerbare Wetenschap, TCA & Live Meldingen**
   - **SHA-256 Hash-Chained Audit Ledger:** Elke trade, configuratie-hash en 5-minuten equity-snapshot wordt onveranderbaar vastgelegd in `experiments/<EXP-ID>/audit_chain.jsonl` en is offline te verifiëren met `python3 scripts/verify_audit.py`.
   - **Transaction-Cost Analysis (TCA) & Self-Diagnostics (`GET /api/experiment/diagnostics`):** Meet exact je totale volume, gewogen slippage (bps), effectieve fees, totale execution drag (% van kapitaal), winst/verlies per AI-agent, en per US-beurssessie.
   - **Live Telegram & Discord Alerts + Dagelijkse Slotbrief:** Optionele directe meldingen op je telefoon bij iedere paper-trade, SEC Form 4 insider cluster, kill-switch, en automatisch om `16:05 ET` een dagoverzicht met NAV & SHA-256 hash.
   - **Crash-Proof 24/7 Persistence:** SQLite `WAL` + `synchronous=FULL` slaat na elke fill direct alles op (inclusief posities, dynamische aandelen, ATR, cooldowns, gedachten en AI-gewichten). `./scripts/run_24_7.sh` houdt je Mac wakker (`caffeinate -is`), maakt elke herstart een veilige hot-backup (laatste 24 bewaard) en herstart automatisch bij fouten.

---

## Startgids voor Volgende Week op jouw Apple M5 Pro (24 GB RAM)

### Stap 1: Repo ophalen & bijwerken
```bash
git clone https://github.com/StansPersonalHub/meridian-all-seeing-trader.git
cd meridian-all-seeing-trader
git pull origin main

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Stap 2: (Aanbevolen) Lokale AI CIO op je M5 Pro via Ollama
Installeer [Ollama](https://ollama.com) en download **`qwen2.5:14b`** (~9 GB RAM, razendsnel op M5 Pro):
```bash
ollama pull qwen2.5:14b
```

### Stap 3: `.env` configureren (allemaal optioneel)
```bash
cp .env.example .env
```
Vul in `.env` in wat je wilt activeren:
```env
# 1. Lokale 24/7 AI Strategist op Apple M5 Pro (gratis, onbeperkt)
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:14b

# 2. Optioneel: Gratis Alpaca PAPER API voor echte IEX NBBO & paper order-mirroring
#    (https://app.alpaca.markets -> Paper Trading -> API Keys)
# ALPACA_PAPER_API_KEY=PK...
# ALPACA_PAPER_SECRET_KEY=...

# 3. Optioneel: Live telefoonmeldingen (Trades, SEC Form 4 clusters, Dagelijkse 16:05 ET brief)
# DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
# TELEGRAM_BOT_TOKEN=123456:ABC...
# TELEGRAM_CHAT_ID=987654321
```

### Stap 4: Start de 14-daagse 24/7 Watchdog
```bash
chmod +x scripts/run_24_7.sh
./scripts/run_24_7.sh
```
Open daarna **`http://localhost:8000`** op jouw Mac:
1. Ga naar het tabblad **`Experiment`** en klik 2× op **`New €5,000 trial`** om jouw officiële, schone 14-daagse SHA-256 proef te starten.
2. Klik eventueel op **`Test alert`** om je Discord/Telegram koppeling direct te checken.
3. Volg op **`Mind`** live de causale nieuws-verbindingen & redenering, op **`Desk`** de grafieken & posities, en op **`Experiment`** de 6 Readiness Gates + TCA & Self-Diagnostics.
4. Na 14 dagen: download het volledige rapport (`Report (.md)` + `Audit (.json)` + `SHA-256 (.jsonl)`) en draai:
```bash
python3 scripts/verify_audit.py
```

---

## Tests draaien
```bash
python3 -m pytest tests/test_meridian_v4.py tests/test_institutional_quant_v3.py tests/test_crash_recovery.py tests/test_publication_realism.py tests/test_equities_and_research_api.py -v
```
