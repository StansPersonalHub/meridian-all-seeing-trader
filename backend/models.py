"""Strongly-typed Pydantic domain models shared across all Meridian v2.0 subsystems."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from backend.config import DEFAULT_STRATEGY_WEIGHTS

AssetClass = Literal["crypto", "equity"]
Timeframe = Literal["1m", "5m", "15m", "1h"]
MarketRegime = Literal["TRENDING_UP", "TRENDING_DOWN", "MEAN_REVERTING", "HIGH_VOLATILITY"]
OrderSide = Literal["BUY", "SELL"]
PositionSide = Literal["LONG", "SHORT"]
SignalAction = Literal["STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL"]
ImpactTier = Literal["HIGH", "MEDIUM", "LOW"]
NewsCategory = Literal["MACRO", "REGULATORY", "EARNINGS", "ETF_FLOW", "SECURITY", "MARKET", "GENERAL"]
TradeAction = Literal[
    "OPEN",
    "CLOSE",
    "PARTIAL_TP",
    "STOP_LOSS",
    "TAKE_PROFIT",
    "TRAILING_STOP",
    "SIGNAL_EXIT",
    "MANUAL",
    "KILL_SWITCH",
]
RiskStatus = Literal["NOMINAL", "CAUTION", "HALTED"]
AIVerdict = Literal[
    "APPROVE",
    "VETO_LOW_EV",
    "VETO_MTF_CONFLICT",
    "VETO_LLM",
    "VETO_RISK",
    "HOLD",
]


class Candle(BaseModel):
    timestamp: int  # Unix epoch seconds
    open: float
    high: float
    low: float
    close: float
    volume: float


class OrderBookLevel(BaseModel):
    price: float
    size: float


class OrderBook(BaseModel):
    symbol: str
    venue: str
    timestamp: float
    bids: list[OrderBookLevel] = Field(default_factory=list)
    asks: list[OrderBookLevel] = Field(default_factory=list)
    best_bid: float = 0.0
    best_ask: float = 0.0
    mid_price: float = 0.0
    spread_bps: float = 0.0
    imbalance: float = 0.0  # [-1.0, +1.0] positive = bid heavy


class MacroContext(BaseModel):
    eur_usd_rate: float = 1.08  # 1 EUR = X USD
    fear_greed_value: int = 50
    fear_greed_label: str = "Neutral"
    fear_greed_delta_24h: int = 0
    crypto_breadth_pct: float = 50.0  # % of crypto universe above 1h EMA21
    median_1h_return_pct: float = 0.0
    avg_news_sentiment: float = 0.0
    vix: float | None = None
    us10y_yield: float | None = None
    crude_oil: float | None = None
    gold_price: float | None = None
    updated_at: float = 0.0


class MarketTick(BaseModel):
    symbol: str
    name: str
    asset_class: AssetClass
    venue: str
    price: float
    bid: float
    ask: float
    spread_bps: float
    change_24h_pct: float
    volume_24h: float
    high_24h: float
    low_24h: float
    timestamp: float
    latency_ms: float = 0.0
    cross_venue_price: float | None = None
    cross_venue_spread_bps: float | None = None
    market_open: bool = True
    market_state: str = "REGULAR"  # "REGULAR" | "PRE" | "POST" | "CLOSED" | "24/7"
    quote_timestamp: float | None = None
    dollar_volume_24h: float = 0.0


class NewsItem(BaseModel):
    id: str
    title: str
    summary: str = ""
    source: str
    url: str
    published_at: float
    symbols: list[str] = Field(default_factory=list)
    sentiment_score: float = 0.0  # [-1.0, +1.0]
    confidence: float = 0.5  # [0.0, 1.0]
    impact: ImpactTier = "LOW"
    category: NewsCategory = "GENERAL"
    matched_terms: list[str] = Field(default_factory=list)


class SymbolSentiment(BaseModel):
    symbol: str
    score: float = 0.0  # Time-decayed weighted sentiment [-1.0, +1.0]
    momentum: float = 0.0  # Recent vs older sentiment shift
    article_count: int = 0
    high_impact_count: int = 0
    latest_headline: str | None = None
    updated_at: float = 0.0


class AgentVote(BaseModel):
    agent_name: str
    display_name: str
    score: float  # [-1.0, +1.0]
    confidence: float  # [0.0, 1.0]
    weight: float  # Effective regime + AI-learned weight
    weighted_contribution: float  # Contribution to composite [-100, +100]
    rationale: str
    key_metrics: dict[str, Any] = Field(default_factory=dict)


class CompositeSignal(BaseModel):
    symbol: str
    timestamp: float
    regime: MarketRegime
    composite_score: float  # [-100.0, +100.0]
    confidence: float  # [0.0, 1.0]
    action: SignalAction
    target_entry: float
    stop_loss: float
    take_profit: float
    atr: float
    rsi_14: float
    ema_9: float
    ema_21: float
    ema_55: float
    vwap: float
    adx_14: float
    bb_upper: float
    bb_lower: float
    htf_bias: float = 0.0  # Multi-timeframe (1h + 15m) bias [-1, +1]
    expected_edge_bps: float = 0.0  # AI estimated net EV after fees/slippage
    ai_verdict: AIVerdict = "HOLD"
    ai_thesis: str = ""
    agents: list[AgentVote] = Field(default_factory=list)
    rationale: str = ""


class Position(BaseModel):
    symbol: str
    side: PositionSide
    quantity: float
    entry_price: float
    current_price: float
    stop_loss: float
    take_profit: float
    trailing_stop: float
    unrealized_pnl: float = 0.0  # Account currency (EUR when currency=EUR)
    unrealized_pnl_pct: float = 0.0
    notional_value: float = 0.0  # Account currency
    opened_at: float
    strategy_source: str = "meridian_ai_ensemble"
    fees_paid: float = 0.0  # Account currency
    entry_score: float = 0.0
    highest_price: float = 0.0
    lowest_price: float = 0.0
    partial_tp_taken: bool = False
    entry_regime: MarketRegime = "MEAN_REVERTING"
    entry_agent_votes: dict[str, float] = Field(default_factory=dict)


class TradeRecord(BaseModel):
    id: str
    symbol: str
    side: PositionSide
    action: TradeAction
    quantity: float
    entry_price: float
    exit_price: float | None = None
    fill_price: float
    slippage_bps: float
    fee_usd: float  # Kept for backwards compatibility (represents account-currency fee)
    realized_pnl: float = 0.0  # Account currency (EUR)
    realized_pnl_pct: float = 0.0
    hold_seconds: float = 0.0
    timestamp: float
    rationale: str = ""
    agent_contributions: dict[str, float] = Field(default_factory=dict)
    fx_rate_used: float = 1.08
    experiment_id: str | None = None


class EquityPoint(BaseModel):
    timestamp: float
    nav: float
    cash: float
    unrealized_pnl: float
    realized_pnl: float
    drawdown_pct: float
    benchmark_nav: float | None = None


class DecisionLogEntry(BaseModel):
    timestamp: float
    symbol: str
    regime: MarketRegime
    composite_score: float
    action: SignalAction
    executed: bool
    reason: str
    ai_verdict: AIVerdict = "HOLD"
    expected_edge_bps: float = 0.0


class RiskState(BaseModel):
    daily_pnl: float = 0.0
    daily_pnl_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    current_drawdown_pct: float = 0.0
    gross_exposure_usd: float = 0.0  # Account currency notional
    gross_exposure_pct: float = 0.0
    open_positions_count: int = 0
    circuit_breaker_tripped: bool = False
    kill_switch_active: bool = False
    status: RiskStatus = "NOMINAL"
    vol_target_multiplier: float = 1.0
    vol_posture: str = "Normal"
    sector_exposures_pct: dict[str, float] = Field(default_factory=dict)


class PerformanceMetrics(BaseModel):
    currency: str = "EUR"
    eur_usd_rate: float = 1.08
    nav: float
    cash: float
    initial_capital: float
    total_pnl: float
    total_return_pct: float
    realized_pnl: float
    unrealized_pnl: float
    total_fees_usd: float
    total_trades: int
    closed_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    profit_factor: float
    sharpe_ratio: float
    max_drawdown_pct: float
    avg_win_usd: float
    avg_loss_usd: float
    expectancy_usd: float


class AIBrainStatus(BaseModel):
    mode: str = "Meridian Bayesian Quant AI"
    llm_provider: str | None = None
    llm_active: bool = False
    total_evaluations: int = 0
    approved_count: int = 0
    vetoed_low_ev: int = 0
    vetoed_mtf_conflict: int = 0
    vetoed_llm: int = 0
    learning_updates: int = 0
    learned_multipliers: dict[str, float] = Field(default_factory=dict)
    agent_posterior_win_rate: dict[str, float] = Field(default_factory=dict)
    recent_theses: list[dict[str, Any]] = Field(default_factory=list)


class ExperimentStatus(BaseModel):
    experiment_id: str
    name: str
    currency: str = "EUR"
    initial_capital: float = 5000.0
    started_at: float
    target_days: int = 14
    elapsed_hours: float = 0.0
    progress_pct: float = 0.0
    config_hash: str
    audit_chain_length: int = 0
    audit_chain_verified: bool = True
    latest_chain_hash: str = ""
    current_nav: float = 5000.0
    strategy_return_pct: float = 0.0
    btc_benchmark_return_pct: float = 0.0
    basket_benchmark_return_pct: float = 0.0
    alpha_vs_btc_pct: float = 0.0
    alpha_vs_basket_pct: float = 0.0
    fee_drag_pct: float = 0.0
    readiness_gates: list[dict[str, Any]] = Field(default_factory=list)
    readiness_verdict: str = "IN_PROGRESS"


class BotConfig(BaseModel):
    currency: str = "EUR"
    autonomous_enabled: bool = True
    initial_capital: float = 5000.0
    risk_per_trade_pct: float = 1.0
    max_position_pct: float = 24.0
    max_gross_exposure_pct: float = 80.0
    daily_drawdown_limit_pct: float = 3.5
    entry_threshold: float = 32.0
    exit_threshold: float = 16.0
    min_ev_edge_bps: float = 10.0
    taker_fee_bps: float = 6.0
    maker_fee_bps: float = 4.0
    atr_stop_multiplier: float = 2.0
    atr_tp_multiplier: float = 3.8
    partial_tp_enabled: bool = True
    mtf_filter_enabled: bool = True
    allow_shorting: bool = True
    allow_short_small_caps: bool = False
    cooldown_seconds: int = 300
    trade_extended_hours: bool = False
    trade_equities_when_closed: bool = False
    min_equity_dollar_volume_usd: float = 5_000_000.0
    min_equity_price_usd: float = 5.0
    equity_short_borrow_apr_pct: float = 1.5
    max_sector_exposure_pct: float = 30.0
    max_pair_correlation: float = 0.80
    vix_vol_targeting_enabled: bool = True
    earnings_blackout_hours: float = 24.0
    fomc_blackout_enabled: bool = True
    opening_bell_guard_minutes: int = 15
    closing_bell_guard_minutes: int = 10
    sec_filings_enabled: bool = True
    relative_strength_enabled: bool = True
    options_flow_enabled: bool = True
    notifications_enabled: bool = True
    passive_limit_execution: bool = True
    limit_order_ttl_seconds: int = 45
    quarter_kelly_sizing: bool = True
    auto_promote_discoveries: bool = True
    max_dynamic_symbols: int = 8
    strategy_weights: dict[str, float] = Field(
        default_factory=lambda: dict(DEFAULT_STRATEGY_WEIGHTS)
    )


class ThoughtEvent(BaseModel):
    id: str
    timestamp: float
    stage: Literal[
        "NEWS_SCAN",
        "CAUSAL_LINK",
        "RADAR_PROMOTE",
        "SIGNAL_EVAL",
        "EV_GATE",
        "LLM_REVIEW",
        "PAPER_EXEC",
        "BAYESIAN_LEARN",
    ]
    symbol: str | None = None
    headline: str
    detail: str = ""
    sentiment: Literal["pos", "neg", "gold", "neutral"] = "neutral"
    metrics: dict[str, Any] = Field(default_factory=dict)


class ManualOrderRequest(BaseModel):
    symbol: str
    side: OrderSide
    notional_usd: float | None = None  # Account currency notional (EUR)
    quantity: float | None = None
    stop_loss_pct: float | None = 1.8
    take_profit_pct: float | None = 3.6


class BacktestRequest(BaseModel):
    symbol: str = "NVDA"
    timeframe: Timeframe = "1h"
    initial_capital: float = 5000.0
    entry_threshold: float = 32.0
    risk_per_trade_pct: float = 1.0
    fee_bps: float = 6.0
    allow_shorting: bool = True


class BacktestResult(BaseModel):
    symbol: str
    timeframe: Timeframe
    bars_tested: int
    start_time: int
    end_time: int
    initial_capital: float
    final_nav: float
    total_return_pct: float
    buy_and_hold_pct: float
    alpha_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown_pct: float
    win_rate_pct: float
    profit_factor: float
    expectancy_usd: float
    total_trades: int
    total_fees_usd: float
    equity_curve: list[dict[str, Any]] = Field(default_factory=list)
    trades: list[dict[str, Any]] = Field(default_factory=list)
    regime_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
