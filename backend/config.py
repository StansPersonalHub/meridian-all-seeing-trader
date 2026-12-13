"""Configuration and universe definitions for Meridian Quantitative Trading Desk."""

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "meridian.db"
FRONTEND_DIR = BASE_DIR / "frontend"


@dataclass(frozen=True)
class SymbolSpec:
    symbol: str
    name: str
    asset_class: str  # "crypto" | "equity"
    coinbase_id: str | None = None
    kraken_pair: str | None = None
    yahoo_symbol: str | None = None
    keywords: tuple[str, ...] = ()
    price_decimals: int = 2
    qty_decimals: int = 4


UNIVERSE: list[SymbolSpec] = [
    # 24/7 Live Crypto Markets (Coinbase Exchange + Kraken cross-venue)
    SymbolSpec(
        symbol="BTC-USD",
        name="Bitcoin",
        asset_class="crypto",
        coinbase_id="BTC-USD",
        kraken_pair="XBTUSD",
        yahoo_symbol="BTC-USD",
        keywords=("bitcoin", "btc", "satoshi", "halving", "spot bitcoin", "bitcoin etf", "microstrategy", "strategy"),
        price_decimals=2,
        qty_decimals=5,
    ),
    SymbolSpec(
        symbol="ETH-USD",
        name="Ethereum",
        asset_class="crypto",
        coinbase_id="ETH-USD",
        kraken_pair="ETHUSD",
        yahoo_symbol="ETH-USD",
        keywords=("ethereum", "eth", "ether", "vitalik", "erc-20", "ethereum etf", "layer 2", "staking"),
        price_decimals=2,
        qty_decimals=4,
    ),
    SymbolSpec(
        symbol="SOL-USD",
        name="Solana",
        asset_class="crypto",
        coinbase_id="SOL-USD",
        kraken_pair="SOLUSD",
        yahoo_symbol="SOL-USD",
        keywords=("solana", "sol", "phantom", "jupiter", "jito", "solana etf"),
        price_decimals=2,
        qty_decimals=3,
    ),
    SymbolSpec(
        symbol="XRP-USD",
        name="XRP",
        asset_class="crypto",
        coinbase_id="XRP-USD",
        kraken_pair="XRPUSD",
        yahoo_symbol="XRP-USD",
        keywords=("xrp", "ripple", "rlusd"),
        price_decimals=4,
        qty_decimals=1,
    ),
    SymbolSpec(
        symbol="LINK-USD",
        name="Chainlink",
        asset_class="crypto",
        coinbase_id="LINK-USD",
        kraken_pair="LINKUSD",
        yahoo_symbol="LINK-USD",
        keywords=("chainlink", "link", "ccip", "price oracle", "blockchain oracle", "defi oracle"),
        price_decimals=3,
        qty_decimals=2,
    ),
    SymbolSpec(
        symbol="AVAX-USD",
        name="Avalanche",
        asset_class="crypto",
        coinbase_id="AVAX-USD",
        kraken_pair="AVAXUSD",
        yahoo_symbol="AVAX-USD",
        keywords=("avalanche", "avax", "subnet"),
        price_decimals=2,
        qty_decimals=2,
    ),
    # US Equities & Macro Benchmarks (Yahoo Finance live/intraday)
    SymbolSpec(
        symbol="NVDA",
        name="NVIDIA",
        asset_class="equity",
        yahoo_symbol="NVDA",
        keywords=("nvidia", "nvda", "blackwell", "jensen huang", "gpu", "ai chips", "semiconductor"),
        price_decimals=2,
        qty_decimals=2,
    ),
    SymbolSpec(
        symbol="AAPL",
        name="Apple",
        asset_class="equity",
        yahoo_symbol="AAPL",
        keywords=("apple", "aapl", "iphone", "tim cook", "cupertino"),
        price_decimals=2,
        qty_decimals=2,
    ),
    SymbolSpec(
        symbol="SPY",
        name="S&P 500 ETF",
        asset_class="equity",
        yahoo_symbol="SPY",
        keywords=("s&p 500", "sp500", "spy", "wall street", "stocks", "fed", "federal reserve", "cpi", "inflation", "powell", "treasury", "rate cut", "payroll"),
        price_decimals=2,
        qty_decimals=2,
    ),
    SymbolSpec(
        symbol="TSLA",
        name="Tesla",
        asset_class="equity",
        yahoo_symbol="TSLA",
        keywords=("tesla", "tsla", "elon musk", "ev", "robotaxi", "cybertruck"),
        price_decimals=2,
        qty_decimals=2,
    ),
]

SYMBOL_MAP: dict[str, SymbolSpec] = {s.symbol: s for s in UNIVERSE}
CRYPTO_SYMBOLS: list[str] = [s.symbol for s in UNIVERSE if s.asset_class == "crypto"]
EQUITY_SYMBOLS: list[str] = [s.symbol for s in UNIVERSE if s.asset_class == "equity"]

DEFAULT_STRATEGY_WEIGHTS: dict[str, float] = {
    "mtf_macro": 0.22,
    "trend": 0.20,
    "mean_reversion": 0.14,
    "microstructure": 0.14,
    "news_sentiment": 0.14,
    "vol_breakout": 0.09,
    "cross_asset": 0.07,
}

EXPERIMENTS_DIR = BASE_DIR / "experiments"
EUR_FX_URL = "https://api.coinbase.com/v2/exchange-rates?currency=EUR"
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=5"

NEWS_RSS_FEEDS: list[tuple[str, str]] = [
    ("Yahoo Finance", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=BTC-USD,ETH-USD,SOL-USD,NVDA,AAPL,SPY,TSLA&region=US&lang=en-US"),
    ("CNBC Markets", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Google Finance Wire", "https://news.google.com/rss/search?q=bitcoin+OR+ethereum+OR+solana+OR+stock+market+OR+federal+reserve&hl=en-US&gl=US&ceid=US:en"),
]
