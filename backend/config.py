"""Configuration and Equities-first universe definitions for Meridian All-Seeing Eye."""

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "meridian.db"
FRONTEND_DIR = BASE_DIR / "frontend"
EXPERIMENTS_DIR = BASE_DIR / "experiments"

# HARD SAFETY INVARIANT: Meridian executes ONLY simulated paper trades (zero real brokerage routing).
PAPER_TRADING_ONLY: bool = True
MAX_DYNAMIC_POOL: int = 12

SEC_USER_AGENT = "MeridianQuantResearch/2.0 (research@meridian-desk.local)"
EUR_FX_URL = "https://api.coinbase.com/v2/exchange-rates?currency=EUR"
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=5"


@dataclass(frozen=True)
class SymbolSpec:
    symbol: str
    name: str
    asset_class: str  # "equity" | "crypto"
    sector: str = "Market"
    coinbase_id: str | None = None
    kraken_pair: str | None = None
    yahoo_symbol: str | None = None
    keywords: tuple[str, ...] = ()
    price_decimals: int = 2
    qty_decimals: int = 4


# Equities & ETFs FIRST (Primary Focus) + 24/7 Major Crypto Companion
UNIVERSE: list[SymbolSpec] = [
    # --- Primary US & European Institutional Equities & ETFs ---
    SymbolSpec(
        symbol="NVDA",
        name="NVIDIA",
        asset_class="equity",
        sector="Semiconductors & AI",
        yahoo_symbol="NVDA",
        keywords=("nvidia", "nvda", "blackwell", "rubin", "jensen huang", "gpu", "ai chips", "cuda"),
        price_decimals=2,
        qty_decimals=3,
    ),
    SymbolSpec(
        symbol="AAPL",
        name="Apple",
        asset_class="equity",
        sector="Consumer Tech",
        yahoo_symbol="AAPL",
        keywords=("apple", "aapl", "iphone", "tim cook", "cupertino", "app store", "macbook"),
        price_decimals=2,
        qty_decimals=3,
    ),
    SymbolSpec(
        symbol="MSFT",
        name="Microsoft",
        asset_class="equity",
        sector="Cloud & Enterprise AI",
        yahoo_symbol="MSFT",
        keywords=("microsoft", "msft", "azure", "satya nadella", "copilot", "windows"),
        price_decimals=2,
        qty_decimals=3,
    ),
    SymbolSpec(
        symbol="AMZN",
        name="Amazon",
        asset_class="equity",
        sector="Cloud & E-Commerce",
        yahoo_symbol="AMZN",
        keywords=("amazon", "amzn", "aws", "andy jassy", "prime video", "e-commerce"),
        price_decimals=2,
        qty_decimals=3,
    ),
    SymbolSpec(
        symbol="META",
        name="Meta Platforms",
        asset_class="equity",
        sector="Digital Ads & AI",
        yahoo_symbol="META",
        keywords=("meta platforms", "facebook", "instagram", "zuckerberg", "llama", "whatsapp"),
        price_decimals=2,
        qty_decimals=3,
    ),
    SymbolSpec(
        symbol="TSLA",
        name="Tesla",
        asset_class="equity",
        sector="EV & Autonomy",
        yahoo_symbol="TSLA",
        keywords=("tesla", "tsla", "elon musk", "robotaxi", "cybertruck", "optimus", "fsd"),
        price_decimals=2,
        qty_decimals=3,
    ),
    SymbolSpec(
        symbol="AMD",
        name="AMD",
        asset_class="equity",
        sector="Semiconductors",
        yahoo_symbol="AMD",
        keywords=("advanced micro devices", "lisa su", "epyc", "ryzen", "instinct mi"),
        price_decimals=2,
        qty_decimals=3,
    ),
    SymbolSpec(
        symbol="ASML",
        name="ASML Holding",
        asset_class="equity",
        sector="European Lithography",
        yahoo_symbol="ASML",
        keywords=("asml", "euv lithography", "veldhoven", "chipmaking equipment"),
        price_decimals=2,
        qty_decimals=3,
    ),
    SymbolSpec(
        symbol="SPY",
        name="S&P 500 ETF",
        asset_class="equity",
        sector="US Broad Market",
        yahoo_symbol="SPY",
        keywords=("s&p 500", "sp500", "spy", "wall street", "stocks", "fed", "federal reserve", "cpi", "inflation", "powell", "treasury", "rate cut", "payroll"),
        price_decimals=2,
        qty_decimals=3,
    ),
    SymbolSpec(
        symbol="QQQ",
        name="Nasdaq-100 ETF",
        asset_class="equity",
        sector="US Tech Index",
        yahoo_symbol="QQQ",
        keywords=("nasdaq", "qqq", "big tech", "magnificent seven", "tech stocks"),
        price_decimals=2,
        qty_decimals=3,
    ),
    # --- Secondary 24/7 Crypto Companion Markets ---
    SymbolSpec(
        symbol="BTC-USD",
        name="Bitcoin",
        asset_class="crypto",
        sector="Digital Store of Value",
        coinbase_id="BTC-USD",
        kraken_pair="XBTUSD",
        yahoo_symbol="BTC-USD",
        keywords=("bitcoin", "btc", "satoshi", "halving", "spot bitcoin", "bitcoin etf", "microstrategy"),
        price_decimals=2,
        qty_decimals=5,
    ),
    SymbolSpec(
        symbol="ETH-USD",
        name="Ethereum",
        asset_class="crypto",
        sector="Smart Contracts",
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
        sector="High-Throughput L1",
        coinbase_id="SOL-USD",
        kraken_pair="SOLUSD",
        yahoo_symbol="SOL-USD",
        keywords=("solana", "phantom", "jupiter", "jito", "solana etf"),
        price_decimals=2,
        qty_decimals=3,
    ),
    SymbolSpec(
        symbol="LINK-USD",
        name="Chainlink",
        asset_class="crypto",
        sector="DeFi Infrastructure",
        coinbase_id="LINK-USD",
        kraken_pair="LINKUSD",
        yahoo_symbol="LINK-USD",
        keywords=("chainlink", "ccip", "price oracle", "blockchain oracle", "defi oracle"),
        price_decimals=3,
        qty_decimals=2,
    ),
]

DEFAULT_SYMBOL: str = "NVDA"
SYMBOL_MAP: dict[str, SymbolSpec] = {s.symbol: s for s in UNIVERSE}
EQUITY_SYMBOLS: list[str] = [s.symbol for s in UNIVERSE if s.asset_class == "equity"]
CRYPTO_SYMBOLS: list[str] = [s.symbol for s in UNIVERSE if s.asset_class == "crypto"]

DEFAULT_STRATEGY_WEIGHTS: dict[str, float] = {
    "mtf_macro": 0.20,
    "trend": 0.19,
    "mean_reversion": 0.13,
    "microstructure": 0.13,
    "news_sentiment": 0.13,
    "vol_breakout": 0.08,
    "cross_asset": 0.06,
    "options_flow": 0.08,
}

NEWS_RSS_FEEDS: list[tuple[str, str]] = [
    (
        "Yahoo Finance Equities",
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=NVDA,AAPL,MSFT,AMZN,META,TSLA,AMD,ASML,SPY,QQQ&region=US&lang=en-US",
    ),
    (
        "CNBC Markets",
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
    ),
    (
        "CNBC Tech",
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=19854910",
    ),
    (
        "CNBC Investing",
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839069",
    ),
    (
        "CNBC Earnings",
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839135",
    ),
    (
        "CNBC Economy",
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258",
    ),
    (
        "CNBC World & Geopolitics",
        "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100727362",
    ),
    (
        "MarketWatch Top",
        "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    ),
    (
        "Federal Reserve Official",
        "https://www.federalreserve.gov/feeds/press_all.xml",
    ),
    (
        "US FDA Official",
        "https://www.fda.gov/about-fda/contact-fda/stay-informed/rss-feeds/press-releases/rss.xml",
    ),
    (
        "Google Finance Equities",
        "https://news.google.com/rss/search?q=NVIDIA+OR+Apple+OR+Microsoft+OR+ASML+OR+stock+market+OR+Federal+Reserve+OR+earnings&hl=en-US&gl=US&ceid=US:en",
    ),
    (
        "Google Catalysts",
        "https://news.google.com/rss/search?q=stock+surge+OR+earnings+beat+OR+AI+infrastructure+OR+semiconductor+OR+biotech+FDA+OR+defense+contract+OR+merger+OR+acquisition&hl=en-US&gl=US&ceid=US:en",
    ),
    (
        "Google Supply Chain & Macro",
        "https://news.google.com/rss/search?q=energy+grid+OR+nuclear+power+OR+data+center+cooling+OR+copper+shortage+OR+tariff+OR+oil+shock+OR+small+cap+breakout&hl=en-US&gl=US&ceid=US:en",
    ),
    (
        "Cointelegraph",
        "https://cointelegraph.com/rss",
    ),
]
