"""SQLite persistence layer (WAL mode, thread-safe) for Meridian Quantitative Trading Desk."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.config import DB_PATH
from backend.models import EquityPoint, NewsItem, Position, TradeRecord

# Account-specific kv_state keys cleared during a paper account reset.
_PAPER_ACCOUNT_KV_KEYS: tuple[str, ...] = (
    "cash",
    "initial_capital",
    "peak_nav",
    "day_start_nav",
    "day_start_date",
    "realized_pnl",
    "total_fees_usd",
    "kill_switch_active",
    "broker_state",
    "account_state",
    "paper_account",
    "risk_state",
    "cooldowns",
)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class MeridianStorage:
    """Thread-safe SQLite storage with WAL mode for trades, equity curve, positions, news, and KV state."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=15.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=FULL;")
            cur.execute("PRAGMA busy_timeout=15000;")
            cur.execute("PRAGMA foreign_keys=ON;")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    action TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL,
                    fill_price REAL NOT NULL,
                    slippage_bps REAL NOT NULL,
                    fee_usd REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    realized_pnl_pct REAL NOT NULL,
                    hold_seconds REAL NOT NULL,
                    timestamp REAL NOT NULL,
                    rationale TEXT NOT NULL,
                    agent_contributions TEXT NOT NULL
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_trades_ts ON trades (timestamp DESC);")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS equity_curve (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    nav REAL NOT NULL,
                    cash REAL NOT NULL,
                    unrealized_pnl REAL NOT NULL,
                    realized_pnl REAL NOT NULL,
                    drawdown_pct REAL NOT NULL
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_equity_ts ON equity_curve (timestamp ASC);")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS positions (
                    symbol TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS news (
                    id TEXT PRIMARY KEY,
                    published_at REAL NOT NULL,
                    payload TEXT NOT NULL
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_news_pub ON news (published_at DESC);")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def save_trade(self, trade: TradeRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO trades (
                    id, symbol, side, action, quantity, entry_price, exit_price,
                    fill_price, slippage_bps, fee_usd, realized_pnl, realized_pnl_pct,
                    hold_seconds, timestamp, rationale, agent_contributions
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    trade.id,
                    trade.symbol,
                    trade.side,
                    trade.action,
                    trade.quantity,
                    trade.entry_price,
                    trade.exit_price,
                    trade.fill_price,
                    trade.slippage_bps,
                    trade.fee_usd,
                    trade.realized_pnl,
                    trade.realized_pnl_pct,
                    trade.hold_seconds,
                    trade.timestamp,
                    trade.rationale,
                    json.dumps(trade.agent_contributions),
                ),
            )
            self._conn.commit()

    def load_trades(self, limit: int = 250) -> list[TradeRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, symbol, side, action, quantity, entry_price, exit_price,
                       fill_price, slippage_bps, fee_usd, realized_pnl, realized_pnl_pct,
                       hold_seconds, timestamp, rationale, agent_contributions
                FROM trades
                ORDER BY timestamp DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()

        trades: list[TradeRecord] = []
        for row in rows:
            try:
                contribs = json.loads(row["agent_contributions"]) if row["agent_contributions"] else {}
            except json.JSONDecodeError:
                contribs = {}
            trades.append(
                TradeRecord(
                    id=row["id"],
                    symbol=row["symbol"],
                    side=row["side"],
                    action=row["action"],
                    quantity=float(row["quantity"]),
                    entry_price=float(row["entry_price"]),
                    exit_price=float(row["exit_price"]) if row["exit_price"] is not None else None,
                    fill_price=float(row["fill_price"]),
                    slippage_bps=float(row["slippage_bps"]),
                    fee_usd=float(row["fee_usd"]),
                    realized_pnl=float(row["realized_pnl"]),
                    realized_pnl_pct=float(row["realized_pnl_pct"]),
                    hold_seconds=float(row["hold_seconds"]),
                    timestamp=float(row["timestamp"]),
                    rationale=row["rationale"],
                    agent_contributions=contribs,
                )
            )
        return trades

    def save_equity_point(self, point: EquityPoint) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO equity_curve (
                    timestamp, nav, cash, unrealized_pnl, realized_pnl, drawdown_pct
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    point.timestamp,
                    point.nav,
                    point.cash,
                    point.unrealized_pnl,
                    point.realized_pnl,
                    point.drawdown_pct,
                ),
            )
            self._conn.commit()

    def load_equity_curve(self, limit: int = 500) -> list[EquityPoint]:
        """Load the most recent `limit` equity points ordered chronologically (oldest -> newest)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT timestamp, nav, cash, unrealized_pnl, realized_pnl, drawdown_pct
                FROM (
                    SELECT id, timestamp, nav, cash, unrealized_pnl, realized_pnl, drawdown_pct
                    FROM equity_curve
                    ORDER BY timestamp DESC, id DESC
                    LIMIT ?
                )
                ORDER BY timestamp ASC, id ASC;
                """,
                (limit,),
            ).fetchall()

        return [
            EquityPoint(
                timestamp=float(row["timestamp"]),
                nav=float(row["nav"]),
                cash=float(row["cash"]),
                unrealized_pnl=float(row["unrealized_pnl"]),
                realized_pnl=float(row["realized_pnl"]),
                drawdown_pct=float(row["drawdown_pct"]),
            )
            for row in rows
        ]

    def save_positions(self, positions: dict[str, Position]) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute("DELETE FROM positions;")
            if positions:
                self._conn.executemany(
                    "INSERT INTO positions (symbol, payload, updated_at) VALUES (?, ?, ?);",
                    [(sym, pos.model_dump_json(), now) for sym, pos in positions.items()],
                )
            self._conn.commit()

    def load_positions(self) -> dict[str, Position]:
        with self._lock:
            rows = self._conn.execute("SELECT symbol, payload FROM positions;").fetchall()

        result: dict[str, Position] = {}
        for row in rows:
            result[row["symbol"]] = Position.model_validate_json(row["payload"])
        return result

    def save_news(self, items: list[NewsItem]) -> None:
        if not items:
            return
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO news (id, published_at, payload) VALUES (?, ?, ?);",
                [(item.id, item.published_at, item.model_dump_json()) for item in items],
            )
            self._conn.commit()

    def load_news(self, limit: int = 100) -> list[NewsItem]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload FROM news ORDER BY published_at DESC LIMIT ?;",
                (limit,),
            ).fetchall()
        return [NewsItem.model_validate_json(row["payload"]) for row in rows]

    def save_kv(self, key: str, value: Any) -> None:
        serialized = json.dumps(value, default=_json_default)
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO kv_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at;
                """,
                (key, serialized, now),
            )
            self._conn.commit()

    def load_kv(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM kv_state WHERE key = ?;",
                (key,),
            ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return default

    def clear_paper_account(self) -> None:
        """Reset trades, equity curve, open positions, and paper account cash/broker KV state."""
        placeholders = ",".join("?" for _ in _PAPER_ACCOUNT_KV_KEYS)
        with self._lock:
            self._conn.execute("DELETE FROM trades;")
            self._conn.execute("DELETE FROM equity_curve;")
            self._conn.execute("DELETE FROM positions;")
            self._conn.execute(
                f"DELETE FROM kv_state WHERE key IN ({placeholders}) OR key LIKE 'account_%' OR key LIKE 'broker_%' OR key LIKE 'paper_%';",
                _PAPER_ACCOUNT_KV_KEYS,
            )
            self._conn.commit()

    def backup_database(self, dest_path: Path | str) -> Path:
        """Create a consistent hot SQLite backup using SQLite's online backup API."""
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._conn.commit()
            dst_conn = sqlite3.connect(str(target), timeout=15.0)
            try:
                self._conn.backup(dst_conn)
            finally:
                dst_conn.close()
        return target
