"""Cryptographically verifiable 14-day paper trading experiment tracker & audit ledger.

Maintains an append-only SHA-256 hash-chained JSONL audit log at
``EXPERIMENTS_DIR / <experiment_id> / "audit_chain.jsonl"`` alongside persistent
metadata in ``MeridianStorage`` (SQLite WAL), benchmark alpha tracking against
BTC-USD and an equal-weight 6-asset crypto basket, 6 institutional live-capital
readiness gates, and publication-grade JSON/Markdown scientific audit reports.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.config import CRYPTO_SYMBOLS, EQUITY_SYMBOLS, EXPERIMENTS_DIR
from backend.data.storage import MeridianStorage
from backend.models import (
    AIBrainStatus,
    BotConfig,
    ExperimentStatus,
    MarketTick,
    PerformanceMetrics,
    RiskState,
    TradeRecord,
)

GENESIS_HASH = "0" * 64
DEFAULT_EXPERIMENT_NAME = "Meridian All-Seeing Eye · €5,000 14-Day Trial"
ACTIVE_EXPERIMENT_KV_KEY = "active_experiment"

_REQUIRED_CHAIN_KEYS = frozenset(
    {"seq", "timestamp", "event_type", "experiment_id", "payload", "prev_hash", "hash"}
)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _canonical_json(data: Any) -> str:
    """Serialize data to deterministic canonical JSON for cryptographic hashing."""
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )


def _extract_tick_price(tick: MarketTick | dict[str, Any] | None) -> float:
    if tick is None:
        return 0.0
    if isinstance(tick, MarketTick):
        return float(tick.price)
    if isinstance(tick, dict):
        try:
            return float(tick.get("price") or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _fmt_utc(ts: float) -> str:
    if ts <= 0:
        return "N/A"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _currency_symbol(currency: str) -> str:
    code = (currency or "EUR").upper()
    if code == "EUR":
        return "€"
    if code == "USD":
        return "$"
    if code == "GBP":
        return "£"
    return f"{code} "


class ExperimentTracker:
    """Manages an immutable, SHA-256 hash-chained scientific paper trading experiment."""

    KV_KEY = ACTIVE_EXPERIMENT_KV_KEY

    def __init__(
        self,
        storage: MeridianStorage,
        experiments_dir: Path = EXPERIMENTS_DIR,
    ) -> None:
        self.storage = storage
        self.experiments_dir = Path(experiments_dir)
        self._lock = threading.RLock()

        saved = self.storage.load_kv(self.KV_KEY)
        if isinstance(saved, dict) and saved.get("experiment_id"):
            self.experiment_id: str = str(saved["experiment_id"])
            self.name: str = str(saved.get("name") or DEFAULT_EXPERIMENT_NAME)
            self.currency: str = str(saved.get("currency") or "EUR")
            self.initial_capital: float = float(saved.get("initial_capital") or 5000.0)
            self.started_at: float = float(saved.get("started_at") or time.time())
            self.target_days: int = int(saved.get("target_days") or 14)
            self.config_hash: str = str(saved.get("config_hash") or "")
            raw_prices = saved.get("benchmark_start_prices") or {}
            self.benchmark_start_prices: dict[str, float] = {
                str(k): float(v)
                for k, v in raw_prices.items()
                if v is not None and float(v) > 0
            }
            self._initialized: bool = bool(saved.get("initialized", False))
        else:
            self.experiment_id = self._generate_experiment_id()
            self.name = DEFAULT_EXPERIMENT_NAME
            self.currency = "EUR"
            self.initial_capital = 5000.0
            self.started_at = time.time()
            self.target_days = 14
            self.config_hash = ""
            self.benchmark_start_prices = {}
            self._initialized = False

        self._seq: int = 0
        self._latest_hash: str = ""
        self._sync_tip_from_disk()

    @property
    def experiment_dir(self) -> Path:
        return self.experiments_dir / self.experiment_id

    @property
    def audit_chain_path(self) -> Path:
        return self.experiment_dir / "audit_chain.jsonl"

    def _generate_experiment_id(self) -> str:
        date_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d")
        for _ in range(16):
            suffix = secrets.token_hex(2).upper()
            candidate = f"EXP-{date_str}-{suffix}"
            if not (self.experiments_dir / candidate).exists():
                return candidate
        return f"EXP-{date_str}-{secrets.token_hex(4).upper()}"

    @staticmethod
    def _compute_config_hash(config: BotConfig) -> str:
        canonical = _canonical_json(config.model_dump())
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _snapshot_benchmark_prices(ticks: dict[str, MarketTick]) -> dict[str, float]:
        symbols = list(dict.fromkeys(["SPY", *EQUITY_SYMBOLS, "BTC-USD", *CRYPTO_SYMBOLS, *ticks.keys()]))
        prices: dict[str, float] = {}
        for sym in symbols:
            px = _extract_tick_price(ticks.get(sym))
            if px > 0:
                prices[sym] = px
        return prices

    def _persist_metadata(self) -> None:
        self.storage.save_kv(
            self.KV_KEY,
            {
                "experiment_id": self.experiment_id,
                "name": self.name,
                "currency": self.currency,
                "initial_capital": self.initial_capital,
                "started_at": self.started_at,
                "target_days": self.target_days,
                "config_hash": self.config_hash,
                "benchmark_start_prices": dict(self.benchmark_start_prices),
                "initialized": self._initialized,
            },
        )

    def _sync_tip_from_disk(self) -> None:
        """Synchronize sequence number and latest hash from existing JSONL chain if present."""
        path = self.audit_chain_path
        if not path.exists():
            self._seq = 0
            self._latest_hash = ""
            return

        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            self._seq = 0
            self._latest_hash = ""
            return

        last_seq = 0
        last_hash = ""
        for line in lines:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict) and "seq" in rec and "hash" in rec:
                    last_seq = int(rec["seq"])
                    last_hash = str(rec["hash"])
            except (json.JSONDecodeError, TypeError, ValueError):
                break
        self._seq = last_seq
        self._latest_hash = last_hash

    def ensure_initialized(self, config: BotConfig, ticks: dict[str, MarketTick]) -> None:
        """Ensure experiment directory, metadata, benchmarks, and genesis audit event exist."""
        with self._lock:
            self.experiment_dir.mkdir(parents=True, exist_ok=True)
            self._sync_tip_from_disk()

            metadata_changed = False
            if not self.config_hash:
                self.config_hash = self._compute_config_hash(config)
                metadata_changed = True

            if not self._initialized:
                self.currency = config.currency
                self.initial_capital = float(config.initial_capital)
                metadata_changed = True

            # Fill benchmark start prices if empty or missing any crypto symbol
            fresh_prices = self._snapshot_benchmark_prices(ticks)
            for sym, px in fresh_prices.items():
                if sym not in self.benchmark_start_prices:
                    self.benchmark_start_prices[sym] = px
                    metadata_changed = True

            is_new_chain = self._seq == 0
            if is_new_chain:
                self._initialized = True
                self._persist_metadata()
                self.append_event(
                    "EXPERIMENT_STARTED",
                    {
                        "name": self.name,
                        "currency": self.currency,
                        "initial_capital": self.initial_capital,
                        "target_days": self.target_days,
                        "started_at": self.started_at,
                        "config_hash": self.config_hash,
                        "config": config.model_dump(),
                        "benchmark_start_prices": dict(self.benchmark_start_prices),
                    },
                )
            else:
                if not self._initialized:
                    self._initialized = True
                    metadata_changed = True
                if metadata_changed:
                    self._persist_metadata()

    def start_new_experiment(
        self,
        config: BotConfig,
        ticks: dict[str, MarketTick],
        name: str | None = None,
        initial_capital: float = 5000.0,
        target_days: int = 14,
    ) -> ExperimentStatus:
        """Create a brand new experiment ID, fresh SHA-256 chain, and benchmark snapshot."""
        with self._lock:
            self.experiment_id = self._generate_experiment_id()
            if name and name.strip():
                self.name = name.strip()
            elif initial_capital == 5000.0 and target_days == 14:
                self.name = DEFAULT_EXPERIMENT_NAME
            else:
                sym = _currency_symbol(config.currency)
                self.name = f"Meridian All-Seeing Eye · {sym}{initial_capital:,.0f} {target_days}-Day Trial"

            self.currency = config.currency
            self.initial_capital = float(initial_capital)
            self.target_days = max(1, int(target_days))
            self.started_at = time.time()
            self.config_hash = self._compute_config_hash(config)
            self.benchmark_start_prices = self._snapshot_benchmark_prices(ticks)
            self._initialized = True
            self._seq = 0
            self._latest_hash = ""

            self.experiment_dir.mkdir(parents=True, exist_ok=True)
            self._persist_metadata()

            self.append_event(
                "EXPERIMENT_STARTED",
                {
                    "name": self.name,
                    "currency": self.currency,
                    "initial_capital": self.initial_capital,
                    "target_days": self.target_days,
                    "started_at": self.started_at,
                    "config_hash": self.config_hash,
                    "config": config.model_dump(),
                    "benchmark_start_prices": dict(self.benchmark_start_prices),
                },
            )

            baseline_metrics = PerformanceMetrics(
                currency=self.currency,
                nav=self.initial_capital,
                cash=self.initial_capital,
                initial_capital=self.initial_capital,
                total_pnl=0.0,
                total_return_pct=0.0,
                realized_pnl=0.0,
                unrealized_pnl=0.0,
                total_fees_usd=0.0,
                total_trades=0,
                closed_trades=0,
                winning_trades=0,
                losing_trades=0,
                win_rate_pct=0.0,
                profit_factor=0.0,
                sharpe_ratio=0.0,
                max_drawdown_pct=0.0,
                avg_win_usd=0.0,
                avg_loss_usd=0.0,
                expectancy_usd=0.0,
            )
            return self.get_status(baseline_metrics, ticks, RiskState())

    def append_event(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Thread-safely append a SHA-256 hash-chained record to ``audit_chain.jsonl``."""
        with self._lock:
            self.experiment_dir.mkdir(parents=True, exist_ok=True)
            if self._seq == 0 and self.audit_chain_path.exists():
                self._sync_tip_from_disk()

            prev_hash = self._latest_hash if self._seq > 0 else GENESIS_HASH
            seq = self._seq + 1
            timestamp = time.time()

            # Round-trip payload through canonical JSON so re-serialization during
            # verification produces identical bytes regardless of input types.
            normalized_payload: dict[str, Any] = json.loads(_canonical_json(payload))

            entry_without_hash: dict[str, Any] = {
                "seq": seq,
                "timestamp": timestamp,
                "event_type": str(event_type),
                "experiment_id": self.experiment_id,
                "payload": normalized_payload,
                "prev_hash": prev_hash,
            }
            canonical = _canonical_json(entry_without_hash)
            entry_hash = hashlib.sha256((prev_hash + canonical).encode("utf-8")).hexdigest()

            record: dict[str, Any] = {**entry_without_hash, "hash": entry_hash}
            serialized_line = _canonical_json(record)

            with self.audit_chain_path.open("a", encoding="utf-8") as fh:
                fh.write(serialized_line + "\n")
                fh.flush()
                os.fsync(fh.fileno())

            self._seq = seq
            self._latest_hash = entry_hash
            return record

    def verify_chain(self) -> tuple[bool, int, str]:
        """Verify every ``prev_hash`` and SHA-256 digest in ``audit_chain.jsonl`` from line 1.

        Returns ``(verified, record_count, latest_hash)``.
        """
        with self._lock:
            path = self.audit_chain_path
            if not path.exists():
                return True, 0, ""

            try:
                raw_text = path.read_text(encoding="utf-8")
            except OSError:
                return False, 0, ""

            if not raw_text:
                return True, 0, ""

            lines = raw_text.splitlines()
            expected_prev_hash = GENESIS_HASH
            latest_hash = ""
            count = 0

            for idx, line in enumerate(lines, start=1):
                if not line:
                    return False, count, latest_hash
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    return False, count, latest_hash

                if not isinstance(record, dict):
                    return False, count, latest_hash
                if not _REQUIRED_CHAIN_KEYS.issubset(record.keys()):
                    return False, count, latest_hash
                if record.get("seq") != idx:
                    return False, count, latest_hash
                if record.get("experiment_id") != self.experiment_id:
                    return False, count, latest_hash
                if record.get("prev_hash") != expected_prev_hash:
                    return False, count, latest_hash

                recorded_hash = record.get("hash")
                if not isinstance(recorded_hash, str) or len(recorded_hash) != 64:
                    return False, count, latest_hash

                entry_without_hash = {k: v for k, v in record.items() if k != "hash"}
                canonical = _canonical_json(entry_without_hash)
                recomputed = hashlib.sha256(
                    (expected_prev_hash + canonical).encode("utf-8")
                ).hexdigest()

                if recorded_hash != recomputed:
                    return False, count, latest_hash

                expected_prev_hash = recorded_hash
                latest_hash = recorded_hash
                count += 1

            return True, count, latest_hash

    def get_audit_log(self, limit: int = 200) -> list[dict[str, Any]]:
        """Return newest-first audit records from ``audit_chain.jsonl``."""
        with self._lock:
            path = self.audit_chain_path
            if not path.exists() or limit <= 0:
                return []
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                return []

            records: list[dict[str, Any]] = []
            for line in reversed(lines):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if isinstance(rec, dict):
                        records.append(rec)
                except json.JSONDecodeError:
                    continue
                if len(records) >= limit:
                    break
            return records

    def _compute_full_benchmarks(
        self,
        ticks: dict[str, MarketTick],
    ) -> dict[str, Any]:
        """Compute SPY, Equities Basket, BTC-USD, Crypto Basket, and full Universe Basket returns."""
        equity_set = set(EQUITY_SYMBOLS) | {"SPY", "QQQ"}
        crypto_set = set(CRYPTO_SYMBOLS) | {"BTC-USD"}

        ordered_syms = list(
            dict.fromkeys(
                [
                    *self.benchmark_start_prices.keys(),
                    *EQUITY_SYMBOLS,
                    *CRYPTO_SYMBOLS,
                    *ticks.keys(),
                ]
            )
        )

        per_symbol: dict[str, dict[str, Any]] = {}
        all_returns: list[float] = []
        equity_returns: list[float] = []
        crypto_returns: list[float] = []

        for sym in ordered_syms:
            start_px = self.benchmark_start_prices.get(sym, 0.0)
            tick = ticks.get(sym)
            curr_px = _extract_tick_price(tick)
            if start_px <= 0 and curr_px <= 0:
                continue

            if isinstance(tick, MarketTick):
                asset_cls = tick.asset_class
            elif sym in equity_set:
                asset_cls = "equity"
            elif sym in crypto_set or sym.endswith("-USD"):
                asset_cls = "crypto"
            else:
                asset_cls = "equity"

            if start_px > 0 and curr_px > 0:
                ret_pct = ((curr_px - start_px) / start_px) * 100.0
                all_returns.append(ret_pct)
                if asset_cls == "equity":
                    equity_returns.append(ret_pct)
                else:
                    crypto_returns.append(ret_pct)
            else:
                ret_pct = 0.0

            per_symbol[sym] = {
                "asset_class": asset_cls,
                "start_price": round(start_px, 6),
                "current_price": round(curr_px, 6),
                "return_pct": round(ret_pct, 4),
            }

        def _single_ret(sym: str) -> float:
            s_px = self.benchmark_start_prices.get(sym, 0.0)
            c_px = _extract_tick_price(ticks.get(sym))
            return ((c_px - s_px) / s_px) * 100.0 if (s_px > 0 and c_px > 0) else 0.0

        btc_return_pct = _single_ret("BTC-USD")
        spy_return_pct = _single_ret("SPY")
        equities_basket_return_pct = (
            sum(equity_returns) / len(equity_returns) if equity_returns else 0.0
        )
        crypto_basket_return_pct = (
            sum(crypto_returns) / len(crypto_returns) if crypto_returns else 0.0
        )
        basket_return_pct = (
            sum(all_returns) / len(all_returns) if all_returns else 0.0
        )

        return {
            "spy_return_pct": spy_return_pct,
            "equities_basket_return_pct": equities_basket_return_pct,
            "btc_return_pct": btc_return_pct,
            "crypto_basket_return_pct": crypto_basket_return_pct,
            "basket_return_pct": basket_return_pct,
            "per_symbol": per_symbol,
        }

    def _compute_benchmarks(
        self,
        ticks: dict[str, MarketTick],
    ) -> tuple[float, float, dict[str, dict[str, Any]]]:
        """Compute BTC return %, multi-asset universe basket return %, and per-symbol table."""
        full = self._compute_full_benchmarks(ticks)
        return full["btc_return_pct"], full["basket_return_pct"], full["per_symbol"]

    def get_status(
        self,
        metrics: PerformanceMetrics,
        ticks: dict[str, MarketTick],
        risk: RiskState,
    ) -> ExperimentStatus:
        """Compute live experiment progress, benchmark alpha, readiness gates, and verdict."""
        now = time.time()
        elapsed_hours = max(0.0, (now - self.started_at) / 3600.0)
        target_hours = max(1.0, float(self.target_days) * 24.0)
        progress_pct = min(100.0, (elapsed_hours / target_hours) * 100.0)

        verified, chain_len, latest_hash = self.verify_chain()
        btc_ret, basket_ret, _ = self._compute_benchmarks(ticks)

        strategy_ret = float(metrics.total_return_pct)
        alpha_vs_btc = strategy_ret - btc_ret
        alpha_vs_basket = strategy_ret - basket_ret
        fee_drag_pct = (metrics.total_fees_usd / max(metrics.initial_capital, 1.0)) * 100.0
        effective_max_dd = max(float(metrics.max_drawdown_pct), float(risk.max_drawdown_pct))

        readiness_gates: list[dict[str, Any]] = [
            {
                "id": "min_trades",
                "label": "Minimum Sample Size",
                "target": ">= 30 closed trades",
                "current": f"{metrics.closed_trades} closed trades",
                "passed": metrics.closed_trades >= 30,
            },
            {
                "id": "positive_alpha",
                "label": "Positive Alpha vs Crypto Basket",
                "target": "> 0.00%",
                "current": f"{alpha_vs_basket:+.2f}%",
                "passed": alpha_vs_basket > 0.0,
            },
            {
                "id": "sharpe",
                "label": "Risk-Adjusted Return (Sharpe)",
                "target": ">= 1.20",
                "current": f"{metrics.sharpe_ratio:.2f}",
                "passed": metrics.sharpe_ratio >= 1.20,
            },
            {
                "id": "drawdown",
                "label": "Drawdown Discipline",
                "target": "<= 6.00%",
                "current": f"{effective_max_dd:.2f}%",
                "passed": effective_max_dd <= 6.0,
            },
            {
                "id": "profit_factor",
                "label": "Asymmetric Payoff (Profit Factor)",
                "target": ">= 1.30",
                "current": f"{metrics.profit_factor:.2f}",
                "passed": metrics.profit_factor >= 1.30,
            },
            {
                "id": "audit_chain",
                "label": "Cryptographic Audit Chain",
                "target": "100% SHA-256 Verified",
                "current": (
                    f"100% Verified ({chain_len} records)"
                    if (verified and chain_len > 0)
                    else ("UNINITIALIZED (0 records)" if verified else f"TAMPERED ({chain_len} valid)")
                ),
                "passed": bool(verified and chain_len > 0),
            },
        ]

        if all(gate["passed"] for gate in readiness_gates):
            readiness_verdict = "READY"
        elif effective_max_dd > 6.0 or strategy_ret < -5.0:
            readiness_verdict = "CAUTION"
        else:
            readiness_verdict = "IN_PROGRESS"

        return ExperimentStatus(
            experiment_id=self.experiment_id,
            name=self.name,
            currency=metrics.currency or self.currency,
            initial_capital=round(self.initial_capital, 2),
            started_at=self.started_at,
            target_days=self.target_days,
            elapsed_hours=round(elapsed_hours, 2),
            progress_pct=round(progress_pct, 2),
            config_hash=self.config_hash,
            audit_chain_length=chain_len,
            audit_chain_verified=verified,
            latest_chain_hash=latest_hash,
            current_nav=round(metrics.nav, 2),
            strategy_return_pct=round(strategy_ret, 4),
            btc_benchmark_return_pct=round(btc_ret, 4),
            basket_benchmark_return_pct=round(basket_ret, 4),
            alpha_vs_btc_pct=round(alpha_vs_btc, 4),
            alpha_vs_basket_pct=round(alpha_vs_basket, 4),
            fee_drag_pct=round(fee_drag_pct, 4),
            readiness_gates=readiness_gates,
            readiness_verdict=readiness_verdict,
        )

    @staticmethod
    def _compute_symbol_attribution(trades: list[TradeRecord]) -> dict[str, dict[str, Any]]:
        buckets: dict[str, dict[str, Any]] = {}
        for trd in trades:
            entry = buckets.setdefault(
                trd.symbol,
                {
                    "total_executions": 0,
                    "closed_trades": 0,
                    "wins": 0,
                    "losses": 0,
                    "realized_pnl": 0.0,
                    "total_fees": 0.0,
                    "total_hold_seconds": 0.0,
                },
            )
            entry["total_executions"] += 1
            entry["total_fees"] += float(trd.fee_usd)
            if trd.action != "OPEN":
                entry["closed_trades"] += 1
                entry["realized_pnl"] += float(trd.realized_pnl)
                entry["total_hold_seconds"] += float(trd.hold_seconds)
                if trd.realized_pnl > 0:
                    entry["wins"] += 1
                elif trd.realized_pnl < 0:
                    entry["losses"] += 1

        summary: dict[str, dict[str, Any]] = {}
        for sym, b in sorted(buckets.items()):
            closed = b["closed_trades"]
            summary[sym] = {
                "total_executions": b["total_executions"],
                "closed_trades": closed,
                "wins": b["wins"],
                "losses": b["losses"],
                "win_rate_pct": round((b["wins"] / closed) * 100.0, 2) if closed > 0 else 0.0,
                "realized_pnl": round(b["realized_pnl"], 4),
                "total_fees": round(b["total_fees"], 4),
                "avg_hold_seconds": round(b["total_hold_seconds"] / closed, 1) if closed > 0 else 0.0,
            }
        return summary

    def generate_report_json(
        self,
        metrics: PerformanceMetrics,
        ticks: dict[str, MarketTick],
        risk: RiskState,
        ai_status: AIBrainStatus | dict[str, Any] | None,
        trades: list[TradeRecord],
    ) -> dict[str, Any]:
        """Generate a structured JSON-serializable scientific experiment report."""
        now = time.time()
        status = self.get_status(metrics, ticks, risk)
        full_bench = self._compute_full_benchmarks(ticks)
        per_symbol_bench = full_bench["per_symbol"]
        symbol_attribution = self._compute_symbol_attribution(trades)

        spy_ret = round(float(full_bench["spy_return_pct"]), 4)
        eq_basket_ret = round(float(full_bench["equities_basket_return_pct"]), 4)
        cr_basket_ret = round(float(full_bench["crypto_basket_return_pct"]), 4)
        strat_ret = float(status.strategy_return_pct)

        if isinstance(ai_status, BaseModel):
            ai_dict: dict[str, Any] = ai_status.model_dump()
        elif isinstance(ai_status, dict):
            ai_dict = dict(ai_status)
        else:
            ai_dict = {}

        action_counts: dict[str, int] = {}
        for trd in trades:
            action_counts[trd.action] = action_counts.get(trd.action, 0) + 1

        from backend.experiment.diagnostics import compute_tca_and_diagnostics

        diagnostics = compute_tca_and_diagnostics(
            trades=trades,
            initial_capital=self.initial_capital,
            currency=self.currency,
        )

        return {
            "report_version": "4.0",
            "generated_at": now,
            "generated_at_utc": _fmt_utc(now),
            "experiment": status.model_dump(),
            "performance": metrics.model_dump(),
            "risk": risk.model_dump(),
            "ai_brain": ai_dict,
            "diagnostics": diagnostics,
            "benchmarks": {
                "spy_benchmark_return_pct": spy_ret,
                "alpha_vs_spy_pct": round(strat_ret - spy_ret, 4),
                "equities_basket_return_pct": eq_basket_ret,
                "alpha_vs_equities_basket_pct": round(strat_ret - eq_basket_ret, 4),
                "btc_return_pct": status.btc_benchmark_return_pct,
                "crypto_basket_return_pct": cr_basket_ret,
                "alpha_vs_crypto_basket_pct": round(strat_ret - cr_basket_ret, 4),
                "basket_return_pct": status.basket_benchmark_return_pct,
                "alpha_vs_btc_pct": status.alpha_vs_btc_pct,
                "alpha_vs_basket_pct": status.alpha_vs_basket_pct,
                "assets": per_symbol_bench,
            },
            "symbol_attribution": symbol_attribution,
            "trade_summary": {
                "total_records": len(trades),
                "action_counts": action_counts,
                "recent_trades": [t.model_dump() for t in trades[:50]],
            },
            "audit_integrity": {
                "verified": status.audit_chain_verified,
                "record_count": status.audit_chain_length,
                "latest_hash": status.latest_chain_hash,
                "chain_path": str(self.audit_chain_path),
            },
        }

    def generate_report_markdown(
        self,
        metrics: PerformanceMetrics,
        ticks: dict[str, MarketTick],
        risk: RiskState,
        ai_status: AIBrainStatus | dict[str, Any] | None,
        trades: list[TradeRecord],
    ) -> str:
        """Produce a publication-grade Markdown scientific experiment audit report."""
        report = self.generate_report_json(metrics, ticks, risk, ai_status, trades)
        exp = report["experiment"]
        perf = report["performance"]
        rsk = report["risk"]
        ai = report["ai_brain"]
        bench = report["benchmarks"]
        sym_attr = report["symbol_attribution"]
        audit = report["audit_integrity"]

        ccy = _currency_symbol(exp["currency"])
        gates = exp["readiness_gates"]
        passed_gates = sum(1 for g in gates if g["passed"])
        chain_badge = "VERIFIED (100% SHA-256 Intact)" if audit["verified"] else "TAMPERED / INTEGRITY FAILURE"

        lines: list[str] = [
            f"# {exp['name']} — Scientific Audit Report",
            "",
            "> **Meridian Quantitative Trading Desk v2.0 (All-Seeing Eye)** · Immutable Paper-to-Live Validation Dossier",
            "",
            "## Experiment Metadata",
            "",
            "| Field | Value |",
            "| :--- | :--- |",
            f"| **Experiment ID** | `{exp['experiment_id']}` |",
            f"| **Generated At** | `{report['generated_at_utc']}` |",
            f"| **Started At** | `{_fmt_utc(exp['started_at'])}` |",
            f"| **Horizon / Progress** | `{exp['elapsed_hours']:.2f}h / {exp['target_days'] * 24}h ({exp['progress_pct']:.2f}%)` |",
            f"| **Base Currency / FX** | `{exp['currency']}` (`1 EUR = {perf['eur_usd_rate']:.4f} USD`) |",
            f"| **Config SHA-256 Hash** | `{exp['config_hash'] or 'N/A'}` |",
            f"| **Audit Chain Status** | **{chain_badge}** (`{audit['record_count']}` records) |",
            f"| **Latest Chain Hash** | `{audit['latest_hash'] or 'N/A'}` |",
            f"| **Readiness Verdict** | **`{exp['readiness_verdict']}`** (`{passed_gates}/{len(gates)}` gates passed) |",
            "",
            "---",
            "",
            "## 1. Executive Performance Summary",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| **Initial Capital** | {ccy}{perf['initial_capital']:,.2f} |",
            f"| **Current NAV** | {ccy}{perf['nav']:,.2f} |",
            f"| **Available Cash** | {ccy}{perf['cash']:,.2f} |",
            f"| **Total P&L** | {ccy}{perf['total_pnl']:+,.2f} ({perf['total_return_pct']:+.2f}%) |",
            f"| **Realized P&L** | {ccy}{perf['realized_pnl']:+,.2f} |",
            f"| **Unrealized P&L** | {ccy}{perf['unrealized_pnl']:+,.2f} |",
            f"| **Total Fees / Fee Drag** | {ccy}{perf['total_fees_usd']:,.2f} ({exp['fee_drag_pct']:.2f}%) |",
            f"| **Closed Trades (W / L)** | {perf['closed_trades']} ({perf['winning_trades']}W / {perf['losing_trades']}L) |",
            f"| **Win Rate** | {perf['win_rate_pct']:.2f}% |",
            f"| **Profit Factor** | {perf['profit_factor']:.2f} |",
            f"| **Sharpe Ratio** | {perf['sharpe_ratio']:.2f} |",
            f"| **Max Drawdown** | {perf['max_drawdown_pct']:.2f}% |",
            f"| **Average Win / Loss** | {ccy}{perf['avg_win_usd']:+,.2f} / {ccy}{perf['avg_loss_usd']:+,.2f} |",
            f"| **Trade Expectancy** | {ccy}{perf['expectancy_usd']:+,.2f} |",
            "",
            "---",
            "",
            "## 2. Benchmark Comparison & Alpha Attribution",
            "",
            "| Portfolio / Benchmark | Return (%) | Alpha vs Benchmark (%) |",
            "| :--- | ---: | ---: |",
            f"| **Meridian Strategy ({exp['currency']})** | {exp['strategy_return_pct']:+.2f}% | — |",
            f"| **S&P 500 ETF (`SPY`) Buy & Hold** | {bench['spy_benchmark_return_pct']:+.2f}% | {bench['alpha_vs_spy_pct']:+.2f}% |",
            f"| **Equal-Weight Equities Basket** | {bench['equities_basket_return_pct']:+.2f}% | {bench['alpha_vs_equities_basket_pct']:+.2f}% |",
            f"| **BTC-USD Buy & Hold** | {exp['btc_benchmark_return_pct']:+.2f}% | {exp['alpha_vs_btc_pct']:+.2f}% |",
            f"| **Equal-Weight Crypto Basket** | {bench['crypto_basket_return_pct']:+.2f}% | {bench['alpha_vs_crypto_basket_pct']:+.2f}% |",
            f"| **Equal-Weight Universe Basket** | {exp['basket_benchmark_return_pct']:+.2f}% | {exp['alpha_vs_basket_pct']:+.2f}% |",
            "",
            "### Universe Benchmark Constituents",
            "",
            "| Symbol | Asset Class | Start Price (USD) | Current Price (USD) | Return (%) |",
            "| :--- | :---: | ---: | ---: | ---: |",
        ]

        for sym, info in bench["assets"].items():
            cls_label = str(info.get("asset_class") or "asset").upper()
            lines.append(
                f"| `{sym}` | `{cls_label}` | ${info['start_price']:,.4f} | ${info['current_price']:,.4f} | {info['return_pct']:+.2f}% |"
            )

        lines.extend(
            [
                "",
                "---",
                "",
                f"## 3. Institutional Live-Capital Readiness Gates ({passed_gates}/{len(gates)})",
                "",
                "| Gate | Target | Current | Status |",
                "| :--- | :--- | :--- | :---: |",
            ]
        )
        for gate in gates:
            badge = "PASS" if gate["passed"] else "FAIL"
            lines.append(
                f"| **{gate['label']}** (`{gate['id']}`) | {gate['target']} | {gate['current']} | **{badge}** |"
            )

        lines.extend(
            [
                "",
                f"**Overall Live-Capital Verdict:** `{exp['readiness_verdict']}`",
                "",
                "---",
                "",
                "## 4. Risk & Exposure Telemetry",
                "",
                "| Risk Control | State |",
                "| :--- | ---: |",
                f"| **Risk Status** | `{rsk['status']}` |",
                f"| **Daily P&L** | {ccy}{rsk['daily_pnl']:+,.2f} ({rsk['daily_pnl_pct']:+.2f}%) |",
                f"| **Current / Max Drawdown** | {rsk['current_drawdown_pct']:.2f}% / {rsk['max_drawdown_pct']:.2f}% |",
                f"| **Gross Exposure** | {ccy}{rsk['gross_exposure_usd']:,.2f} ({rsk['gross_exposure_pct']:.2f}%) |",
                f"| **Open Positions** | {rsk['open_positions_count']} |",
                f"| **Circuit Breaker Tripped** | `{rsk['circuit_breaker_tripped']}` |",
                f"| **Kill Switch Active** | `{rsk['kill_switch_active']}` |",
                "",
                "---",
                "",
                "## 5. AI Brain & Bayesian Ensemble Governance",
                "",
            ]
        )

        if ai:
            lines.extend(
                [
                    "| AI Brain Metric | Value |",
                    "| :--- | ---: |",
                    f"| **Engine Mode** | {ai.get('mode', 'N/A')} |",
                    f"| **LLM Overlay** | {ai.get('llm_provider') or 'Offline / Deterministic'} (active=`{ai.get('llm_active', False)}`) |",
                    f"| **Total Signal Evaluations** | {ai.get('total_evaluations', 0)} |",
                    f"| **Approved Entries** | {ai.get('approved_count', 0)} |",
                    f"| **Vetoed (Low EV)** | {ai.get('vetoed_low_ev', 0)} |",
                    f"| **Vetoed (MTF Conflict)** | {ai.get('vetoed_mtf_conflict', 0)} |",
                    f"| **Vetoed (LLM Risk)** | {ai.get('vetoed_llm', 0)} |",
                    f"| **Bayesian Learning Updates** | {ai.get('learning_updates', 0)} |",
                    "",
                ]
            )
            multipliers = ai.get("learned_multipliers") or {}
            posteriors = ai.get("agent_posterior_win_rate") or {}
            agent_names = sorted(set(multipliers.keys()) | set(posteriors.keys()))
            if agent_names:
                lines.extend(
                    [
                        "### Learned Agent Multipliers & Posterior Win Rates",
                        "",
                        "| Strategy Agent | Learned Multiplier | Posterior Win Rate |",
                        "| :--- | ---: | ---: |",
                    ]
                )
                for agent in agent_names:
                    mult = float(multipliers.get(agent, 1.0))
                    wr = float(posteriors.get(agent, 0.5)) * 100.0 if float(posteriors.get(agent, 0.5)) <= 1.0 else float(posteriors.get(agent, 50.0))
                    lines.append(f"| `{agent}` | {mult:.3f}x | {wr:.1f}% |")
                lines.append("")
        else:
            lines.extend(["_AI Brain telemetry not supplied._", ""])

        lines.extend(
            [
                "---",
                "",
                "## 6. Per-Symbol Execution & P&L Attribution",
                "",
            ]
        )
        if sym_attr:
            lines.extend(
                [
                    "| Symbol | Executions | Closed | Win Rate | Realized P&L | Fees | Avg Hold (s) |",
                    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for sym, stats in sym_attr.items():
                lines.append(
                    f"| `{sym}` | {stats['total_executions']} | {stats['closed_trades']} | "
                    f"{stats['win_rate_pct']:.1f}% | {ccy}{stats['realized_pnl']:+,.2f} | "
                    f"{ccy}{stats['total_fees']:,.2f} | {stats['avg_hold_seconds']:.1f} |"
                )
            lines.append("")
        else:
            lines.extend(["_No trades recorded yet in this experiment._", ""])

        if trades:
            lines.extend(
                [
                    "### Recent Execution Ledger (Latest 15)",
                    "",
                    "| Timestamp (UTC) | Symbol | Side | Action | Qty | Fill Price | Realized P&L | Fee |",
                    "| :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for trd in trades[:15]:
                lines.append(
                    f"| `{_fmt_utc(trd.timestamp)}` | `{trd.symbol}` | {trd.side} | `{trd.action}` | "
                    f"{trd.quantity:.5f} | ${trd.fill_price:,.4f} | {ccy}{trd.realized_pnl:+,.2f} | "
                    f"{ccy}{trd.fee_usd:,.2f} |"
                )
            lines.append("")

        diag = report.get("diagnostics") or {}
        tca = diag.get("tca") or {}
        if tca:
            lines.extend(
                [
                    "---",
                    "",
                    "## 6b. Transaction-Cost Analysis (TCA) & Self-Diagnostics",
                    "",
                    "| TCA Metric | Value |",
                    "| :--- | ---: |",
                    f"| **Total Volume Traded** | {ccy}{tca.get('total_volume_traded', 0.0):,.2f} |",
                    f"| **Weighted Avg Slippage** | {tca.get('avg_slippage_bps', 0.0):.2f} bps |",
                    f"| **Effective Fee Rate** | {tca.get('avg_fee_bps', 0.0):.2f} bps |",
                    f"| **Total Execution Drag (Fees + Est. Slippage)** | {ccy}{tca.get('total_execution_drag', 0.0):,.2f} ({tca.get('drag_pct_of_capital', 0.0):.3f}% of capital) |",
                    f"| **Gross vs Net Realized P&L** | {ccy}{tca.get('gross_realized_pnl', 0.0):+,.2f} / {ccy}{tca.get('net_realized_pnl', 0.0):+,.2f} |",
                    "",
                ]
            )
            recs = diag.get("recommendations") or []
            if recs:
                lines.append("### Data-Driven Diagnostic Notes")
                lines.append("")
                for r in recs:
                    lines.append(f"- {r}")
                lines.append("")

        lines.extend(
            [
                "---",
                "",
                "## 7. Cryptographic Audit Trail Verification",
                "",
                f"- **Ledger Path:** `{audit['chain_path']}`",
                f"- **Integrity Status:** **{chain_badge}**",
                f"- **Total Verified Records:** `{audit['record_count']}`",
                f"- **Genesis Link:** `{GENESIS_HASH}`",
                f"- **Tip SHA-256 Digest:** `{audit['latest_hash'] or 'N/A'}`",
                "",
                "_Every record in `audit_chain.jsonl` commits to `SHA-256(prev_hash || canonical_json(entry_without_hash))`. "
                "Any single-byte alteration invalidates all subsequent links in the chain._",
                "",
            ]
        )
        return "\n".join(lines)
