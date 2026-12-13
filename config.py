"""Central configuration. All secrets come from Railway environment variables.

Nothing here is hard-coded except sane defaults that are safe to expose.
"""
from __future__ import annotations

import os
from datetime import timedelta, timezone


def _get(name: str, default: str | None = None) -> str | None:
    val = os.getenv(name, default)
    if val is not None:
        val = val.strip()
    return val or default


_TRUE = {"1", "true", "yes", "on", "y"}
_FALSE = {"0", "false", "no", "off", "n"}

# Settings that could not be parsed and fell back to their default. main.py
# logs them at startup and includes them in the operator's startup message.
CONFIG_WARNINGS: list[str] = []


def _get_bool(name: str, default: bool = False) -> bool:
    """Strict boolean: blank or unrecognised falls back to the DEFAULT.

    The old parser returned False for anything it did not recognise, so
    `DRY_RUN=ture` (or a blank `DRY_RUN=`) silently switched the bot LIVE.
    A typo must never be able to choose the less safe mode.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in _TRUE:
        return True
    if val in _FALSE:
        return False
    if val:
        CONFIG_WARNINGS.append(
            f"{name}={raw!r} не распознано — использовано значение по "
            f"умолчанию ({default})")
    return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# --- Telegram -------------------------------------------------------------
TELEGRAM_BOT_TOKEN = _get("TELEGRAM_BOT_TOKEN")
# Comma-separated list of chat ids that receive automatic alerts.
TELEGRAM_ALERT_CHAT_IDS = [
    c.strip() for c in (_get("TELEGRAM_ALERT_CHAT_IDS", "") or "").split(",") if c.strip()
]
# Who may talk to the bot at all. Every message costs money (/ask hits the
# Anthropic API), so unknown users are rejected. Falls back to the alert
# recipients. When BOTH are empty the bot is closed by default: strangers get
# their chat_id so the owner can whitelist themselves during first setup.
# Set ALLOW_PUBLIC_ACCESS=true to deliberately run an open bot.
TELEGRAM_ALLOWED_CHAT_IDS = [
    c.strip() for c in (_get("TELEGRAM_ALLOWED_CHAT_IDS", "") or "").split(",") if c.strip()
] or list(TELEGRAM_ALERT_CHAT_IDS)
ALLOW_PUBLIC_ACCESS = _get_bool("ALLOW_PUBLIC_ACCESS", False)

# --- Anthropic ------------------------------------------------------------
ANTHROPIC_API_KEY = _get("ANTHROPIC_API_KEY")
# Latest capable Sonnet for signal interpretation + chat.
ANTHROPIC_MODEL = _get("ANTHROPIC_MODEL", "claude-sonnet-4-6")

# --- Market data sources --------------------------------------------------
BINANCE_API_KEY = _get("BINANCE_API_KEY")          # read-only, optional for public endpoints
BINANCE_API_SECRET = _get("BINANCE_API_SECRET")
BINANCE_FAPI_BASE = _get("BINANCE_FAPI_BASE", "https://fapi.binance.com")

COINGLASS_API_KEY = _get("COINGLASS_API_KEY")
GLASSNODE_API_KEY = _get("GLASSNODE_API_KEY")
CRYPTOQUANT_API_KEY = _get("CRYPTOQUANT_API_KEY")
NEWSAPI_KEY = _get("NEWSAPI_KEY")
FRED_API_KEY = _get("FRED_API_KEY")

# --- Database -------------------------------------------------------------
# Railway provides DATABASE_URL automatically for the PostgreSQL plugin.
DATABASE_URL = _get("DATABASE_URL")

# --- Trading instrument ---------------------------------------------------
SYMBOL = _get("SYMBOL", "BTCUSDT")
SYMBOL_DISPLAY = _get("SYMBOL_DISPLAY", "BTC")

# --- Display timezone -------------------------------------------------------
# Telegram messages show times in this fixed offset (the user's phone TZ).
# Storage, scheduling and all internal arithmetic stay UTC.
# timezone() only accepts offsets strictly inside ±24h; anything outside the
# sane range falls back to the default instead of crashing config import.
DISPLAY_TZ_OFFSET_HOURS = _get_int("DISPLAY_TZ_OFFSET_HOURS", 3)
if not -23 <= DISPLAY_TZ_OFFSET_HOURS <= 23:
    DISPLAY_TZ_OFFSET_HOURS = 3
DISPLAY_TZ = timezone(timedelta(hours=DISPLAY_TZ_OFFSET_HOURS))
DISPLAY_TZ_LABEL = _get("DISPLAY_TZ_LABEL", f"UTC+{DISPLAY_TZ_OFFSET_HOURS}")

# --- Exchange selection ---------------------------------------------------
# Which market-data backend to prefer: "binance", "bybit", or "auto".
# "auto" tries Bybit first (broadly reachable from cloud regions) and falls
# back to Binance — and vice-versa — automatically on geo-block (HTTP 451).
EXCHANGE = (_get("EXCHANGE", "auto") or "auto").lower()

# --- Signal engine tuning -------------------------------------------------
MIN_DIVERSE_CATEGORIES = _get_int("MIN_DIVERSE_CATEGORIES", 3)
# Aggregate risk cap: max simultaneously open (virtual) positions per symbol
# across ALL profiles. Beyond it alerts are still sent (with a warning) but
# no new journal trade is opened — the extra entry is over risk budget.
MAX_OPEN_TRADES = _get_int("MAX_OPEN_TRADES", 3)
# Loss brakes, applied where alerts are delivered. They never change what the
# engine decides (every run is still recorded) — they stop NEW trade alerts
# from reaching the chat while the journal says the day or the streak is bad.
# Counted in net R of closed journal trades. 0 disables a brake.
DAILY_LOSS_LIMIT_R = max(_get_float("DAILY_LOSS_LIMIT_R", 2.0), 0.0)
LOSS_STREAK_PAUSE = max(_get_int("LOSS_STREAK_PAUSE", 3), 0)
LOSS_STREAK_PAUSE_HOURS = max(_get_float("LOSS_STREAK_PAUSE_HOURS", 24.0), 0.0)
COOLDOWN_HOURS = _get_int("COOLDOWN_HOURS", 4)
MAX_SIGNALS_PER_DAY = _get_int("MAX_SIGNALS_PER_DAY", 3)
ATR_MULTIPLIER = _get_float("ATR_MULTIPLIER", 1.5)
RISK_PERCENT = _get_float("RISK_PERCENT", 1.0)
ACCOUNT_BALANCE = _get_float("ACCOUNT_BALANCE", 10000.0)

# --- Data-quality gates (Part A quality pass) -------------------------------
# Last closed candle older than this many bars of the entry TF -> NO_TRADE.
MAX_DATA_AGE_BARS = _get_float("MAX_DATA_AGE_BARS", 3.0)
# ATR percentile at/above which volatility is abnormal -> NO_TRADE.
ABNORMAL_VOL_PERCENTILE = _get_float("ABNORMAL_VOL_PERCENTILE", 95.0)
# Funding |z-score| that counts as "stretched" (contrarian macro points).
# Must stay BELOW the crowded-funding veto extreme (FUNDING_Z_EXTREME=2.0 in
# signal_engine/vetoes.py): score at the signal level, veto at the extreme.
FUNDING_Z_SIGNAL = _get_float("FUNDING_Z_SIGNAL", 1.5)
# Mandatory NO_TRADE thresholds (Part B).
MIN_RISK_REWARD = _get_float("MIN_RISK_REWARD", 1.5)   # to TP2
MIN_CONFIDENCE = _get_float("MIN_CONFIDENCE", 0.3)

# --- Counter-trend exhaustion (require_exhaustion HTF policy) --------------
# Bars a counter-trend (bounce) setup must clear before the HTF gate admits
# it. Used only by signal_engine/exhaustion.py; no shipped profile declares
# the require_exhaustion policy yet.
# Timeframes that must confirm the reversal (multi-TF exhaustion).
BOUNCE_MIN_REVERSAL_TFS = _get_int("BOUNCE_MIN_REVERSAL_TFS", 2)
# Corroborating factors required on top of the mandatory conditions.
BOUNCE_MIN_OPTIONAL_CONFIRMATIONS = _get_int("BOUNCE_MIN_OPTIONAL_CONFIRMATIONS", 1)

# Score thresholds (see ТЗ "Финальная классификация").
SCORE_ALERT_MIN = _get_int("SCORE_ALERT_MIN", 8)     # 8-10 -> push to Telegram
SCORE_JOURNAL_MIN = _get_int("SCORE_JOURNAL_MIN", 5)  # 5-7 -> store, available via /signal

# --- Trading costs (used by the backtest to report NET results) ------------
TAKER_FEE_PCT = _get_float("TAKER_FEE_PCT", 0.05)   # % per side (Binance futures taker)
SLIPPAGE_PCT = _get_float("SLIPPAGE_PCT", 0.03)     # % per round trip, conservative

# --- Scheduler ------------------------------------------------------------
# Analysis cadence lives in signal_engine/profiles.py (per-profile
# interval_minutes: swing hourly, intraday every 15m).
ALERT_CHECK_INTERVAL_MINUTES = _get_int("ALERT_CHECK_INTERVAL_MINUTES", 5)
# How often open trades are checked for stop/target hits.
TRADE_CHECK_INTERVAL_MINUTES = _get_int("TRADE_CHECK_INTERVAL_MINUTES", 15)

# Proactive reversal (bottom/top) alerts.
ENABLE_REVERSAL_ALERTS = _get_bool("ENABLE_REVERSAL_ALERTS", True)
# How many timeframes (of 1H/4H/12H/1D) must confirm before alerting.
REVERSAL_ALERT_MIN_TFS = _get_int("REVERSAL_ALERT_MIN_TFS", 2)
REVERSAL_ALERT_COOLDOWN_HOURS = _get_int("REVERSAL_ALERT_COOLDOWN_HOURS", 4)
# Toggle for the intraday (15m) analysis stream; its cadence/timeframes are
# defined by the "intraday" profile in signal_engine/profiles.py.
ENABLE_FAST_ANALYSIS = _get_bool("ENABLE_FAST_ANALYSIS", True)
# Toggle for the position (4H entry, 1D structure) stream targeting
# multi-day 2000-5000pt moves.
ENABLE_POSITION_ANALYSIS = _get_bool("ENABLE_POSITION_ANALYSIS", True)
# Toggle for the counter-trend bounce stream. OFF by default: the "bounce"
# profile is observation_only (forecast ledger only — no signal row, no
# Telegram, no journal trade), and with the flag false no scheduler job is
# registered for it at all.
ENABLE_BOUNCE_PROFILE = _get_bool("ENABLE_BOUNCE_PROFILE", False)

# --- Spot snapshot refresh (S4A.1) -----------------------------------------
# The Telegram spot screener reads a snapshot file; this keeps it fresh. The
# refresher runs INSIDE this process (one Railway service, one filesystem) and
# shells out to the same CLI an operator would run by hand.
ENABLE_SPOT_SNAPSHOT_REFRESH = _get_bool("ENABLE_SPOT_SNAPSHOT_REFRESH", True)
# Cadence in hours. The source is daily OHLCV, so anything faster buys nothing;
# 2h keeps the snapshot comfortably inside the reader's 24h fail-closed limit
# even after several consecutive failures.
# Clamped, because this value is interpolated into a cron expression
# (hour="*/N"). A typo of 0 would make APScheduler reject the trigger, and
# build_scheduler() runs before the bot finishes starting — so a mistyped spot
# setting would take the whole bot down. No Telegram feature outside the spot
# section may depend on the spot section, and that includes its config.
#
# The ceiling is 12, for two independent reasons and the stricter one wins:
# APScheduler rejects a step above 23 for the hour field, and a cadence past
# 12h could not keep the snapshot inside the reader's 24h fail-closed limit
# with any margin — the scanner would go dark by design between refreshes.
SPOT_SNAPSHOT_REFRESH_MAX_HOURS = 12
SPOT_SNAPSHOT_REFRESH_HOURS = min(SPOT_SNAPSHOT_REFRESH_MAX_HOURS, max(1, _get_int(
    "SPOT_SNAPSHOT_REFRESH_HOURS", 2)))
# A live build measured ~33s over 467 symbols; this bounds a hung socket.
SPOT_SNAPSHOT_BUILD_TIMEOUT_SECONDS = _get_int(
    "SPOT_SNAPSHOT_BUILD_TIMEOUT_SECONDS", 600)

# --- Forecast observability ledger ------------------------------------------
# Every analysis run (including WAIT / NO_TRADE / blocked) is recorded in the
# forecasts table; outcome tracking measures what price did afterwards.
ENABLE_FORECAST_LEDGER = _get_bool("ENABLE_FORECAST_LEDGER", True)
OUTCOME_TRACK_INTERVAL_MINUTES = _get_int("OUTCOME_TRACK_INTERVAL_MINUTES", 30)
# Versioning stamped on every forecast row so later analysis can separate
# records produced by different prompt/model generations.
PROMPT_VERSION = _get("PROMPT_VERSION", "2026-07-obs-1")
MODEL_VERSION = ANTHROPIC_MODEL
# Analytics lineage (Stage 9): stamped on every forecast row so later analysis
# can separate records produced by different strategy / context generations.
# Pure metadata — NOT used in any trading decision, gate, or score.
# 2026-12-audit-1: zones are built from every zone timeframe of the profile
# (6h for swing, 2h for intraday were never fetched before), the volume point
# is direction-aware, and missing_invalidation checks the invalidation level.
# Rows stamped with an earlier version were produced by a different engine and
# must not be pooled with these when the forward record is evaluated.
STRATEGY_VERSION = _get("STRATEGY_VERSION", "2026-12-audit-1")
CONTEXT_VERSION = _get("CONTEXT_VERSION", "2026-12-audit-1")

# --- Operating mode -------------------------------------------------------
# Dry-run: run the whole pipeline but do NOT send Telegram alerts by default
# (ТЗ step 10). SEND_DRY_RUN_ALERTS keeps dry-run enabled but allows manual
# Telegram notifications for visibility.
DRY_RUN = _get_bool("DRY_RUN", True)
SEND_DRY_RUN_ALERTS = _get_bool("SEND_DRY_RUN_ALERTS", False)

# --- Operator notifications (sent in every mode, DRY_RUN included) ---------
# A stream that fails this many times in a row triggers one operator message
# (and one more when it recovers).
OPERATOR_FAILURE_THRESHOLD = max(1, _get_int("OPERATOR_FAILURE_THRESHOLD", 3))
# Daily "I am alive" summary; set ENABLE_HEARTBEAT=false to switch it off.
ENABLE_HEARTBEAT = _get_bool("ENABLE_HEARTBEAT", True)
HEARTBEAT_HOUR_UTC = min(23, max(0, _get_int("HEARTBEAT_HOUR_UTC", 6)))
# PT-1 paper trading of the daily trend rule (reports/paper/SPEC.md): one
# message a day and a paper ledger. Places no orders in any mode.
ENABLE_PAPER_TREND = _get_bool("ENABLE_PAPER_TREND", True)
# How often to retry PostgreSQL while running on the in-memory fallback.
DB_RECONNECT_INTERVAL_SECONDS = max(15, _get_int("DB_RECONNECT_INTERVAL_SECONDS", 60))
# Hard ceiling on the commentary-only Claude call that sits on the alert path.
AI_INTERPRET_TIMEOUT_SECONDS = _get_float("AI_INTERPRET_TIMEOUT_SECONDS", 15.0)

# HTTP behaviour
HTTP_TIMEOUT = _get_float("HTTP_TIMEOUT", 15.0)


def missing_required() -> list[str]:
    """Env vars without which the bot cannot start at all."""
    required = {"TELEGRAM_BOT_TOKEN": TELEGRAM_BOT_TOKEN}
    return [k for k, v in required.items() if not v]


def missing_recommended() -> list[str]:
    """Env vars the bot degrades gracefully without (but shouldn't in prod):
    no AI interpretation / no persistence respectively."""
    recommended = {
        "ANTHROPIC_API_KEY": ANTHROPIC_API_KEY,
        "DATABASE_URL": DATABASE_URL,
    }
    return [k for k, v in recommended.items() if not v]
