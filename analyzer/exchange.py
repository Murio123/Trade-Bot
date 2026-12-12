"""Market-data client with automatic failover between exchanges.

Presents the same async surface as a single exchange client but routes each
call through an ordered list of backends. If the primary backend geo-blocks
the request (HTTP 451 / 403) or errors, it transparently retries on the next
backend and remembers the one that worked.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

import config
from analyzer.binance import BinanceClient
from analyzer.bybit import BybitClient

log = logging.getLogger(__name__)

# Errors that mean "this exchange won't serve us from here" -> try the next one.
_GEO_STATUS = {451, 403}
# When BOTH backends fail, retry the whole round with exponential backoff
# instead of giving up (and instead of hammering rate-limited endpoints).
_MAX_ROUNDS = 3
_BACKOFF_BASE = 0.5
_MAX_RETRY_AFTER = 30.0


def _normalise_close_time(df: Any) -> Any:
    """One close-time convention for the runtime, whichever venue answered.

    Binance stamps a bar's close at `…59.999`, Bybit at the next bar's open.
    The forecast ledger dedups on the exact close time, so after a venue switch
    the same candle looked new and was analysed twice. Rounding up to the
    second maps both onto the boundary.
    """
    try:
        if df is not None and len(df) and "close_time" in df.columns:
            df["close_time"] = df["close_time"].dt.ceil("s")
    except (AttributeError, TypeError):  # not a datetime column: leave as is
        pass
    return df


class MarketClient:
    def __init__(self) -> None:
        self.binance = BinanceClient()
        self.bybit = BybitClient()
        if config.EXCHANGE == "binance":
            self.backends = [("binance", self.binance), ("bybit", self.bybit)]
        elif config.EXCHANGE == "bybit":
            self.backends = [("bybit", self.bybit), ("binance", self.binance)]
        else:  # auto -> Bybit first (more reliable from cloud regions)
            self.backends = [("bybit", self.bybit), ("binance", self.binance)]
        self.active_name = self.backends[0][0]

    async def close(self) -> None:
        await self.binance.close()
        await self.bybit.close()

    async def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        # Try the last-known-good backend first, then the rest. A 429 on one
        # exchange immediately falls over to the other (separate rate-limit
        # pools); when a whole round fails, back off exponentially — honouring
        # the largest Retry-After we saw — before trying again.
        ordered = sorted(self.backends, key=lambda b: b[0] != self.active_name)
        last_exc: Exception | None = None
        for round_no in range(_MAX_ROUNDS):
            retry_after = 0.0
            for name, backend in ordered:
                try:
                    result = await getattr(backend, method)(*args, **kwargs)
                    if name != self.active_name:
                        log.info("Market data source switched to %s", name)
                        self.active_name = name
                    return result
                except httpx.HTTPStatusError as exc:
                    last_exc = exc
                    status = exc.response.status_code
                    if status == 429:
                        ra = exc.response.headers.get("retry-after")
                        try:
                            retry_after = max(retry_after, float(ra))
                        except (TypeError, ValueError):
                            pass
                        log.warning("%s rate-limited (429) on %s -> trying next backend",
                                    name, method)
                        continue
                    if status in _GEO_STATUS:
                        log.warning("%s blocked (HTTP %s) on %s -> trying next backend",
                                    name, status, method)
                        continue
                    log.warning("%s HTTP error on %s: %s -> trying next backend",
                                name, method, exc)
                    continue
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    log.warning("%s failed on %s: %s -> trying next backend",
                                name, method, exc)
                    continue
            if round_no < _MAX_ROUNDS - 1:
                delay = min(max(_BACKOFF_BASE * (2 ** round_no), retry_after),
                            _MAX_RETRY_AFTER)
                log.warning("all backends failed on %s (round %d/%d) — retrying in %.1fs",
                            method, round_no + 1, _MAX_ROUNDS, delay)
                await asyncio.sleep(delay)
        raise last_exc if last_exc else RuntimeError(f"No backend served {method}")

    # --- delegated methods (identical signatures across both clients) -----
    async def klines(self, interval: str, limit: int = 300, symbol: str | None = None,
                     end_time: int | None = None):
        return _normalise_close_time(
            await self._call("klines", interval, limit, symbol, end_time=end_time))

    async def klines_many(self, intervals: list[str], limit: int = 300,
                          symbol: str | None = None) -> dict[str, Any]:
        """Every timeframe of ONE analysis from ONE venue.

        Per-call failover lets concurrent requests land on different exchanges
        when the primary hiccups mid-batch: zones from one venue, the entry
        candle from another. Here the whole batch succeeds on a single backend
        or moves to the next one together. An empty frame counts as a failure —
        an exchange answering 200 with no candles must not be analysed.
        """
        ordered = sorted(self.backends, key=lambda b: b[0] != self.active_name)
        last_exc: Exception | None = None
        for round_no in range(_MAX_ROUNDS):
            for name, backend in ordered:
                try:
                    frames = await asyncio.gather(
                        *[backend.klines(tf, limit, symbol) for tf in intervals])
                    empty = [tf for tf, df in zip(intervals, frames)
                             if df is None or len(df) == 0]
                    if empty:
                        raise RuntimeError(f"empty klines for {','.join(empty)}")
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    log.warning("%s failed on klines batch: %s -> trying next backend",
                                name, exc)
                    continue
                if name != self.active_name:
                    log.info("Market data source switched to %s", name)
                    self.active_name = name
                return {tf: _normalise_close_time(df)
                        for tf, df in zip(intervals, frames)}
            if round_no < _MAX_ROUNDS - 1:
                await asyncio.sleep(_BACKOFF_BASE * (2 ** round_no))
        raise last_exc if last_exc else RuntimeError("No backend served klines batch")

    async def funding_history(self, symbol: str | None = None, *,
                              start_time: int | None = None,
                              end_time: int | None = None,
                              limit: int = 1000) -> list[dict[str, Any]]:
        """Settled funding records, pinned to Binance — deliberately no failover.

        Realized-funding accounting (P1) is defined on the Binance settlement
        series; a silent switch to another venue's rates would change what
        `net_after_costs` means from one cycle to the next. When Binance is
        unreachable this raises, and the caller leaves the cost NULL.

        This method did not exist before: the outcome job called it on this
        client, hit AttributeError on every cycle, and wrote NULL for every
        forecast's net result.
        """
        return await self.binance.funding_history(
            symbol, start_time=start_time, end_time=end_time, limit=limit)

    async def current_price(self, symbol: str | None = None) -> float:
        return await self._call("current_price", symbol)

    async def funding_rate(self, symbol: str | None = None, limit: int = 30) -> dict[str, Any]:
        return await self._call("funding_rate", symbol, limit)

    async def open_interest(self, symbol: str | None = None) -> float:
        return await self._call("open_interest", symbol)

    async def open_interest_hist(self, period: str = "1h", limit: int = 30,
                                 symbol: str | None = None) -> list[dict[str, Any]]:
        return await self._call("open_interest_hist", period, limit, symbol)

    async def long_short_ratio(self, period: str = "1h", limit: int = 1,
                               symbol: str | None = None) -> dict[str, Any]:
        return await self._call("long_short_ratio", period, limit, symbol)

    async def agg_trades(self, limit: int = 1000, symbol: str | None = None) -> list[dict[str, Any]]:
        return await self._call("agg_trades", limit, symbol)


def create_market_client() -> MarketClient:
    return MarketClient()
