"""The daily trend rule: the one implementation the research and the bot share.

`tools/trend_core.py` (H3) and `tools/h4_evaluate.py` (H4) import these
functions for the historical evaluation; `paper/engine.py` calls the same ones
for the live decision. A rule that exists twice drifts, and then the paper
record measures something other than what the evaluation measured.

Pure numpy, no I/O, no clock.
"""
from __future__ import annotations

import numpy as np

# Frozen by reports/h3/SPEC.md and reports/h4/SPEC.md (trial t_ef0543f189d46be9).
SMA_DAYS = 100
HALFLIFE_DAYS = 30
TARGET_VOL = 0.40
BAND = 0.10
COST_PER_SIDE = 0.00115
ANNUAL_DAYS = 365


def sma(close: np.ndarray, n: int) -> np.ndarray:
    """N-day mean including the day itself; NaN until N closes exist."""
    c = np.asarray(close, dtype=float)
    out = np.full(c.size, np.nan)
    if n < 1 or c.size < n:
        return out
    csum = np.cumsum(np.insert(c, 0, 0.0))
    out[n - 1:] = (csum[n:] - csum[:-n]) / n
    return out


def sma_state(close: np.ndarray, n: int) -> np.ndarray:
    """H3 §4.1: 1 where the close is above its own N-day mean, 0 otherwise.

    The mean includes the day itself. Undefined means flat, never long.
    """
    c = np.asarray(close, dtype=float)
    mean = sma(c, n)
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(mean), 0.0, (c > mean).astype(float))


def ewma_sigma(close: np.ndarray, halflife: int = HALFLIFE_DAYS) -> np.ndarray:
    """H4 §5.1–5.2: annualised EWMA volatility of daily log returns.

    `sigma[t]` uses closes up to and including day t. Day 0 has no return and
    therefore no forecast (NaN).
    """
    c = np.asarray(close, dtype=float)
    sigma = np.full(c.size, np.nan)
    if c.size < 2:
        return sigma
    g2 = np.log(c[1:] / c[:-1]) ** 2
    lam = 0.5 ** (1.0 / halflife)
    v = g2[0]
    sigma[1] = np.sqrt(ANNUAL_DAYS * v)
    for i in range(1, g2.size):
        v = lam * v + (1.0 - lam) * g2[i]
        sigma[i + 1] = np.sqrt(ANNUAL_DAYS * v)
    return sigma


def desired_weights(state: np.ndarray, sigma: np.ndarray, target: float) -> np.ndarray:
    """H4 §5.3 before the one-day shift: the share day t's close asks for.

    State times min(1, σ*/σ), never above 1. A forecast of zero (a price that
    did not move) caps at 1; a missing forecast means no position.
    """
    s = np.asarray(state, dtype=float)
    sg = np.asarray(sigma, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(sg > 0, np.minimum(1.0, target / sg), 1.0)
    scale = np.where(np.isnan(sg), 0.0, scale)
    return s * scale


def target_weights(state: np.ndarray, sigma: np.ndarray, target: float) -> np.ndarray:
    """H4 §5.3: tomorrow's share is what today's close asks for. No leverage."""
    want = desired_weights(state, sigma, target)
    out = np.zeros(want.size)
    out[1:] = want[:-1]
    return out


def band_step(held: float, target: float, band: float = BAND) -> float:
    """H4 §5.4, one day: move on entry, on exit, or once past the band."""
    if target == 0.0 or held == 0.0 or abs(target - held) >= band:
        return float(target)
    return float(held)


def banded(target: np.ndarray, band: float = BAND) -> np.ndarray:
    """H4 §5.4: the held share over a whole series, starting from nothing."""
    held = np.zeros(np.asarray(target).size)
    w = 0.0
    for i, t in enumerate(np.asarray(target, dtype=float)):
        w = band_step(w, float(t), band)
        held[i] = w
    return held
