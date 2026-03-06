"""
=============================================================================
AUTOMATED TRADING SYSTEM
=============================================================================
Based on:
  - Max Dama on Automated Trading (2008-2011)
  - Harris, Trading and Exchanges: Market Microstructure for Practitioners (2003)

Architecture:
  1.  Core Data Structures   (Bars, Quotes, Trades, Orders, Positions)
  2.  Online Algorithms       (EMA, Variance, Covariance, Regression)
  3.  Alpha Signals           (Microprice, Bid-Ask Imbalance, Momentum)
  4.  Risk Management         (Kelly Criterion, Portfolio Allocation)
  5.  Execution               (TWAP, VWAP, Execution Shortfall Model)
  6.  Strategies              (Market Making, Momentum, Mean Reversion)
  7.  Backtesting Engine      (Event-driven, pitfall-aware)
  8.  Portfolio Manager       (Multi-strategy with Markowitz ≈ Kelly)
  9.  Synthetic Market        (GBM + mean-reversion + momentum)
  10. Demo Runner
=============================================================================
"""

import numpy as np
import pandas as pd
import scipy.optimize
import warnings
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
from enum import Enum
from collections import deque

warnings.filterwarnings("ignore")


# =============================================================================
# SECTION 1: CORE DATA STRUCTURES
# =============================================================================

class Side(Enum):
    BUY  =  1
    SELL = -1


class OrderType(Enum):
    MARKET = "market"
    LIMIT  = "limit"


@dataclass
class Bar:
    """OHLCV bar — the most common data format (Max Dama §5.1)"""
    timestamp: float
    open:      float
    high:      float
    low:       float
    close:     float
    volume:    float


@dataclass
class Quote:
    """
    Best bid/offer snapshot (Max Dama §5.1, Harris Chapter 3).
    Harris: the spread compensates market makers for adverse selection risk.
    """
    timestamp: float
    symbol:    str
    bid:       float
    ask:       float
    bid_size:  float
    ask_size:  float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread(self) -> float:
        return self.ask - self.bid


@dataclass
class Trade:
    """An executed market transaction"""
    timestamp: float
    symbol:    str
    price:     float
    size:      float
    side:      Side   # buyer- or seller-initiated (Lee-Ready rule)


@dataclass
class Order:
    """
    Instruction to buy or sell (Max Dama §8.3 API design).
    Tracks partial fills for realistic simulation.
    """
    order_id:   int
    symbol:     str
    side:       Side
    quantity:   float
    order_type: OrderType
    price:      Optional[float] = None   # None → market order
    filled:     float = 0.0
    status:     str   = "pending"        # pending | open | filled | cancelled


@dataclass
class Position:
    """Tracks inventory + realized P&L for one symbol"""
    symbol:       str
    quantity:     float = 0.0
    avg_cost:     float = 0.0
    realized_pnl: float = 0.0

    def unrealized_pnl(self, current_price: float) -> float:
        return self.quantity * (current_price - self.avg_cost)

    def total_pnl(self, current_price: float) -> float:
        return self.realized_pnl + self.unrealized_pnl(current_price)

    def update(self, side: Side, qty: float, fill_price: float):
        """Update position after a fill using FIFO average cost"""
        signed_qty = qty * side.value
        old_qty    = self.quantity

        if old_qty == 0.0:
            self.avg_cost = fill_price
        elif old_qty * signed_qty > 0:                         # adding to position
            total         = abs(old_qty) + qty
            self.avg_cost = (abs(old_qty) * self.avg_cost + qty * fill_price) / total
        else:                                                   # reducing / closing
            closed             = min(abs(old_qty), qty)
            realized           = closed * (fill_price - self.avg_cost) * np.sign(old_qty)
            self.realized_pnl += realized

        self.quantity += signed_qty


# =============================================================================
# SECTION 2: ONLINE ALGORITHMS  (Max Dama §4.8)
# =============================================================================

class OnlineEMA:
    """
    Exponential Moving Average — memoryless, O(1) per update.

    For aperiodic data supply timestamps and a time_scale in the same units.
    For periodic data omit timestamps and set time_scale = 1/alpha.

    Max Dama: "Applying an EMA will push the peak of the information
               horizon out further so you have more time to act on it."
    """

    def __init__(self, time_scale: float = 60.0):
        self.time_scale = time_scale
        self.ema: Optional[float] = None
        self._last_time: Optional[float] = None

    def update(self, value: float,
               timestamp: Optional[float] = None) -> float:
        if self.ema is None:
            self.ema        = value
            self._last_time = timestamp
            return self.ema

        if timestamp is not None and self._last_time is not None:
            dt     = max(timestamp - self._last_time, 0.0)
            alpha  = min(dt / self.time_scale, 1.0)
            self._last_time = timestamp
        else:
            alpha = 1.0 / self.time_scale

        self.ema += alpha * (value - self.ema)
        return self.ema

    def reset(self):
        self.ema        = None
        self._last_time = None


class OnlineVariance:
    """
    Streaming variance with exponential weighting.

    Max Dama: "Online algorithms make sliding-window validation easy
               and speed up high-frequency strategies."
    """

    def __init__(self, time_scale: float = 60.0):
        self.time_scale = time_scale
        self.ema        = 0.0
        self.var        = 1e-8
        self._last_time: Optional[float] = None
        self.n          = 0

    def update(self, value: float,
               timestamp: Optional[float] = None) -> float:
        self.n += 1

        if timestamp is not None and self._last_time is not None:
            dt    = max(timestamp - self._last_time, 0.0)
            alpha = min(dt / self.time_scale, 1.0)
        else:
            alpha = 1.0 / self.time_scale

        self._last_time = timestamp
        old_ema  = self.ema
        self.ema += alpha * (value - self.ema)
        self.var += alpha * ((value - old_ema) * (value - self.ema) - self.var)
        self.var  = max(self.var, 1e-12)
        return self.var


class OnlineCovariance:
    """Streaming covariance — assumes zero-mean (good for returns)"""

    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.cov   = 0.0

    def update(self, x: float, y: float) -> float:
        self.cov += self.alpha * (x * y - self.cov)
        return self.cov


class OnlineRegression:
    """
    Online linear regression: y_hat = beta * x  (no intercept).
    Max Dama: "Think of regression as a unit converter — signal → return."
    """

    def __init__(self, alpha: float = 0.01):
        self.cov_xy = OnlineCovariance(alpha)
        self.var_x  = OnlineVariance(1.0 / alpha)
        self.beta   = 0.0

    def update(self, x: float, y: float) -> float:
        cov = self.cov_xy.update(x, y)
        var = self.var_x.update(x)
        if var > 1e-12:
            self.beta = cov / var
        return self.beta

    def predict(self, x: float) -> float:
        return self.beta * x


class OutlierTrimmer:
    """
    Trim return outliers beyond N standard deviations.
    Max Dama §4.8: "Trimming outliers of the training set often makes
                    out-of-sample predictions more accurate."
    """

    def __init__(self, n_std: float = 4.0):
        self.n_std = n_std

    def trim(self, returns: np.ndarray) -> np.ndarray:
        mu  = np.mean(returns)
        std = np.std(returns)
        lo  = mu - self.n_std * std
        hi  = mu + self.n_std * std
        return np.clip(returns, lo, hi)


class InformationCoefficient:
    """
    Rolling IC = corr(signal_t, return_t+h).
    Max Dama §4.8: "A higher IC means the signal is more accurate."
    """

    def __init__(self, window: int = 100):
        self.window  = window
        self.signals: deque = deque(maxlen=window)
        self.returns: deque = deque(maxlen=window)

    def update(self, signal: float, realized_return: float):
        self.signals.append(signal)
        self.returns.append(realized_return)

    @property
    def ic(self) -> float:
        if len(self.signals) < 10:
            return 0.0
        s = np.array(self.signals)
        r = np.array(self.returns)
        if np.std(s) < 1e-12 or np.std(r) < 1e-12:
            return 0.0
        return float(np.corrcoef(s, r)[0, 1])


# =============================================================================
# SECTION 3: ALPHA SIGNALS  (Max Dama §4)
# =============================================================================

class MicropriceSignal:
    """
    Weighted midpoint / microprice  (Max Dama §4.7, Citadel v Teza).

    microprice = (bid × ask_size + ask × bid_size) / (bid_size + ask_size)

    Intuition (Harris Chapter 6): if the ask queue is bigger, the bid is
    more likely to be hit first → true price is closer to the bid.
    A large ask_size weights the bid price MORE heavily.
    """

    def compute(self, quote: Quote) -> float:
        total = quote.bid_size + quote.ask_size
        if total == 0:
            return quote.mid
        return (quote.bid * quote.ask_size + quote.ask * quote.bid_size) / total

    def signal(self, quote: Quote) -> float:
        """Deviation of microprice from mid — sign indicates direction."""
        return self.compute(quote) - quote.mid


class BidAskImbalanceSignal:
    """
    Normalized bid-ask size imbalance with EMA smoothing (Max Dama §4.8).

    signal_raw  = (bid_size − ask_size) / (bid_size + ask_size)  ∈ [−1, 1]
    signal_ema  = EMA(signal_raw)

    Max Dama: normalization improved IC from 0.029 → 0.039 on a real strategy.
    """

    def __init__(self, ema_time_scale: float = 30.0):
        self.smoother = OnlineEMA(time_scale=ema_time_scale)
        self.ic_tracker = InformationCoefficient(window=200)

    def raw(self, quote: Quote) -> float:
        total = quote.bid_size + quote.ask_size
        if total == 0:
            return 0.0
        return (quote.bid_size - quote.ask_size) / total

    def update(self, quote: Quote) -> float:
        return self.smoother.update(self.raw(quote), quote.timestamp)


class MomentumSignal:
    """
    Fast-slow EMA crossover on log returns (Max Dama §2.3 Momentum).
    Positive → upward momentum; negative → downward momentum.
    """

    def __init__(self, fast_scale: float = 5.0, slow_scale: float = 20.0):
        self.fast = OnlineEMA(fast_scale)
        self.slow = OnlineEMA(slow_scale)
        self._last_price: Optional[float] = None

    def update(self, price: float, timestamp: float) -> float:
        if self._last_price is None or self._last_price <= 0:
            self.fast.update(0.0, timestamp)
            self.slow.update(0.0, timestamp)
            self._last_price = price
            return 0.0

        ret = np.log(price / self._last_price)
        self._last_price = price
        f = self.fast.update(ret, timestamp)
        s = self.slow.update(ret, timestamp)
        return f - s


class ZScoreSignal:
    """
    Z-score of price relative to rolling EMA/std.
    Used by MeanReversionStrategy.  Positive z → price above mean → short.
    """

    def __init__(self, lookback: float = 20.0):
        self.ema = OnlineEMA(lookback)
        self.var = OnlineVariance(lookback)

    def update(self, price: float, timestamp: Optional[float] = None) -> float:
        self.ema.update(price, timestamp)
        self.var.update(price, timestamp)
        std = np.sqrt(self.var.var)
        if std < 1e-8 or self.ema.ema is None:
            return 0.0
        return (price - self.ema.ema) / std


# =============================================================================
# SECTION 4: RISK MANAGEMENT — KELLY CRITERION  (Max Dama §6)
# =============================================================================

class KellyCriterion:
    """
    Optimal position sizing via Kelly Criterion (Max Dama §6.1).

    Kelly maximizes E[log(1 + f·r)], equivalent to maximizing geometric growth.
    Max Dama §6.5 proves: Kelly ≈ Markowitz with λ = 0.5.
    """

    @staticmethod
    def gaussian(mu: float, sigma2: float,
                 max_leverage: float = 5.0) -> float:
        """
        Analytic solution for Gaussian returns: f* = μ/σ²
        Derived in Max Dama §6.1 via Taylor expansion.
        """
        if sigma2 <= 1e-12:
            return 0.0
        return float(np.clip(mu / sigma2, -max_leverage, max_leverage))

    @staticmethod
    def empirical(returns: np.ndarray,
                  max_leverage: float = 5.0,
                  stop_loss: float = -np.inf) -> float:
        """
        Numerically optimize E[log(1+f·r)] over historical returns.
        Max Dama §6.4: "Very general and useful for skewed/fat-tailed returns."
        """
        if len(returns) < 20:
            return 0.0

        r = returns.copy()
        if np.isfinite(stop_loss):
            r = np.maximum(r, stop_loss)

        def neg_log_growth(f_arr: np.ndarray) -> float:
            f       = f_arr[0]
            inside  = 1.0 + f * r
            if np.any(inside <= 0):
                return 1e10
            return -np.mean(np.log(inside))

        def gradient(f_arr: np.ndarray) -> np.ndarray:
            f      = f_arr[0]
            inside = 1.0 + f * r
            if np.any(inside <= 0):
                return np.array([0.0])
            return -np.array([np.mean(r / inside)])

        try:
            res = scipy.optimize.minimize(
                neg_log_growth, x0=[1.0], jac=gradient,
                method="L-BFGS-B",
                bounds=[(-max_leverage, max_leverage)]
            )
            return float(res.x[0]) if res.success else 0.0
        except Exception:
            return 0.0

    @staticmethod
    def half_kelly(f_full: float) -> float:
        """
        Half-Kelly: widely used conservative heuristic.
        Cuts variance by 75% at the cost of ~25% of peak growth rate.
        """
        return f_full * 0.5


class PortfolioAllocator:
    """
    Multi-strategy mean-variance optimization  (Max Dama §6.2).

    maximize: E[w·r] − λ Var[w·r]
    with λ = 0.5  →  equivalent to Kelly (proven in §6.5).

    Regularization shrinks the covariance matrix toward the identity
    to reduce the influence of spurious correlations (§6.2 item 3).
    """

    def __init__(self, n: int, regularization: float = 0.15):
        self.n   = n
        self.reg = regularization

    def markowitz(self,
                  expected_returns: np.ndarray,
                  covariance:       np.ndarray,
                  risk_aversion:    float = 0.5) -> np.ndarray:
        n       = len(expected_returns)
        # Shrink toward scaled identity  (regularization)
        avg_var = np.mean(np.diag(covariance))
        cov_reg = (1.0 - self.reg) * covariance + self.reg * avg_var * np.eye(n)

        def neg_obj(w):
            return -(np.dot(w, expected_returns) - risk_aversion * w @ cov_reg @ w)

        def grad(w):
            return -(expected_returns - 2.0 * risk_aversion * cov_reg @ w)

        w0 = np.ones(n) / n
        try:
            res = scipy.optimize.minimize(
                neg_obj, w0, jac=grad, method="SLSQP",
                bounds=[(-2.0, 2.0)] * n,
                constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
            )
            return res.x if res.success else w0
        except Exception:
            return w0

    def equal_weight(self) -> np.ndarray:
        """1/N portfolio — surprisingly hard to beat out-of-sample (§6.2)."""
        return np.ones(self.n) / self.n


# =============================================================================
# SECTION 5: EXECUTION  (Max Dama §7)
# =============================================================================

class TWAPExecutor:
    """
    Time-Weighted Average Price: slices order evenly over a time window.
    Max Dama §7.2: spreads participation to reduce liquidity impact.
    """

    def __init__(self, total_qty: float, duration: float, n_slices: int = 10):
        self.total_qty  = total_qty
        self.duration   = duration
        self.slice_size = total_qty / n_slices
        self._submitted = 0.0
        self._start:    Optional[float] = None

    def next_slice(self, t: float) -> float:
        if self._start is None:
            self._start = t
        progress  = min((t - self._start) / self.duration, 1.0)
        target    = progress * self.total_qty
        to_submit = max(target - self._submitted, 0.0)
        if to_submit >= self.slice_size * 0.5:
            self._submitted += to_submit
            return to_submit
        return 0.0

    @property
    def remaining(self) -> float:
        return self.total_qty - self._submitted


class VWAPExecutor:
    """
    Volume-Weighted Average Price: participate proportional to historical volume.
    Max Dama §7.2: "VWAP is better than TWAP" — trades when market is liquid.
    """

    def __init__(self, total_qty: float,
                 volume_profile: np.ndarray,
                 schedule:       np.ndarray):
        self.total_qty      = total_qty
        self.profile        = volume_profile / volume_profile.sum()
        self.schedule       = schedule
        self._submitted     = 0.0
        self._slice_idx     = 0

    def next_slice(self, t: float) -> float:
        while (self._slice_idx < len(self.schedule) - 1 and
               t >= self.schedule[self._slice_idx]):
            self._slice_idx += 1
        if self._slice_idx >= len(self.profile):
            return 0.0
        target    = self.total_qty * self.profile[:self._slice_idx].sum()
        to_submit = max(target - self._submitted, 0.0)
        self._submitted += to_submit
        return to_submit


class ExecutionShortfallModel:
    """
    Execution Shortfall = Liquidity Impact + Alpha Loss  (Max Dama §7.3-7.5).

    Harris Chapter 13: "Traders who demand immediacy pay the spread and
    move prices against themselves; patient traders earn the spread."

    The model finds the optimal execution duration that minimises total cost.
    Beyond *capacity*, expected shortfall ≥ alpha → strategy unprofitable.
    """

    def __init__(self,
                 alpha_rate:        float,   # alpha earned per unit time
                 alpha_horizon:     float,   # total duration of alpha signal
                 impact_coeff:      float,   # market-impact coefficient k
                 order_size:        float,   # shares to execute
                 adv:               float):  # average daily volume
        self.alpha_rate    = alpha_rate
        self.alpha_horizon = alpha_horizon
        self.k             = impact_coeff
        self.order_size    = order_size
        self.adv           = adv

    def participation_rate(self, duration: float) -> float:
        return self.order_size / max(self.adv * duration, 1e-6)

    def liquidity_impact(self, duration: float) -> float:
        """Square-root market impact (empirically validated, Lillo-Farmer §7.7)"""
        pr = self.participation_rate(duration)
        return self.k * np.sqrt(pr) * self.order_size

    def alpha_loss(self, duration: float) -> float:
        """Linear alpha decay: miss a fraction proportional to execution time"""
        frac_missed = min(duration / self.alpha_horizon, 1.0)
        return self.alpha_rate * self.alpha_horizon * frac_missed * 0.5

    def total_shortfall(self, duration: float) -> float:
        return self.liquidity_impact(duration) + self.alpha_loss(duration)

    def optimal_duration(self,
                         lo: float = 0.5,
                         hi: Optional[float] = None) -> float:
        if hi is None:
            hi = self.alpha_horizon
        durations = np.linspace(lo, hi, 500)
        costs     = [self.total_shortfall(d) for d in durations]
        return float(durations[int(np.argmin(costs))])

    def capacity(self) -> float:
        """
        Strategy capacity: the order size at which it is no longer profitable.
        (Max Dama §7.5: "look at how much transaction costs have to rise to
        make there be no optimal execution time.")
        """
        total_alpha = self.alpha_rate * self.alpha_horizon
        if self.k <= 0 or total_alpha <= 0:
            return np.inf
        # k * sqrt(Q/ADV) * Q = total_alpha  →  Q^1.5 = total_alpha * sqrt(ADV) / k
        cap = (total_alpha * np.sqrt(self.adv) / self.k) ** (2.0 / 3.0)
        return float(cap)


# =============================================================================
# SECTION 6: STRATEGY CLASSES
# =============================================================================

class BaseStrategy:
    """
    Abstract base for all strategies.
    Tracks position, P&L history, Sharpe, and max drawdown.
    """

    def __init__(self, name: str, symbol: str, capital: float = 100_000.0):
        self.name         = name
        self.symbol       = symbol
        self.capital      = capital
        self.position     = Position(symbol)
        self.pnl_history: List[float]  = []
        self.signal_history: List[float] = []
        self._order_counter = 0

    # -- subclasses override these ------------------------------------------
    def on_bar(self,   bar:   Bar)   -> Optional[Order]: return None
    def on_quote(self, quote: Quote) -> Optional[List[Order]]: return None
    def on_trade(self, trade: Trade) -> Optional[Order]: return None

    # -- helpers -------------------------------------------------------------
    def _next_id(self) -> int:
        self._order_counter += 1
        return self._order_counter

    def current_pnl(self, price: float) -> float:
        return self.position.total_pnl(price)

    @property
    def sharpe(self) -> float:
        if len(self.pnl_history) < 10:
            return 0.0
        rets = np.diff(self.pnl_history)
        std  = np.std(rets)
        if std < 1e-12:
            return 0.0
        return float(np.mean(rets) / std * np.sqrt(252))

    @property
    def max_drawdown(self) -> float:
        if len(self.pnl_history) < 2:
            return 0.0
        eq   = np.array(self.pnl_history)
        peak = np.maximum.accumulate(eq)
        dd   = (eq - peak) / (np.abs(peak) + 1e-10)
        return float(np.min(dd))


# ---------------------------------------------------------------------------
# 6a. Market Making Strategy
# ---------------------------------------------------------------------------
class MarketMakingStrategy(BaseStrategy):
    """
    Simple inventory-aware market maker (Max Dama §2.3, Harris Chapters 6-9).

    Uses microprice to estimate true value and skews quotes to manage inventory.

    Harris: "Market makers profit from the spread but bear inventory risk.
             They widen spreads in volatile markets to protect themselves."

    Inventory skew: the larger our long position, the lower we quote
    (to attract sellers and reduce inventory).
    """

    def __init__(self, symbol: str, capital: float = 100_000.0,
                 half_spread: float = 0.02,
                 max_inventory: float = 1_000.0,
                 ema_scale: float = 10.0,
                 order_size: float = 100.0):
        super().__init__("MarketMaking", symbol, capital)
        self.half_spread     = half_spread
        self.max_inventory   = max_inventory
        self.order_size      = order_size
        self.microprice      = MicropriceSignal()
        self.imbalance       = BidAskImbalanceSignal(ema_scale)

    def on_quote(self, quote: Quote) -> List[Order]:
        mp       = self.microprice.compute(quote)
        imb      = self.imbalance.update(quote)
        inv_frac = self.position.quantity / max(self.max_inventory, 1)

        # Skew true-price estimate by imbalance signal
        true_est = mp + imb * self.half_spread * 0.5

        # Skew spread symmetrically to manage inventory risk
        inv_skew       = -inv_frac * self.half_spread
        bid_price      = true_est - self.half_spread + inv_skew
        ask_price      = true_est + self.half_spread + inv_skew

        self.signal_history.append(true_est - quote.mid)

        orders: List[Order] = []

        if self.position.quantity < self.max_inventory:
            orders.append(Order(
                order_id   = self._next_id(),
                symbol     = self.symbol,
                side       = Side.BUY,
                quantity   = self.order_size,
                order_type = OrderType.LIMIT,
                price      = round(bid_price, 4)
            ))

        if self.position.quantity > -self.max_inventory:
            orders.append(Order(
                order_id   = self._next_id(),
                symbol     = self.symbol,
                side       = Side.SELL,
                quantity   = self.order_size,
                order_type = OrderType.LIMIT,
                price      = round(ask_price, 4)
            ))

        return orders


# ---------------------------------------------------------------------------
# 6b. Momentum Strategy
# ---------------------------------------------------------------------------
class MomentumStrategy(BaseStrategy):
    """
    EMA-crossover trend follower with Kelly position sizing (Max Dama §2.3).

    "If it's going up, it's going to go up more: filters are key."
    Kelly sizing: use half-kelly once we have ≥50 trades of history.
    """

    def __init__(self, symbol: str, capital: float = 100_000.0,
                 fast_scale: float = 5.0, slow_scale: float = 20.0,
                 threshold: float = 0.0003,
                 max_pos_size: float = 500.0):
        super().__init__("Momentum", symbol, capital)
        self.momentum     = MomentumSignal(fast_scale, slow_scale)
        self.threshold    = threshold
        self.max_pos      = max_pos_size
        self.kelly        = KellyCriterion()
        self._returns:    deque = deque(maxlen=300)
        self._last_pnl    = 0.0

    def on_bar(self, bar: Bar) -> Optional[Order]:
        signal = self.momentum.update(bar.close, bar.timestamp)
        self.signal_history.append(signal)

        cur_pnl = self.current_pnl(bar.close)
        if self.pnl_history:
            self._returns.append((cur_pnl - self._last_pnl) / max(self.capital, 1))
        self._last_pnl = cur_pnl
        self.pnl_history.append(cur_pnl)

        # Kelly position sizing (Gaussian approximation)
        if len(self._returns) >= 50:
            r_arr   = np.array(self._returns)
            mu      = float(np.mean(r_arr))
            sigma2  = float(np.var(r_arr))
            f_full  = self.kelly.gaussian(mu, sigma2)
            f       = self.kelly.half_kelly(f_full)      # conservative
            target  = np.clip(f * self.capital / max(bar.close, 1),
                              -self.max_pos, self.max_pos)
        else:
            # Simple threshold-based sizing before we have enough history
            target = (self.max_pos * 0.2 * np.sign(signal)
                      if abs(signal) > self.threshold else 0.0)

        delta = target - self.position.quantity
        if abs(delta) < 5:
            return None

        return Order(
            order_id   = self._next_id(),
            symbol     = self.symbol,
            side       = Side.BUY if delta > 0 else Side.SELL,
            quantity   = abs(delta),
            order_type = OrderType.MARKET
        )


# ---------------------------------------------------------------------------
# 6c. Mean Reversion Strategy
# ---------------------------------------------------------------------------
class MeanReversionStrategy(BaseStrategy):
    """
    Z-score mean reversion  (Max Dama §2.3).

    "If it's going up, it's going to go down: filters are key."
    Entry when |z| > entry_z; exit when |z| < exit_z.

    Harris Chapter 11: informed traders push prices away from fundamentals;
    mean reversion profits when prices snap back after uninformed order flow.
    """

    def __init__(self, symbol: str, capital: float = 100_000.0,
                 lookback: float = 20.0,
                 entry_z: float  = 1.8,
                 exit_z:  float  = 0.4,
                 pos_size: float = 200.0):
        super().__init__("MeanReversion", symbol, capital)
        self.zscore    = ZScoreSignal(lookback)
        self.entry_z   = entry_z
        self.exit_z    = exit_z
        self.pos_size  = pos_size
        self._warmup   = 0

    def on_bar(self, bar: Bar) -> Optional[Order]:
        z = self.zscore.update(bar.close, bar.timestamp)
        self.signal_history.append(z)
        self._warmup += 1
        self.pnl_history.append(self.current_pnl(bar.close))

        if self._warmup < 20:
            return None

        cur_qty = self.position.quantity

        if z >  self.entry_z:
            target = -self.pos_size           # overbought → short
        elif z < -self.entry_z:
            target =  self.pos_size           # oversold  → long
        elif abs(z) < self.exit_z:
            target = 0.0                      # near mean  → flat
        else:
            return None                       # hold current

        delta = target - cur_qty
        if abs(delta) < 1:
            return None

        return Order(
            order_id   = self._next_id(),
            symbol     = self.symbol,
            side       = Side.BUY if delta > 0 else Side.SELL,
            quantity   = abs(delta),
            order_type = OrderType.MARKET
        )


# =============================================================================
# SECTION 7: BACKTESTING ENGINE  (Max Dama §5)
# =============================================================================

class Backtester:
    """
    Event-driven backtester that avoids the classic pitfalls (Max Dama §5.3):

    ✓ No time-travel:  signals from bar N execute on bar N+1's open.
    ✓ Slippage:        market orders fill with a percentage penalty.
    ✓ Transaction costs: per-share commission deducted on every fill.
    ✓ No survivorship bias: feed any data set, including delisted names.
    ✓ Adverse selection:   limit orders fill only when price crosses level.
    """

    def __init__(self,
                 strategy:             BaseStrategy,
                 commission_per_share: float = 0.0035,
                 slippage_bps:         float = 5.0,
                 initial_capital:      float = 100_000.0):
        self.strategy    = strategy
        self.commission  = commission_per_share
        self.slippage    = slippage_bps / 10_000.0
        self.cash        = initial_capital
        self._trades:    List[Dict] = []
        self.equity:     List[float] = []
        self.timestamps: List[float] = []

    # -- internal helpers ----------------------------------------------------
    def _market_fill(self, order: Order, ref_price: float) -> float:
        """Slippage: buy higher / sell lower than reference price."""
        return ref_price * (1.0 + self.slippage * order.side.value)

    def _limit_fill(self, order: Order, quote: Quote) -> Optional[float]:
        """Limit order fills only if market crosses the limit price."""
        if order.side == Side.BUY  and quote.ask <= order.price:
            return quote.ask
        if order.side == Side.SELL and quote.bid >= order.price:
            return quote.bid
        return None

    def _execute(self, order: Order, fill_price: float, bar_idx: int = 0):
        commission = self.commission * order.quantity
        trade_cash = fill_price * order.quantity * order.side.value
        self.cash -= trade_cash + commission
        self.strategy.position.update(order.side, order.quantity, fill_price)
        self._trades.append({
            "bar_idx":    bar_idx,
            "price":      fill_price,
            "qty_signed": order.quantity * order.side.value,
            "commission": commission,
            "side":       order.side,
        })
        order.status = "filled"
        order.filled  = order.quantity

    # -- main backtest runners -----------------------------------------------
    def run_bars(self, bars: List[Bar]) -> Dict:
        """
        Bar-level backtest.
        Signal is generated on bar close; fills at the next bar's open.
        This is the canonical way to avoid look-ahead bias.
        """
        pending: Optional[Order] = None

        for i, bar in enumerate(bars):
            # Execute yesterday's signal at today's open
            if pending is not None:
                fill = self._market_fill(pending, bar.open)
                self._execute(pending, fill, bar_idx=i)
                pending = None

            # Generate today's signal
            order = self.strategy.on_bar(bar)
            if order is not None:
                pending = order

            portfolio_value = self.cash + self.strategy.position.quantity * bar.close
            self.equity.append(portfolio_value)
            self.timestamps.append(bar.timestamp)

        return self.metrics()

    def run_quotes(self, quotes: List[Quote]) -> Dict:
        """
        Quote-level backtest.
        New limit quotes replace all previous open orders each tick
        (simulates cancelling stale quotes like a real market maker).
        """
        open_orders: List[Order] = []

        for quote in quotes:
            # Try to fill existing limit orders
            still_open = []
            for o in open_orders:
                fp = self._limit_fill(o, quote)
                if fp is not None:
                    self._execute(o, fp)
                else:
                    still_open.append(o)
            open_orders = still_open

            # Generate new orders
            result = self.strategy.on_quote(quote)
            if isinstance(result, list):
                open_orders = result    # replace stale quotes
            elif result is not None:
                open_orders.append(result)

            portfolio_value = self.cash + self.strategy.position.quantity * quote.mid
            self.equity.append(portfolio_value)
            self.timestamps.append(quote.timestamp)

        return self.metrics()

    def metrics(self) -> Dict:
        """
        Performance report (Max Dama §4.10 Checklist).
        Includes Sharpe, max drawdown, win rate, and annualised return.
        """
        eq = np.array(self.equity)
        if len(eq) < 2:
            return {}

        rets     = np.diff(eq) / (eq[:-1] + 1e-10)
        ann      = np.sqrt(252)
        sharpe   = float(np.mean(rets) / (np.std(rets) + 1e-12) * ann)

        peak     = np.maximum.accumulate(eq)
        dd       = (eq - peak) / (np.abs(peak) + 1e-10)
        max_dd   = float(np.min(dd))

        total_ret = (eq[-1] - eq[0]) / max(eq[0], 1)

        # Simple win-rate: count profitable round-trips
        wins = 0; total_trades = 0
        pos  = 0.0; entry = 0.0
        for t in self._trades:
            if pos == 0:
                pos   = t["qty_signed"]
                entry = t["price"]
            else:
                pnl = (t["price"] - entry) * pos
                total_trades += 1
                wins         += int(pnl > 0)
                pos, entry   = 0.0, 0.0

        win_rate = wins / max(total_trades, 1)

        return {
            "total_return_pct":  round(total_ret  * 100, 2),
            "sharpe_ratio":      round(sharpe,           3),
            "max_drawdown_pct":  round(max_dd     * 100, 2),
            "win_rate_pct":      round(win_rate   * 100, 1),
            "n_fills":           len(self._trades),
            "final_equity":      round(eq[-1],           2),
            "initial_equity":    round(eq[0],            2),
            "ann_volatility_pct":round(np.std(rets)*ann*100, 2),
        }


# =============================================================================
# SECTION 8: PORTFOLIO MANAGER  (Max Dama §6.2)
# =============================================================================

class PortfolioManager:
    """
    Combines multiple strategies with Markowitz ≈ Kelly allocation.

    Key idea (Max Dama §6.2): "Even putting money in a strategy with lower
    expected profit can help because the benefits of cancelling risk are
    initially more powerful than sacrificing some profit."
    """

    def __init__(self, total_capital: float = 1_000_000.0):
        self.total_capital = total_capital
        self.strategies:   List[BaseStrategy]    = []
        self.backtests:    List[Backtester]       = []
        self.weights:      np.ndarray             = np.array([])
        self._allocator:   Optional[PortfolioAllocator] = None

    def add(self, strategy: BaseStrategy, initial_capital: float):
        self.strategies.append(strategy)
        self.backtests.append(
            Backtester(strategy, initial_capital=initial_capital)
        )
        n = len(self.strategies)
        self._allocator = PortfolioAllocator(n)
        self.weights    = np.ones(n) / n

    def run_all_bars(self, bars: List[Bar]) -> List[Dict]:
        return [bt.run_bars(bars) for bt in self.backtests]

    def rebalance(self) -> np.ndarray:
        """
        Compute optimal weights from realised equity curves.
        Falls back to equal weight when history is insufficient.
        """
        n = len(self.strategies)
        if n == 0:
            return np.array([])

        histories = [np.array(bt.equity) for bt in self.backtests]
        min_len   = min(len(h) for h in histories)

        if min_len < 40:
            self.weights = self._allocator.equal_weight()
            return self.weights

        ret_mat = np.array([
            np.diff(h[-60:]) / (h[-60:-1] + 1e-10) for h in histories
        ])   # shape: (n_strategies, window-1)

        exp_rets = ret_mat.mean(axis=1)
        cov_mat  = np.cov(ret_mat) if n > 1 else np.array([[ret_mat.var()]])

        self.weights = self._allocator.markowitz(exp_rets, cov_mat)
        return self.weights

    def capital_for(self, idx: int) -> float:
        if idx >= len(self.weights):
            return self.total_capital / max(len(self.strategies), 1)
        return float(self.total_capital * abs(self.weights[idx]))


# =============================================================================
# SECTION 9: SYNTHETIC MARKET GENERATOR
# =============================================================================

class SyntheticMarket:
    """
    Geometric Brownian Motion + mean reversion + momentum.

    Allows us to test strategies without needing real data.
    The regime (trending vs mean-reverting) can be toggled
    to verify that each strategy outperforms in its target regime.
    """

    def __init__(self,
                 initial_price:    float = 100.0,
                 drift:            float = 0.0001,   # per bar
                 volatility:       float = 0.012,    # per bar
                 mean_rev_speed:   float = 0.02,     # κ: pull toward long_run_mean
                 momentum_factor:  float = 0.12,     # persistence of last return
                 spread_bps:       float = 6.0,
                 seed:             int   = 42):
        np.random.seed(seed)
        self.price       = initial_price
        self.long_run    = initial_price
        self.mu          = drift
        self.sigma       = volatility
        self.kappa       = mean_rev_speed
        self.mom         = momentum_factor
        self.spread_half = initial_price * spread_bps / 10_000
        self.t           = 0
        self._last_ret   = 0.0

    def _step(self) -> float:
        shock    = np.random.normal(0, self.sigma)
        mr       = self.kappa * (np.log(self.long_run) - np.log(self.price))
        momentum = self.mom * self._last_ret
        log_ret  = self.mu + mr + momentum + shock
        self._last_ret = log_ret
        self.price    *= np.exp(log_ret)
        self.t        += 1
        return log_ret

    def next_bar(self) -> Bar:
        log_ret = self._step()
        shock_abs = abs(np.random.normal(0, self.sigma))
        return Bar(
            timestamp = float(self.t),
            open      = self.price * np.exp(-abs(log_ret) * 0.3),
            high      = self.price * (1 + shock_abs),
            low       = self.price * (1 - shock_abs),
            close     = self.price,
            volume    = float(np.random.lognormal(10, 1))
        )

    def next_quote(self, symbol: str = "SYN") -> Quote:
        self._step()
        spread    = self.spread_half * (1 + abs(self._last_ret) / self.sigma)
        bid_size  = float(max(100, int(np.random.lognormal(6, 0.8))))
        ask_size  = float(max(100, int(np.random.lognormal(6, 0.8))))
        return Quote(
            timestamp = float(self.t),
            symbol    = symbol,
            bid       = self.price - spread,
            ask       = self.price + spread,
            bid_size  = bid_size,
            ask_size  = ask_size
        )

    def bars(self, n: int) -> List[Bar]:
        return [self.next_bar() for _ in range(n)]

    def quotes(self, n: int, symbol: str = "SYN") -> List[Quote]:
        return [self.next_quote(symbol) for _ in range(n)]


# =============================================================================
# SECTION 10: DEMO RUNNER
# =============================================================================

def _header(title: str):
    print(f"\n{'='*62}")
    print(f"  {title}")
    print(f"{'='*62}")

def _section(n: int, title: str):
    print(f"\n[{n}] {title}")
    print(f"    {'-'*(len(title)+4)}")


def run_demo():
    _header("AUTOMATED TRADING SYSTEM")
    print("  Based on Max Dama on Automated Trading (2011)")
    print("  + Harris, Trading and Exchanges (2003)")

    # ------------------------------------------------------------------
    # 1. Generate synthetic price data
    # ------------------------------------------------------------------
    _section(1, "Generating Synthetic Market Data")
    mkt = SyntheticMarket(initial_price=100, drift=0.0001, volatility=0.013,
                          mean_rev_speed=0.03, momentum_factor=0.18,
                          spread_bps=6, seed=7)
    bars_all = mkt.bars(800)

    print(f"    Bars generated  : {len(bars_all)}")
    prices = [b.close for b in bars_all]
    print(f"    Price range     : ${min(prices):.2f}  —  ${max(prices):.2f}")
    print(f"    Realised vol    : {np.std(np.diff(np.log(prices)))*np.sqrt(252)*100:.1f}% ann.")

    # ------------------------------------------------------------------
    # 2. Signal showcase on first 10 quotes
    # ------------------------------------------------------------------
    _section(2, "Microprice & Bid-Ask Imbalance Signals")
    qmkt   = SyntheticMarket(seed=11)
    quotes = qmkt.quotes(10, "SYN")
    mp_sig = MicropriceSignal()
    imb_sig= BidAskImbalanceSignal(ema_time_scale=5.0)

    hdr = f"    {'t':>4}  {'Bid':>8}  {'Ask':>8}  {'Mid':>8}  {'Microprice':>11}  {'Imbalance':>11}"
    print(hdr)
    print(f"    {'-'*4}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*11}  {'-'*11}")
    for q in quotes:
        mp  = mp_sig.compute(q)
        imb = imb_sig.update(q)
        print(f"    {int(q.timestamp):>4}  {q.bid:>8.3f}  {q.ask:>8.3f}  {q.mid:>8.3f}  {mp:>11.5f}  {imb:>11.5f}")

    # ------------------------------------------------------------------
    # 3. Run individual strategies
    # ------------------------------------------------------------------
    _section(3, "Backtesting Individual Strategies")

    strategy_cfgs = [
        MomentumStrategy(
            "SYN", capital=100_000, fast_scale=5, slow_scale=22,
            threshold=0.0003, max_pos_size=600
        ),
        MeanReversionStrategy(
            "SYN", capital=100_000, lookback=18, entry_z=1.6,
            exit_z=0.35, pos_size=300
        ),
    ]

    all_results: Dict[str, Dict] = {}
    all_backtests: Dict[str, Backtester] = {}

    for strat in strategy_cfgs:
        bt = Backtester(strat, commission_per_share=0.003,
                        slippage_bps=5, initial_capital=100_000)
        metrics = bt.run_bars(bars_all)
        all_results[strat.name] = metrics
        all_backtests[strat.name] = bt

        print(f"\n    ── {strat.name} ──")
        print(f"       Total Return    : {metrics['total_return_pct']:+.2f}%")
        print(f"       Sharpe Ratio    : {metrics['sharpe_ratio']:.3f}")
        print(f"       Max Drawdown    : {metrics['max_drawdown_pct']:.2f}%")
        print(f"       Win Rate        : {metrics['win_rate_pct']:.1f}%")
        print(f"       Fills           : {metrics['n_fills']}")
        print(f"       Final Equity    : ${metrics['final_equity']:>10,.0f}")
        print(f"       Ann. Volatility : {metrics['ann_volatility_pct']:.2f}%")

    # ------------------------------------------------------------------
    # 4. Kelly Criterion
    # ------------------------------------------------------------------
    _section(4, "Kelly Criterion Position Sizing")
    kelly = KellyCriterion()

    mom_bt = all_backtests["Momentum"]
    eq     = np.array(mom_bt.equity)
    if len(eq) > 50:
        rets   = np.diff(eq) / (eq[:-1] + 1e-10)
        mu_r   = float(np.mean(rets))
        var_r  = float(np.var(rets))
        f_gauss= kelly.gaussian(mu_r, var_r)
        f_emp  = kelly.empirical(OutlierTrimmer(4).trim(rets))
        f_half = kelly.half_kelly(f_gauss)

        print(f"    Daily μ           : {mu_r*100:.4f}%")
        print(f"    Daily σ           : {np.sqrt(var_r)*100:.4f}%")
        print(f"    Gaussian Kelly f* : {f_gauss:+.3f}×")
        print(f"    Empirical Kelly f*: {f_emp:+.3f}×")
        print(f"    Half-Kelly (used) : {f_half:+.3f}×")

    # ------------------------------------------------------------------
    # 5. Portfolio allocation (Markowitz ≈ Kelly)
    # ------------------------------------------------------------------
    _section(5, "Portfolio Allocation — Markowitz ≈ Kelly (§6.5)")
    pm = PortfolioManager(total_capital=200_000)
    for strat, bt in zip(strategy_cfgs, [all_backtests[s.name] for s in strategy_cfgs]):
        # Re-attach so PortfolioManager can read equity curves
        pm.strategies.append(strat)
        pm.backtests.append(bt)

    pm._allocator = PortfolioAllocator(len(pm.strategies))
    weights = pm.rebalance()

    print(f"    Strategy correlations:")
    eqs  = [np.array(bt.equity) for bt in pm.backtests]
    min_l= min(len(e) for e in eqs)
    rmat = np.array([np.diff(e[:min_l]) / (e[:min_l-1]+1e-10) for e in eqs])
    corr = float(np.corrcoef(rmat)[0, 1])
    print(f"      {strategy_cfgs[0].name} ↔ {strategy_cfgs[1].name} : {corr:.3f}")
    print(f"    MVO weights    : {dict(zip([s.name for s in strategy_cfgs], weights.round(3)))}")
    print(f"    Equal weights  : 1/N = {1/len(strategy_cfgs):.3f} each")

    exp_rets = rmat.mean(axis=1)
    print(f"    Expected daily returns: {dict(zip([s.name for s in strategy_cfgs], (exp_rets*100).round(4)))}")

    # ------------------------------------------------------------------
    # 6. Execution shortfall
    # ------------------------------------------------------------------
    _section(6, "Execution Shortfall & Capacity Analysis (§7)")
    es = ExecutionShortfallModel(
        alpha_rate     = 0.0002,     # 2bp/min alpha
        alpha_horizon  = 60.0,       # 60-minute signal window
        impact_coeff   = 0.04,       # square-root impact coefficient
        order_size     = 15_000,     # shares to execute
        adv            = 3_000_000   # average daily volume
    )

    opt_dur  = es.optimal_duration(lo=1, hi=60)
    tot_sf   = es.total_shortfall(opt_dur)
    cap      = es.capacity()

    print(f"    Optimal execution duration  : {opt_dur:.1f} min")
    print(f"    Liquidity impact at optimal : {es.liquidity_impact(opt_dur):.5f}")
    print(f"    Alpha loss at optimal       : {es.alpha_loss(opt_dur):.5f}")
    print(f"    Total shortfall at optimal  : {tot_sf:.5f}")
    print(f"    Strategy capacity           : {cap:>10,.0f} shares")

    dur_grid = [5, 10, 20, 30, 45, 60]
    print(f"\n    Duration scan:")
    print(f"    {'Duration':>10}  {'Liq.Impact':>12}  {'AlphaLoss':>11}  {'Total':>10}")
    for d in dur_grid:
        mk = " ← optimal" if abs(d - opt_dur) < 5 else ""
        print(f"    {d:>9}m  {es.liquidity_impact(d):>12.5f}  "
              f"{es.alpha_loss(d):>11.5f}  {es.total_shortfall(d):>10.5f}{mk}")

    # ------------------------------------------------------------------
    # 7. Information Coefficient over time
    # ------------------------------------------------------------------
    _section(7, "Information Coefficient (Signal Quality, §4.8)")
    ic_tracker = InformationCoefficient(window=100)
    signals    = strategy_cfgs[1].signal_history    # z-score signals
    pnls       = strategy_cfgs[1].pnl_history
    rolling_ic = []

    if len(signals) > 10 and len(pnls) > 1:
        returns_from_pnl = np.diff(pnls)
        n_pts = min(len(signals) - 1, len(returns_from_pnl))
        for i in range(n_pts):
            ic_tracker.update(signals[i], returns_from_pnl[i])
            if i % 50 == 0 and i > 0:
                rolling_ic.append((i, ic_tracker.ic))

        print(f"    MeanReversion strategy rolling IC:")
        for t, ic_val in rolling_ic:
            bar_str = "█" * max(0, int(abs(ic_val) * 30))
            sign    = "+" if ic_val >= 0 else ""
            print(f"      t={t:>4}  IC={sign}{ic_val:>7.4f}  {bar_str}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    _header("SUMMARY")
    print(f"  {'Strategy':<20} {'Return':>9}  {'Sharpe':>7}  {'MaxDD':>8}  {'Fills':>6}")
    print(f"  {'-'*20} {'-'*9}  {'-'*7}  {'-'*8}  {'-'*6}")
    for name, m in all_results.items():
        print(f"  {name:<20} "
              f"{m['total_return_pct']:>+8.2f}%  "
              f"{m['sharpe_ratio']:>7.3f}  "
              f"{m['max_drawdown_pct']:>7.2f}%  "
              f"{m['n_fills']:>6}")

    print(f"\n  MVO portfolio weights : {dict(zip([s.name for s in strategy_cfgs], weights.round(3)))}")
    print(f"  Optimal exec duration : {opt_dur:.1f} min")
    print(f"  Strategy capacity     : {cap:,.0f} shares")
    print()

    return {
        "results":   all_results,
        "backtests": all_backtests,
        "weights":   weights,
        "exec_model": es
    }


def load_yfinance_bars(ticker: str = "AAPL",
                       period: str  = "2y",
                       interval: str = "1d") -> List[Bar]:
    """
    Download OHLCV data from Yahoo Finance and convert to Bar objects.
    Requires:  pip install yfinance
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("Run:  pip install yfinance")

    print(f"  Downloading {ticker} ({period}, {interval}) from Yahoo Finance…")
    df = yf.download(ticker, period=period, interval=interval,
                     auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for {ticker!r}. Check the ticker symbol.")

    # Newer yfinance returns MultiIndex columns like ("Open", "AAPL") — flatten them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    bars: List[Bar] = []
    for i, (ts, row) in enumerate(df.iterrows()):
        bars.append(Bar(
            timestamp = float(i),
            open      = float(row["Open"]),
            high      = float(row["High"]),
            low       = float(row["Low"]),
            close     = float(row["Close"]),
            volume    = float(row["Volume"]),
        ))

    print(f"  Loaded {len(bars)} bars  |  "
          f"{df.index[0].date()} → {df.index[-1].date()}")
    return bars, list(df.index)


# =============================================================================
# SECTION 11: PLOTTING
# =============================================================================

def plot_results(ticker, bars, dates, all_backtests):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
        from matplotlib.lines import Line2D
    except ImportError:
        print("  matplotlib not installed — skipping plots (pip install matplotlib)")
        return

    prices  = [b.close for b in bars]
    volumes = [b.volume for b in bars]
    xs      = list(range(len(bars)))

    C = {
        "bg": "#0d1117", "panel": "#161b22", "grid": "#21262d",
        "text": "#e6edf3", "muted": "#8b949e",
        "mom": "#58a6ff", "mr": "#f78166", "bah": "#3fb950",
        "buy": "#3fb950", "sell": "#f85149",
        "pos": "#3fb950", "neg": "#f85149", "vol": "#30363d",
    }
    strategy_colors = {"Momentum": C["mom"], "MeanReversion": C["mr"]}

    plt.rcParams.update({
        "figure.facecolor": C["bg"], "axes.facecolor": C["panel"],
        "axes.edgecolor": C["grid"], "axes.labelcolor": C["text"],
        "axes.titlecolor": C["text"], "xtick.color": C["muted"],
        "ytick.color": C["muted"], "grid.color": C["grid"],
        "text.color": C["text"], "legend.facecolor": C["panel"],
        "legend.edgecolor": C["grid"], "font.family": "monospace",
    })

    fig = plt.figure(figsize=(18, 26), facecolor=C["bg"])
    fig.suptitle(f"  {ticker} — Automated Trading System Dashboard",
                 fontsize=15, color=C["text"], x=0.02, ha="left", y=0.999)

    gs = gridspec.GridSpec(6, 2, figure=fig, hspace=0.55, wspace=0.3,
                           left=0.06, right=0.97, top=0.980, bottom=0.04)

    def set_date_ticks(ax, n=8):
        import numpy as np
        step = max(1, len(xs) // n)
        tpos = xs[::step]
        tlbl = [str(dates[i])[:10] for i in tpos]
        ax.set_xticks(tpos)
        ax.set_xticklabels(tlbl, rotation=30, ha="right", fontsize=7)

    import numpy as np
    prices  = np.array(prices)
    volumes = np.array(volumes)

    # ── Panel 1: Price + volume + trade markers ───────────────────────────────
    ax_price = fig.add_subplot(gs[0, :])
    ax_vol   = ax_price.twinx()
    ax_vol.bar(xs, volumes, color=C["vol"], alpha=0.4, width=1, zorder=1)
    ax_vol.set_ylabel("Volume", color=C["muted"], fontsize=8)
    ax_vol.tick_params(axis="y", colors=C["muted"], labelsize=7)
    ax_vol.set_ylim(0, volumes.max() * 4)

    ax_price.plot(xs, prices, color=C["text"], lw=1.3, zorder=3, label=ticker)
    ax_price.set_ylabel("Price ($)", fontsize=9)
    ax_price.set_title(f"Price + Trade Signals — {ticker}", fontsize=10, pad=6)
    ax_price.grid(True, alpha=0.4, zorder=0)
    ax_price.set_xlim(xs[0], xs[-1])
    set_date_ticks(ax_price)

    legend_items = [Line2D([0],[0], color=C["text"], lw=1.5, label=ticker)]
    markers_buy  = {"Momentum": "^", "MeanReversion": "D"}
    markers_sell = {"Momentum": "v", "MeanReversion": "d"}
    offsets      = {"Momentum": 0.0, "MeanReversion": 0.006}

    for sname, bt in all_backtests.items():
        col = strategy_colors.get(sname, C["muted"])
        off = offsets.get(sname, 0.0)
        buys  = [(t["bar_idx"], t["price"]) for t in bt._trades if t["side"].value > 0]
        sells = [(t["bar_idx"], t["price"]) for t in bt._trades if t["side"].value < 0]
        if buys:
            bx, bp = zip(*buys)
            ax_price.scatter(bx, [p*(1-0.009-off) for p in bp],
                             marker=markers_buy[sname], color=C["buy"], s=45, zorder=5, alpha=0.85)
        if sells:
            sx, sp = zip(*sells)
            ax_price.scatter(sx, [p*(1+0.009+off) for p in sp],
                             marker=markers_sell[sname], color=C["sell"], s=45, zorder=5, alpha=0.85)
        legend_items += [
            Line2D([0],[0], marker=markers_buy[sname],  color=col, lw=0, markersize=8, label=f"{sname} Buy"),
            Line2D([0],[0], marker=markers_sell[sname], color=col, lw=0, markersize=8, label=f"{sname} Sell"),
        ]
    ax_price.legend(handles=legend_items, loc="upper left", fontsize=8, ncol=3, framealpha=0.6)

    # ── Panel 2: Equity curves ────────────────────────────────────────────────
    ax_eq = fig.add_subplot(gs[1, 0])
    initial = 100_000.0
    bah = initial * (prices / prices[0])
    ax_eq.plot(xs, bah, color=C["bah"], lw=1.2, ls="--", label="Buy & Hold", alpha=0.7)
    for sname, bt in all_backtests.items():
        col = strategy_colors.get(sname, C["muted"])
        eq  = np.array(bt.equity)
        ax_eq.plot(xs[:len(eq)], eq, color=col, lw=1.5, label=sname)
    ax_eq.axhline(initial, color=C["muted"], lw=0.7, ls=":", alpha=0.5)
    ax_eq.set_title("Equity Curves vs Buy & Hold", fontsize=10, pad=6)
    ax_eq.set_ylabel("Portfolio ($)", fontsize=9)
    ax_eq.legend(fontsize=8, framealpha=0.6)
    ax_eq.grid(True, alpha=0.4)
    ax_eq.set_xlim(xs[0], xs[-1])
    set_date_ticks(ax_eq)

    # ── Panel 3: Drawdown ─────────────────────────────────────────────────────
    ax_dd = fig.add_subplot(gs[1, 1])
    bah_peak = np.maximum.accumulate(bah)
    bah_dd   = (bah - bah_peak) / bah_peak * 100
    ax_dd.fill_between(xs, bah_dd, 0, color=C["bah"], alpha=0.15, label="Buy & Hold")
    ax_dd.plot(xs, bah_dd, color=C["bah"], lw=0.8, ls="--", alpha=0.5)
    for sname, bt in all_backtests.items():
        col = strategy_colors.get(sname, C["muted"])
        eq  = np.array(bt.equity)
        peak = np.maximum.accumulate(eq)
        dd   = (eq - peak) / (np.abs(peak) + 1e-10) * 100
        ax_dd.fill_between(xs[:len(dd)], dd, 0, color=col, alpha=0.18)
        ax_dd.plot(xs[:len(dd)], dd, color=col, lw=1.2, label=sname)
    ax_dd.set_title("Drawdown (%)", fontsize=10, pad=6)
    ax_dd.set_ylabel("Drawdown (%)", fontsize=9)
    ax_dd.legend(fontsize=8, framealpha=0.6)
    ax_dd.grid(True, alpha=0.4)
    ax_dd.set_xlim(xs[0], xs[-1])
    set_date_ticks(ax_dd)

    # ── Panels 4 & 5: Daily P&L bars ─────────────────────────────────────────
    for cidx, (sname, bt) in enumerate(all_backtests.items()):
        ax_pnl = fig.add_subplot(gs[2, cidx])
        col    = strategy_colors.get(sname, C["muted"])
        eq     = np.array(bt.equity)
        daily  = np.diff(eq, prepend=eq[0])
        colors = [C["pos"] if v >= 0 else C["neg"] for v in daily]
        ax_pnl.bar(xs[:len(daily)], daily, color=colors, width=1, zorder=2)
        ax_pnl.axhline(0, color=C["muted"], lw=0.7)
        ax_pnl.set_title(f"Daily P&L — {sname}", fontsize=10, pad=6)
        ax_pnl.set_ylabel("P&L ($)", fontsize=9)
        ax_pnl.grid(True, alpha=0.3, axis="y")
        ax_pnl.set_xlim(xs[0], xs[-1])
        set_date_ticks(ax_pnl)

    # ── Panel 6: Per-trade P&L scatter + cumulative ───────────────────────────
    ax_tr = fig.add_subplot(gs[3, 0])
    for sname, bt in all_backtests.items():
        col = strategy_colors.get(sname, C["muted"])
        trades = bt._trades
        tpnl, tbars = [], []
        pos = 0.0; entry = 0.0
        for t in trades:
            if pos == 0.0:
                pos = t["qty_signed"]; entry = t["price"]
            else:
                tpnl.append((t["price"] - entry) * pos - t["commission"])
                tbars.append(t["bar_idx"])
                pos = 0.0
        if tpnl:
            c_arr = [C["pos"] if p >= 0 else C["neg"] for p in tpnl]
            ax_tr.scatter(tbars, tpnl, c=c_arr, s=35, alpha=0.75,
                          edgecolors=col, linewidths=0.4, label=sname, zorder=3)
            ax_tr.plot(tbars, np.cumsum(tpnl), color=col, lw=1.3, ls="--",
                       alpha=0.7, label=f"{sname} cumul.")
    ax_tr.axhline(0, color=C["muted"], lw=0.7)
    ax_tr.set_title("Per-Trade P&L + Cumulative", fontsize=10, pad=6)
    ax_tr.set_ylabel("P&L ($)", fontsize=9)
    ax_tr.legend(fontsize=7, framealpha=0.6)
    ax_tr.grid(True, alpha=0.3)
    ax_tr.set_xlim(xs[0], xs[-1])
    set_date_ticks(ax_tr)

    # ── Panel 7: Trade P&L histogram ─────────────────────────────────────────
    ax_hist = fig.add_subplot(gs[3, 1])
    for sname, bt in all_backtests.items():
        col = strategy_colors.get(sname, C["muted"])
        trades = bt._trades
        tpnl = []
        pos = 0.0; entry = 0.0
        for t in trades:
            if pos == 0.0:
                pos = t["qty_signed"]; entry = t["price"]
            else:
                tpnl.append((t["price"] - entry) * pos - t["commission"])
                pos = 0.0
        if tpnl:
            ax_hist.hist(tpnl, bins=25, color=col, alpha=0.55,
                         label=sname, edgecolor=C["bg"])
    ax_hist.axvline(0, color=C["sell"], lw=1.2, ls="--")
    ax_hist.set_title("Trade P&L Distribution", fontsize=10, pad=6)
    ax_hist.set_xlabel("P&L per trade ($)", fontsize=9)
    ax_hist.set_ylabel("Count", fontsize=9)
    ax_hist.legend(fontsize=8, framealpha=0.6)
    ax_hist.grid(True, alpha=0.3, axis="y")

    # ── Panels 8 & 9: Signals ────────────────────────────────────────────────
    signal_titles = {
        "Momentum":      "Momentum Signal (fast − slow EMA)",
        "MeanReversion": "Mean-Reversion Z-Score",
    }
    for cidx, (sname, bt) in enumerate(all_backtests.items()):
        ax_sig = fig.add_subplot(gs[4, cidx])
        col    = strategy_colors.get(sname, C["muted"])
        sig    = np.array(bt.strategy.signal_history)
        sxs    = np.arange(len(sig))
        ax_sig.fill_between(sxs, sig, 0, where=(sig >= 0), color=C["buy"],  alpha=0.25)
        ax_sig.fill_between(sxs, sig, 0, where=(sig <  0), color=C["sell"], alpha=0.25)
        ax_sig.plot(sxs, sig, color=col, lw=0.9, alpha=0.85)
        ax_sig.axhline(0, color=C["muted"], lw=0.7)
        if sname == "MeanReversion":
            s = bt.strategy
            for lv, lc in [(s.entry_z, C["sell"]), (-s.entry_z, C["buy"]),
                           (s.exit_z, C["muted"]), (-s.exit_z, C["muted"])]:
                ax_sig.axhline(lv, color=lc, lw=0.8, ls="--", alpha=0.6)
        ax_sig.set_title(signal_titles.get(sname, sname), fontsize=10, pad=6)
        ax_sig.set_ylabel("Signal", fontsize=9)
        ax_sig.grid(True, alpha=0.3)
        ax_sig.set_xlim(0, max(len(sig), 1))

    # ── Panel 10: Rolling Sharpe ──────────────────────────────────────────────
    ax_sh = fig.add_subplot(gs[5, :])
    window = 60

    def rolling_sharpe(rets, w):
        rs = np.full(len(rets), np.nan)
        for i in range(w, len(rets)):
            ch = rets[i-w:i]
            std = np.std(ch)
            rs[i] = np.mean(ch) / std * np.sqrt(252) if std > 1e-12 else 0
        return rs

    bah_rets = np.diff(bah) / (bah[:-1] + 1e-10)
    bah_rs   = rolling_sharpe(bah_rets, window)
    ax_sh.plot(xs[1:], bah_rs, color=C["bah"], lw=1, ls="--", label="Buy & Hold", alpha=0.6)

    for sname, bt in all_backtests.items():
        col  = strategy_colors.get(sname, C["muted"])
        eq   = np.array(bt.equity)
        rets = np.diff(eq) / (eq[:-1] + 1e-10)
        rs   = rolling_sharpe(rets, window)
        ax_sh.plot(xs[1:len(rs)+1], rs, color=col, lw=1.3, label=sname)

    ax_sh.axhline(0, color=C["muted"], lw=0.8, ls=":")
    ax_sh.axhline(1,  color=C["pos"], lw=0.6, ls="--", alpha=0.4)
    ax_sh.axhline(-1, color=C["neg"], lw=0.6, ls="--", alpha=0.4)
    ax_sh.set_title(f"Rolling {window}-Day Sharpe Ratio", fontsize=10, pad=6)
    ax_sh.set_ylabel("Sharpe", fontsize=9)
    ax_sh.legend(fontsize=8, framealpha=0.6, ncol=3)
    ax_sh.grid(True, alpha=0.3)
    ax_sh.set_xlim(xs[0], xs[-1])
    set_date_ticks(ax_sh)

    out = f"{ticker}_trading_dashboard.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=C["bg"])
    print(f"\n  Dashboard saved → {out}")
    plt.close()


def run_live(ticker: str = "AAPL"):
    """
    Full pipeline using real Yahoo Finance data for a given ticker.
    """
    _header(f"AUTOMATED TRADING SYSTEM  —  {ticker}")
    print("  Based on Max Dama on Automated Trading (2011)")
    print("  + Harris, Trading and Exchanges (2003)")

    # ------------------------------------------------------------------
    # 1. Fetch real data
    # ------------------------------------------------------------------
    _section(1, f"Fetching Real Market Data: {ticker}")
    bars_all, dates = load_yfinance_bars(ticker, period="2y", interval="1d")

    prices = [b.close for b in bars_all]
    log_rets = np.diff(np.log(prices))
    print(f"    Price range     : ${min(prices):.2f}  —  ${max(prices):.2f}")
    print(f"    Realised vol    : {np.std(log_rets)*np.sqrt(252)*100:.1f}% ann.")
    print(f"    Total return    : {(prices[-1]/prices[0]-1)*100:+.1f}%")

    # ------------------------------------------------------------------
    # 2. Signal showcase on last 10 bars (bid/ask simulated from OHLC)
    # ------------------------------------------------------------------
    _section(2, "Microprice & Bid-Ask Imbalance Signals (last 10 bars)")
    mp_sig  = MicropriceSignal()
    imb_sig = BidAskImbalanceSignal(ema_time_scale=5.0)

    # Approximate bid/ask from OHLC: typical spread = 0.01–0.05% for large caps
    avg_spread_frac = 0.0003
    hdr = (f"    {'Bar':>4}  {'Bid':>9}  {'Ask':>9}  {'Mid':>9}  "
           f"{'Microprice':>11}  {'Imbalance':>11}")
    print(hdr)
    print(f"    {'-'*4}  {'-'*9}  {'-'*9}  {'-'*9}  {'-'*11}  {'-'*11}")

    for bar in bars_all[-10:]:
        half_sp  = bar.close * avg_spread_frac / 2
        bid_size = bar.volume * 0.4
        ask_size = bar.volume * 0.6
        q = Quote(
            timestamp = bar.timestamp,
            symbol    = ticker,
            bid       = bar.close - half_sp,
            ask       = bar.close + half_sp,
            bid_size  = bid_size,
            ask_size  = ask_size,
        )
        mp  = mp_sig.compute(q)
        imb = imb_sig.update(q)
        print(f"    {int(bar.timestamp):>4}  {q.bid:>9.3f}  {q.ask:>9.3f}  "
              f"{q.mid:>9.3f}  {mp:>11.5f}  {imb:>11.5f}")

    # ------------------------------------------------------------------
    # 3. Backtest strategies
    # ------------------------------------------------------------------
    _section(3, "Backtesting Individual Strategies")

    strategy_cfgs = [
        MomentumStrategy(
            ticker, capital=100_000, fast_scale=5, slow_scale=22,
            threshold=0.0003, max_pos_size=600
        ),
        MeanReversionStrategy(
            ticker, capital=100_000, lookback=18, entry_z=1.6,
            exit_z=0.35, pos_size=300
        ),
    ]

    all_results:   Dict[str, Dict]       = {}
    all_backtests: Dict[str, Backtester] = {}

    for strat in strategy_cfgs:
        bt = Backtester(strat, commission_per_share=0.003,
                        slippage_bps=5, initial_capital=100_000)
        metrics = bt.run_bars(bars_all)
        all_results[strat.name]   = metrics
        all_backtests[strat.name] = bt

        print(f"\n    ── {strat.name} ──")
        print(f"       Total Return    : {metrics['total_return_pct']:+.2f}%")
        print(f"       Sharpe Ratio    : {metrics['sharpe_ratio']:.3f}")
        print(f"       Max Drawdown    : {metrics['max_drawdown_pct']:.2f}%")
        print(f"       Win Rate        : {metrics['win_rate_pct']:.1f}%")
        print(f"       Fills           : {metrics['n_fills']}")
        print(f"       Final Equity    : ${metrics['final_equity']:>10,.0f}")
        print(f"       Ann. Volatility : {metrics['ann_volatility_pct']:.2f}%")

    # ------------------------------------------------------------------
    # 4. Kelly sizing
    # ------------------------------------------------------------------
    _section(4, "Kelly Criterion Position Sizing")
    kelly   = KellyCriterion()
    mom_bt  = all_backtests["Momentum"]
    eq      = np.array(mom_bt.equity)

    if len(eq) > 50:
        rets   = np.diff(eq) / (eq[:-1] + 1e-10)
        mu_r   = float(np.mean(rets))
        var_r  = float(np.var(rets))
        f_gauss= kelly.gaussian(mu_r, var_r)
        f_emp  = kelly.empirical(OutlierTrimmer(4).trim(rets))
        f_half = kelly.half_kelly(f_gauss)

        print(f"    Daily μ           : {mu_r*100:.4f}%")
        print(f"    Daily σ           : {np.sqrt(var_r)*100:.4f}%")
        print(f"    Gaussian Kelly f* : {f_gauss:+.3f}×")
        print(f"    Empirical Kelly f*: {f_emp:+.3f}×")
        print(f"    Half-Kelly (used) : {f_half:+.3f}×")

    # ------------------------------------------------------------------
    # 5. Portfolio allocation
    # ------------------------------------------------------------------
    _section(5, "Portfolio Allocation — Markowitz ≈ Kelly (§6.5)")
    pm = PortfolioManager(total_capital=200_000)
    for strat, bt in zip(strategy_cfgs,
                         [all_backtests[s.name] for s in strategy_cfgs]):
        pm.strategies.append(strat)
        pm.backtests.append(bt)

    pm._allocator = PortfolioAllocator(len(pm.strategies))
    weights = pm.rebalance()

    eqs   = [np.array(bt.equity) for bt in pm.backtests]
    min_l = min(len(e) for e in eqs)
    rmat  = np.array([np.diff(e[:min_l]) / (e[:min_l-1]+1e-10) for e in eqs])
    corr  = float(np.corrcoef(rmat)[0, 1])

    print(f"    Strategy correlation: {strategy_cfgs[0].name} ↔ "
          f"{strategy_cfgs[1].name} = {corr:.3f}")
    print(f"    MVO weights : "
          f"{dict(zip([s.name for s in strategy_cfgs], weights.round(3)))}")

    # ------------------------------------------------------------------
    # 6. Execution shortfall using real ADV
    # ------------------------------------------------------------------
    _section(6, "Execution Shortfall & Capacity Analysis (§7)")
    avg_volume = float(np.mean([b.volume for b in bars_all[-60:]]))
    order_size = avg_volume * 0.005   # 0.5% of ADV

    es = ExecutionShortfallModel(
        alpha_rate    = 0.0002,
        alpha_horizon = 60.0,
        impact_coeff  = 0.04,
        order_size    = order_size,
        adv           = avg_volume
    )

    opt_dur = es.optimal_duration(lo=1, hi=60)
    cap     = es.capacity()

    print(f"    60-day avg daily volume : {avg_volume:>14,.0f} shares")
    print(f"    Order size (0.5% ADV)   : {order_size:>14,.0f} shares")
    print(f"    Optimal exec duration   : {opt_dur:.1f} min")
    print(f"    Total shortfall         : {es.total_shortfall(opt_dur):.5f}")
    print(f"    Strategy capacity       : {cap:>14,.0f} shares")

    # ------------------------------------------------------------------
    # 7. Rolling IC
    # ------------------------------------------------------------------
    _section(7, "Information Coefficient (Signal Quality, §4.8)")
    ic_tracker = InformationCoefficient(window=100)
    signals    = strategy_cfgs[1].signal_history
    pnls       = strategy_cfgs[1].pnl_history
    rolling_ic = []

    if len(signals) > 10 and len(pnls) > 1:
        rets_from_pnl = np.diff(pnls)
        n_pts = min(len(signals) - 1, len(rets_from_pnl))
        for i in range(n_pts):
            ic_tracker.update(signals[i], rets_from_pnl[i])
            if i % max(n_pts // 10, 1) == 0 and i > 0:
                rolling_ic.append((i, ic_tracker.ic))

        print(f"    MeanReversion rolling IC:")
        for t, ic_val in rolling_ic:
            bar_str = "█" * max(0, int(abs(ic_val) * 30))
            sign    = "+" if ic_val >= 0 else ""
            print(f"      t={t:>4}  IC={sign}{ic_val:>7.4f}  {bar_str}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    _header(f"SUMMARY  —  {ticker}")
    print(f"  {'Strategy':<20} {'Return':>9}  {'Sharpe':>7}  {'MaxDD':>8}  {'Fills':>6}")
    print(f"  {'-'*20} {'-'*9}  {'-'*7}  {'-'*8}  {'-'*6}")
    for name, m in all_results.items():
        print(f"  {name:<20} "
              f"{m['total_return_pct']:>+8.2f}%  "
              f"{m['sharpe_ratio']:>7.3f}  "
              f"{m['max_drawdown_pct']:>7.2f}%  "
              f"{m['n_fills']:>6}")

    print(f"\n  MVO portfolio weights : "
          f"{dict(zip([s.name for s in strategy_cfgs], weights.round(3)))}")
    print(f"  Optimal exec duration : {opt_dur:.1f} min")
    print(f"  Strategy capacity     : {cap:,.0f} shares\n")

    # ------------------------------------------------------------------
    # 8. Charts
    # ------------------------------------------------------------------
    _section(8, "Generating Charts")
    plot_results(ticker, bars_all, dates, all_backtests)


if __name__ == "__main__":
    run_live(ticker="AAPL")