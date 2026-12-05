"""Minute-bar backtest using Alpaca SPY and option trade bars."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Callable

import numpy as np
import pandas as pd

from options.american import (
    american_call_greeks,
    american_call_implied_vol,
    american_call_price,
)
from options.black_scholes import bs_greeks, bs_price, implied_vol
from trading.config import TradingConfig
from trading.mm import book_quote
from trading.performance import summarize
from trading.risk import contracts_to_trade, inventory_fraction
from trading.signal import calibration_factor, make_signal, make_volatility_market
from trading.quotes import Quote
from trading.sim_book import SimBook

MULTIPLIER = 100
NY_TZ = "America/New_York"
_EUROPEAN_GREEK_KEYS = (
    "price",
    "delta",
    "gamma",
    "vega",
    "vega_pt",
    "theta_year",
    "theta_day",
    "rho",
)


def _utilization_summary(observations: pd.DataFrame) -> dict[str, float]:
    summary = {}
    for metric in ("gross_exposure", "long_position_value"):
        values = observations[metric].astype(float)
        percentages = observations[f"{metric}_pct"].astype(float)
        summary[f"max_{metric}"] = float(values.max())
        summary[f"avg_{metric}"] = float(values.mean())
        summary[f"max_{metric}_pct"] = float(percentages.max())
        summary[f"avg_{metric}_pct"] = float(percentages.mean())
    return summary


@lru_cache(maxsize=65_536)
def _cached_european_call_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    volatility: float,
) -> float:
    return float(
        bs_price(spot, strike, maturity, rate, dividend, volatility, "C")
    )


@lru_cache(maxsize=65_536)
def _cached_european_call_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    volatility: float,
) -> tuple[float, ...]:
    greeks = bs_greeks(
        spot, strike, maturity, rate, dividend, volatility, "C"
    )
    return tuple(float(greeks[key]) for key in _EUROPEAN_GREEK_KEYS)


@lru_cache(maxsize=65_536)
def _cached_european_call_implied_vol(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
) -> float:
    return float(
        implied_vol(price, spot, strike, maturity, rate, dividend, "C", iters=40)
    )


@dataclass
class MinutePosition:
    position_id: int
    side: int
    qty: int
    initial_qty: int
    symbol: str
    strike: float
    expiry: pd.Timestamp
    expiry_session: int | None
    entry_time: pd.Timestamp
    entry_session: int
    entry_price: float
    p_entry: float
    last_mid: float
    last_iv: float
    last_greeks: dict[str, float]
    last_mark_time: pd.Timestamp
    option_pnl: float = 0.0
    costs: float = 0.0
    exit_pending: bool = False


@dataclass
class PendingOrder:
    symbol: str
    side: int
    qty: int
    created_at: pd.Timestamp
    purpose: str
    position_id: int | None = None
    limit_price: float | None = None
    fill_probability: float = 1.0


class MinuteBarEngine:
    def __init__(
        self,
        cfg: TradingConfig,
        forecasts: pd.DataFrame,
        daily_market: pd.DataFrame,
        stock_bars: pd.DataFrame,
        option_bars: pd.DataFrame,
        call_schedule: pd.DataFrame,
        *,
        option_half_spread_bps: float = 25.0,
        max_option_stale_minutes: int = 5,
    ):
        if option_half_spread_bps < 0:
            raise ValueError("option_half_spread_bps must be non-negative")
        if max_option_stale_minutes < 0:
            raise ValueError("max_option_stale_minutes must be non-negative")
        if cfg.expiry_exit_sessions < 0:
            raise ValueError("expiry_exit_sessions must be non-negative")
        if cfg.exercise_style not in ("american", "european"):
            raise ValueError("exercise_style must be 'american' or 'european'")
        self.cfg = cfg
        self.forecasts = forecasts.copy().sort_index()
        self.daily_market = daily_market.copy().sort_index()
        forecast_index = pd.DatetimeIndex(self.forecasts.index)
        market_index = pd.DatetimeIndex(self.daily_market.index)
        self.forecasts.index = forecast_index.tz_localize(None).normalize()
        self.daily_market.index = market_index.tz_localize(None).normalize()
        self.forecast_dates = pd.DatetimeIndex(self.forecasts.index)
        self.market_dates = pd.DatetimeIndex(self.daily_market.index)
        self.option_half_spread_bps = option_half_spread_bps
        self.max_option_stale_minutes = max_option_stale_minutes
        self.stock = self._prepare_stock(stock_bars)
        self.option_frames = self._prepare_options(option_bars)
        self.schedule = self._prepare_schedule(call_schedule)
        if self.stock.empty:
            raise ValueError("No regular-session SPY minute bars were provided.")
        if self.forecasts.empty:
            raise ValueError("No daily forecasts were provided.")
        if not self.schedule:
            raise ValueError("No daily option-contract selections were provided.")
        if cfg.strategy not in (
            "prob",
            "point",
            "market_maker",
            "mm_passive",
            "always_long",
            "always_short",
        ):
            raise ValueError(f"Unsupported intraday strategy {cfg.strategy!r}")

    @staticmethod
    def _to_et(values: pd.Series) -> pd.Series:
        timestamps = pd.to_datetime(values, utc=True)
        return timestamps.dt.tz_convert(NY_TZ)

    def _prepare_stock(self, bars: pd.DataFrame) -> pd.DataFrame:
        frame = bars.copy()
        frame["timestamp_et"] = self._to_et(frame["timestamp"])
        frame = frame.set_index("timestamp_et").sort_index()
        frame = frame[
            (frame.index.weekday < 5)
            & (frame.index.time >= pd.Timestamp("09:30").time())
            & (frame.index.time < pd.Timestamp("16:00").time())
        ]
        return frame[~frame.index.duplicated(keep="last")]

    def _prepare_options(self, bars: pd.DataFrame) -> dict[str, pd.DataFrame]:
        if bars.empty:
            return {}
        frame = bars.copy()
        frame["timestamp_et"] = self._to_et(frame["timestamp"])
        frame = frame.set_index("timestamp_et").sort_index()
        frame = frame[
            (frame.index.weekday < 5)
            & (frame.index.time >= pd.Timestamp("09:30").time())
            & (frame.index.time < pd.Timestamp("16:00").time())
        ]
        return {
            str(symbol): group[~group.index.duplicated(keep="last")]
            for symbol, group in frame.groupby("symbol", sort=False)
        }

    @staticmethod
    def _prepare_schedule(schedule: pd.DataFrame) -> dict:
        if schedule.empty:
            return {}
        frame = schedule.copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.date
        frame["expiration_date"] = pd.to_datetime(frame["expiration_date"]).dt.normalize()
        return {
            row["date"]: {
                "symbol": str(row["symbol"]),
                "strike": float(row["strike"]),
                "expiry": pd.Timestamp(row["expiration_date"]),
                "dte": int(row["dte"]),
            }
            for _, row in frame.iterrows()
        }

    def _rates(self, session_date) -> tuple[float, float]:
        day = pd.Timestamp(session_date)
        position = self.market_dates.searchsorted(day, side="right") - 1
        if position < 0:
            return 0.0, 0.0
        row = self.daily_market.iloc[position]
        rate = float(row.get("rate", 0.0))
        dividend = float(row.get("div_yield", 0.0))
        return (
            rate if np.isfinite(rate) else 0.0,
            dividend if np.isfinite(dividend) else 0.0,
        )

    def _option_bar(self, symbol: str, timestamp: pd.Timestamp):
        frame = self.option_frames.get(symbol)
        if frame is None or frame.empty:
            return None, False
        location = frame.index.searchsorted(timestamp, side="right") - 1
        if location < 0:
            return None, False
        bar = frame.iloc[location]
        age_seconds = (timestamp - frame.index[location]).total_seconds()
        if age_seconds > self.max_option_stale_minutes * 60:
            return None, False
        return bar, frame.index[location] == timestamp

    def _quote(
        self,
        symbol: str,
        timestamp: pd.Timestamp,
        spot: float,
        rate: float,
        dividend: float,
        contract: dict,
    ) -> tuple[Quote | None, Any, bool]:
        bar, exact = self._option_bar(symbol, timestamp)
        if bar is None:
            return None, None, False
        mid = float(bar["close"])
        if not np.isfinite(mid) or mid <= 0:
            return None, bar, exact
        expiry = pd.Timestamp(contract["expiry"])
        time_to_expiry = self._time_to_expiry(expiry, timestamp)
        dte = max(0, int(math.ceil(time_to_expiry * 365.0)))
        strike = float(contract["strike"])
        iv = self._option_implied_vol(
            mid, spot, strike, time_to_expiry, rate, dividend
        )
        if not np.isfinite(iv) or iv <= 0:
            return None, bar, exact

        half_price = max(0.01, mid * self.option_half_spread_bps / 10_000.0)
        bid = max(0.0, mid - half_price)
        ask = mid + half_price
        vega = self._option_vega(
            spot, strike, time_to_expiry, rate, dividend, iv
        )
        iv_half_spread = half_price / vega if np.isfinite(vega) and vega > 1e-8 else 0.005
        iv_bid = max(1e-4, iv - iv_half_spread)
        iv_ask = iv + iv_half_spread

        quote = Quote(
            key=symbol,
            K=strike,
            expiry=expiry,
            bid=bid,
            ask=ask,
            mid=mid,
            iv=iv,
            spot=spot,
            r=rate,
            q=dividend,
            dte=dte,
            iv_spread_pts=(iv_ask - iv_bid) * 100.0,
            iv_bid=iv_bid,
            iv_ask=iv_ask,
        )
        return quote, bar, exact

    def _model_mark_quote(
        self,
        position: MinutePosition,
        timestamp: pd.Timestamp,
        spot: float,
        rate: float,
        dividend: float,
    ) -> Quote:
        """Mark a position at its last observed IV when no fresh option bar exists."""
        maturity = self._time_to_expiry(position.expiry, timestamp)
        iv = max(float(position.last_iv), 1e-4)
        mid = (
            max(float(spot) - position.strike, 0.0)
            if maturity <= 0
            else self._option_price(
                spot, position.strike, maturity, rate, dividend, iv
            )
        )
        return Quote(
            key=position.symbol,
            K=position.strike,
            expiry=position.expiry,
            bid=mid,
            ask=mid,
            mid=mid,
            iv=iv,
            spot=spot,
            r=rate,
            q=dividend,
            dte=max(0, int(math.ceil(maturity * 365.0))),
        )

    def _option_price(
        self,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        dividend: float,
        volatility: float,
    ) -> float:
        if self.cfg.exercise_style == "american":
            return american_call_price(
                spot, strike, maturity, rate, dividend, volatility
            )
        return _cached_european_call_price(
            float(spot),
            float(strike),
            float(maturity),
            float(rate),
            float(dividend),
            float(volatility),
        )

    def _option_greeks(
        self,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        dividend: float,
        volatility: float,
    ) -> dict[str, float]:
        greeks = (
            american_call_greeks(
                spot, strike, maturity, rate, dividend, volatility
            )
            if self.cfg.exercise_style == "american"
            else dict(
                zip(
                    _EUROPEAN_GREEK_KEYS,
                    _cached_european_call_greeks(
                        float(spot),
                        float(strike),
                        float(maturity),
                        float(rate),
                        float(dividend),
                        float(volatility),
                    ),
                )
            )
        )
        return {key: float(value) for key, value in greeks.items()}

    def _option_vega(
        self,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        dividend: float,
        volatility: float,
    ) -> float:
        if self.cfg.exercise_style == "european":
            greeks = _cached_european_call_greeks(
                float(spot),
                float(strike),
                float(maturity),
                float(rate),
                float(dividend),
                float(volatility),
            )
            return greeks[3]
        step = max(1e-4, volatility * 1e-3)
        upper = self._option_price(
            spot, strike, maturity, rate, dividend, volatility + step
        )
        lower_volatility = max(volatility - step, 1e-8)
        lower = self._option_price(
            spot, strike, maturity, rate, dividend, lower_volatility
        )
        return (upper - lower) / (volatility + step - lower_volatility)

    def _option_implied_vol(
        self,
        price: float,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        dividend: float,
    ) -> float:
        if self.cfg.exercise_style == "american":
            return american_call_implied_vol(
                price, spot, strike, maturity, rate, dividend
            )
        return _cached_european_call_implied_vol(
            float(price),
            float(spot),
            float(strike),
            float(maturity),
            float(rate),
            float(dividend),
        )

    @staticmethod
    def _time_to_expiry(expiry: pd.Timestamp, timestamp: pd.Timestamp) -> float:
        expiry_at_close = expiry.tz_localize(NY_TZ) + pd.Timedelta(hours=16)
        return max(
            (expiry_at_close - timestamp).total_seconds() / (365.0 * 86400.0),
            0.0,
        )

    def _greeks(self, quote: Quote, timestamp: pd.Timestamp) -> dict[str, float]:
        greeks = self._option_greeks(
            quote.spot,
            quote.K,
            self._time_to_expiry(quote.expiry, timestamp),
            quote.r,
            quote.q,
            quote.iv,
        )
        return {
            key: float(greeks[key])
            for key in ("delta", "gamma", "vega_pt", "theta_day")
        }

    def _forecast(self, session_date):
        position = int(
            self.forecast_dates.searchsorted(
                pd.Timestamp(session_date), side="left"
            )
        ) - 1
        if position < 0:
            return None, None
        return self.forecasts.iloc[position].copy(), position

    def _bar_at(self, symbol: str, timestamp: pd.Timestamp):
        frame = self.option_frames.get(symbol)
        if frame is None or timestamp not in frame.index:
            return None
        return frame.loc[timestamp]

    def _make_pending_order(
        self,
        pending: list[PendingOrder],
        *,
        symbol: str,
        side: int,
        qty: int,
        timestamp: pd.Timestamp,
        purpose: str,
        position_id: int | None = None,
        limit_price: float | None = None,
        fill_probability: float = 1.0,
    ) -> None:
        if qty <= 0 or side not in (-1, 1):
            return
        if purpose == "entry" and any(
            order.purpose == "entry"
            and order.symbol == symbol
            and order.side == side
            for order in pending
        ):
            return
        pending.append(
            PendingOrder(
                symbol=symbol,
                side=side,
                qty=qty,
                created_at=timestamp,
                purpose=purpose,
                position_id=position_id,
                limit_price=limit_price,
                fill_probability=fill_probability,
            )
        )

    def run(
        self,
        progress_callback: Callable[[int, int], None] | None = None,
    ):
        cfg = self.cfg
        total_bars = len(self.stock)
        progress_interval = max(1, total_bars // 100)
        if progress_callback is not None:
            progress_callback(0, total_bars)
        sessions = sorted({timestamp.date() for timestamp in self.stock.index})
        session_position = {day: position for position, day in enumerate(sessions)}

        def expiry_session_index(expiry) -> int | None:
            expiry_date = pd.Timestamp(expiry).date()
            eligible = [day for day in sessions if day <= expiry_date]
            if not eligible or expiry_date > sessions[-1]:
                return None
            return session_position[eligible[-1]]

        symbol_expiry_sessions = {
            contract["symbol"]: expiry_session_index(contract["expiry"])
            for contract in self.schedule.values()
        }

        cash = float(cfg.capital)
        shares = 0
        pending_hedge_target: int | None = None
        pending_orders: list[PendingOrder] = []
        positions: list[MinutePosition] = []
        next_position_id = 1
        last_entry_session = -10**9
        peak_equity = cash
        halted_until = -1
        halt_active = False
        kill_events: list = []
        previous_spot = None
        previous_equity = cash
        intraday_rows = []
        signals = []
        trades = []
        fills_log: list[dict] = []
        book = SimBook(cfg.mm_touch_fill_prob, cfg.mm_participation)
        mm_mode = cfg.strategy in ("market_maker", "mm_passive")
        factor_cache: dict[int, float] = {}
        last_minute_of_session = set(self.stock.groupby(self.stock.index.date).tail(1).index)
        last_stock_ts = self.stock.index[-1]
        # minute_costs / timestamp / session_* are rebound every iteration; settle() reads the current values.
        minute_costs = dict(cost_spread=0.0, cost_fees=0.0, cost_hedge=0.0)
        timestamp = session_date = session_idx = spot = None

        def settle(order, qty, fill_price, reference, source):
            """Book one fill (cash, costs, positions). Used for market orders, resting-quote fills and marketable-at-post fills.
            MM fills NET against opposite inventory in the same contract (FIFO) before opening anything new."""
            nonlocal cash, next_position_id
            if order.purpose == "exit":
                held = next((p for p in positions if p.position_id == order.position_id), None)
                if held is None:                      # already netted away by market-making fills: nothing to close
                    return
                qty = min(qty, abs(held.qty))
            fee = qty * cfg.fee_per_contract
            spread_cost = order.side * qty * MULTIPLIER * (fill_price - reference)
            cash -= order.side * qty * MULTIPLIER * fill_price + fee
            minute_costs["cost_spread"] += spread_cost
            minute_costs["cost_fees"] += fee
            created = getattr(order, "created_at", timestamp)
            fills_log.append(
                {
                    "timestamp": timestamp, "session": pd.Timestamp(session_date), "symbol": order.symbol,
                    "side": order.side, "qty": qty, "price": fill_price, "reference": reference,
                    "spread_cost": spread_cost, "fee": fee, "purpose": order.purpose, "source": source,
                    "limit": getattr(order, "limit", getattr(order, "limit_price", float("nan"))),
                    "age_minutes": (timestamp - created).total_seconds() / 60.0,
                }
            )
            remaining = qty
            unit_cost = (spread_cost + fee) / qty
            if order.purpose in ("mm", "exit") and order.purpose != "entry":
                if order.purpose == "exit":
                    targets = [p for p in positions if p.position_id == order.position_id]
                else:
                    targets = sorted(
                        (p for p in positions if p.symbol == order.symbol and p.qty * order.side < 0),
                        key=lambda p: p.entry_time,
                    )
                for position in targets:
                    if remaining <= 0:
                        break
                    take = min(remaining, abs(position.qty))
                    position.qty += order.side * take
                    position.costs += unit_cost * take
                    remaining -= take
                    if position.qty == 0:
                        trades.append(
                            {
                                "entry_date": position.entry_time, "exit_date": timestamp, "side": position.side,
                                "contracts": position.initial_qty, "symbol": position.symbol, "strike": position.strike,
                                "pnl_option": position.option_pnl, "costs": position.costs,
                                "pnl_est": position.option_pnl - position.costs,
                                "hold_days": session_idx - position.entry_session,
                                "exit_kind": "netted" if order.purpose == "mm" else "exit",
                            }
                        )
                        positions.remove(position)
            if remaining > 0 and order.purpose in ("entry", "mm"):
                contract = next((c for c in self.schedule.values() if c["symbol"] == order.symbol), None)
                if contract is None:
                    raise ValueError(f"Missing contract metadata for {order.symbol}")
                expiry_session = expiry_session_index(contract["expiry"])
                rate_now, dividend_now = self._rates(session_date)
                time_to_expiry = self._time_to_expiry(contract["expiry"], timestamp)
                fill_iv = self._option_implied_vol(
                    max(reference, fill_price),
                    spot,
                    contract["strike"],
                    time_to_expiry,
                    rate_now,
                    dividend_now,
                )
                if not np.isfinite(fill_iv):
                    fill_iv = 0.2
                greeks = self._option_greeks(
                    spot,
                    contract["strike"],
                    time_to_expiry,
                    rate_now,
                    dividend_now,
                    fill_iv,
                )
                positions.append(
                    MinutePosition(
                        position_id=next_position_id, side=order.side, qty=order.side * remaining, initial_qty=remaining,
                        symbol=order.symbol, strike=contract["strike"], expiry=contract["expiry"],
                        expiry_session=expiry_session, entry_time=timestamp, entry_session=session_idx,
                        entry_price=fill_price, p_entry=float("nan"), last_mid=reference, last_iv=fill_iv,
                        last_greeks={k: float(greeks[k]) for k in ("delta", "gamma", "vega_pt", "theta_day")} | {"_spot": spot},
                        last_mark_time=timestamp, costs=unit_cost * remaining,
                    )
                )
                next_position_id += 1

        def settle_expiring_position(position: MinutePosition, intrinsic: float):
            nonlocal cash, shares
            signed_qty = position.qty
            expiry_pnl = signed_qty * MULTIPLIER * (intrinsic - position.last_mid)
            position.option_pnl += expiry_pnl
            raw_components["expiry"] += expiry_pnl

            if intrinsic > 0:
                shares += signed_qty * MULTIPLIER
                cash -= signed_qty * MULTIPLIER * position.strike

            trades.append(
                {
                    "entry_date": position.entry_time,
                    "exit_date": timestamp,
                    "side": position.side,
                    "contracts": position.initial_qty,
                    "symbol": position.symbol,
                    "strike": position.strike,
                    "pnl_option": position.option_pnl,
                    "pnl_expiry": expiry_pnl,
                    "settlement_intrinsic": intrinsic,
                    "costs": position.costs,
                    "pnl_est": position.option_pnl - position.costs,
                    "hold_days": session_idx - position.entry_session,
                    "exit_kind": "expiry",
                }
            )
            positions.remove(position)

        for bar_number, (timestamp, stock_bar) in enumerate(
            self.stock.iterrows(), start=1
        ):
            session_date = timestamp.date()
            session_idx = session_position[session_date]
            spot = float(stock_bar["close"])
            rate, dividend = self._rates(session_date)
            expiring_symbols = {
                symbol
                for symbol, expiry_idx in symbol_expiry_sessions.items()
                if expiry_idx is not None
                and session_idx >= expiry_idx - cfg.expiry_exit_sessions
            }
            if expiring_symbols:
                book.cancel_where(lambda order: order.symbol in expiring_symbols)
                pending_orders = [
                    order
                    for order in pending_orders
                    if not (
                        order.symbol in expiring_symbols
                        and order.purpose == "entry"
                    )
                ]
            quote_cache: dict[str, Quote | None] = {}
            qmemo: dict = {}

            def get_quote(symbol, expiry, strike):
                """At most one implied-vol solve per contract per minute."""
                if symbol not in qmemo:
                    qmemo[symbol] = self._quote(symbol, timestamp, spot, rate, dividend, {"expiry": expiry, "strike": strike})
                return qmemo[symbol]
            raw_components = dict(
                delta=0.0, gamma=0.0, theta=0.0, vega=0.0, expiry=0.0
            )
            minute_costs = dict(cost_spread=0.0, cost_fees=0.0, cost_hedge=0.0)
            modeled_option_marks = 0

            def quote_for(position: MinutePosition):
                if position.symbol not in quote_cache:
                    q, _, _ = get_quote(position.symbol, position.expiry, position.strike)
                    quote_cache[position.symbol] = q
                return quote_cache[position.symbol]

            for position in list(positions):
                quote, _, exact = get_quote(position.symbol, position.expiry, position.strike)
                if quote is None or not exact:
                    quote = self._model_mark_quote(
                        position, timestamp, spot, rate, dividend
                    )
                    modeled_option_marks += 1
                quote_cache[position.symbol] = quote
                if np.isfinite(position.last_mid):
                    dt_days = max(
                        (timestamp - position.last_mark_time).total_seconds() / 86400.0,
                        0.0,
                    )
                    d_spot = spot - position.last_greeks.get("_spot", spot)
                    greeks = position.last_greeks
                    signed_shares = position.qty * MULTIPLIER
                    delta_pnl = greeks["delta"] * d_spot
                    gamma_pnl = 0.5 * greeks["gamma"] * d_spot**2
                    theta_pnl = greeks["theta_day"] * dt_days
                    vega_pnl = greeks["vega_pt"] * (quote.iv - position.last_iv) * 100.0
                    actual_option_pnl = position.qty * MULTIPLIER * (quote.mid - position.last_mid)
                    raw_components["delta"] += signed_shares * delta_pnl
                    raw_components["gamma"] += signed_shares * gamma_pnl
                    raw_components["theta"] += signed_shares * theta_pnl
                    raw_components["vega"] += signed_shares * vega_pnl
                    position.option_pnl += actual_option_pnl
                current_greeks = self._greeks(quote, timestamp)
                position.last_mid = quote.mid
                position.last_iv = quote.iv
                position.last_greeks = {**current_greeks, "_spot": spot}
                position.last_mark_time = timestamp

            if previous_spot is not None:
                raw_components["delta"] += shares * (spot - previous_spot)

            remaining_orders = []
            for order in pending_orders:
                age = (timestamp - order.created_at).total_seconds() / 60.0
                bar = self._bar_at(order.symbol, timestamp)
                if bar is None or float(bar.get("volume", 0.0)) <= 0:
                    if age <= self.max_option_stale_minutes:
                        remaining_orders.append(order)
                    else:
                        if order.position_id is not None:
                            for position in positions:
                                if position.position_id == order.position_id:
                                    position.exit_pending = False
                        signals.append(
                            {
                                "timestamp": timestamp,
                                "strategy": cfg.strategy,
                                "event": "order_expired_no_option_trade",
                                "symbol": order.symbol,
                                "side": order.side,
                            }
                        )
                    continue

                reference = float(bar["close"])
                half_spread = max(
                    0.01,
                    reference * self.option_half_spread_bps / 10_000.0,
                )
                if order.limit_price is None:
                    fill_price = reference + order.side * half_spread
                else:
                    crossed = (
                        float(bar["low"]) <= order.limit_price
                        if order.side > 0
                        else float(bar["high"]) >= order.limit_price
                    )
                    if not crossed:
                        if age <= self.max_option_stale_minutes:
                            remaining_orders.append(order)
                        continue
                    seed = int(timestamp.value % (2**32)) + (order.side > 0)
                    if np.random.default_rng(seed).random() > order.fill_probability:
                        if age <= self.max_option_stale_minutes:
                            remaining_orders.append(order)
                        continue
                    fill_price = order.limit_price

                settle(order, order.qty, fill_price, reference, "market" if order.limit_price is None else "pending_limit")

            pending_orders = remaining_orders

            # ---- resting quotes: fills from bars that printed THIS minute (only orders created before it are eligible)
            if len(book):
                for book_symbol in sorted(book.symbols()):
                    bar_now = self._bar_at(book_symbol, timestamp)
                    if bar_now is None:
                        continue
                    for bf in book.on_bar(book_symbol, timestamp, bar_now):
                        settle(bf, bf.qty, bf.price, bf.reference, bf.source)

            if pending_hedge_target is not None:
                trade_shares = pending_hedge_target - shares
                if trade_shares:
                    fill_price = spot * (
                        1.0
                        + math.copysign(cfg.hedge_cost_bps / 10_000.0, trade_shares)
                    )
                    hedge_cost = abs(trade_shares) * spot * cfg.hedge_cost_bps / 10_000.0
                    cash -= trade_shares * fill_price
                    minute_costs["cost_hedge"] += hedge_cost
                    shares += trade_shares
                pending_hedge_target = None

            contract = self.schedule.get(session_date)
            forecast_row, forecast_pos = self._forecast(session_date)
            candidate_quote = None
            candidate_bar = None
            candidate_exact = False
            if contract is not None:
                if contract["symbol"] in quote_cache:
                    candidate_quote = quote_cache[contract["symbol"]]
                    candidate_bar = self._bar_at(contract["symbol"], timestamp)
                    candidate_exact = candidate_bar is not None
                else:
                    candidate_quote, candidate_bar, candidate_exact = get_quote(
                        contract["symbol"], contract["expiry"], contract["strike"]
                    )
                    quote_cache[contract["symbol"]] = candidate_quote
            candidate_expiry_session = (
                expiry_session_index(contract["expiry"])
                if contract is not None
                else None
            )
            candidate_in_exit_window = (
                candidate_expiry_session is not None
                and session_idx
                >= candidate_expiry_session - cfg.expiry_exit_sessions
            )

            net_vega = sum(
                position.qty
                * MULTIPLIER
                * position.last_greeks["vega_pt"]
                for position in positions
            )
            net_delta = sum(
                position.qty
                * MULTIPLIER
                * position.last_greeks["delta"]
                for position in positions
            )

            if (
                forecast_row is not None
                and candidate_quote is not None
                and candidate_exact
                and candidate_bar is not None
                and float(candidate_bar.get("volume", 0.0)) > 0
                and timestamp != self.stock.index[-1]
                and session_idx > halted_until
                and not mm_mode
                and not candidate_in_exit_window
            ):
                row = forecast_row.copy()
                row["iv"] = candidate_quote.iv
                factor = calibration_factor(
                    self.forecasts,
                    forecast_pos,
                    cfg.horizon,
                    cfg,
                )
                half_spread_vol = (
                    candidate_quote.iv_spread_pts / 200.0
                    if np.isfinite(candidate_quote.iv_spread_pts)
                    else cfg.syn_half_spread_vol_pts / 100.0
                )
                entry_window_open = (
                    cfg.strategy in ("market_maker", "mm_passive")
                    or session_idx - last_entry_session
                    >= cfg.min_days_between_entries
                )
                if entry_window_open:
                    signal = make_signal(
                        timestamp,
                        row,
                        candidate_quote.iv,
                        half_spread_vol,
                        inventory_fraction(net_vega, cfg),
                        factor,
                        cfg,
                    )
                    signals.append(signal.__dict__)
                    if signal.side:
                        quantity = contracts_to_trade(
                            signal.side,
                            signal.size_scale,
                            self._greeks(candidate_quote, timestamp)["vega_pt"]
                            * MULTIPLIER,
                            net_vega,
                            cfg,
                        )
                        spread_ok = (
                            2 * half_spread_vol * 100
                            <= cfg.max_spread_vol_pts
                        )
                        self._make_pending_order(
                            pending_orders,
                            symbol=contract["symbol"],
                            side=signal.side,
                            qty=quantity if spread_ok else 0,
                            timestamp=timestamp,
                            purpose="entry",
                        )
                        if quantity > 0 and spread_ok:
                            last_entry_session = session_idx

            # ---- order-book market making: keep a two-sided quote RESTING on every contract we hold or may trade
            if (
                mm_mode
                and forecast_row is not None
                and timestamp != last_stock_ts
                and timestamp not in last_minute_of_session
                and session_idx > halted_until
            ):
                if session_idx not in factor_cache:
                    factor_cache[session_idx] = calibration_factor(self.forecasts, forecast_pos, cfg.horizon, cfg)
                mm_row = forecast_row.copy()
                mm_row["iv"] = candidate_quote.iv if candidate_quote is not None else float("nan")
                gamma_unit = 0.5 * (0.01 * spot) ** 2 * MULTIPLIER          # $ P&L of a 1% spot move per unit of per-share gamma
                gamma_cap = cfg.mm_max_gamma_frac * cfg.capital
                net_gamma_now = sum(p.qty * p.last_greeks["gamma"] for p in positions) * gamma_unit
                net_vega_now = sum(p.qty * MULTIPLIER * p.last_greeks["vega_pt"] for p in positions)
                gross_now = sum(abs(p.qty) * MULTIPLIER * p.last_greeks["vega_pt"] for p in positions)
                mq = book_quote(mm_row, inventory_fraction(net_vega_now, cfg), factor_cache[session_idx], cfg)
                active = {
                    p.symbol: (p.strike, p.expiry)
                    for p in positions
                    if p.symbol not in expiring_symbols
                }
                if contract is not None and not candidate_in_exit_window:
                    active.setdefault(contract["symbol"], (contract["strike"], contract["expiry"]))
                for symbol in sorted(active):
                    strike_k, expiry_k = active[symbol]
                    t_exp = self._time_to_expiry(expiry_k, timestamp)
                    if t_exp <= 0:
                        continue
                    g_center = self._option_greeks(
                        spot,
                        strike_k,
                        t_exp,
                        rate,
                        dividend,
                        max(mq["center_vol"], 1e-3),
                    )
                    vega_one = float(g_center["vega_pt"]) * MULTIPLIER
                    gamma_one = float(g_center["gamma"]) * gamma_unit
                    if vega_one <= 0:
                        continue
                    ref_quote, ref_bar, ref_exact = get_quote(symbol, expiry_k, strike_k)
                    data_now = ref_exact and ref_quote is not None and float(ref_bar.get("volume", 0.0)) > 0
                    mkt_bid = ref_quote.bid if data_now else None
                    mkt_ask = ref_quote.ask if data_now else None
                    for side, quote_vol in ((1, mq["bid_vol"]), (-1, mq["ask_vol"])):
                        want = contracts_to_trade(side, cfg.mm_clip_frac / max(1, len(active)), vega_one, net_vega_now, cfg)
                        want = min(want, int(max(0.0, cfg.max_gross_vega - gross_now) // vega_one))
                        if gamma_one > 0:                       # position-aware gamma room on this side
                            want = min(want, int(max(0.0, gamma_cap - side * net_gamma_now) // gamma_one))
                        px = self._option_price(
                            spot, strike_k, t_exp, rate, dividend, quote_vol
                        )
                        px = max(math.floor(px * 100 + 1e-9) / 100 if side > 0 else math.ceil(px * 100 - 1e-9) / 100, 0.01)
                        resting = book.orders(symbol=symbol, side=side, purpose="mm")
                        for extra in resting[1:]:
                            book.cancel(extra.id)
                        kwargs = dict(
                            market_bid=mkt_bid, market_ask=mkt_ask, post_only=(cfg.strategy == "mm_passive"),
                            quote_vol=quote_vol, immediate_fill=cfg.mm_immediate_fill,
                        )
                        if resting:
                            _, _, new_fills = book.replace(
                                resting[0], new_limit=px, new_qty=want, ts=timestamp,
                                price_tol=cfg.mm_requote_price_tol, size_tol=cfg.mm_requote_size_tol, **kwargs,
                            )
                        elif want > 0:
                            _, new_fills = book.post(symbol=symbol, side=side, qty=want, limit=px, ts=timestamp, purpose="mm", **kwargs)
                        else:
                            new_fills = []
                        for nf in new_fills:                     # marketable when sent: filled at the DATA price right now
                            settle(nf, nf.qty, nf.price, nf.reference, nf.source)
                            net_vega_now += nf.side * nf.qty * vega_one
                            gross_now += nf.qty * vega_one
                            net_gamma_now += nf.side * nf.qty * gamma_one

            for position in list(positions):
                age_sessions = session_idx - position.entry_session
                near_expiry = (
                    position.expiry_session is not None
                    and session_idx
                    >= position.expiry_session - cfg.expiry_exit_sessions
                )
                if (
                    (age_sessions >= cfg.hold or near_expiry)
                    and not position.exit_pending
                    and timestamp != self.stock.index[-1]
                ):
                    self._make_pending_order(
                        pending_orders,
                        symbol=position.symbol,
                        side=-1 if position.qty > 0 else 1,
                        qty=abs(position.qty),
                        timestamp=timestamp,
                        purpose="exit",
                        position_id=position.position_id,
                    )
                    position.exit_pending = True

            if timestamp in last_minute_of_session:
                expired_positions = [
                    position
                    for position in positions
                    if position.expiry_session is not None
                    and session_idx >= position.expiry_session
                ]
                for position in expired_positions:
                    intrinsic = max(spot - position.strike, 0.0)
                    settle_expiring_position(position, intrinsic)
                    pending_orders = [
                        order
                        for order in pending_orders
                        if order.position_id != position.position_id
                    ]
                    book.cancel_where(
                        lambda order: order.symbol == position.symbol
                    )
                if expired_positions:
                    net_delta = sum(
                        position.qty
                        * MULTIPLIER
                        * position.last_greeks["delta"]
                        for position in positions
                    )
                    net_vega = sum(
                        position.qty
                        * MULTIPLIER
                        * position.last_greeks["vega_pt"]
                        for position in positions
                    )

            if (
                mm_mode
                or abs(-int(round(net_delta)) - shares) >= cfg.hedge_min_shares
                or (not positions and shares != 0)
            ):
                pending_hedge_target = -int(round(net_delta))

            option_value = 0.0
            gross_option_value = 0.0
            long_option_value = 0.0
            for position in positions:
                quote = quote_for(position)
                mark = quote.mid if quote is not None else position.last_mid
                option_value += position.qty * MULTIPLIER * mark
                position_value = abs(position.qty) * MULTIPLIER * mark
                gross_option_value += position_value
                if position.qty > 0:
                    long_option_value += position_value
            gross_exposure = abs(shares) * spot + gross_option_value
            long_position_value = max(shares, 0) * spot + long_option_value
            gross_exposure_pct = (
                100.0 * gross_exposure / cfg.capital
                if cfg.capital > 0
                else float("nan")
            )
            long_position_value_pct = (
                100.0 * long_position_value / cfg.capital
                if cfg.capital > 0
                else float("nan")
            )
            equity = cash + shares * spot + option_value
            if halt_active and session_idx > halted_until:      # halt over: restart from here, do not re-trigger on the old peak
                halt_active = False
                peak_equity = equity
            peak_equity = max(peak_equity, equity)
            drawdown = (peak_equity - equity) / cfg.capital
            if drawdown > cfg.dd_kill and session_idx > halted_until:
                halted_until = session_idx + cfg.halt_days
                halt_active = True
                kill_events.append(timestamp)
            if session_idx <= halted_until:
                for position in positions:
                    if not position.exit_pending:
                        self._make_pending_order(
                            pending_orders,
                            symbol=position.symbol,
                            side=-1 if position.qty > 0 else 1,
                            qty=abs(position.qty),
                            timestamp=timestamp,
                            purpose="exit",
                            position_id=position.position_id,
                        )
                        position.exit_pending = True

            if timestamp in last_minute_of_session:
                book.cancel_all(tif="DAY")

            total_cost = sum(minute_costs.values())
            intraday_rows.append(
                {
                    "timestamp": timestamp,
                    "session": pd.Timestamp(session_date),
                    "spot": spot,
                    "equity": equity,
                    "gross_exposure": gross_exposure,
                    "gross_exposure_pct": gross_exposure_pct,
                    "long_position_value": long_position_value,
                    "long_position_value_pct": long_position_value_pct,
                    "pnl_delta": raw_components["delta"],
                    "pnl_gamma": raw_components["gamma"],
                    "pnl_theta": raw_components["theta"],
                    "pnl_vega": raw_components["vega"],
                    "pnl_expiry": raw_components["expiry"],
                    "cost_spread": minute_costs["cost_spread"],
                    "cost_fees": minute_costs["cost_fees"],
                    "cost_hedge": minute_costs["cost_hedge"],
                    "modeled_option_marks": modeled_option_marks,
                    "n_positions": len(positions),
                    "shares": shares,
                    "net_delta_opt": net_delta,
                    "net_vega": net_vega,
                    "day_pnl_minute": equity - previous_equity,
                    "cost_total_minute": total_cost,
                }
            )
            previous_equity = equity
            previous_spot = spot
            if (
                progress_callback is not None
                and bar_number < total_bars
                and bar_number % progress_interval == 0
            ):
                progress_callback(bar_number, total_bars)

        if intraday_rows:
            final_timestamp = self.stock.index[-1]
            final_stock = self.stock.iloc[-1]
            final_spot = float(final_stock["close"])
            final_rate, final_dividend = self._rates(final_timestamp.date())
            final_costs = dict(cost_spread=0.0, cost_fees=0.0, cost_hedge=0.0)
            for position in list(positions):
                quote, _, _ = self._quote(
                    position.symbol,
                    final_timestamp,
                    final_spot,
                    final_rate,
                    final_dividend,
                    {"expiry": position.expiry, "strike": position.strike},
                )
                mark = quote.mid if quote is not None else position.last_mid
                half_spread = max(
                    0.01,
                    mark * self.option_half_spread_bps / 10_000.0,
                )
                side = -1 if position.qty > 0 else 1
                qty = abs(position.qty)
                fill_price = mark + side * half_spread
                fee = qty * cfg.fee_per_contract
                spread_cost = side * qty * MULTIPLIER * (fill_price - mark)
                cash -= side * qty * MULTIPLIER * fill_price + fee
                final_costs["cost_spread"] += spread_cost
                final_costs["cost_fees"] += fee
                position.costs += spread_cost + fee
                trades.append(
                    {
                        "entry_date": position.entry_time,
                        "exit_date": final_timestamp,
                        "side": position.side,
                        "contracts": position.initial_qty,
                        "symbol": position.symbol,
                        "strike": position.strike,
                        "pnl_option": position.option_pnl,
                        "costs": position.costs,
                        "pnl_est": position.option_pnl - position.costs,
                        "hold_days": session_position[final_timestamp.date()]
                        - position.entry_session,
                        "exit_kind": "end_of_sample",
                    }
                )
                positions.remove(position)
            if shares:
                hedge_cost = abs(shares) * final_spot * cfg.hedge_cost_bps / 10_000.0
                cash += shares * final_spot - hedge_cost
                final_costs["cost_hedge"] += hedge_cost
                shares = 0
            intraday_rows[-1]["equity"] = cash
            intraday_rows[-1]["shares"] = 0
            intraday_rows[-1]["n_positions"] = 0
            intraday_rows[-1]["net_delta_opt"] = 0.0
            intraday_rows[-1]["net_vega"] = 0.0
            intraday_rows[-1]["gross_exposure"] = 0.0
            intraday_rows[-1]["gross_exposure_pct"] = 0.0
            intraday_rows[-1]["long_position_value"] = 0.0
            intraday_rows[-1]["long_position_value_pct"] = 0.0
            for key, value in final_costs.items():
                intraday_rows[-1][key] += value

        minute_frame = pd.DataFrame(intraday_rows)
        daily = self._daily_results(minute_frame)
        trade_frame = pd.DataFrame(trades)
        signal_frame = pd.DataFrame(signals)
        result_summary = summarize(daily, trade_frame, cfg.capital)
        result_summary.update(_utilization_summary(minute_frame))
        fills_frame = pd.DataFrame(fills_log)
        result_summary.update(self._activity_summary(fills_frame, book, len(sessions)))
        result_summary["exercise_style"] = cfg.exercise_style
        result_summary["modeled_option_marks"] = int(
            daily["modeled_option_marks"].sum()
        )
        result_summary["n_drawdown_halts"] = len(kill_events)
        result = {
            "daily": daily,
            "trades": trade_frame,
            "signals": signal_frame,
            "summary": result_summary,
            "minute": minute_frame,
            "fills": fills_frame,
        }
        if progress_callback is not None:
            progress_callback(total_bars, total_bars)
        return result

    @staticmethod
    def _activity_summary(fills: pd.DataFrame, book: SimBook, n_sessions: int) -> dict:
        """How active was the strategy? (Added because a strategy that fills twice in six months is not a market.)"""
        out = {"n_fills": int(len(fills)), "n_sessions": n_sessions, **{f"book_{k}": int(v) for k, v in book.stats.items()}}
        if len(fills):
            out["contracts_traded"] = int(fills["qty"].sum())
            out["n_buy_fills"] = int((fills["side"] > 0).sum())
            out["n_sell_fills"] = int((fills["side"] < 0).sum())
            out["sessions_with_a_fill"] = int(fills["session"].nunique())
            out["fills_per_session"] = float(len(fills) / max(n_sessions, 1))
            out["median_minutes_to_fill"] = float(fills["age_minutes"].median())
            for src, n in fills["source"].value_counts().items():
                out[f"fills_{src}"] = int(n)
        return out

    def _daily_results(self, minute_frame: pd.DataFrame) -> pd.DataFrame:
        if minute_frame.empty:
            return pd.DataFrame()
        rows = []
        previous_equity = float(self.cfg.capital)
        for session, group in minute_frame.groupby("session", sort=True):
            last = group.iloc[-1]
            day_pnl = float(last["equity"] - previous_equity)
            cost_spread = float(group["cost_spread"].sum())
            cost_fees = float(group["cost_fees"].sum())
            cost_hedge = float(group["cost_hedge"].sum())
            pnl_delta = float(group["pnl_delta"].sum())
            pnl_gamma = float(group["pnl_gamma"].sum())
            pnl_theta = float(group["pnl_theta"].sum())
            pnl_vega = float(group["pnl_vega"].sum())
            pnl_expiry = float(group["pnl_expiry"].sum())
            pnl_resid = (
                day_pnl
                + cost_spread
                + cost_fees
                + cost_hedge
                - pnl_delta
                - pnl_gamma
                - pnl_theta
                - pnl_vega
                - pnl_expiry
            )
            rows.append(
                {
                    "date": session,
                    "spot": float(last["spot"]),
                    "equity": float(last["equity"]),
                    **_utilization_summary(group),
                    "day_pnl": day_pnl,
                    "pnl_delta": pnl_delta,
                    "pnl_gamma": pnl_gamma,
                    "pnl_theta": pnl_theta,
                    "pnl_vega": pnl_vega,
                    "pnl_expiry": pnl_expiry,
                    "pnl_resid": pnl_resid,
                    "cost_spread": cost_spread,
                    "cost_fees": cost_fees,
                    "cost_hedge": cost_hedge,
                    "n_pos": int(last["n_positions"]),
                    "shares": int(last["shares"]),
                    "net_delta_opt": float(last["net_delta_opt"]),
                    "net_vega": float(last["net_vega"]),
                    "minute_bars": int(len(group)),
                    "modeled_option_marks": int(
                        group["modeled_option_marks"].sum()
                    ),
                }
            )
            previous_equity = float(last["equity"])
        return pd.DataFrame(rows).set_index("date")
