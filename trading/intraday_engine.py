"""Minute-bar backtest using Alpaca SPY and option trade bars."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from options.black_scholes import bs_greeks, bs_price, implied_vol
from trading.config import TradingConfig
from trading.mm import mm_quote
from trading.performance import summarize
from trading.risk import contracts_to_trade, inventory_fraction
from trading.signal import calibration_factor, make_signal, make_volatility_market
from trading.quotes import Quote

MULTIPLIER = 100
NY_TZ = "America/New_York"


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
        iv = float(
            implied_vol(
                mid,
                spot,
                strike,
                time_to_expiry,
                rate,
                dividend,
                "C",
                iters=40,
            )
        )
        if not np.isfinite(iv) or iv <= 0:
            return None, bar, exact

        half_price = max(0.01, mid * self.option_half_spread_bps / 10_000.0)
        bid = max(0.0, mid - half_price)
        ask = mid + half_price
        vega = float(
            bs_greeks(
                spot, strike, time_to_expiry, rate, dividend, iv, "C"
            )["vega"]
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

    @staticmethod
    def _time_to_expiry(expiry: pd.Timestamp, timestamp: pd.Timestamp) -> float:
        expiry_at_close = expiry.tz_localize(NY_TZ) + pd.Timedelta(hours=16)
        return max(
            (expiry_at_close - timestamp).total_seconds() / (365.0 * 86400.0),
            0.0,
        )

    def _greeks(self, quote: Quote, timestamp: pd.Timestamp) -> dict[str, float]:
        greeks = bs_greeks(
            quote.spot,
            quote.K,
            self._time_to_expiry(quote.expiry, timestamp),
            quote.r,
            quote.q,
            quote.iv,
            "C",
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

    def run(self):
        cfg = self.cfg
        sessions = sorted({timestamp.date() for timestamp in self.stock.index})
        session_position = {day: position for position, day in enumerate(sessions)}
        cash = float(cfg.capital)
        shares = 0
        pending_hedge_target: int | None = None
        pending_orders: list[PendingOrder] = []
        positions: list[MinutePosition] = []
        next_position_id = 1
        last_entry_session = -10**9
        peak_equity = cash
        halted_until = -1
        previous_spot = None
        previous_equity = cash
        intraday_rows = []
        signals = []
        trades = []

        for timestamp, stock_bar in self.stock.iterrows():
            session_date = timestamp.date()
            session_idx = session_position[session_date]
            spot = float(stock_bar["close"])
            rate, dividend = self._rates(session_date)
            quote_cache: dict[str, Quote | None] = {}
            raw_components = dict(delta=0.0, gamma=0.0, theta=0.0, vega=0.0)
            minute_costs = dict(cost_spread=0.0, cost_fees=0.0, cost_hedge=0.0)

            def quote_for(position: MinutePosition):
                if position.symbol not in quote_cache:
                    q, _, _ = self._quote(
                        position.symbol,
                        timestamp,
                        spot,
                        rate,
                        dividend,
                        {"expiry": position.expiry, "strike": position.strike},
                    )
                    quote_cache[position.symbol] = q
                return quote_cache[position.symbol]

            for position in list(positions):
                quote, _, exact = self._quote(
                    position.symbol,
                    timestamp,
                    spot,
                    rate,
                    dividend,
                    {"expiry": position.expiry, "strike": position.strike},
                )
                if quote is None:
                    quote_cache[position.symbol] = None
                    continue
                if not exact:
                    quote.mid = position.last_mid
                    quote.iv = position.last_iv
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

                fee = order.qty * cfg.fee_per_contract
                spread_cost = order.side * order.qty * MULTIPLIER * (fill_price - reference)
                cash -= order.side * order.qty * MULTIPLIER * fill_price + fee
                minute_costs["cost_spread"] += spread_cost
                minute_costs["cost_fees"] += fee

                if order.purpose == "entry":
                    contract = next(
                        (
                            item
                            for item in self.schedule.values()
                            if item["symbol"] == order.symbol
                        ),
                        None,
                    )
                    if contract is None:
                        raise ValueError(f"Missing contract metadata for {order.symbol}")
                    expiry_sessions = [
                        day
                        for day in sessions
                        if day <= contract["expiry"].date()
                    ]
                    expiry_session = (
                        session_position[expiry_sessions[-1]]
                        if expiry_sessions
                        and contract["expiry"].date() <= sessions[-1]
                        else None
                    )
                    rate_now, dividend_now = self._rates(session_date)
                    time_to_expiry = self._time_to_expiry(
                        contract["expiry"], timestamp
                    )
                    fill_iv = float(
                        implied_vol(
                            max(reference, fill_price),
                            spot,
                            contract["strike"],
                            time_to_expiry,
                            rate_now,
                            dividend_now,
                            "C",
                        )
                    )
                    if not np.isfinite(fill_iv):
                        fill_iv = 0.2
                    greeks = bs_greeks(
                        spot,
                        contract["strike"],
                        time_to_expiry,
                        rate_now,
                        dividend_now,
                        fill_iv,
                        "C",
                    )
                    positions.append(
                        MinutePosition(
                            position_id=next_position_id,
                            side=order.side,
                            qty=order.side * order.qty,
                            initial_qty=order.qty,
                            symbol=order.symbol,
                            strike=contract["strike"],
                            expiry=contract["expiry"],
                            expiry_session=expiry_session,
                            entry_time=timestamp,
                            entry_session=session_idx,
                            entry_price=fill_price,
                            p_entry=float("nan"),
                            last_mid=reference,
                            last_iv=fill_iv,
                            last_greeks={
                                key: float(greeks[key])
                                for key in ("delta", "gamma", "vega_pt", "theta_day")
                            }
                            | {"_spot": spot},
                            last_mark_time=timestamp,
                            costs=spread_cost + fee,
                        )
                    )
                    next_position_id += 1
                else:
                    position = next(
                        (
                            item
                            for item in positions
                            if item.position_id == order.position_id
                        ),
                        None,
                    )
                    if position is None:
                        continue
                    quantity = min(order.qty, abs(position.qty))
                    position.qty += order.side * quantity
                    position.costs += spread_cost + fee
                    if position.qty == 0:
                        trades.append(
                            {
                                "entry_date": position.entry_time,
                                "exit_date": timestamp,
                                "side": position.side,
                                "contracts": position.initial_qty,
                                "symbol": position.symbol,
                                "strike": position.strike,
                                "pnl_option": position.option_pnl,
                                "costs": position.costs,
                                "pnl_est": position.option_pnl - position.costs,
                                "hold_days": session_idx - position.entry_session,
                            }
                        )
                        positions.remove(position)

            pending_orders = remaining_orders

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
                    candidate_quote, candidate_bar, candidate_exact = self._quote(
                        contract["symbol"], timestamp, spot, rate, dividend, contract
                    )
                    quote_cache[contract["symbol"]] = candidate_quote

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
                    if cfg.strategy == "market_maker":
                        market = make_volatility_market(
                            timestamp,
                            row,
                            inventory_fraction(net_vega, cfg),
                            factor,
                            cfg,
                        )
                        valid_market = (
                            np.isfinite(candidate_quote.iv_spread_pts)
                            and 0 <= candidate_quote.iv_spread_pts
                            <= cfg.max_spread_vol_pts
                        )
                        if valid_market:
                            signals.append(
                                {
                                    "timestamp": timestamp,
                                    "strategy": cfg.strategy,
                                    "event": "quote",
                                    "symbol": contract["symbol"],
                                    "center_vol": market.center_vol,
                                    "bid_vol": market.bid_vol,
                                    "ask_vol": market.ask_vol,
                                    "market_iv_bid": candidate_quote.iv_bid,
                                    "market_iv_ask": candidate_quote.iv_ask,
                                }
                            )
                            gross = sum(
                                abs(position.qty)
                                * MULTIPLIER
                                * position.last_greeks["vega_pt"]
                                for position in positions
                            )
                            for side, crossed, limit_vol in (
                                (1, candidate_quote.iv_ask <= market.bid_vol, market.bid_vol),
                                (-1, candidate_quote.iv_bid >= market.ask_vol, market.ask_vol),
                            ):
                                if not crossed:
                                    continue
                                greek = self._greeks(candidate_quote, timestamp)
                                vega_one = greek["vega_pt"] * MULTIPLIER
                                quantity = contracts_to_trade(
                                    side, 1.0, vega_one, net_vega, cfg
                                )
                                if vega_one > 0:
                                    quantity = min(
                                        quantity,
                                        int(
                                            max(0.0, cfg.max_gross_vega - gross)
                                            // vega_one
                                        ),
                                    )
                                if quantity <= 0:
                                    continue
                                limit_price = float(
                                    bs_price(
                                        spot,
                                        candidate_quote.K,
                                        self._time_to_expiry(
                                            candidate_quote.expiry, timestamp
                                        ),
                                        rate,
                                        dividend,
                                        limit_vol,
                                        "C",
                                    )
                                )
                                self._make_pending_order(
                                    pending_orders,
                                    symbol=contract["symbol"],
                                    side=side,
                                    qty=quantity,
                                    timestamp=timestamp,
                                    purpose="entry",
                                    limit_price=limit_price,
                                )
                                gross += quantity * vega_one
                                last_entry_session = session_idx
                    elif cfg.strategy == "mm_passive":
                        quote = mm_quote(
                            row,
                            self.forecasts,
                            forecast_pos,
                            candidate_quote,
                            inventory_fraction(net_vega, cfg),
                            factor,
                            cfg,
                        )
                        if quote is not None:
                            if not 0 <= cfg.mm_fill_prob <= 1:
                                raise ValueError("mm_fill_prob must be between 0 and 1")
                            if not 0 < cfg.mm_clip_frac <= 1:
                                raise ValueError("mm_clip_frac must be in (0, 1]")
                            vega_one = (
                                self._greeks(candidate_quote, timestamp)["vega_pt"]
                                * MULTIPLIER
                            )
                            gross = sum(
                                abs(position.qty)
                                * MULTIPLIER
                                * position.last_greeks["vega_pt"]
                                for position in positions
                            )
                            placed = False
                            for side, limit_vol in (
                                (1, quote["bid_vol"]),
                                (-1, quote["ask_vol"]),
                            ):
                                available_gross = max(
                                    0.0, cfg.max_gross_vega - gross
                                )
                                quantity = contracts_to_trade(
                                    side,
                                    cfg.mm_clip_frac,
                                    vega_one,
                                    net_vega,
                                    cfg,
                                )
                                if vega_one > 0:
                                    quantity = min(
                                        quantity,
                                        int(available_gross // vega_one),
                                    )
                                if quantity <= 0:
                                    continue
                                limit_price = float(
                                    bs_price(
                                        spot,
                                        candidate_quote.K,
                                        self._time_to_expiry(
                                            candidate_quote.expiry, timestamp
                                        ),
                                        rate,
                                        dividend,
                                        limit_vol,
                                        "C",
                                    )
                                )
                                self._make_pending_order(
                                    pending_orders,
                                    symbol=contract["symbol"],
                                    side=side,
                                    qty=quantity,
                                    timestamp=timestamp,
                                    purpose="entry",
                                    limit_price=limit_price,
                                    fill_probability=cfg.mm_fill_prob,
                                )
                                gross += quantity * vega_one
                                placed = True
                            if placed:
                                last_entry_session = session_idx
                    else:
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

            for position in list(positions):
                age_sessions = session_idx - position.entry_session
                near_expiry = (
                    position.expiry_session is not None
                    and session_idx >= position.expiry_session - 1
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

            if (
                cfg.strategy == "market_maker"
                or abs(-int(round(net_delta)) - shares) >= cfg.hedge_min_shares
                or (not positions and shares != 0)
            ):
                pending_hedge_target = -int(round(net_delta))

            option_value = 0.0
            for position in positions:
                quote = quote_for(position)
                mark = quote.mid if quote is not None else position.last_mid
                option_value += position.qty * MULTIPLIER * mark
            equity = cash + shares * spot + option_value
            peak_equity = max(peak_equity, equity)
            drawdown = (peak_equity - equity) / cfg.capital
            if drawdown > cfg.dd_kill and session_idx > halted_until:
                halted_until = session_idx + cfg.halt_days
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

            total_cost = sum(minute_costs.values())
            intraday_rows.append(
                {
                    "timestamp": timestamp,
                    "session": pd.Timestamp(session_date),
                    "spot": spot,
                    "equity": equity,
                    "pnl_delta": raw_components["delta"],
                    "pnl_gamma": raw_components["gamma"],
                    "pnl_theta": raw_components["theta"],
                    "pnl_vega": raw_components["vega"],
                    "cost_spread": minute_costs["cost_spread"],
                    "cost_fees": minute_costs["cost_fees"],
                    "cost_hedge": minute_costs["cost_hedge"],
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
            for key, value in final_costs.items():
                intraday_rows[-1][key] += value

        minute_frame = pd.DataFrame(intraday_rows)
        daily = self._daily_results(minute_frame)
        trade_frame = pd.DataFrame(trades)
        signal_frame = pd.DataFrame(signals)
        result_summary = summarize(daily, trade_frame, cfg.capital)
        return {
            "daily": daily,
            "trades": trade_frame,
            "signals": signal_frame,
            "summary": result_summary,
            "minute": minute_frame,
        }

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
            pnl_resid = (
                day_pnl
                + cost_spread
                + cost_fees
                + cost_hedge
                - pnl_delta
                - pnl_gamma
                - pnl_theta
                - pnl_vega
            )
            rows.append(
                {
                    "date": session,
                    "spot": float(last["spot"]),
                    "equity": float(last["equity"]),
                    "day_pnl": day_pnl,
                    "pnl_delta": pnl_delta,
                    "pnl_gamma": pnl_gamma,
                    "pnl_theta": pnl_theta,
                    "pnl_vega": pnl_vega,
                    "pnl_resid": pnl_resid,
                    "cost_spread": cost_spread,
                    "cost_fees": cost_fees,
                    "cost_hedge": cost_hedge,
                    "n_pos": int(last["n_positions"]),
                    "shares": int(last["shares"]),
                    "net_delta_opt": float(last["net_delta_opt"]),
                    "net_vega": float(last["net_vega"]),
                    "minute_bars": int(len(group)),
                }
            )
            previous_equity = float(last["equity"])
        return pd.DataFrame(rows).set_index("date")
