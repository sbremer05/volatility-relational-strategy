"""
Daily loop (all information = close of day t). Instrument: one call per position, delta-hedged with SPY shares.
  long vol : buy call (at ask), short  delta*100*n shares      short vol: sell call (at bid), long delta*100*n shares
  market_maker: quote both sides around modeled vol; daily market-cross snapshots trigger fills at our limits
  1) mark open calls at today's quote, attribute the day's P&L (delta/gamma/theta/vega/residual)
  2) exits (after `hold` trading days, drawdown kill switch, or last day)
  3) signal from forecast distribution; size from vega budget given CURRENT inventory; enter
  4) re-hedge net delta with shares at the close
Equity marks options at MID; execution slippage, fees and hedge costs are charged explicitly when incurred.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from options.black_scholes import bs_price
from trading.mm import mm_quote, passive_fill
from trading.broker import Broker, SimBroker
from trading.config import TradingConfig
from trading.performance import summarize
from trading.risk import contracts_to_trade, inventory_fraction
from trading.signal import calibration_factor, make_signal, make_volatility_market

MULT = 100


@dataclass
class Position:
    side: int
    qty: int                 # signed contracts
    key: object
    K: float
    entry_date: pd.Timestamp
    entry_idx: int
    exit_idx: int
    entry_iv_ref: float
    p_entry: float
    prev_mid: float
    prev_iv: float
    prev_g: dict
    pnl_hedged: float = 0.0  # option P&L net of an ideal delta hedge, before costs
    costs: float = 0.0


@dataclass
class Result:
    daily: pd.DataFrame
    trades: pd.DataFrame
    signals: pd.DataFrame
    summary: dict
    cfg: TradingConfig
    label: str


class Engine:
    def __init__(self, cfg: TradingConfig, bp: pd.DataFrame, mkt: pd.DataFrame, quotes, broker: Broker | None = None):
        self.cfg, self.bp, self.mkt, self.q = cfg, bp, mkt, quotes
        self.broker = broker or SimBroker()

    def _mm_passive(self, t, di, row, bp, pos, q, book, rec, sigs, cash, net_vega, c, trades):
        """Quote both sides AT the market; fills reduce opposite inventory first (FIFO), the rest opens new risk."""
        cfg, br = self.cfg, self.broker
        quote = mm_quote(row, bp, pos, q, inventory_fraction(net_vega, cfg), c, cfg)
        if quote is None:
            return cash
        v1 = q.greeks()["vega_pt"] * MULT
        if v1 <= 0:
            return cash
        n_fill = max(1, int(cfg.mm_clip_frac * cfg.max_net_vega // v1))
        log = dict(date=t, strategy="mm_passive", net_vega=net_vega, **{k: quote[k] for k in (
            "center_vol", "bid_vol", "ask_vol", "mkt_bid_iv", "mkt_ask_iv", "mult", "u", "inv")})
        for side in (1, -1):
            hit, vol, taker = passive_fill(quote, side, t, cfg)
            log[f"fill_{'buy' if side > 0 else 'sell'}"] = bool(hit)
            if not hit:
                continue
            left = n_fill
            for p in list(book):                       # 1) net against opposite inventory (FIFO)
                if left <= 0:
                    break
                if p.qty * side >= 0:
                    continue
                qp = self.q.get(t, p.key)
                if qp is None:
                    continue
                m = min(left, abs(p.qty))
                off = vol - quote["mkt_mid_iv"]
                fill = float(bs_price(qp.spot, qp.K, max(qp.dte, 0) / 365.0, qp.r, qp.q, max(self._mid_iv(qp) + off, 1e-3), "C"))
                fee = m * cfg.fee_per_contract
                cash -= side * m * MULT * fill + fee
                cost = side * m * MULT * (fill - qp.mid)
                rec["cost_spread"] += cost; rec["cost_fees"] += fee
                frac = m / abs(p.qty)
                alloc_pnl, alloc_cost = p.pnl_hedged * frac, p.costs * frac
                trades.append(dict(entry_date=p.entry_date, exit_date=t, side=p.side, contracts=m, strike=p.K,
                                   iv_ref_entry=p.entry_iv_ref, p_entry=float("nan"), pnl_hedged=alloc_pnl,
                                   costs=alloc_cost + cost + fee, pnl_est=alloc_pnl - alloc_cost - cost - fee,
                                   hold_days=di - p.entry_idx, exit_kind="netted"))
                p.pnl_hedged -= alloc_pnl; p.costs -= alloc_cost
                p.qty += side * m
                left -= m
                if p.qty == 0:
                    book.remove(p)
            if left > 0:                                # 2) open new inventory within caps
                nv = sum(p.qty * MULT * p.prev_g["vega_pt"] for p in book)
                gross = sum(abs(p.qty) * MULT * p.prev_g["vega_pt"] for p in book)
                n = contracts_to_trade(side, 1.0, v1, nv, cfg)
                n = min(left, n, int(max(0.0, cfg.max_gross_vega - gross) // v1))
                if n > 0:
                    fill = float(bs_price(q.spot, q.K, max(q.dte, 0) / 365.0, q.r, q.q, max(vol, 1e-3), "C"))
                    fee = n * cfg.fee_per_contract
                    cash -= side * n * MULT * fill + fee
                    cost = side * n * MULT * (fill - q.mid)
                    rec["cost_spread"] += cost; rec["cost_fees"] += fee
                    book.append(Position(side, side * n, q.key, q.K, t, di, di + cfg.hold, float(row["iv"]), float("nan"),
                                         q.mid, q.iv, q.greeks(), 0.0, cost + fee))
        sigs.append(log)
        return cash

    @staticmethod
    def _mid_iv(q) -> float:
        return 0.5 * (q.iv_bid + q.iv_ask) if np.isfinite(q.iv_bid) and np.isfinite(q.iv_ask) else q.iv

    def run(self) -> Result:
        cfg, bp, mkt, br = self.cfg, self.bp, self.mkt, self.broker
        dates = bp.index[bp.index.isin(mkt.index)]

        if cfg.start:
            dates = dates[dates >= pd.Timestamp(cfg.start)]

        if cfg.end:
            dates = dates[dates <= pd.Timestamp(cfg.end)]

        pos_of = {d: i for i, d in enumerate(bp.index)}
        cash, shares, peak, halted_until = cfg.capital, 0, cfg.capital, -1
        book: list[Position] = []
        daily, trades, sigs = [], [], []
        prev_S = prev_date = None
        prev_eq, last_entry = cfg.capital, -10 ** 9

        for di, t in enumerate(dates):
            S, row = float(mkt.at[t, "close"]), bp.loc[t]
            rec = dict(
                date = t,
                spot = S,
                pnl_delta = 0.0,
                pnl_gamma = 0.0,
                pnl_theta = 0.0,
                pnl_vega = 0.0,
                pnl_resid = 0.0,
                cost_spread = 0.0,
                cost_fees = 0.0,
                cost_hedge = 0.0
            )
            last_day = di == len(dates) - 1

            # 1) mark & attribute
            for p in book:
                q = self.q.get(t, p.key)

                # missing quote: keep previous mark
                if q is None:
                    continue

                if not np.isfinite(q.iv):
                    q.iv = p.prev_iv

                if prev_S is not None:
                    f, g, dS, dt = p.qty * MULT, p.prev_g, S - prev_S, (t - prev_date).days
                    comp = dict(
                        pnl_delta = g["delta"] * dS,
                        pnl_gamma = 0.5 * g["gamma"] * dS ** 2,
                        pnl_theta = g["theta_day"] * dt,
                        pnl_vega = g["vega_pt"] * (q.iv - p.prev_iv) * 100
                    )

                    for k, v in comp.items():
                        rec[k] += f * v

                    act = f * (q.mid - p.prev_mid)
                    rec["pnl_resid"] += act - f * sum(comp.values())
                    p.pnl_hedged += act - f * g["delta"] * dS

                p.prev_mid, p.prev_iv, p.prev_g = q.mid, q.iv, q.greeks()

            # hedge leg (net delta = option delta + hedge)
            if prev_S is not None:
                rec["pnl_delta"] += shares * (S - prev_S)

            opt_val = sum(p.qty * MULT * p.prev_mid for p in book)
            eq_pre = cash + opt_val + shares * S
            if di == halted_until + 1:
                peak = eq_pre          # re-baseline BEFORE the check, once the halt ends; otherwise the kill re-fires forever
            peak = max(peak, eq_pre)
            kill = di > halted_until and (peak - eq_pre) / cfg.capital > cfg.dd_kill   # not while already halted (would extend the halt forever)

            if kill:
                halted_until = di + cfg.halt_days
            if eq_pre < cfg.capital * (1 - cfg.max_total_loss):
                halted_until = 10 ** 9  # hard stop: permanent halt after losing max_total_loss of starting capital
                kill = True

            # 2) exits
            keep = []
            for p in book:
                q = self.q.get(t, p.key)
                if (di >= p.exit_idx or kill or last_day) and q is not None:
                    fill, fee = br.fill_option(q.bid, q.ask, -p.qty, cfg.fee_per_contract)
                    # closing a long sells, closing a short buys back
                    cash += p.qty * MULT * fill - fee
                    cost = abs(p.qty) * MULT * abs(fill - q.mid)
                    rec["cost_spread"] += cost; rec["cost_fees"] += fee
                    p.costs += cost + fee
                    trades.append(dict(
                        entry_date = p.entry_date,
                        exit_date = t,
                        side = p.side,
                        contracts = abs(p.qty),
                        strike = p.K,
                        iv_ref_entry = p.entry_iv_ref,
                        p_entry = p.p_entry,
                        pnl_hedged = p.pnl_hedged,
                        costs = p.costs,
                        pnl_est = p.pnl_hedged - p.costs,
                        hold_days = di - p.entry_idx
                    ))
                else:
                    keep.append(p)

            book = keep

            # 3) signal & entry
            iv_ref = float(row["iv"]) if np.isfinite(row["iv"]) else np.nan
            net_vega = sum(p.qty * MULT * p.prev_g["vega_pt"] for p in book)

            entry_window_open = (
                cfg.strategy in ("market_maker", "mm_passive")
                or di - last_entry >= cfg.min_days_between_entries
            )
            if di > halted_until and entry_window_open and np.isfinite(iv_ref) and not last_day:
                cand = self.q.candidates(t, S)
                q = self.q.get(t, cand[0]) if cand else None

                if q is not None:
                    hs = cand[1] if np.isfinite(cand[1]) else 0.01
                    c = calibration_factor(bp, pos_of[t], cfg.horizon, cfg)
                    if not np.isfinite(q.iv):
                        q.iv = iv_ref

                    if cfg.strategy == "market_maker":
                        market = make_volatility_market(
                            t, row, inventory_fraction(net_vega, cfg), c, cfg
                        )
                        buy_crossed = np.isfinite(q.iv_ask) and q.iv_ask <= market.bid_vol
                        sell_crossed = np.isfinite(q.iv_bid) and q.iv_bid >= market.ask_vol
                        valid_market = (
                            np.isfinite(q.iv_spread_pts)
                            and 0 <= q.iv_spread_pts <= cfg.max_spread_vol_pts
                        )
                        sigs.append({
                            **market.__dict__,
                            "strategy": "market_maker",
                            "net_vega": net_vega,
                            "buy_crossed": bool(buy_crossed and valid_market),
                            "sell_crossed": bool(sell_crossed and valid_market),
                            "fill_model": "daily_quote_cross_at_limit_no_queue",
                        })

                        if valid_market:
                            for side, crossed, limit_vol in (
                                (1, buy_crossed, market.bid_vol),
                                (-1, sell_crossed, market.ask_vol),
                            ):
                                if not crossed:
                                    continue

                                g = q.greeks()
                                vega_per_contract = g["vega_pt"] * MULT
                                n = contracts_to_trade(
                                    side, 1.0, vega_per_contract, net_vega, cfg
                                )
                                gross_vega = sum(
                                    abs(p.qty) * MULT * p.prev_g["vega_pt"] for p in book
                                )
                                gross_room = max(0.0, cfg.max_gross_vega - gross_vega)
                                if vega_per_contract > 0:
                                    n = min(n, int(gross_room // vega_per_contract))
                                if n <= 0:
                                    continue

                                limit_price = float(bs_price(
                                    q.spot,
                                    q.K,
                                    max(q.dte, 0) / 365.0,
                                    q.r,
                                    q.q,
                                    limit_vol,
                                    "C",
                                ))
                                fill, fee = br.fill_option(
                                    limit_price,
                                    limit_price,
                                    side * n,
                                    cfg.fee_per_contract,
                                )
                                cash -= side * n * MULT * fill + fee
                                cost = side * n * MULT * (fill - q.mid)
                                rec["cost_spread"] += cost
                                rec["cost_fees"] += fee
                                book.append(Position(
                                    side,
                                    side * n,
                                    q.key,
                                    q.K,
                                    t,
                                    di,
                                    di + cfg.hold,
                                    iv_ref,
                                    float("nan"),
                                    q.mid,
                                    q.iv,
                                    g,
                                    0.0,
                                    cost + fee,
                                ))
                                net_vega += side * n * vega_per_contract
                                last_entry = di
                    elif cfg.strategy == "mm_passive":
                        cash = self._mm_passive(t, di, row, bp, pos_of[t], q, book, rec, sigs, cash, net_vega, c, trades)
                        net_vega = sum(p.qty * MULT * p.prev_g["vega_pt"] for p in book)
                    else:
                        sig = make_signal(
                            t, row, iv_ref, hs, inventory_fraction(net_vega, cfg), c, cfg
                        )
                        sigs.append(sig.__dict__)
                        g = q.greeks()
                        n = contracts_to_trade(
                            sig.side, sig.size_scale, g["vega_pt"] * MULT, net_vega, cfg
                        )

                        if sig.side and n > 0 and 2 * hs * 100 <= cfg.max_spread_vol_pts:
                            fill, fee = br.fill_option(q.bid, q.ask, sig.side * n, cfg.fee_per_contract)
                            cash -= sig.side * n * MULT * fill + fee
                            cost = sig.side * n * MULT * (fill - q.mid)
                            rec["cost_spread"] += cost
                            rec["cost_fees"] += fee
                            book.append(Position(
                                sig.side,
                                sig.side * n,
                                q.key,
                                q.K,
                                t,
                                di,
                                di + cfg.hold,
                                iv_ref,
                                sig.p_long if sig.side > 0 else sig.p_short,
                                q.mid,
                                q.iv,
                                g,
                                0.0,
                                cost + fee,
                            ))
                            last_entry = di

            # 4) delta hedge
            net_delta = sum(p.qty * MULT * p.prev_g["delta"] for p in book)
            target = -int(round(net_delta))
            trade = target - shares

            if (
                cfg.strategy == "market_maker"
                or abs(trade) >= cfg.hedge_min_shares
                or (not book and shares != 0)
            ):
                fill, cost = br.fill_shares(S, trade, cfg.hedge_cost_bps)
                cash -= trade * fill + cost
                rec["cost_hedge"] += cost
                shares = target

            equity = cash + sum(p.qty * MULT * p.prev_mid for p in book) + shares * S
            gross_vega = sum(
                abs(p.qty) * MULT * p.prev_g["vega_pt"] for p in book
            )
            rec.update(
                equity = equity,
                shares = shares,
                n_pos = len(book),
                net_delta_opt = net_delta,
                net_vega = sum(p.qty * MULT * p.prev_g["vega_pt"] for p in book),
                gross_vega = gross_vega,
                net_gamma = sum(p.qty * MULT * p.prev_g["gamma"] for p in book),
                net_theta = sum(p.qty * MULT * p.prev_g["theta_day"] for p in book),
                day_pnl = equity - prev_eq
            )
            daily.append(rec)
            prev_S, prev_date, prev_eq = S, t, equity

        d = pd.DataFrame(daily).set_index("date")
        tr, sg = pd.DataFrame(trades), pd.DataFrame(sigs)
        return Result(d, tr, sg, summarize(d, tr, cfg.capital), cfg, getattr(self.q, "label", ""))
