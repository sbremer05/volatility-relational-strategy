"""
Paper-trading runner for the passive vol market-maker.

  python -m paper.runner --mock --once                      # rehearsal on fake data, no network
  python -m paper.runner --once                             # DRY RUN against TWS paper: reads quotes, prints/logs orders, sends nothing
  python -m paper.runner --loop 45 --live-orders --approve  # sends PAPER orders after you approve each batch
Stop instantly: create a file named STOP in the working directory (or Ctrl-C). Orders are cancelled on exit.
"""
from __future__ import annotations
import argparse, json, sys, time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from options.black_scholes import bs_greeks, bs_price, implied_vol
from paper.gateway import Gateway, IBKRGateway, MockGateway, OptQuote
from paper.guards import PaperGuardError, stop_requested
from trading.config import TradingConfig
from trading.mm import mm_quote
from trading.quotes import Quote
from trading.risk import contracts_to_trade, inventory_fraction
from trading.signal import calibration_factor

MULT, TICK = 100, 0.01
LIVE_DEFAULTS = dict(strategy="mm_passive", max_net_vega=1500.0, max_gross_vega=1500.0, mm_clip_frac=0.2)   # small first-day risk
MAX_ORDER_CONTRACTS, MAX_HEDGE_SHARES, MAX_ORDERS_PER_CYCLE = 5, 400, 4


def floor_tick(x): return np.floor(x / TICK + 1e-9) * TICK
def ceil_tick(x): return np.ceil(x / TICK - 1e-9) * TICK


def load_inputs(horizon=21):
    bp = pd.read_csv(ROOT / "outputs" / "tables" / f"bayes_forecasts_h{horizon}.csv", index_col=0, parse_dates=True)
    mkt = pd.read_csv(ROOT / "data" / "processed" / "market_daily.csv", index_col=0, parse_dates=True)
    return bp, mkt


def book_greeks(gw: Gateway, held: list, S: float, r: float, q: float) -> dict:
    """Net $ vega-per-vol-point, delta (shares) and gamma of the held calls, each at its own mid IV."""
    out = dict(vega=0.0, delta=0.0, gamma=0.0, theta=0.0)
    for h in held:
        oq = gw.option_quote(h["expiry"], h["strike"])
        if oq is None or h["qty"] == 0:
            continue
        T = max(oq.dte, 0) / 365.0
        iv = implied_vol(0.5 * (oq.bid + oq.ask), S, oq.strike, T, r, q, "C")
        if not np.isfinite(iv):
            continue
        g = bs_greeks(S, oq.strike, T, r, q, iv, "C")
        for k, kk in (("vega", "vega_pt"), ("delta", "delta"), ("gamma", "gamma"), ("theta", "theta_day")):
            out[k] += h["qty"] * MULT * float(g[kk])
    return out


def plan_cycle(gw: Gateway, bp: pd.DataFrame, cfg: TradingConfig, r: float, q_div: float, stale_ok_days: int = 7, now=None) -> dict:
    """Pure planning step: reads the gateway, returns what we WOULD do. Never sends anything."""
    now = pd.Timestamp(now or datetime.now())
    plan = dict(ts=str(now), orders=[], cancel_all=True, hedge=0, notes=[])
    row, pos = bp.iloc[-1], len(bp) - 1
    stale = (now.normalize() - bp.index[-1]).days
    plan["forecast_date"], plan["forecast_age_days"] = str(bp.index[-1].date()), int(stale)
    if stale > stale_ok_days:
        plan["notes"].append(f"forecast is {stale} days old (> {stale_ok_days}): refresh data and re-run main.py forecast; NOT quoting")
        return plan
    S = gw.spot()
    oq = gw.pick_call(target_dte=cfg.syn_dte - 5, min_dte=25, max_dte=60, rate=r, div=q_div)
    if oq is None:
        plan["notes"].append("no usable call quote (no bid/ask)")
        return plan
    T = oq.dte / 365.0
    ivb = float(implied_vol(oq.bid, S, oq.strike, T, r, q_div, "C"))
    iva = float(implied_vol(oq.ask, S, oq.strike, T, r, q_div, "C"))
    plan.update(spot=S, strike=oq.strike, expiry=str(oq.expiry.date()), dte=oq.dte, mkt_bid=oq.bid, mkt_ask=oq.ask, iv_bid=ivb, iv_ask=iva)
    held, shares = gw.positions()
    g = book_greeks(gw, held, S, r, q_div)
    plan.update(net_vega=g["vega"], net_delta_opt=g["delta"], shares=shares, net_gamma=g["gamma"], net_theta=g["theta"])
    if not (np.isfinite(ivb) and np.isfinite(iva)):
        plan["notes"].append("could not invert IV from bid/ask (zero bid or stale quote)")
    else:
        mid = 0.5 * (ivb + iva)
        quote = Quote(("live",), oq.strike, oq.expiry, oq.bid, oq.ask, 0.5 * (oq.bid + oq.ask), mid, S, r, q_div, oq.dte, (iva - ivb) * 100, ivb, iva)
        c = calibration_factor(bp, pos, cfg.horizon, cfg)
        mq = mm_quote(row, bp, pos, quote, inventory_fraction(g["vega"], cfg), c, cfg)
        if mq is None:
            plan["notes"].append("quote withheld: market too wide / invalid")
        else:
            plan["mm"] = {k: float(v) for k, v in mq.items()}
            v1 = float(bs_greeks(S, oq.strike, T, r, q_div, mid, "C")["vega_pt"]) * MULT
            n_fill = int(min(MAX_ORDER_CONTRACTS, max(1, cfg.mm_clip_frac * cfg.max_net_vega // max(v1, 1e-9))))
            gross = sum(abs(h["qty"]) for h in held) * v1                       # conservative: every held lot at today's vega
            gross_room = max(0.0, cfg.max_gross_vega - gross)
            for side, vol, touch_ok in ((1, mq["bid_vol"], mq["bid_vol"] >= ivb), (-1, mq["ask_vol"], mq["ask_vol"] <= iva)):
                px = float(bs_price(S, oq.strike, T, r, q_div, vol, "C"))
                px = float(floor_tick(px) if side > 0 else ceil_tick(px))
                px = min(px, oq.ask - TICK) if side > 0 else max(px, oq.bid + TICK)  # never cross the market (no taker orders live)
                held_here = sum(h["qty"] for h in held if h["strike"] == oq.strike and h["expiry"] == oq.expiry)
                closing = max(0, min(n_fill, -side * held_here))                    # lots that reduce inventory are always allowed
                opening = contracts_to_trade(side, 1.0, v1, g["vega"], cfg)
                opening = min(max(0, n_fill - closing), opening, int(gross_room // max(v1, 1e-9)))
                n = int(min(MAX_ORDER_CONTRACTS, closing + opening))
                if not touch_ok:
                    plan["notes"].append(f"{'bid' if side > 0 else 'ask'} outside market (uncertainty/skew): not posted")
                elif n > 0 and px > 0:
                    plan["orders"].append(dict(side=side, qty=n, price=round(px, 2), vol=vol))
    target = -int(round(g["delta"]))
    trade = target - shares
    if abs(trade) >= cfg.hedge_min_shares:
        plan["hedge"] = int(np.clip(trade, -MAX_HEDGE_SHARES, MAX_HEDGE_SHARES))
    return plan


def in_hours(now=None) -> bool:
    t = (now or datetime.now(ZoneInfo("America/New_York")))
    return t.weekday() < 5 and (9, 35) <= (t.hour, t.minute) <= (15, 55)


def execute(gw: Gateway, plan: dict, oq_fn=None, live: bool = False, approve: bool = False) -> list:
    """Sends the plan (paper account only). Returns the list of actions taken."""
    taken = []
    if stop_requested():
        return ["STOP file present: nothing sent"]
    if not live:
        return ["dry-run: nothing sent"]
    if approve and (plan["orders"] or plan["hedge"]):
        print(json.dumps({k: plan[k] for k in ("orders", "hedge")}, indent=2))
        if input("Send these PAPER orders? [y/N] ").strip().lower() != "y":
            return ["declined by user"]
    gw.cancel_orders([o["id"] for o in gw.open_orders()])
    q = OptQuote(pd.Timestamp(plan["expiry"]), plan["strike"], plan["mkt_bid"], plan["mkt_ask"], plan["dte"]) if "expiry" in plan else None
    for o in plan["orders"][:MAX_ORDERS_PER_CYCLE]:
        taken.append(("opt", gw.place_option_limit(q, o["side"], o["qty"], o["price"])))
    if plan["hedge"]:
        taken.append(("hedge", gw.place_shares_market(plan["hedge"])))
    return taken


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=7497)
    ap.add_argument("--client-id", type=int, default=17); ap.add_argument("--mock", action="store_true")
    ap.add_argument("--once", action="store_true"); ap.add_argument("--loop", type=int, default=0, help="seconds between cycles")
    ap.add_argument("--live-orders", action="store_true", help="actually send orders to the PAPER account (default: dry run)")
    ap.add_argument("--approve", action="store_true", help="ask y/N before each batch of orders")
    ap.add_argument("--ignore-hours", action="store_true"); ap.add_argument("--delayed", action="store_true", help="use delayed data (type 3)")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = TradingConfig(**{**LIVE_DEFAULTS, **{k: float(v) if v.replace('.', '', 1).replace('-', '', 1).isdigit() else v for k, v in (s.split("=", 1) for s in a.set)}})
    bp, mkt = load_inputs(cfg.horizon)
    r, qd = float(mkt["rate"].iloc[-1]), float(mkt["div_yield"].iloc[-1])
    if a.mock:
        exp = pd.Timestamp.today().normalize() + pd.Timedelta(days=40)
        gw = MockGateway(spot_px=float(mkt["close"].iloc[-1]), quote=OptQuote(exp, round(float(mkt["close"].iloc[-1])), 15.00, 15.20, 40))
    else:
        gw = IBKRGateway(a.host, a.port, a.client_id, 3 if a.delayed else 1)
    log_dir = ROOT / "outputs" / "paper_logs"; log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{datetime.now():%Y%m%d}.jsonl"
    print(f"account={gw.account} live_orders={a.live_orders} approve={a.approve} log={log}")
    try:
        while True:
            if not (a.mock or a.ignore_hours or in_hours()):
                print("outside regular hours (use --ignore-hours to override); sleeping"); time.sleep(60); continue
            plan = plan_cycle(gw, bp, cfg, r, qd)
            taken = execute(gw, plan, live=a.live_orders, approve=a.approve)
            plan["taken"] = taken
            with open(log, "a") as f:
                f.write(json.dumps(plan, default=str) + "\n")
            print(json.dumps({k: plan.get(k) for k in ("ts", "spot", "strike", "dte", "iv_bid", "iv_ask", "net_vega", "shares", "orders", "hedge", "notes", "taken")}, default=str))
            if not a.loop or a.once or stop_requested():
                break
            time.sleep(a.loop)
    except (KeyboardInterrupt, PaperGuardError) as e:
        print("stopping:", e)
    finally:
        if a.live_orders:
            gw.cancel_orders([o["id"] for o in gw.open_orders()])


if __name__ == "__main__":
    main()
