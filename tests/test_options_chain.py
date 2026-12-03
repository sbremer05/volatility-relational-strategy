import pandas as pd

from options.chain import CallQuote, select_call


def _call_row(strike, ln_k_fwd, *, cp="C", quote_ok=True, iv_smile=0.2, dte=30):
    return {
        "date": pd.Timestamp("2025-01-02"),
        "expiry": pd.Timestamp("2025-02-01"),
        "strike": strike,
        "dte": dte,
        "spot": 100.0,
        "rate": 0.02,
        "div_yield": 0.01,
        "T": dte / 365,
        "ln_k_fwd": ln_k_fwd,
        "bid": 2.0,
        "ask": 2.2,
        "mid": 2.1,
        "iv_bid": 0.19,
        "iv_ask": 0.21,
        "iv_mid": 0.20,
        "iv_smile": iv_smile,
        "quote_ok": quote_ok,
        "cp": cp,
        "delta": 0.6,
        "gamma": 0.03,
        "vega_pt": 0.1,
        "theta_day": -0.02,
    }


def test_select_call_does_not_require_put():
    day = pd.DataFrame([
        _call_row(101.0, 0.01),
        _call_row(103.0, 0.03, cp="P"),
    ])

    quote, reason = select_call(day)

    assert reason == "ok"
    assert isinstance(quote, CallQuote)
    assert quote.strike == 101.0
    assert quote.key() == ("2025-02-01", 101.0, "C")


def test_select_call_rejects_bad_quotes_and_non_near_forward_calls():
    bad_quote_day = pd.DataFrame([
        _call_row(100.0, 0.0, quote_ok=False),
        _call_row(101.0, 0.01, cp="P"),
    ])
    far_call_day = pd.DataFrame([_call_row(105.0, 0.05)])

    quote, reason = select_call(bad_quote_day)
    assert quote is None
    assert reason == "no_usable_calls_in_dte_window"

    quote, reason = select_call(far_call_day)
    assert quote is None
    assert reason.startswith("not_atm")


def test_call_quote_hedge_shares_tracks_current_delta():
    quote = CallQuote(
        date=pd.Timestamp("2025-01-02"), expiry=pd.Timestamp("2025-02-01"), strike=100.0, dte=30,
        spot=100.0, rate=0.02, div_yield=0.01, T=30 / 365, ln_k_fwd=0.0,
        bid=2.0, ask=2.2, mid=2.1, iv_bid=0.19, iv_ask=0.21, iv_mid=0.20,
        delta=0.6, gamma=0.03, vega_pt=0.1, theta_day=-0.02, iv_smile=0.2, multiplier=100,
    )

    assert quote.hedge_shares() == -60.0
    assert quote.hedge_shares(contracts=2) == -120.0
