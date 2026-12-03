# Strategy report: delta-hedged volatility market-making on SPY options

*Prepared 2026-12-02. All numbers are reproducible from this repo (commands at the end). Simulated results are labeled; nothing here is live trading P&L.*

## 1. Bottom line

1. **The forecast has no tradable edge over implied vol (IV).** When the model says "P(realized < implied) = 85%", realized vol was below implied 67% of the time, the same as when it said 53%. Correlation between the model-minus-IV gap and the realized IV-minus-RV is **+0.02**. Every forecast-driven directional rule lost money after costs in simulation (probability rule -$16.7k, point rule -$126k and a 50% hard stop). The only directional strategy that ended positive is *unconditional* short vol (+$48.5k over 7.7 years, Sharpe 0.13, 25.7% max drawdown), which is variance-risk-premium carry with tail risk, not forecast skill.
2. **A passive, delta-neutral market maker is the right structure for what the data does support**, and the simulation of it is profitable (synthetic 2019-2026: **+$110k on $250k, Sharpe 2.8, max drawdown 1.4%; 598 trades; both sides**). But that profit is **entirely spread capture under an assumed fill model**. Remove the captured spread and what is left is about **-$5k selection / -$2k holdout**, i.e. the book is market-neutral, as intended, and earns nothing beyond the spread.
3. **Therefore the live paper test is not a test of the forecast. It is a test of the assumed fill rate and adverse selection.** The simulation breaks even at roughly **0.4 vol points of adverse selection per fill** on an assumed 0.5 vol point half-spread. Paper fills (simulated by IBKR, often at favorable top-of-book) will not tell you the truth about this. Treat day-one results as a plumbing test.
4. **What the probabilities are good for here:** deciding when to *step away*. Relative forecast uncertainty has a weak but real link to the size of the vol surprise (Spearman +0.22 on 2018-2023, +0.07 on 2024+). Quotes widen with it, which in practice means they leave the market and stop filling. Whether that widening adds P&L is **not demonstrated** (section 5).

## 2. What was built (and what you changed vs what I changed)

| Layer | Folder | Status |
|---|---|---|
| Forecast (Bayesian NIG regression, walk-forward, calibration) | `forecasting/` | yours, unchanged |
| Black-Scholes, Greeks, IV, chain, IV context | `options/` | yours, unchanged |
| Directional signal, `market_maker` (your wide-band version), engine, risk, sim quotes | `trading/` | yours + earlier work |
| **Passive MM quote logic + fill model** | `trading/mm.py` | **new** |
| **Engine: inventory netting, kill-switch fix, hard stop** | `trading/engine.py` | **changed** |
| **Sweeps with selection/holdout split** | `trading/sweep.py` | **new** |
| **Diagnostics (is the forecast informative?)** | `trading/diagnose.py` | **new** |
| **IBKR paper-trading runner, guards, mock gateway** | `paper/` | **new, untested against a live TWS** |
| Tests | `tests/test_mm_passive.py`, `tests/test_paper.py` (+ yours) | **new; 34 tests pass in the suite excluding `test_run_output` which needs `arch`** |

## 3. Diagnosis: where the issues were

### 3.1 The signal (the model)
`python -m trading.diagnose` (full output in `outputs/tables/diagnostics.md`), 1,971 out-of-sample days:

| Predicted P(RV<IV) bucket | n | Predicted | Realized freq IV>RV | Mean (IV^2 - RV^2) |
|---|---|---|---|---|
| 0-0.4 | 50 | 0.36 | 0.76 | +0.0053 |
| 0.4-0.6 | 989 | 0.53 | 0.68 | -0.0008 |
| 0.6-0.8 | 883 | 0.67 | 0.68 | -0.0089 |
| 0.8-0.9 | 49 | 0.85 | 0.67 | -0.0307 |

* The realized frequency is flat (about 0.68) in every bucket, and the highest-confidence bucket has the *worst* variance edge. The probability is not informative, it is the unconditional "IV usually exceeds RV" fact.
* **Selling vol is not a free lunch in variance terms.** IV exceeds RV on 68% of days and by 0.5 vol points on average, but `mean(IV^2 - RV^2)` is **negative** (-0.005). A delta-hedged option's P&L is proportional to realized minus implied *variance*, so the fat right tail (the few large vol spikes in the sample) outweighs the frequent small wins.
* `always_short` shows this: gamma P&L -$1.07M against theta +$1.27M over 7.7 years (synthetic); it nets +$48.5k only because the tail losses are barely smaller than the carry, with a 25.7% drawdown on the way.
* The model median is ~1.6 vol points below realized on average (median vs mean of a lognormal). Quoting around the forecast median, as the earlier `market_maker` did, builds in a bias.

### 3.2 The earlier `market_maker` (why it traded once in 20 years)
* Its half-width was `(q90 - q10)/2` of the forecast: median **6.9 vol points**, against a market half-spread of ~0.5. A quote that wide almost never touches the market. Result: 3 trades synthetic over 7.7 years, 11 real, -$40k / -$17k.
* Its buys were booked at *our* limit even when the market offer was cheaper (so it paid up when it did trade).
* Centered on the forecast median, which sits ~2 vol points below IV, so it was structurally a seller of vol.
* The outcome-randomness of RV (what q10-q90 measures) is the wrong width for a maker: it is mostly diversified away over many small trades. The relevant width is *how much worse than normal* our uncertainty is today.

### 3.3 Engine defects found and fixed
* **Kill switch never resumed (two bugs).** After a 15% drawdown the check kept re-firing every day *during* the halt, extending it indefinitely, and the peak was never re-baselined. Strategies that hit it simply stopped for good. Fixed: no new kill while halted, peak re-baselines on the first day after the halt, plus a permanent hard stop (`max_total_loss`, default 50%). This changes the directional benchmarks: they now keep trading after a halt, so `always_long` and the point rule run into the hard stop instead of sitting out.
* No netting: an opposite fill opened a new position instead of reducing inventory, so inventory could never mean-revert. Fixed in `mm_passive` (FIFO netting, remainder opens new risk).
* In synthetic mode the instrument is a rolling 45-day ATM call, which is a different contract every day. Netting therefore closes each lot on *its own* contract at the same vol offset from that contract's market mid.

### 3.4 Remaining data limitations (unchanged)
* Real mode has **one expiry** (Jan-15-2027), usable (ATM within 5%) on about 170 of 550 days, far-dated for most of them, so real P&L is vega-dominated and only 46 trades. Treat real results as plumbing validation, not evidence.
* Synthetic mode uses a flat term structure and no skew; "vega P&L" there is the 30-day IV index moving.
* Daily snapshots cannot see order flow, queue position or adverse selection.

## 4. The passive market maker (`strategy=mm_passive`)

**Quote** (all in vol, converted to option prices with Black-Scholes):
* center = market mid IV + `mm_model_weight` x (model fair vol - 30d IV) - `mm_inventory_skew` x inventory x half-width
* half-width = market half-spread x `mult`, `mult = clip((scale_t / trailing median scale)^gamma, 0.8, 4)`
* ask side gets extra width `(mm_ask_mult-1) x (u-1)` only when uncertainty is above normal (safety skew: short vol is the dangerous side).

**Behavior:** at normal uncertainty we sit at the touch on both sides. Unusually certain (`u<1`) we step inside the market. Unusually uncertain (`u>1`) the quote is outside the market and does not fill, i.e. the probabilities *widen the window* and effectively pull us. Model weight defaults to 0 because the gap carries no information (section 5).

**Delta:** every fill is hedged to delta-neutral with SPY shares at the close (live: market orders when off by >= 5 shares). P&L exposure is gamma/theta/vega only.

**Fill model (assumption, not estimate):** a quote at or inside the touch is hit with probability `mm_fill_prob` per side per day (35%, scaled up when improving the market); a quote that crosses the opposite side is a taker fill at the market price. Quotes outside the market never fill. Fills are deterministic per date and side (seeded), so runs are reproducible.

**Inventory and risk:** net vega cap (short cap = 50% of long), gross vega cap, inventory skew that leans quotes back toward flat, max age of a lot = 21 trading days (then closed by crossing), 15% drawdown halt for 21 days, 50% hard stop.

## 5. Results

### 5.1 All strategies (synthetic Black-Scholes quotes, 2019-2026, $250k, defaults)
| Strategy | P&L | Sharpe | Max DD | Trades |
|---|---|---|---|---|
| prob (directional) | -$16.7k | -0.22 | -12.0% | 4 |
| point forecast | -$126.0k (hard stop) | -0.89 | -50.4% | 15 |
| market_maker (wide band, original) | -$39.8k | -0.38 | -26.6% | 3 |
| **mm_passive** | **+$110.3k** | **2.76** | **-1.4%** | 598 (375 long / 223 short) |
| always short (unconditional carry) | +$48.5k | +0.13 | -25.7% | 377 |
| always long | -$127.3k (hard stop) | -0.75 | -50.0% | 23 |

Real Bloomberg quotes (Sep 2024 - Nov 2026): mm_passive +$7.4k (46 trades, Sharpe 3.0, DD -0.1%), prob -$0.6k, point -$9.3k, original market_maker -$17.5k, always short -$5.6k, always long -$29.0k. Real mode has very little quotable history; weak evidence.

### 5.2 What drives the mm_passive P&L (selection = 2019-2023, holdout = 2024+; chosen on selection, holdout read once)
| Stress | Selection P&L | Holdout P&L | Reading |
|---|---|---|---|
| Baseline | $76.4k | $34.4k | |
| Adverse selection 0.25 vol pt / fill | $28.3k | $13.1k | |
| Adverse selection 0.50 vol pt / fill | **-$19.9k** | **-$8.2k** | break-even about 0.4 |
| Adverse selection 0.75 / 1.0 | -$70k / -$113k | -$28k / -$13k | |
| Market half-spread 0.15 / 0.25 / 0.5 / 1.0 | $19k / $36k / $76k / $155k | $9k / $16k / $34k / $71k | linear in spread |
| Fill prob 0.1 / 0.2 / 0.35 / 0.6 | $19k / $43k / $76k / $149k | $15k / $14k / $34k / $66k | linear in fills |
| **P&L excluding captured spread** | **-$5.0k** | **-$1.9k** | no edge beyond the spread |
| Model weight 0 / 0.25 / 0.5 / 1.0 | $76k / -$138k / -$127k / -$137k | $34k / stopped / stopped / stopped | **any weight on the model's view hits the 50% hard stop on selection; holdout never trades** |
| Inventory skew 0 / 0.5 / 1 / 2 | $146k / $77k / $69k / $76k | $31k / $34k / $34k / $34k | skew 0 looked best on selection only because it ran net short vol in a benign period (+$46k ex-spread); holdout Sharpe 0.4 vs 2.5 |
| Width exponent 0 / 0.5 / 1 / 2 | $71k / $76k / $71k / $78k | $33k / $34k / $33k / $30k | within noise: widening not shown to add value |
| Ask extra width 1.0 / 1.5 / 2.5 | $77k / $76k / $76k | $34k / $34k / $34k | no effect |

(Sweep tables: `outputs/tables/sweep_mm_*.csv`. Defaults chosen: inventory skew 2.0 and width exponent 0.5, the best on selection; holdout agreed but differences are small.)

### 5.3 How to read this honestly
* The headline +$110k is `half-spread x fill probability x vega` with almost nothing else in it. Doubling the assumed spread doubles the profit. The only evidence about the *forecast* in this table is the negative one (model weight).
* The inventory-skew result is the cleanest illustration of why one must not trust a single period: a net-short-vol book made +$46k ex-spread on 2019-2023 and lost on 2024+.
* Quoting width is the one real use of the probabilities, and its marginal value is within noise here.

## 6. Going live on paper tomorrow

`paper/` implements: contract pick (SPY call nearest the forward, 25-60 DTE), IV from bid/ask via your Black-Scholes, the same `mm_quote` as the sim, never crossing the market live (no taker orders), size limits, delta hedge with SPY market orders, JSONL logs of every cycle, STOP-file kill, paper-only port and account guards (refuses 7496/4001 and any account not starting DU/DF), dry-run by default, optional y/N approval, regular-hours check, and a stale-forecast refusal (>7 days).

**Not verified:** `IBKRGateway` was written against the ib_async API from documentation and has *not* been run against TWS here (no network/TWS). Expect small fixes on first contact. The mock-gateway tests cover all the decision logic, guards and order flow.

**Suggested sequence** (details in `paper/README.md`):
1. TWS or IB Gateway paper, API enabled, port 7497. `pip install ib_async`.
2. Refresh forecast data (Bloomberg export, `main.py build-data`, `main.py forecast --horizon 21`).
3. `python -m paper.runner --mock --once`, then `python -m paper.runner --once` (dry-run on real paper quotes). Compare plan to TWS screen.
4. `python -m paper.runner --loop 45 --live-orders --approve`. Defaults are small (net/gross vega cap $1,500/vol pt, <=5 contracts/order, <=400 hedge shares).
5. After the session, `outputs/paper_logs/*.jsonl` is the record. Compare fills to the model's quote vols to estimate *your* adverse selection. That number is what decides whether this strategy has an edge.

**Paper-trading caveats:** IBKR paper fills are simulated and optimistic; delayed data (type 3) makes quotes stale for a maker; one session cannot establish profitability; the forecast file is up to a few days stale (it only supplies the relative-uncertainty gate, with model weight 0).

## 7. Recommended next steps (in order of value)
1. Collect your own fill data (above) and replace `mm_fill_prob` / `mm_adverse_vol_pts` with measured values. This is the only thing that can make the P&L claim real.
2. Get more expiries/history (WRDS OptionMetrics) to test quoting on actual option histories rather than the synthetic flat-term model.
3. Replace the model-scale gate with a simple vol-of-vol / IV-change gate and compare (Spearman with surprise was +0.19 for vol-of-vol, similar to the model scale).
4. Add vega hedging with a second expiry and an intraday hedge loop (the sim hedges once per day at the close; true gamma P&L needs intraday).
5. Only then revisit using the model direction (`mm_model_weight > 0`); today it hurts.

## 8. Reproduce
```
python -m pytest tests -q                                    # (test_run_output needs the `arch` package)
python -m trading.diagnose
python run_trading.py --mode synthetic --compare
python run_trading.py --mode real --compare
python -m trading.sweep adverse   # also: fill spread width inventory weight pull
python -m paper.runner --mock --once
```
