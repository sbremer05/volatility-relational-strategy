# paper/ : paper-trading the passive vol market-maker (IBKR, PAPER ONLY)

Dry-run is the default. Nothing is sent unless you pass `--live-orders`. See `docs/STRATEGY_REPORT.md` section 6.

## Setup
1. TWS or IB Gateway in **paper** mode. Enable API (Settings > API > Enable ActiveX and Socket Clients), port **7497** (TWS) or **4002** (Gateway). Untick "Read-Only API" only when you are ready to send orders.
2. `pip install ib_async`
3. Refresh the forecast: update the Bloomberg xlsx files, `python main.py build-data`, `python main.py forecast --horizon 21`. The runner refuses to quote if the latest forecast is more than 7 days old.

## Run
```
python -m paper.runner --mock --once                               # rehearsal, no network
python -m paper.runner --once --delayed                            # DRY RUN on paper quotes (delayed data if you have no subscription)
python -m paper.runner --loop 45 --live-orders --approve           # PAPER orders after you type y each batch
python -m paper.runner --loop 45 --live-orders --set max_net_vega=3000   # looser limits
```
Stop: create a file named `STOP` in the working directory, or Ctrl-C (open orders are cancelled on exit).

## What each cycle does
1. Pick the SPY call nearest the forward in 25-60 DTE, read bid/ask, invert Black-Scholes IV for bid and ask.
2. Read positions; compute net vega/delta from each held call at its own mid IV.
3. `trading.mm.mm_quote` -> bid vol / ask vol; convert to prices; round conservatively; **never cross the market**; skip a side that is outside the market (this is the "uncertainty widened the window" case).
4. Size: <=5 contracts per order, vega caps (default $1,500/vol pt), lots that reduce inventory always allowed.
5. Cancel all open SPY option orders, place the new quotes, then hedge delta with an SPY market order if off by >= 5 shares (max 400).
6. Append the full plan to `outputs/paper_logs/YYYYMMDD.jsonl`.

## Guards (`paper/guards.py`)
Only ports 7497/4002; every managed account must start with DU/DF or the program exits; STOP file; dry-run default; regular-hours only (override `--ignore-hours`); per-cycle order and size caps.

## Not verified
`IBKRGateway` has not been run against a real TWS from the build environment. Verify in dry-run first: spot, chosen contract, bid/ask and IV should match what TWS shows. Fills are tracked via the position read on the next cycle (no fill callbacks yet).
