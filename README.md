# MOEX Market Analysis

Automated pipeline for Russian stock market signal prediction using LightGBM.

**Pipeline:** collect raw data → aggregate returns → train model → predict signals → notify Telegram

## How it works

1. **`collector.py`** — downloads daily candles from MOEX ISS API (free, no auth) and yfinance for macro data (US indices, oil, USD/RUB, VIX). Runtime ~25 min due to MOEX ISS pagination.
2. **`aggregator.py`** — computes log returns, quality-checks coverage per ticker, saves `returns.csv`. Runtime ~30 sec.
3. **`predictor.py`** — trains a LightGBM binary classifier per ticker (target: +1.5% in 5 trading days), calibrates precision threshold via walk-forward validation, sends active signals to Telegram, saves `data/signals/signals.json` and `notebooks/model_report.ipynb`. Runtime ~2 min.

## Signals

Active signal fires when `probability ≥ threshold`, where threshold is calibrated to achieve ≥58% precision on walk-forward validation (baseline ≈ 30%).

Latest signals: [`data/signals/signals.json`](data/signals/signals.json)  
Model report notebook: [`notebooks/model_report.ipynb`](notebooks/model_report.ipynb)

## Quick start

```powershell
# Clone and set up
cd market-analysis
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Configure Telegram (optional)
copy .env.example .env
# Edit .env: fill in TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID

# Run full pipeline
.venv\Scripts\python collector.py    # ~25 min
.venv\Scripts\python aggregator.py   # ~30 sec
.venv\Scripts\python predictor.py    # ~2 min
```

## Telegram setup

1. Create a bot via [@BotFather](https://t.me/BotFather) → copy the token
2. Send any message to your bot, then open `https://api.telegram.org/bot<TOKEN>/getUpdates` to find your `chat_id`
3. Copy `.env.example` → `.env` and fill in both values

## GitHub Actions (automated)

The workflow [`.github/workflows/signals.yml`](.github/workflows/signals.yml) runs the full pipeline **every hour Mon–Fri 10:00–19:00 MSK** (07:00–16:00 UTC).

Add two repository secrets (`Settings → Secrets → Actions`):
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

After each run `data/signals/signals.json` is auto-committed to the repo.

> **GitHub Actions minutes:** each run takes ~28 min. 10 runs/day × 20 trading days = ~5 600 min/month. Public repos have unlimited free minutes; private repos are limited to 2 000 min/month on the free plan.

## Tickers

| Ticker | Company |
|--------|---------|
| SBER.ME | Sberbank |
| ROSN.ME | Rosneft |
| GAZP.ME | Gazprom |

Macro features: IMOEX, Brent (BZ=F), USD/RUB (USDRUB=X), VIX, SPY.

## Project structure

```
market-analysis/
├── collector.py           # Step 1: MOEX ISS + yfinance download
├── aggregator.py          # Step 2: returns & quality report
├── predictor.py           # Step 3: LightGBM signals + Telegram + notebook
├── analyzer.py            # Optional: exploratory analysis notebook
├── requirements.txt
├── .env.example
├── .github/workflows/
│   └── signals.yml        # Hourly pipeline, Mon–Fri
├── data/
│   ├── raw/               # collector output — CSVs not tracked in git
│   ├── processed/         # aggregator output — CSVs not tracked in git
│   └── signals/
│       └── signals.json   # latest predictions (auto-committed)
└── notebooks/
    ├── market_analysis.ipynb   # exploratory analysis
    └── model_report.ipynb      # per-ticker model details
```
