# market-analysis

Data pipeline: collect → aggregate → predict signals → notify Telegram.

## Project structure

```
market-analysis/
├── collector.py           # Step 1: download raw data (MOEX ISS + yfinance)
├── aggregator.py          # Step 2: compute returns & quality report
├── predictor.py           # Step 3: LightGBM signals + Telegram notify
├── analyzer.py            # Optional: full notebook analysis
├── requirements.txt
├── .env                   # TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (never commit)
├── .env.example           # template
├── .github/workflows/
│   └── daily_signals.yml  # GitHub Actions: runs pipeline Mon–Fri 19:00 MSK
├── data/
│   ├── raw/               # OUTPUT of collector — do NOT read CSVs
│   │   ├── moex_stocks.csv
│   │   ├── moex_indices.csv
│   │   ├── us_market.csv
│   │   ├── macro.csv
│   │   └── download_meta.json    # read for collector run status
│   ├── processed/         # OUTPUT of aggregator — do NOT read CSVs
│   │   ├── returns.csv
│   │   └── quality_report.json   # read for aggregator results
│   └── signals/
│       └── signals.json          # read for today's predictions
└── .venv/                 # virtual environment
```

## CRITICAL: file access rules

**Never read any `*.csv` files** — they are large (tens of MB). Use JSON files instead.

| Goal | File to read |
|------|-------------|
| Check collector results | `data/raw/download_meta.json` |
| Check aggregator results / quality | `data/processed/quality_report.json` |
| Check today's signals | `data/signals/signals.json` |
| Debug any script | read the `.py` file directly |

## Pipeline

```powershell
# Full pipeline
.venv\Scripts\python collector.py   # ~25 min (MOEX ISS pagination)
.venv\Scripts\python aggregator.py  # ~30 sec
.venv\Scripts\python predictor.py   # ~2 min (trains LightGBM + sends Telegram)
```

## Virtual environment

`.venv\` at project root.  
Activate: `.venv\Scripts\Activate.ps1`  
Install deps: `.venv\Scripts\pip install -r requirements.txt`

## Telegram setup (first time)

1. Create bot via @BotFather → get token
2. Get your chat_id: send message to bot, call `getUpdates` API
3. Copy `.env.example` → `.env`, fill in values
4. For GitHub Actions: add secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`

## Scripts are standalone — none imports another
