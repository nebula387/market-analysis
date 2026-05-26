"""
Market data collector — downloads OHLCV data and saves to CSV.
MOEX tickers: MOEX ISS open API. US/macro: yfinance.
Run once to populate data/raw/. See CLAUDE.md for project rules.
"""
from __future__ import annotations

import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import colorlog
import pandas as pd
import requests
import yfinance as yf
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger() -> colorlog.Logger:
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s%(levelname)s%(reset)s %(message)s",
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red",
        },
    ))
    logger = colorlog.getLogger("collector")
    logger.addHandler(handler)
    logger.setLevel("INFO")
    return logger


log = setup_logger()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

START_DATE = "2010-01-01"
OUTPUT_DIR = Path("data/raw")

MOEX_STOCKS = ["SBER", "GAZP", "LKOH", "VTBR", "GMKN", "YNDX", "ROSN", "NVTK", "MGNT", "MTSS"]
MOEX_INDICES = ["IMOEX", "RTSI"]

YF_GROUPS: dict[str, list[str]] = {
    "us_market": ["SPY", "QQQ", "XLF", "XLE", "GLD", "TLT", "AAPL", "MSFT", "XOM", "JPM"],
    "macro": ["USDRUB=X", "EURRUB=X", "BZ=F", "GC=F", "^VIX", "^TNX", "^GSPC"],
}

QUALITY_MIN_ROWS = 100
QUALITY_MAX_MISSING_PCT = 20.0

# ---------------------------------------------------------------------------
# MOEX ISS API
# ---------------------------------------------------------------------------

def fetch_moex_candles(ticker: str, is_index: bool = False) -> pd.DataFrame:
    """Fetch full daily history for one MOEX ticker via ISS API with pagination."""
    if is_index:
        url = f"https://iss.moex.com/iss/engines/stock/markets/index/securities/{ticker}/candles.json"
    else:
        url = f"https://iss.moex.com/iss/engines/stock/markets/shares/securities/{ticker}/candles.json"

    all_rows: list[list] = []
    start = 0
    while True:
        params = {
            "from": START_DATE,
            "till": date.today().isoformat(),
            "interval": 24,
            "start": start,
        }
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()["candles"]
        rows = data["data"]
        if not rows:
            break
        cols = data["columns"]
        all_rows.extend(rows)
        start += 100
        time.sleep(0.3)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows, columns=cols)
    df["date"] = pd.to_datetime(df["begin"]).dt.date
    df = df[["date", "close"]].rename(columns={"close": ticker + ".ME"})
    df = df.drop_duplicates("date").sort_values("date")
    return df.set_index("date")


def collect_moex(stocks: list[str], indices: list[str]) -> tuple[list[str], list[str], dict[str, int]]:
    """Download all MOEX stocks and indices via ISS API, save to separate CSVs."""
    success: list[str] = []
    failed: list[str] = []
    rows_per_group: dict[str, int] = {}

    # stocks
    stock_frames: list[pd.DataFrame] = []
    for ticker in tqdm(stocks, desc="MOEX stocks", unit="ticker"):
        df = fetch_moex_candles(ticker, is_index=False)
        if df.empty:
            log.warning(f"{ticker}: empty response, skipping")
            failed.append(ticker + ".ME")
        else:
            stock_frames.append(df)
            success.append(ticker + ".ME")

    if stock_frames:
        result = pd.concat(stock_frames, axis=1, sort=True)
        save_csv(result, OUTPUT_DIR / "moex_stocks.csv")
        rows_per_group["moex_stocks"] = len(result)
    else:
        rows_per_group["moex_stocks"] = 0
        log.warning("No MOEX stocks data saved")

    # indices
    index_frames: list[pd.DataFrame] = []
    for ticker in tqdm(indices, desc="MOEX indices", unit="ticker"):
        df = fetch_moex_candles(ticker, is_index=True)
        if df.empty:
            log.warning(f"{ticker}: empty response, skipping")
            failed.append(ticker + ".ME")
        else:
            index_frames.append(df)
            success.append(ticker + ".ME")

    if index_frames:
        result = pd.concat(index_frames, axis=1, sort=True)
        save_csv(result, OUTPUT_DIR / "moex_indices.csv")
        rows_per_group["moex_indices"] = len(result)
    else:
        rows_per_group["moex_indices"] = 0
        log.warning("No MOEX indices data saved")

    return success, failed, rows_per_group

# ---------------------------------------------------------------------------
# yfinance (US market + macro) — unchanged
# ---------------------------------------------------------------------------

def download_group(group_name: str, tickers: list[str]) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    """Download one yfinance group; returns (df, success_list, failed_list)."""
    log.info(f"Downloading group: {group_name} ({len(tickers)} tickers)")

    success: list[str] = []
    failed: list[str] = []

    with tqdm(total=len(tickers), desc=group_name, unit="ticker") as pbar:
        df = yf.download(
            tickers,
            start=START_DATE,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        pbar.update(len(tickers))

    if df is None or df.empty:
        log.warning(f"No data returned for group {group_name}")
        failed = tickers[:]
        return None, success, failed

    if isinstance(df.columns, pd.MultiIndex):
        available = df["Close"].columns.tolist() if "Close" in df.columns.get_level_values(0) else []
    else:
        available = tickers

    for t in tickers:
        if t in available:
            close_col = ("Close", t) if isinstance(df.columns, pd.MultiIndex) else "Close"
            if close_col in df.columns and df[close_col].notna().any():
                success.append(t)
            else:
                failed.append(t)
        else:
            failed.append(t)

    if failed:
        log.warning(f"Failed tickers in {group_name}: {failed}")

    return df, success, failed

# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------

def quality_check(df: pd.DataFrame, tickers: list[str]) -> list[dict[str, Any]]:
    """Quality check for yfinance MultiIndex DataFrames."""
    warnings: list[dict[str, Any]] = []
    if df is None or df.empty:
        return warnings

    for ticker in tickers:
        if isinstance(df.columns, pd.MultiIndex):
            if ("Close", ticker) not in df.columns:
                continue
            col = df["Close"][ticker]
        else:
            col = df.get("Close", pd.Series(dtype=float))

        total = len(col)
        missing = col.isna().sum()
        missing_pct = (missing / total * 100) if total > 0 else 100.0

        reasons: list[str] = []
        if total < QUALITY_MIN_ROWS:
            reasons.append(f"rows={total} < {QUALITY_MIN_ROWS}")
        if missing_pct > QUALITY_MAX_MISSING_PCT:
            reasons.append(f"missing={missing_pct:.1f}% > {QUALITY_MAX_MISSING_PCT}%")

        if reasons:
            warnings.append({"ticker": ticker, "reasons": reasons})
            log.warning(f"Quality flag [{ticker}]: {', '.join(reasons)}")

    return warnings


def quality_check_flat(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Quality check for flat MOEX ISS DataFrames (date index, ticker columns)."""
    warnings: list[dict[str, Any]] = []
    if df is None or df.empty:
        return warnings

    for col in df.columns:
        total = len(df)
        missing = int(df[col].isna().sum())
        missing_pct = (missing / total * 100) if total > 0 else 100.0

        reasons: list[str] = []
        if total < QUALITY_MIN_ROWS:
            reasons.append(f"rows={total} < {QUALITY_MIN_ROWS}")
        if missing_pct > QUALITY_MAX_MISSING_PCT:
            reasons.append(f"missing={missing_pct:.1f}% > {QUALITY_MAX_MISSING_PCT}%")

        if reasons:
            warnings.append({"ticker": col, "reasons": reasons})
            log.warning(f"Quality flag [{col}]: {', '.join(reasons)}")

    return warnings

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    log.info(f"Saved {len(df):,} rows → {path}")


def build_meta(
    rows_per_group: dict[str, int],
    tickers_success: list[str],
    tickers_failed: list[str],
    quality_warnings: list[dict[str, Any]],
    date_range: dict[str, str],
) -> dict[str, Any]:
    return {
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "tickers_success": tickers_success,
        "tickers_failed": tickers_failed,
        "rows_per_group": rows_per_group,
        "date_range": date_range,
        "quality_warnings": quality_warnings,
    }

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_success: list[str] = []
    all_failed: list[str] = []
    all_warnings: list[dict[str, Any]] = []
    rows_per_group: dict[str, int] = {}
    date_start: str = START_DATE
    date_end: str = ""

    # --- MOEX via ISS API ---
    moex_success, moex_failed, moex_rows = collect_moex(MOEX_STOCKS, MOEX_INDICES)
    all_success.extend(moex_success)
    all_failed.extend(moex_failed)
    rows_per_group.update(moex_rows)

    for fname in ("moex_stocks.csv", "moex_indices.csv"):
        fpath = OUTPUT_DIR / fname
        if fpath.exists():
            df_flat = pd.read_csv(fpath, index_col=0, parse_dates=True)
            if not df_flat.empty:
                all_warnings.extend(quality_check_flat(df_flat))
                if not date_end and len(df_flat.index) > 0:
                    date_end = str(df_flat.index[-1].date())

    # --- US + Macro via yfinance ---
    for group_name, tickers in YF_GROUPS.items():
        df, success, failed = download_group(group_name, tickers)
        all_success.extend(success)
        all_failed.extend(failed)

        if df is not None and not df.empty:
            rows_per_group[group_name] = len(df)
            if not date_end and len(df.index) > 0:
                date_end = str(df.index[-1].date())
            all_warnings.extend(quality_check(df, success))
            save_csv(df, OUTPUT_DIR / f"{group_name}.csv")
        else:
            rows_per_group[group_name] = 0
            all_failed.extend([t for t in tickers if t not in failed])

    meta = build_meta(
        rows_per_group=rows_per_group,
        tickers_success=all_success,
        tickers_failed=all_failed,
        quality_warnings=all_warnings,
        date_range={"start": date_start, "end": date_end},
    )

    meta_path = OUTPUT_DIR / "download_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"Metadata → {meta_path}")

    log.info(
        f"Done. Success: {len(all_success)} tickers, "
        f"Failed: {len(all_failed)}, "
        f"Warnings: {len(all_warnings)}"
    )
