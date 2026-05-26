"""
Market data aggregator — reads raw CSVs, computes returns and features,
saves to data/processed/. See CLAUDE.md for project rules.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import colorlog
import numpy as np
import pandas as pd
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
        },
    ))
    logger = colorlog.getLogger("aggregator")
    logger.addHandler(handler)
    logger.setLevel("INFO")
    return logger


log = setup_logger()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")

RAW_FILES = {
    "moex_stocks": RAW_DIR / "moex_stocks.csv",
    "moex_indices": RAW_DIR / "moex_indices.csv",
    "us_market": RAW_DIR / "us_market.csv",
    "macro": RAW_DIR / "macro.csv",
}

MAX_FFILL_DAYS = 3
MIN_TICKER_COVERAGE = 0.5  # drop dates where >50% tickers are NaN

VERDICT_GOOD_COVERAGE = 0.95
VERDICT_GOOD_GAP = 20  # MOEX has 15-day New Year holiday gaps; 5 was too strict
VERDICT_WARN_COVERAGE = 0.80
VERDICT_WARN_GAP = 40

# ---------------------------------------------------------------------------
# Step 1 — Load and flatten
# ---------------------------------------------------------------------------

def load_close(path: Path, group_name: str) -> pd.DataFrame:
    """Load a raw CSV and return a flat close-price DataFrame (date index, ticker columns).

    Handles two formats:
    - yfinance MultiIndex CSV (Price/Ticker two-row header) → extract Close level
    - MOEX ISS flat CSV (single header, ticker columns already are close prices)
    """
    log.info(f"Loading {group_name}: {path}")

    # Detect format by peeking at the two-row header
    peek = pd.read_csv(path, header=[0, 1], nrows=0)
    is_multiindex = "Close" in peek.columns.get_level_values(0)

    if is_multiindex:
        df = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
        close_cols = [(lvl0, lvl1) for lvl0, lvl1 in df.columns if lvl0 == "Close"]
        if not close_cols:
            log.warning(f"No Close column found in {path}, skipping group")
            return pd.DataFrame()
        close_df = df[close_cols].copy()
        close_df.columns = [lvl1 for _, lvl1 in close_cols]
        return close_df
    else:
        # Flat format from MOEX ISS: date index, columns are already close prices
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df


def merge_all_groups() -> pd.DataFrame:
    """Load all groups, merge on Date index."""
    frames: list[pd.DataFrame] = []
    for group_name, path in RAW_FILES.items():
        if not path.exists():
            log.warning(f"File not found, skipping: {path}")
            continue
        df = load_close(path, group_name)
        if not df.empty:
            frames.append(df)

    if not frames:
        raise RuntimeError("No data loaded from raw CSVs")

    merged = pd.concat(frames, axis=1, sort=True)
    merged.index = pd.to_datetime(merged.index)
    merged.sort_index(inplace=True)
    log.info(f"Merged shape before cleaning: {merged.shape}")
    return merged


def clean_merged(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill up to 3 days, then drop rows where >50% tickers are NaN."""
    df = df.ffill(limit=MAX_FFILL_DAYS)
    threshold = int(df.shape[1] * MIN_TICKER_COVERAGE)
    df = df.dropna(thresh=threshold)
    log.info(f"Shape after cleaning: {df.shape}")
    return df

# ---------------------------------------------------------------------------
# Step 2 — Compute returns
# ---------------------------------------------------------------------------

def compute_ticker_features(close: pd.Series) -> pd.DataFrame:
    """Compute return features for a single ticker's close series."""
    daily = close.pct_change()
    log_ret = np.log(close / close.shift(1))
    weekly = close.pct_change(5)
    monthly = close.pct_change(21)
    vol20 = daily.rolling(20).std() * np.sqrt(252)
    vol60 = daily.rolling(60).std() * np.sqrt(252)

    ticker = close.name
    return pd.DataFrame({
        f"{ticker}_close": close,
        f"{ticker}_daily_ret": daily,
        f"{ticker}_log_ret": log_ret,
        f"{ticker}_weekly_ret": weekly,
        f"{ticker}_monthly_ret": monthly,
        f"{ticker}_vol20": vol20,
        f"{ticker}_vol60": vol60,
    })


def build_returns(close_df: pd.DataFrame) -> pd.DataFrame:
    """Compute features for all tickers and concat into wide format."""
    parts: list[pd.DataFrame] = []
    for ticker in tqdm(close_df.columns, desc="Computing returns", unit="ticker"):
        try:
            feat = compute_ticker_features(close_df[ticker])
            parts.append(feat)
        except Exception as exc:
            log.warning(f"Skipping {ticker}: {exc}")

    returns = pd.concat(parts, axis=1)
    returns.index.name = "date"
    return returns

# ---------------------------------------------------------------------------
# Step 3 — Quality report
# ---------------------------------------------------------------------------

def ticker_quality(close: pd.Series, total_days: int) -> dict[str, Any]:
    valid = close.dropna()
    if valid.empty:
        return {
            "coverage_pct": 0.0,
            "max_gap_days": total_days,
            "start_date": None,
            "annualized_vol": None,
            "total_return_pct": None,
            "verdict": "poor",
        }

    coverage_pct = len(valid) / total_days

    # Longest consecutive NaN streak
    nan_mask = close.isna()
    max_gap = 0
    current_gap = 0
    for v in nan_mask:
        if v:
            current_gap += 1
            max_gap = max(max_gap, current_gap)
        else:
            current_gap = 0

    start_date = str(valid.index[0].date())

    daily = close.pct_change()
    vol = daily.rolling(20).std().iloc[-1] * np.sqrt(252)
    annualized_vol = round(float(vol), 4) if pd.notna(vol) else None

    first_valid = valid.iloc[0]
    last_valid = valid.iloc[-1]
    total_return_pct = round((last_valid / first_valid - 1) * 100, 2) if first_valid != 0 else None

    if coverage_pct >= VERDICT_GOOD_COVERAGE and max_gap <= VERDICT_GOOD_GAP:
        verdict = "good"
    elif coverage_pct >= VERDICT_WARN_COVERAGE and max_gap <= VERDICT_WARN_GAP:
        verdict = "warning"
    else:
        verdict = "poor"

    return {
        "coverage_pct": round(coverage_pct, 4),
        "max_gap_days": max_gap,
        "start_date": start_date,
        "annualized_vol": annualized_vol,
        "total_return_pct": total_return_pct,
        "verdict": verdict,
    }


def build_quality_report(close_df: pd.DataFrame) -> dict[str, Any]:
    total_days = len(close_df)
    per_ticker: dict[str, Any] = {}
    good, warning, poor = [], [], []

    for ticker in tqdm(close_df.columns, desc="Quality check", unit="ticker"):
        q = ticker_quality(close_df[ticker], total_days)
        per_ticker[ticker] = q
        if q["verdict"] == "good":
            good.append(ticker)
        elif q["verdict"] == "warning":
            warning.append(ticker)
        else:
            poor.append(ticker)

    recommendation = (
        f"{len(good)} tickers good, {len(warning)} warnings, {len(poor)} poor. "
        + ("Safe to proceed with analysis." if len(poor) == 0 else
           f"Review {len(poor)} poor-quality tickers before analysis.")
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_tickers": len(per_ticker),
        "good": good,
        "warning": warning,
        "poor": poor,
        "per_ticker": per_ticker,
        "recommendation": recommendation,
    }

# ---------------------------------------------------------------------------
# Print quality table
# ---------------------------------------------------------------------------

VERDICT_ICON = {"good": "[OK] ", "warning": "[!!] ", "poor": "[--] "}


def print_quality_table(per_ticker: dict[str, Any]) -> None:
    header = f"{'Ticker':<12} | {'Coverage':>8} | {'Max Gap':>7} | {'Vol':>6} | {'Total Return':>13} | Verdict"
    sep = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for ticker, q in per_ticker.items():
        cov = f"{q['coverage_pct']*100:.0f}%" if q["coverage_pct"] is not None else "N/A"
        gap = f"{q['max_gap_days']} days"
        vol = f"{q['annualized_vol']*100:.0f}%" if q["annualized_vol"] is not None else "N/A"
        ret = f"{q['total_return_pct']:+.0f}%" if q["total_return_pct"] is not None else "N/A"
        icon = VERDICT_ICON.get(q["verdict"], "?")
        print(f"{ticker:<12} | {cov:>8} | {gap:>7} | {vol:>6} | {ret:>13} | {icon} {q['verdict']}")
    print(sep)

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1
    raw_close = merge_all_groups()
    close_df = clean_merged(raw_close)

    # Step 2
    returns = build_returns(close_df)
    returns_path = OUT_DIR / "returns.csv"
    returns.to_csv(returns_path)
    log.info(f"Saved returns → {returns_path}  shape={returns.shape}")

    # Step 3
    report = build_quality_report(close_df)
    report_path = OUT_DIR / "quality_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"Quality report → {report_path}")

    print_quality_table(report["per_ticker"])
    print(f"\n{report['recommendation']}")
    print("Quality report saved. Run analyzer.py to proceed.")
