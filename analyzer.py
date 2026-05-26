"""
Market data analyzer — reads data/processed/, runs 5 analysis modules,
outputs notebooks/market_analysis.ipynb.
Does NOT import collector.py or aggregator.py.
See CLAUDE.md for project rules.
"""
from __future__ import annotations

import base64
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import colorlog
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import nbformat
from matplotlib.figure import Figure
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger() -> colorlog.Logger:
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s%(levelname)s%(reset)s %(message)s",
        log_colors={"DEBUG": "cyan", "INFO": "green", "WARNING": "yellow", "ERROR": "red"},
    ))
    logger = colorlog.getLogger("analyzer")
    logger.addHandler(handler)
    logger.setLevel("INFO")
    return logger

log = setup_logger()

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------

PROCESSED_DIR = Path("data/processed")
RETURNS_CSV    = PROCESSED_DIR / "returns.csv"
QUALITY_REPORT = PROCESSED_DIR / "quality_report.json"
NOTEBOOKS_DIR  = Path("notebooks")

MOEX_INDEX_NAMES: set[str] = {"IMOEX.ME", "RTSI.ME"}

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# NotebookBuilder
# ---------------------------------------------------------------------------

class NotebookBuilder:
    """Stateful builder that assembles an nbformat v4 notebook."""

    def __init__(self) -> None:
        self.nb = nbformat.v4.new_notebook()
        self.cells: list = []

    def md(self, text: str) -> None:
        self.cells.append(nbformat.v4.new_markdown_cell(text))

    def fig(self, figure: Figure, title: str = "") -> None:
        """Serialize figure to base64 PNG and embed as display_data output cell."""
        buf = io.BytesIO()
        figure.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(figure)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")
        output = nbformat.v4.new_output(
            output_type="display_data",
            data={"image/png": b64, "text/plain": title or "<Figure>"},
            metadata={"image/png": {"width": 900}},
        )
        cell = nbformat.v4.new_code_cell(source=f"# {title}" if title else "# Figure")
        cell["outputs"] = [output]
        self.cells.append(cell)

    def table(self, df: pd.DataFrame, title: str = "") -> None:
        """Embed DataFrame as text/plain output cell."""
        output = nbformat.v4.new_output(
            output_type="stream",
            name="stdout",
            text=df.to_string(),
        )
        cell = nbformat.v4.new_code_cell(source=f"# {title}" if title else "# Table")
        cell["outputs"] = [output]
        self.cells.append(cell)

    def callout(self, text: str) -> None:
        self.cells.append(nbformat.v4.new_markdown_cell(f"> **Note:** {text}"))

    def save(self, path: Path) -> None:
        self.nb["cells"] = self.cells
        path.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(self.nb, str(path))

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data() -> tuple[pd.DataFrame, dict, list[str], list[str]]:
    """Load returns.csv filtered to usable tickers. Returns (ret_df, report, usable, poor)."""
    with open(QUALITY_REPORT, encoding="utf-8") as f:
        report = json.load(f)

    usable: list[str] = report["good"] + report["warning"]
    poor: list[str]   = report["poor"]

    if len(usable) < 5:
        print(f"ERROR: only {len(usable)} usable tickers (need ≥ 5)", file=sys.stderr)
        sys.exit(1)

    ret_df = pd.read_csv(RETURNS_CSV, index_col=0, parse_dates=True)
    keep = [c for c in ret_df.columns if any(c.startswith(t + "_") for t in usable)]
    ret_df = ret_df[keep]

    log.info(f"Loaded {len(ret_df)} rows, {len(ret_df.columns)} cols, {len(usable)} tickers")
    return ret_df, report, usable, poor

# ---------------------------------------------------------------------------
# Analysis 1 — Correlation
# ---------------------------------------------------------------------------

def correlation_analysis(ret_df: pd.DataFrame) -> tuple[Figure, str]:
    """4 Pearson correlation heatmaps. Returns (figure, callout_text)."""
    daily_cols = [c for c in ret_df.columns if c.endswith("_daily_ret")]

    periods: dict[str, pd.DataFrame] = {
        "Full Period":   ret_df[daily_cols],
        "Pre-2022":      ret_df.loc[:"2021-12-31", daily_cols],
        "Post-2022":     ret_df.loc["2022-01-01":, daily_cols],
        "Crisis 2020":   ret_df.loc["2020-01-01":"2020-12-31", daily_cols],
    }

    fig, axes = plt.subplots(2, 2, figsize=(22, 18))
    corr_pre: pd.DataFrame | None = None
    corr_post: pd.DataFrame | None = None

    for ax, (title, df) in zip(axes.flat, periods.items()):
        df_clean = df.dropna(how="all", axis=1).dropna()
        if df_clean.empty:
            ax.set_title(f"{title} — no data")
            continue
        corr = df_clean.corr()
        if title == "Pre-2022":
            corr_pre = corr
        elif title == "Post-2022":
            corr_post = corr

        labels = [c.replace("_daily_ret", "") for c in corr.columns]
        sns.heatmap(
            corr, ax=ax, cmap="RdBu_r", vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 6},
            xticklabels=labels, yticklabels=labels,
            square=True, linewidths=0.3,
        )
        ax.set_title(f"{title}  (n={len(corr.columns)})", fontsize=12, pad=10)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.tick_params(axis="y", rotation=0, labelsize=7)

    fig.suptitle("Correlation Structure: MOEX + US Markets", fontsize=15, y=1.01)
    fig.tight_layout()

    callout = "Correlation shown for 4 periods: full, pre-2022, post-2022, crisis 2020."
    if corr_pre is not None and corr_post is not None:
        shared = corr_pre.index.intersection(corr_post.index)
        delta = (corr_post.loc[shared, shared] - corr_pre.loc[shared, shared]).abs()
        pairs: list[tuple[str, str, float]] = []
        idx = list(shared)
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                pairs.append((
                    idx[i].replace("_daily_ret", ""),
                    idx[j].replace("_daily_ret", ""),
                    float(delta.iloc[i, j]),
                ))
        pairs.sort(key=lambda x: x[2], reverse=True)
        lines = [f"{a}/{b} (Δr={d:.2f})" for a, b, d in pairs[:3]]
        callout = f"Largest correlation shifts pre→post 2022: {'; '.join(lines)}"

    return fig, callout

# ---------------------------------------------------------------------------
# Analysis 2 — Lead-Lag
# ---------------------------------------------------------------------------

def lead_lag_analysis(
    ret_df: pd.DataFrame,
    target: str = "IMOEX.ME",
    max_lag: int = 10,
) -> tuple[Figure, str]:
    """Cross-correlograms for all tickers vs target. Returns (figure, callout_text)."""
    target_col = f"{target}_daily_ret"
    if target_col not in ret_df.columns:
        log.warning(f"Target column {target_col} not found")
        return plt.figure(), f"{target} not available"

    target_s = ret_df[target_col]
    candidates = sorted({
        c.replace("_daily_ret", "")
        for c in ret_df.columns
        if c.endswith("_daily_ret") and c != target_col
    })

    lags = list(range(-max_lag, max_lag + 1))
    # results: ticker → (rs_list, best_lag, best_r)
    results: dict[str, tuple[list[float], int, float]] = {}

    for ticker in tqdm(candidates, desc="Lead-lag", unit="ticker"):
        col = f"{ticker}_daily_ret"
        if col not in ret_df.columns:
            continue
        s = ret_df[col]
        rs: list[float] = []
        for lag in lags:
            # lag > 0: s.shift(lag) uses ticker's past values → ticker leads target
            pair = pd.concat([target_s, s.shift(lag)], axis=1).dropna()
            r = float(pair.iloc[:, 0].corr(pair.iloc[:, 1])) if len(pair) > 30 else 0.0
            rs.append(r if pd.notna(r) else 0.0)
        best_idx = int(np.argmax(np.abs(rs)))
        results[ticker] = (rs, lags[best_idx], rs[best_idx])

    n = len(results)
    ncols = 4
    nrows = max(1, (n + ncols - 1) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 3))
    axes_flat = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax, (ticker, (rs, best_lag, best_r)) in zip(axes_flat, results.items()):
        colors = ["#aaaaaa"] * len(lags)
        colors[lags.index(best_lag)] = "#e74c3c"
        ax.bar(lags, rs, color=colors, width=0.8)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(ticker, fontsize=9, pad=3)
        ax.set_ylim(-0.8, 0.8)
        ax.tick_params(labelsize=7)
        if best_lag < 0:
            label = f"leads {abs(best_lag)}d (r={best_r:.2f})"
        elif best_lag > 0:
            label = f"lags {best_lag}d (r={best_r:.2f})"
        else:
            label = f"sync (r={best_r:.2f})"
        ax.set_xlabel(label, fontsize=7)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle(f"Lead-Lag vs {target} (±{max_lag} days)", fontsize=13)
    fig.tight_layout()

    top2 = sorted(results.items(), key=lambda x: abs(x[1][2]), reverse=True)[:2]
    lines = []
    for ticker, (_, bl, br) in top2:
        d = "leads" if bl < 0 else ("lags" if bl > 0 else "syncs with")
        lines.append(f"{ticker} {d} {target} by {abs(bl)}d (r={br:.2f})")
    callout = "; ".join(lines) if lines else "No strong lead-lag relationships found."

    return fig, callout

# ---------------------------------------------------------------------------
# Analysis 3 — Factor Decomposition
# ---------------------------------------------------------------------------

def factor_decomposition(
    ret_df: pd.DataFrame,
    moex_stocks: list[str],
) -> tuple[Figure, pd.DataFrame, str]:
    """OLS factor model for MOEX stocks. Returns (figure, coeff_df, callout_text)."""
    factors: dict[str, str] = {
        "Market":   "IMOEX.ME_daily_ret",
        "Oil":      "BZ=F_daily_ret",
        "FX":       "USDRUB=X_daily_ret",
        "Fear/VIX": "^VIX_daily_ret",
    }
    factor_cols = [v for v in factors.values() if v in ret_df.columns]
    if len(factor_cols) < 2:
        log.warning("Too few factor columns available")
        return plt.figure(), pd.DataFrame(), "Insufficient factor data."

    factor_names = [k for k, v in factors.items() if v in ret_df.columns]
    rows: list[dict[str, Any]] = []

    for ticker in tqdm(moex_stocks, desc="Factor OLS", unit="ticker"):
        col = f"{ticker}_daily_ret"
        if col not in ret_df.columns:
            continue
        data = ret_df[[col] + factor_cols].dropna()
        if len(data) < 100:
            log.warning(f"{ticker}: only {len(data)} rows, skipping")
            continue
        y = data[col]
        X = sm.add_constant(data[factor_cols])
        try:
            model = sm.OLS(y, X).fit()
        except Exception as exc:
            log.warning(f"{ticker}: OLS failed: {exc}")
            continue

        row: dict[str, Any] = {
            "ticker": ticker,
            "r_squared": round(model.rsquared, 4),
            "residual_vol": round(float(np.std(model.resid) * np.sqrt(252)), 4),
        }
        for fname, fcol in zip(factor_names, factor_cols):
            row[f"beta_{fname}"] = round(float(model.params.get(fcol, np.nan)), 4)

        # Approximate R² contribution: |beta_i * corr(factor_i, y)| / Σ|..| * R²
        weights = [abs(model.params.get(fc, 0.0) * float(data[fc].corr(y))) for fc in factor_cols]
        wsum = sum(weights) or 1.0
        for fname, w in zip(factor_names, weights):
            row[f"r2_{fname}"] = round(w / wsum * model.rsquared, 4)

        rows.append(row)

    if not rows:
        log.warning("No factor decomposition results computed")
        return plt.figure(), pd.DataFrame(), "Factor decomposition failed — insufficient data."

    coeff_df = pd.DataFrame(rows).set_index("ticker")

    r2_cols   = [c for c in coeff_df.columns if c.startswith("r2_")]
    f_labels  = [c.replace("r2_", "") for c in r2_cols]
    colors    = ["#3498db", "#e67e22", "#2ecc71", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(12, max(6, len(coeff_df) * 0.75)))
    left = np.zeros(len(coeff_df))
    for col, label, color in zip(r2_cols, f_labels, colors):
        vals = coeff_df[col].values
        ax.barh(coeff_df.index, vals, left=left, color=color, label=label)
        left += vals

    ax.set_xlabel("R² contribution by factor")
    ax.set_title("Factor R² Decomposition — MOEX Stocks (OLS)")
    ax.legend(loc="lower right")
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()

    best_r2 = coeff_df["r_squared"].idxmax()
    callout_parts = [f"Highest R²: {best_r2} ({coeff_df.loc[best_r2, 'r_squared']:.0%})"]

    oil_col = next((c for c in coeff_df.columns if c.startswith("beta_Oil")), None)
    fx_col  = next((c for c in coeff_df.columns if c.startswith("beta_FX")), None)
    if oil_col:
        oil_max = coeff_df[oil_col].abs().idxmax()
        callout_parts.append(f"Most oil-sensitive: {oil_max} (β={coeff_df.loc[oil_max, oil_col]:.2f})")
    if fx_col:
        fx_max = coeff_df[fx_col].abs().idxmax()
        callout_parts.append(f"Most FX-sensitive: {fx_max} (β={coeff_df.loc[fx_max, fx_col]:.2f})")

    return fig, coeff_df, ". ".join(callout_parts) + "."

# ---------------------------------------------------------------------------
# Analysis 4 — Regime Analysis
# ---------------------------------------------------------------------------

def regime_analysis(
    ret_df: pd.DataFrame,
    moex_stocks: list[str],
) -> tuple[Figure, str]:
    """Regime analysis based on IMOEX 63-day rolling return. Returns (figure, callout_text)."""
    close_col = "IMOEX.ME_close"
    if close_col not in ret_df.columns:
        log.warning(f"{close_col} not found")
        return plt.figure(), "IMOEX.ME_close not available"

    rolling_3m = ret_df[close_col].pct_change(63)
    regime = pd.Series("sideways", index=ret_df.index, dtype=str)
    regime[rolling_3m >  0.05] = "bull"
    regime[rolling_3m < -0.05] = "bear"

    means:   dict[str, dict[str, float]] = {}
    sharpes: dict[str, dict[str, float]] = {}

    for ticker in moex_stocks:
        col = f"{ticker}_daily_ret"
        if col not in ret_df.columns:
            continue
        means[ticker]   = {}
        sharpes[ticker] = {}
        for r_name in ("bull", "bear", "sideways"):
            subset = ret_df.loc[regime == r_name, col].dropna()
            if len(subset) < 20:
                means[ticker][r_name]   = float("nan")
                sharpes[ticker][r_name] = float("nan")
            else:
                m = float(subset.mean()) * 252
                s = float(subset.std())  * np.sqrt(252)
                means[ticker][r_name]   = round(m, 4)
                sharpes[ticker][r_name] = round(m / s if s > 0 else 0.0, 3)

    if not means:
        return plt.figure(), "No regime data computed."

    tickers_list = list(means.keys())
    x     = np.arange(len(tickers_list))
    width = 0.25
    r_colors = {"bull": "#27ae60", "bear": "#e74c3c", "sideways": "#95a5a6"}

    fig = plt.figure(figsize=(max(14, len(tickers_list) * 1.2), 10))
    ax_bar   = fig.add_axes([0.07, 0.42, 0.90, 0.52])
    ax_table = fig.add_axes([0.07, 0.02, 0.90, 0.35])

    for i, r_name in enumerate(("bull", "bear", "sideways")):
        vals = [means.get(t, {}).get(r_name, float("nan")) for t in tickers_list]
        ax_bar.bar(x + i * width, vals, width, label=r_name,
                   color=r_colors[r_name], alpha=0.85)

    ax_bar.axhline(0, color="black", linewidth=0.5)
    ax_bar.set_xticks(x + width)
    ax_bar.set_xticklabels(tickers_list, rotation=30, ha="right", fontsize=9)
    ax_bar.set_ylabel("Annualized Mean Return")
    ax_bar.set_title("Mean Annualized Return by Market Regime (IMOEX 63-day rolling)")
    ax_bar.legend()

    ax_table.axis("off")
    table_data = [
        [t] + [
            f"{sharpes.get(t, {}).get(r, float('nan')):.2f}"
            if pd.notna(sharpes.get(t, {}).get(r, float("nan"))) else "N/A"
            for r in ("bull", "bear", "sideways")
        ]
        for t in tickers_list
    ]
    col_labels = ["Ticker", "Bull Sharpe", "Bear Sharpe", "Sideways Sharpe"]
    tbl = ax_table.table(cellText=table_data, colLabels=col_labels,
                         loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.auto_set_column_width(list(range(len(col_labels))))
    ax_table.set_title("Sharpe Ratio per Regime", fontsize=10, pad=4)

    best_bull = max(tickers_list, key=lambda t: means[t].get("bull", float("-inf")) or float("-inf"))
    best_bear = max(tickers_list, key=lambda t: means[t].get("bear", float("-inf")) or float("-inf"))
    callout = (
        f"Best bull-market return: {best_bull} ({(means[best_bull].get('bull', 0) or 0)*100:.1f}% ann.). "
        f"Least hurt in bear: {best_bear} ({(means[best_bear].get('bear', 0) or 0)*100:.1f}% ann.)."
    )

    return fig, callout

# ---------------------------------------------------------------------------
# Analysis 5 — US-Russia Link
# ---------------------------------------------------------------------------

def us_russia_link(ret_df: pd.DataFrame) -> tuple[Figure, str]:
    """Rolling 90-day SPY-IMOEX and VIX-SBER correlations. Returns (figure, callout_text)."""
    required = ["SPY_daily_ret", "IMOEX.ME_daily_ret", "^VIX_daily_ret", "SBER.ME_daily_ret"]
    missing = [c for c in required if c not in ret_df.columns]
    if missing:
        log.warning(f"Missing columns: {missing}")
        return plt.figure(), f"Missing data: {missing}"

    window = 90
    corr_spy_imoex = ret_df["SPY_daily_ret"].rolling(window).corr(ret_df["IMOEX.ME_daily_ret"])
    corr_vix_sber  = -ret_df["^VIX_daily_ret"].rolling(window).corr(ret_df["SBER.ME_daily_ret"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    for ax, series, title, color in [
        (ax1, corr_spy_imoex, "SPY vs IMOEX.ME (90-day rolling r)", "#2980b9"),
        (ax2, corr_vix_sber,  "^VIX vs SBER.ME — inverted (90-day rolling −r)", "#c0392b"),
    ]:
        breakdown = series.abs() < 0.2
        ax.plot(series.index, series, color=color, linewidth=1.0)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.fill_between(series.index, -1, 1, where=breakdown,
                        color="red", alpha=0.10, label="|r| < 0.2")
        ax.set_ylim(-1, 1)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Correlation")
        ax.legend(fontsize=8)

    fig.suptitle("Russia–US Market Link (Rolling Correlations)", fontsize=13)
    fig.tight_layout()

    # Find longest breakdown in SPY-IMOEX
    bd = corr_spy_imoex.abs() < 0.2
    bd = bd.dropna()
    longest_start, longest_len = None, 0
    cur_start, cur_len = None, 0
    for idx, val in bd.items():
        if val:
            cur_start = cur_start or idx
            cur_len += 1
            if cur_len > longest_len:
                longest_len, longest_start = cur_len, cur_start
        else:
            cur_start, cur_len = None, 0

    if longest_start is not None:
        ls = str(longest_start.date()) if hasattr(longest_start, "date") else str(longest_start)
        callout = f"Longest SPY-IMOEX breakdown (|r|<0.2): ~{longest_len} trading days from {ls}."
    else:
        callout = "No extended correlation breakdown detected."

    return fig, callout

# ---------------------------------------------------------------------------
# Auto conclusions
# ---------------------------------------------------------------------------

def auto_conclusions(factor_df: pd.DataFrame, lead_lag_callout: str) -> str:
    lines = ["## Conclusions & Next Steps\n"]

    if not factor_df.empty and "r_squared" in factor_df.columns:
        top3 = factor_df["r_squared"].nlargest(3)
        entries = [f"{t} ({v:.0%})" for t, v in top3.items()]
        lines.append(f"**Top predictable stocks (R²):** {', '.join(entries)}\n")
        best = top3.index[0]
        lines.append(f"**Recommended for modeling:** {best} — highest systematic R²\n")
    else:
        lines.append("**Factor model:** insufficient data.\n")

    lines.append(f"**Strongest lead-lag signal:** {lead_lag_callout}\n")
    lines.append(
        "\n*Refresh pipeline: `collector.py` → `aggregator.py` → `analyzer.py`*"
    )
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    ret_df, report, usable, poor = load_data()

    moex_stocks = [t for t in usable if t.endswith(".ME") and t not in MOEX_INDEX_NAMES]
    date_range  = f"{ret_df.index[0].date()} → {ret_df.index[-1].date()}"
    timestamp   = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    nb = NotebookBuilder()

    # Header
    nb.md(
        f"# Market Structure Analysis: MOEX + US\n\n"
        f"*Generated {timestamp} | {len(usable)} tickers | {date_range}*"
    )

    # Data Quality Summary
    nb.md("## Data Quality Summary")
    q_rows = [
        {
            "Ticker":   t,
            "Coverage": f"{v['coverage_pct']*100:.1f}%",
            "Max Gap":  f"{v['max_gap_days']}d",
            "Verdict":  v["verdict"],
        }
        for t, v in report["per_ticker"].items()
    ]
    nb.table(pd.DataFrame(q_rows).set_index("Ticker"), "Quality Summary")
    nb.callout(
        f"Excluded (poor quality): {', '.join(poor) if poor else 'none'}. "
        f"Analysis uses {len(usable)} tickers."
    )

    # 1. Correlation
    log.info("Running correlation analysis...")
    nb.md("## 1. Correlation Structure")
    fig1, callout1 = correlation_analysis(ret_df)
    nb.fig(fig1, "Correlation matrices — 4 time windows")
    nb.callout(callout1)

    # 2. Lead-Lag
    log.info("Running lead-lag analysis...")
    nb.md("## 2. Lead-Lag Relationships")
    fig2, callout2 = lead_lag_analysis(ret_df)
    nb.fig(fig2, "Lead-lag cross-correlograms vs IMOEX.ME")
    nb.callout(callout2)

    # 3. Factor Decomposition
    log.info("Running factor decomposition...")
    nb.md("## 3. Factor Decomposition")
    fig3, coeff_df, callout3 = factor_decomposition(ret_df, moex_stocks)
    nb.fig(fig3, "OLS factor R² decomposition")
    nb.table(coeff_df.round(4), "Factor coefficients")
    nb.callout(callout3)

    # 4. Regime Analysis
    log.info("Running regime analysis...")
    nb.md("## 4. Market Regimes")
    fig4, callout4 = regime_analysis(ret_df, moex_stocks)
    nb.fig(fig4, "Returns and Sharpe by market regime")
    nb.callout(callout4)

    # 5. US-Russia Link
    log.info("Running US-Russia link analysis...")
    nb.md("## 5. Russia-US Market Link")
    fig5, callout5 = us_russia_link(ret_df)
    nb.fig(fig5, "Rolling 90-day correlations")
    nb.callout(callout5)

    # Conclusions
    nb.md(auto_conclusions(coeff_df, callout2))

    out_path = NOTEBOOKS_DIR / "market_analysis.ipynb"
    nb.save(out_path)
    log.info(f"Notebook → {out_path}")
    print("Notebook saved. Open in Jupyter or view on GitHub.")


if __name__ == "__main__":
    main()
