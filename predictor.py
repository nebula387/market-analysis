"""
MOEX signal predictor — trains LightGBM per ticker (UP + DOWN models),
generates directional signals, notifies via Telegram, saves signals.json
and notebooks/model_report.ipynb.
Run: python predictor.py
Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (from .env or environment)
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import colorlog
import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from dotenv import load_dotenv
from matplotlib.figure import Figure
from sklearn.model_selection import TimeSeriesSplit

load_dotenv()
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger() -> colorlog.Logger:
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s%(levelname)s%(reset)s %(message)s",
        log_colors={"DEBUG": "cyan", "INFO": "green", "WARNING": "yellow", "ERROR": "red"},
    ))
    logger = colorlog.getLogger("predictor")
    logger.addHandler(handler)
    logger.setLevel("INFO")
    return logger

log = setup_logger()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TICKERS       = ["SBER.ME", "ROSN.ME", "GAZP.ME"]  # top-3 by factor R²
HORIZON       = 5                                    # predict N days ahead
TARGET_GAIN   = 0.015                                # ±1.5% threshold
PREC_TARGET   = 0.58                                 # target precision (58%+ vs ~30% baseline)
TRAIN_START   = "2022-01-01"                         # post-sanctions regime
TRAIN_YEARS   = 4

RETURNS_CSV    = Path("data/processed/returns.csv")
SIGNALS_DIR    = Path("data/signals")
NOTEBOOKS_DIR  = Path("notebooks")
MODEL_CACHE_DIR = Path("model_cache")

MACRO_TICKERS = ["IMOEX.ME", "BZ=F", "USDRUB=X", "^VIX", "SPY"]

LGB_PARAMS: dict[str, Any] = {
    "n_estimators":      500,
    "learning_rate":     0.03,
    "max_depth":         4,
    "num_leaves":        15,
    "min_child_samples": 30,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "class_weight":      "balanced",
    "random_state":      42,
    "verbosity":         -1,
    "n_jobs":            -1,
}

# ---------------------------------------------------------------------------
# NotebookBuilder
# ---------------------------------------------------------------------------

class NotebookBuilder:
    def __init__(self) -> None:
        self.nb = nbformat.v4.new_notebook()
        self.cells: list = []

    def md(self, text: str) -> None:
        self.cells.append(nbformat.v4.new_markdown_cell(text))

    def fig(self, figure: Figure, title: str = "") -> None:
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
        output = nbformat.v4.new_output(
            output_type="stream", name="stdout", text=df.to_string(),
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
# Feature engineering
# ---------------------------------------------------------------------------

def _safe_name(col: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.]+", "_", col)


def make_features(
    ret_df: pd.DataFrame, ticker: str
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build feature matrix X, y_up (price > +TARGET_GAIN), y_down (price < -TARGET_GAIN).

    Both targets are binary, no lookahead.
    """
    close_col = f"{ticker}_close"
    daily_col = f"{ticker}_daily_ret"

    fwd_ret = ret_df[close_col].pct_change(HORIZON).shift(-HORIZON)
    y_up   = (fwd_ret >  TARGET_GAIN).astype(int)
    y_down = (fwd_ret < -TARGET_GAIN).astype(int)

    feat: dict[str, pd.Series] = {}

    for lag in range(1, 6):
        feat[f"own_ret_lag{lag}"] = ret_df[daily_col].shift(lag)

    feat["own_weekly_ret"]  = ret_df[f"{ticker}_weekly_ret"].shift(1)
    feat["own_monthly_ret"] = ret_df[f"{ticker}_monthly_ret"].shift(1)
    feat["own_vol20"]       = ret_df[f"{ticker}_vol20"].shift(1)
    feat["own_vol60"]       = ret_df[f"{ticker}_vol60"].shift(1)
    feat["own_vol_ratio"]   = feat["own_vol20"] / feat["own_vol60"].replace(0, np.nan)

    vol20     = ret_df[f"{ticker}_vol20"]
    roll_mean = vol20.rolling(90).mean()
    roll_std  = vol20.rolling(90).std().replace(0, np.nan)
    feat["own_vol_zscore"] = ((vol20 - roll_mean) / roll_std).shift(1)

    for mticker in MACRO_TICKERS:
        mcol = f"{mticker}_daily_ret"
        if mcol not in ret_df.columns:
            continue
        safe = _safe_name(mticker)
        for lag in range(1, 4):
            feat[f"macro_{safe}_lag{lag}"] = ret_df[mcol].shift(lag)

    imoex_close = "IMOEX.ME_close"
    if imoex_close in ret_df.columns:
        roll3m = ret_df[imoex_close].pct_change(63).shift(1)
        feat["regime_bull"]  = (roll3m >  0.05).astype(float)
        feat["regime_bear"]  = (roll3m < -0.05).astype(float)
        feat["imoex_3m_ret"] = roll3m

    X = pd.DataFrame(feat, index=ret_df.index)
    X = X.loc[X.index.intersection(y_up.index)]
    y_up   = y_up.loc[X.index]
    y_down = y_down.loc[X.index]

    if ticker.endswith(".ME"):
        X      = X[X.index >= TRAIN_START]
        y_up   = y_up[X.index]
        y_down = y_down[X.index]

    valid = (
        X.dropna().index
        .intersection(y_up.dropna().index)
        .intersection(y_down.dropna().index)
    )
    return X.loc[valid], y_up.loc[valid], y_down.loc[valid]

# ---------------------------------------------------------------------------
# Threshold calibration
# ---------------------------------------------------------------------------

def calibrate_threshold(
    y_true: np.ndarray, probas: np.ndarray, target_prec: float = PREC_TARGET
) -> tuple[float, float]:
    best_thr, best_prec = 0.80, 0.0
    for thr in np.arange(0.50, 0.92, 0.02):
        mask = probas >= thr
        if mask.sum() < 10:
            continue
        prec = float(y_true[mask].mean())
        if prec >= target_prec:
            return round(float(thr), 2), round(prec, 4)
        if prec > best_prec:
            best_prec = prec
            best_thr = float(thr)
    return round(best_thr, 2), round(best_prec, 4)

# ---------------------------------------------------------------------------
# Walk-forward validation
# ---------------------------------------------------------------------------

def walk_forward_eval(
    X: pd.DataFrame, y: pd.Series, label: str = ""
) -> tuple[float, float, list[dict], pd.DataFrame]:
    """Walk-forward validation.

    Returns: (threshold, val_precision, fold_results, prec_curve_df)
    prec_curve_df: index=threshold, cols=[precision, signal_rate]
    """
    tscv = TimeSeriesSplit(n_splits=2, test_size=200)
    fold_store: list[tuple[np.ndarray, np.ndarray]] = []
    fold_meta:  list[dict] = []

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        if y_tr.sum() < 20:
            continue

        model = lgb.LGBMClassifier(**LGB_PARAMS)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_te, y_te)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
        )
        probas = model.predict_proba(X_te)[:, 1]
        fold_store.append((y_te.values, probas))
        fold_meta.append({
            "Fold":         fold_idx + 1,
            "Train rows":   len(train_idx),
            "Test rows":    len(test_idx),
            "Train period": f"{X.iloc[train_idx[0]].name.date()} -> {X.iloc[train_idx[-1]].name.date()}",
            "Test period":  f"{X.iloc[test_idx[0]].name.date()} -> {X.iloc[test_idx[-1]].name.date()}",
            "Pos rate test": f"{y_te.mean():.1%}",
        })

    if not fold_store:
        empty = pd.DataFrame(
            {"precision": [np.nan], "signal_rate": [0.0]},
            index=pd.Index([0.5], name="threshold"),
        )
        return 0.75, 0.0, [], empty

    y_all = np.concatenate([s[0] for s in fold_store])
    p_all = np.concatenate([s[1] for s in fold_store])

    threshold, val_prec = calibrate_threshold(y_all, p_all)

    for meta, (y_te, probas) in zip(fold_meta, fold_store):
        mask = probas >= threshold
        meta["Precision@thr"] = f"{y_te[mask].mean():.2f}" if mask.sum() > 0 else "--"
        meta["Signal rate"]   = f"{mask.mean():.1%}"
        meta["# Signals"]     = int(mask.sum())

    rows = []
    for thr in np.arange(0.40, 0.93, 0.02):
        mask = p_all >= thr
        rows.append({
            "threshold":   round(float(thr), 2),
            "precision":   float(y_all[mask].mean()) if mask.sum() >= 5 else np.nan,
            "signal_rate": float(mask.mean()),
        })
    prec_curve = pd.DataFrame(rows).set_index("threshold")

    tag = f" [{label}]" if label else ""
    log.info(f"  walk-forward{tag}: thr={threshold} prec={val_prec:.2f} "
             f"signal_rate={float((p_all >= threshold).mean()):.1%}")
    return threshold, val_prec, fold_meta, prec_curve

# ---------------------------------------------------------------------------
# Model cache (retrain once per day, reuse on subsequent hourly runs)
# ---------------------------------------------------------------------------

def _cache_stem(ticker: str, date_str: str) -> str:
    return ticker.replace(".", "_") + "_" + date_str


def save_model_cache(ticker: str, date_str: str,
                     model_up, model_down, meta: dict) -> None:
    MODEL_CACHE_DIR.mkdir(exist_ok=True)
    stem = _cache_stem(ticker, date_str)
    joblib.dump(model_up,   MODEL_CACHE_DIR / f"{stem}_up.pkl")
    joblib.dump(model_down, MODEL_CACHE_DIR / f"{stem}_down.pkl")

    serializable = {
        k: v for k, v in meta.items()
        if not isinstance(v, pd.DataFrame)
    }
    serializable["prec_curve_up"]   = meta["prec_curve_up"].reset_index().to_dict("records")
    serializable["prec_curve_down"] = meta["prec_curve_down"].reset_index().to_dict("records")

    (MODEL_CACHE_DIR / f"{stem}_meta.json").write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info(f"[{ticker}] models cached for {date_str}")


def load_model_cache(ticker: str, date_str: str):
    """Returns (model_up, model_down, meta) or None on cache miss."""
    stem  = _cache_stem(ticker, date_str)
    up_p  = MODEL_CACHE_DIR / f"{stem}_up.pkl"
    dn_p  = MODEL_CACHE_DIR / f"{stem}_down.pkl"
    me_p  = MODEL_CACHE_DIR / f"{stem}_meta.json"
    if not (up_p.exists() and dn_p.exists() and me_p.exists()):
        return None

    model_up   = joblib.load(up_p)
    model_down = joblib.load(dn_p)
    meta = json.loads(me_p.read_text(encoding="utf-8"))
    meta["prec_curve_up"]   = pd.DataFrame(meta["prec_curve_up"]).set_index("threshold")
    meta["prec_curve_down"] = pd.DataFrame(meta["prec_curve_down"]).set_index("threshold")
    log.info(f"[{ticker}] loaded cached models ({date_str})")
    return model_up, model_down, meta


# ---------------------------------------------------------------------------
# Train final model + predict (UP + DOWN)
# ---------------------------------------------------------------------------

def train_and_predict(
    ret_df: pd.DataFrame, ticker: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Trains UP and DOWN models for one ticker.

    Direction is data-driven:
      UP      — only UP model fires
      DOWN    — only DOWN model fires
      CONFLICT — both fire (contradictory, treat as no signal)
      NEUTRAL  — neither fires
    """
    log.info(f"[{ticker}] building features...")
    X, y_up, y_down = make_features(ret_df, ticker)
    today_str = str(ret_df.index[-1].date())

    cached = load_model_cache(ticker, today_str)
    if cached:
        model_up, model_down, meta = cached
        thr_up     = meta["thr_up"];    thr_down   = meta["thr_down"]
        vp_up      = meta["vp_up"];     vp_down    = meta["vp_down"]
        folds_up   = meta["folds_up"];  folds_down = meta["folds_down"]
        pc_up      = meta["prec_curve_up"];  pc_down = meta["prec_curve_down"]
        pos_rate_up   = meta["pos_rate_up"];  pos_rate_down = meta["pos_rate_down"]
        train_rows    = meta["train_rows"];   train_period  = meta["train_period"]
    else:
        log.info(f"[{ticker}] rows={len(X)} pos_up={y_up.mean():.1%} pos_down={y_down.mean():.1%}")

        log.info(f"[{ticker}] walk-forward validation (UP)...")
        thr_up, vp_up, folds_up, pc_up = walk_forward_eval(X, y_up, label="UP")

        log.info(f"[{ticker}] walk-forward validation (DOWN)...")
        thr_down, vp_down, folds_down, pc_down = walk_forward_eval(X, y_down, label="DOWN")

        cutoff  = X.index[-1] - pd.DateOffset(years=TRAIN_YEARS)
        X_train = X[X.index >= cutoff]
        pos_rate_up   = float(y_up.mean())
        pos_rate_down = float(y_down.mean())
        train_rows    = len(X_train)
        train_period  = f"{X_train.index[0].date()} -> {X_train.index[-1].date()}"

        log.info(f"[{ticker}] training final models on {train_rows} rows...")
        model_up = lgb.LGBMClassifier(**LGB_PARAMS)
        model_up.fit(X_train, y_up[X_train.index], callbacks=[lgb.log_evaluation(-1)])

        model_down = lgb.LGBMClassifier(**LGB_PARAMS)
        model_down.fit(X_train, y_down[X_train.index], callbacks=[lgb.log_evaluation(-1)])

        save_model_cache(ticker, today_str, model_up, model_down, {
            "thr_up": thr_up, "thr_down": thr_down,
            "vp_up": vp_up, "vp_down": vp_down,
            "folds_up": folds_up, "folds_down": folds_down,
            "prec_curve_up": pc_up, "prec_curve_down": pc_down,
            "pos_rate_up": pos_rate_up, "pos_rate_down": pos_rate_down,
            "train_rows": train_rows, "train_period": train_period,
        })

    proba_up_hist   = pd.Series(model_up.predict_proba(X)[:, 1],   index=X.index, name="proba_up")
    proba_down_hist = pd.Series(model_down.predict_proba(X)[:, 1], index=X.index, name="proba_down")

    p_up   = float(model_up.predict_proba(X.iloc[[-1]])[0, 1])
    p_down = float(model_down.predict_proba(X.iloc[[-1]])[0, 1])

    up_active   = p_up   >= thr_up
    down_active = p_down >= thr_down

    if up_active and not down_active:
        direction = "UP"
    elif down_active and not up_active:
        direction = "DOWN"
    elif up_active and down_active:
        direction = "CONFLICT"  # both fire → skip
    else:
        direction = "NEUTRAL"

    active = (direction in ("UP", "DOWN"))

    close = float(ret_df[f"{ticker}_close"].dropna().iloc[-1])
    as_of = str(ret_df.index[-1].date())

    log.info(
        f"[{ticker}] P_up={p_up:.3f} (thr={thr_up}) | "
        f"P_down={p_down:.3f} (thr={thr_down}) | {direction}"
    )

    signal: dict[str, Any] = {
        "ticker":        ticker,
        "as_of":         as_of,
        "direction":     direction,
        "active":        bool(active),
        "proba_up":      float(round(p_up, 4)),
        "proba_down":    float(round(p_down, 4)),
        "threshold_up":  float(thr_up),
        "threshold_down": float(thr_down),
        "val_prec_up":   float(vp_up),
        "val_prec_down": float(vp_down),
        "current_close": float(round(close, 2)),
    }

    report: dict[str, Any] = {
        "ticker":          ticker,
        "X":               X,
        "y_up":            y_up,
        "y_down":          y_down,
        "train_rows":      train_rows,
        "train_period":    train_period,
        "pos_rate_up":     pos_rate_up,
        "pos_rate_down":   pos_rate_down,
        "threshold_up":    float(thr_up),
        "threshold_down":  float(thr_down),
        "val_prec_up":     float(vp_up),
        "val_prec_down":   float(vp_down),
        "folds_up":        folds_up,
        "folds_down":      folds_down,
        "prec_curve_up":   pc_up,
        "prec_curve_down": pc_down,
        "feat_imp_up":     pd.Series(
            model_up.feature_importances_, index=X.columns
        ).sort_values(ascending=False),
        "feat_imp_down":   pd.Series(
            model_down.feature_importances_, index=X.columns
        ).sort_values(ascending=False),
        "proba_up_hist":   proba_up_hist,
        "proba_down_hist": proba_down_hist,
        "today_proba_up":  p_up,
        "today_proba_down": p_down,
        "direction":       direction,
    }

    return signal, report

# ---------------------------------------------------------------------------
# Model notebook figures
# ---------------------------------------------------------------------------

def _fig_data_overview(report: dict) -> Figure:
    X, y_up = report["X"], report["y_up"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    ax = axes[0]
    counts = pd.Series({
        f"UP >+{TARGET_GAIN*100:.0f}%":    int(y_up.sum()),
        f"DOWN <-{TARGET_GAIN*100:.0f}%":  int(report["y_down"].sum()),
        "Neutral": int(len(y_up) - y_up.sum() - report["y_down"].sum()),
    })
    colors = ["#27ae60", "#e74c3c", "#bdc3c7"]
    ax.bar(counts.index, counts.values, color=colors)
    ax.set_title(
        f"Class distribution\n"
        f"up={report['pos_rate_up']:.1%}  down={report['pos_rate_down']:.1%}"
    )
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 0.5, str(v), ha="center", fontsize=10)

    ax = axes[1]
    corr_up   = X.corrwith(y_up).abs()
    corr_down = X.corrwith(report["y_down"]).abs()
    corr_max  = corr_up.combine(corr_down, max).dropna().sort_values(ascending=False).head(10)
    ax.barh(corr_max.index[::-1], corr_max.values[::-1], color="#3498db")
    ax.set_title("Top 10 features by max |corr| with UP or DOWN target")
    ax.set_xlabel("|Pearson r|")

    fig.suptitle(
        f"{report['ticker']} — Training data  ({report['train_period']})", fontsize=12
    )
    fig.tight_layout()
    return fig


def _fig_prec_curves(report: dict) -> Figure:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16, 4))

    for ax, direction, pc_key, thr_key, vp_key, pr_key, color in [
        (ax_l, "UP",   "prec_curve_up",   "threshold_up",   "val_prec_up",   "pos_rate_up",   "#27ae60"),
        (ax_r, "DOWN", "prec_curve_down",  "threshold_down", "val_prec_down", "pos_rate_down", "#e74c3c"),
    ]:
        pc  = report[pc_key].dropna(subset=["precision"])
        thr = report[thr_key]
        vp  = report[vp_key]
        pr  = report[pr_key]

        ax2 = ax.twinx()
        ax.plot(pc.index, pc["precision"],   color=color,     lw=2,   label="Precision")
        ax2.plot(pc.index, pc["signal_rate"], color="#e67e22", lw=1.5, ls="--", label="Signal rate")
        ax.axhline(PREC_TARGET, color="red",   ls=":", lw=1.2, label=f"Target {PREC_TARGET:.0%}")
        ax.axvline(thr,         color=color,   ls="--", lw=1.8, label=f"Thr = {thr:.0%}")

        ax.set_xlabel("Threshold")
        ax.set_ylabel("Precision")
        ax2.set_ylabel("Signal rate")
        ax.set_ylim(0, 1)
        ax2.set_ylim(0, 1)
        ax.set_title(
            f"{report['ticker']} {direction}: "
            f"prec={vp:.0%}  baseline={pr:.0%}  lift=+{(vp-pr)*100:.0f}pp"
        )
        lines1, lbl1 = ax.get_legend_handles_labels()
        lines2, lbl2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, lbl1 + lbl2, loc="upper left", fontsize=8)

    fig.suptitle(f"{report['ticker']} — Precision vs Threshold (walk-forward)", fontsize=12)
    fig.tight_layout()
    return fig


def _fig_feature_importance(report: dict) -> Figure:
    fi_up   = report["feat_imp_up"].head(20).sort_values()
    fi_down = report["feat_imp_down"].head(20).sort_values()
    h = max(5, len(fi_up) * 0.45)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16, h))

    ax_l.barh(fi_up.index,   fi_up.values,   color="#27ae60")
    ax_l.set_title(f"{report['ticker']} — UP model feature importance")
    ax_l.set_xlabel("Importance (gain)")

    ax_r.barh(fi_down.index, fi_down.values, color="#e74c3c")
    ax_r.set_title(f"{report['ticker']} — DOWN model feature importance")
    ax_r.set_xlabel("Importance (gain)")

    fig.tight_layout()
    return fig


def _fig_historical_proba(report: dict, window: int = 120) -> Figure:
    hp_up   = report["proba_up_hist"].tail(window)
    hp_down = report["proba_down_hist"].tail(window)
    thr_up   = report["threshold_up"]
    thr_down = report["threshold_down"]

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(hp_up.index,   hp_up.values,   color="#27ae60", lw=1.5, label=f"P(UP >+{TARGET_GAIN*100:.0f}%)")
    ax.plot(hp_down.index, hp_down.values, color="#e74c3c", lw=1.5, label=f"P(DOWN >+{TARGET_GAIN*100:.0f}%)")
    ax.axhline(thr_up,   color="#27ae60", ls="--", lw=1.2, label=f"UP thr = {thr_up:.0%}")
    ax.axhline(thr_down, color="#e74c3c", ls="--", lw=1.2, label=f"DOWN thr = {thr_down:.0%}")
    ax.fill_between(hp_up.index, thr_up, hp_up.values,
                    where=hp_up.values >= thr_up, color="#27ae60", alpha=0.2, label="UP signal zone")
    ax.fill_between(hp_down.index, thr_down, hp_down.values,
                    where=hp_down.values >= thr_down, color="#e74c3c", alpha=0.2, label="DOWN signal zone")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_title(f"{report['ticker']} — Model probabilities (last {window} trading days)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# Model notebook
# ---------------------------------------------------------------------------

_DIR_LABEL = {"UP": "BUY", "DOWN": "SELL", "CONFLICT": "CONFLICT", "NEUTRAL": "--"}


def build_model_notebook(reports: list[dict], signals: list[dict]) -> None:
    nb = NotebookBuilder()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    nb.md(
        f"# MOEX Model Report\n\n"
        f"*{ts} | Horizon: {HORIZON}d | Target: +-{TARGET_GAIN*100:.1f}% | "
        f"Train: {TRAIN_START} onwards*"
    )

    nb.md("## Overview")
    sig_by_ticker = {s["ticker"]: s for s in signals}
    overview = pd.DataFrame([
        {
            "Ticker":       r["ticker"],
            "Train rows":   r["train_rows"],
            "Train period": r["train_period"],
            "pos_up":       f"{r['pos_rate_up']:.1%}",
            "pos_down":     f"{r['pos_rate_down']:.1%}",
            "prec_up":      f"{r['val_prec_up']:.0%}",
            "prec_down":    f"{r['val_prec_down']:.0%}",
            "thr_up":       f"{r['threshold_up']:.0%}",
            "thr_dn":       f"{r['threshold_down']:.0%}",
            "P_up today":   f"{r['today_proba_up']*100:.0f}%",
            "P_dn today":   f"{r['today_proba_down']*100:.0f}%",
            "Signal":       _DIR_LABEL.get(r["direction"], r["direction"]),
        }
        for r in reports
    ]).set_index("Ticker")
    nb.table(overview, "Model overview")
    nb.callout(
        "Direction = UP when only UP model fires | DOWN when only DOWN model fires | "
        "CONFLICT when both fire (skip) | NEUTRAL when neither fires."
    )

    for report in reports:
        ticker = report["ticker"]
        nb.md(f"## {ticker}")

        nb.md("### 1. Training Data")
        nb.fig(_fig_data_overview(report), f"{ticker} -- training data overview")
        nb.callout(
            f"Training period: {report['train_period']}. "
            f"Rows: {report['train_rows']}. "
            f"UP rate: {report['pos_rate_up']:.1%}  DOWN rate: {report['pos_rate_down']:.1%}"
        )

        nb.md("### 2. Walk-Forward Validation")
        if report["folds_up"]:
            nb.table(pd.DataFrame(report["folds_up"]),   f"{ticker} -- UP folds")
        if report["folds_down"]:
            nb.table(pd.DataFrame(report["folds_down"]), f"{ticker} -- DOWN folds")
        nb.fig(_fig_prec_curves(report), f"{ticker} -- precision vs threshold")
        nb.callout(
            f"UP:   thr={report['threshold_up']:.0%}  prec={report['val_prec_up']:.0%}  "
            f"lift=+{(report['val_prec_up']-report['pos_rate_up'])*100:.0f}pp  |  "
            f"DOWN: thr={report['threshold_down']:.0%}  prec={report['val_prec_down']:.0%}  "
            f"lift=+{(report['val_prec_down']-report['pos_rate_down'])*100:.0f}pp"
        )

        nb.md("### 3. Feature Importance (UP vs DOWN)")
        nb.fig(_fig_feature_importance(report), f"{ticker} -- feature importance")
        top3_up   = report["feat_imp_up"].head(3)
        top3_down = report["feat_imp_down"].head(3)
        nb.callout(
            f"UP top-3: {', '.join(f'{f} ({v:.0f})' for f, v in top3_up.items())}  |  "
            f"DOWN top-3: {', '.join(f'{f} ({v:.0f})' for f, v in top3_down.items())}"
        )

        nb.md("### 4. Historical Probabilities (last 120 trading days)")
        nb.fig(_fig_historical_proba(report), f"{ticker} -- probabilities over time")
        hp_up   = report["proba_up_hist"]
        hp_down = report["proba_down_hist"]
        nb.callout(
            f"UP signals last 30d: {int((hp_up.tail(30) >= report['threshold_up']).sum())}  |  "
            f"DOWN signals last 30d: {int((hp_down.tail(30) >= report['threshold_down']).sum())}  |  "
            f"Today: direction={report['direction']}  "
            f"P_up={report['today_proba_up']*100:.0f}%  P_down={report['today_proba_down']*100:.0f}%"
        )

    nb.md("## Today's Signals")
    sig_df = pd.DataFrame([
        {
            "Ticker":    s["ticker"],
            "Direction": s.get("direction", "NEUTRAL"),
            "Active":    "YES" if s.get("active") else "no",
            "P_up":      f"{s.get('proba_up', 0)*100:.0f}%",
            "P_down":    f"{s.get('proba_down', 0)*100:.0f}%",
            "thr_up":    f"{s.get('threshold_up', 0)*100:.0f}%",
            "thr_dn":    f"{s.get('threshold_down', 0)*100:.0f}%",
            "Close":     s.get("current_close", "N/A"),
        }
        for s in signals
    ]).set_index("Ticker")
    nb.table(sig_df, "Today's signals")

    active = [f"{s['ticker']}({s['direction']})" for s in signals if s.get("active")]
    if active:
        nb.callout(f"Active signals: {', '.join(active)}")
    else:
        nb.callout("No active signals today.")

    out = NOTEBOOKS_DIR / "model_report.ipynb"
    nb.save(out)
    log.info(f"Model notebook -> {out}")

# ---------------------------------------------------------------------------
# Telegram / terminal output
# ---------------------------------------------------------------------------

_ARROW = {"UP": "UP", "DOWN": "DOWN", "CONFLICT": "~", "NEUTRAL": " "}
_ARROW_TG = {"UP": "⬆️", "DOWN": "⬇️", "CONFLICT": "↔️", "NEUTRAL": "◻"}


def format_telegram(signals: list[dict], date_str: str) -> str:
    lines = [
        f"*MOEX Signals [{date_str}]*",
        f"Horizon: {HORIZON}d | Target: +-{TARGET_GAIN*100:.1f}%\n",
    ]
    for s in signals:
        arrow = _ARROW_TG.get(s.get("direction", "NEUTRAL"), "◻")
        pup   = s.get("proba_up",   0) * 100
        pdn   = s.get("proba_down", 0) * 100
        if s.get("active"):
            lines.append(f"{arrow} *{s['ticker']}* {s['direction']}  P_up={pup:.0f}%  P_dn={pdn:.0f}%")
        else:
            lines.append(f"{arrow} {s['ticker']}  P_up={pup:.0f}%  P_dn={pdn:.0f}%")
    if not any(s.get("active") for s in signals):
        lines.append("\n_No active signals today_")
    return "\n".join(lines)


def format_terminal(signals: list[dict], date_str: str) -> str:
    lines = [
        f"MOEX Signals [{date_str}]",
        f"Horizon: {HORIZON}d | Target: +-{TARGET_GAIN*100:.1f}%",
        "",
    ]
    for s in signals:
        direction = s.get("direction", "NEUTRAL")
        tag  = f"[{direction:8s}]" if s.get("active") else "[        ]"
        pup  = s.get("proba_up",   0) * 100
        pdn  = s.get("proba_down", 0) * 100
        tup  = s.get("threshold_up",   0) * 100
        tdn  = s.get("threshold_down", 0) * 100
        lines.append(
            f"  {tag} {s['ticker']:<10} "
            f"P_up={pup:.0f}%(thr={tup:.0f}%)  P_dn={pdn:.0f}%(thr={tdn:.0f}%)"
        )
    if not any(s.get("active") for s in signals):
        lines.append("\n  No active signals today")
    return "\n".join(lines)


def send_telegram(token: str, chat_id: str, message: str) -> bool:
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"},
            timeout=10,
        )
        return r.ok
    except Exception as exc:
        log.error(f"Telegram error: {exc}")
        return False

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not RETURNS_CSV.exists():
        print(f"ERROR: {RETURNS_CSV} not found. Run aggregator.py first.", file=sys.stderr)
        sys.exit(1)

    log.info(f"Loading {RETURNS_CSV}...")
    ret_df = pd.read_csv(RETURNS_CSV, index_col=0, parse_dates=True)
    log.info(f"  {len(ret_df)} rows | {ret_df.index[-1].date()}")

    signals: list[dict] = []
    reports: list[dict] = []

    for ticker in TICKERS:
        try:
            signal, report = train_and_predict(ret_df, ticker)
            signals.append(signal)
            reports.append(report)
        except Exception as exc:
            log.error(f"[{ticker}] failed: {exc}", exc_info=True)
            signals.append({"ticker": ticker, "active": False, "error": str(exc)})

    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    output: dict[str, Any] = {
        "generated_at":    datetime.now(timezone.utc).isoformat(),
        "horizon_days":    HORIZON,
        "target_gain_pct": TARGET_GAIN * 100,
        "signals":         signals,
    }
    path = SIGNALS_DIR / "signals.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"Signals saved -> {path}")

    if reports:
        log.info("Building model notebook...")
        build_model_notebook(reports, signals)

    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    print(format_terminal(signals, date_str))

    token   = os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
    if token and chat_id:
        ok = send_telegram(token, chat_id, format_telegram(signals, date_str))
        log.info(f"Telegram: {'sent OK' if ok else 'FAILED'}")
    else:
        log.warning("Telegram not configured -- set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env")


if __name__ == "__main__":
    main()
