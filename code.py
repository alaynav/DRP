"""
ewma bollinger bands trading system
- downloads minute bars and stores them locally (pickle)
- grid-search backtest to pick best (window, std_level) by sharpe
- optional paper/live trading loop with risk controls and logging

notes
- do not hardcode api keys in a public repo
- set env vars: alpaca_api_key, alpaca_api_secret
- optional env var: alpaca_base_url (defaults to paper trading)
"""

from __future__ import annotations

import os
import time
import math
import logging
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, Iterable

import numpy as np
import pandas as pd
from alpaca_trade_api.rest import REST, TimeFrame


@dataclass(frozen=True)
class config:
    symbol: str = "MSFT"
    data_path: str = "msft.pickle"

    # backtest parameter grid (from the paper)
    windows: Tuple[int, ...] = (5, 10, 15, 30, 60, 120, 180, 360)
    std_levels: Tuple[float, ...] = tuple(np.linspace(0.1, 1.0, 10))

    # live loop
    interval_sec: int = 60
    live_bars_limit: int = 20

    # risk controls
    max_position_shares: int = 50
    drawdown_stop: float = 0.20

    # execution settings
    use_ioc: bool = True
    buy_price_pad: float = 1.005
    sell_price_pad: float = 0.995

    # sharpe scaling (minute data -> annualize)
    annualize: bool = True
    minutes_per_year: int = 252 * 390


def _logger() -> logging.Logger:
    log = logging.getLogger("ewma_bollinger")
    if not log.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
        )
    return log


log = _logger()


def get_api() -> REST:
    api_key = os.getenv("alpaca_api_key", "").strip()
    api_secret = os.getenv("alpaca_api_secret", "").strip()
    base_url = os.getenv("alpaca_base_url", "https://paper-api.alpaca.markets").strip()

    if not api_key or not api_secret:
        raise RuntimeError(
            "missing alpaca credentials. set env vars:\n"
            "  alpaca_api_key\n"
            "  alpaca_api_secret\n"
            "optional:\n"
            "  alpaca_base_url (paper url default)\n"
        )

    return REST(api_key, api_secret, base_url, api_version="v2")


def save_pickle(df: pd.DataFrame, path: str) -> None:
    df.to_pickle(path)


def load_pickle(path: str) -> pd.DataFrame:
    return pd.read_pickle(path)


def fetch_minute_history(api: REST, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    df = api.get_bars(symbol, TimeFrame.Minute, start_date, end_date).df
    return df.sort_index()


def download_and_store(symbol: str, start_date: str, end_date: str, path: str) -> pd.DataFrame:
    api = get_api()
    df = fetch_minute_history(api, symbol, start_date, end_date)
    save_pickle(df, path)
    log.info("saved %s rows to %s", f"{len(df):,}", path)
    return df


def compute_features(df: pd.DataFrame, window: int, std_level: float) -> pd.DataFrame:
    out = df.copy()

    # ewma mean + ew volatility (ewm std)
    out["ewma"] = out["close"].ewm(span=window).mean()
    out["ew_vol"] = out["close"].ewm(span=window).std()

    # avoid divide-by-zero
    out["z_score"] = (out["close"] - out["ewma"]) / out["ew_vol"].replace(0.0, np.nan)

    # position sizing: only when |z| exceeds threshold; size scales with signal strength
    out["position"] = np.where(
        np.abs(out["z_score"]) > std_level,
        -np.round(out["z_score"] * 2.0),
        0.0,
    )

    out["signal"] = out["position"].diff()
    out["ret"] = out["close"].pct_change()
    out["strategy_ret"] = out["ret"] * out["position"].shift(1)
    out["cum_ret"] = (1.0 + out["strategy_ret"].fillna(0.0)).cumprod()

    return out


def sharpe(returns: pd.Series, cfg: config) -> float:
    r = returns.dropna()
    if r.empty:
        return float("nan")
    sd = float(r.std())
    if sd == 0.0 or np.isnan(sd):
        return float("nan")

    s = float(r.mean() / sd)
    if cfg.annualize:
        s *= math.sqrt(cfg.minutes_per_year)
    return s


def backtest(df: pd.DataFrame, window: int, std_level: float, cfg: config) -> float:
    bt = compute_features(df, window, std_level)
    return sharpe(bt["strategy_ret"], cfg)


def grid_search_best(df: pd.DataFrame, cfg: config) -> Tuple[int, float, Dict[str, float]]:
    scores: Dict[str, float] = {}
    best_score = -np.inf
    best_w = cfg.windows[0]
    best_s = float(cfg.std_levels[0])

    for w in cfg.windows:
        for s in cfg.std_levels:
            s = float(s)
            score = backtest(df, w, s, cfg)
            key = f"window={w}, std={s:.3f}"
            scores[key] = score

            if np.isfinite(score) and score > best_score:
                best_score = score
                best_w, best_s = w, s

    return best_w, best_s, scores


def safe_get_position_qty(api: REST, symbol: str) -> int:
    try:
        pos = api.get_position(symbol)
        return int(float(pos.qty))
    except Exception:
        return 0


def market_open(api: REST) -> bool:
    try:
        return bool(api.get_clock().is_open)
    except Exception:
        return True  # fail open to avoid blocking; order submission will still error if closed


def clamp_position(x: int, limit: int) -> int:
    return max(-limit, min(limit, x))


def submit_ioc_limit(api: REST, symbol: str, qty: int, side: str, limit_price: float) -> None:
    if qty <= 0:
        return
    api.submit_order(
        symbol=symbol,
        qty=qty,
        side=side,
        type="limit",
        time_in_force="ioc",
        limit_price=limit_price,
    )


def live_loop(best_window: int, best_std: float, cfg: config) -> None:
    api = get_api()

    acct = api.get_account()
    equity = float(acct.equity)
    peak_equity = equity

    log.info("starting live loop | symbol=%s | equity=%.2f | window=%s | std=%.3f", cfg.symbol, equity, best_window, best_std)

    while True:
        try:
            if not market_open(api):
                log.info("market closed; sleeping")
                time.sleep(cfg.interval_sec)
                continue

            acct = api.get_account()
            equity = float(acct.equity)
            peak_equity = max(peak_equity, equity)

            dd = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
            if dd <= -cfg.drawdown_stop:
                log.warning("drawdown stop hit | equity=%.2f peak=%.2f dd=%.2f%%", equity, peak_equity, dd * 100)
                break

            bars = api.get_bars(cfg.symbol, TimeFrame.Minute, limit=cfg.live_bars_limit).df
            if bars is None or len(bars) == 0:
                log.warning("no bars returned; sleeping")
                time.sleep(cfg.interval_sec)
                continue

            bars = bars.sort_index()

            # compute latest z on the last slice
            bars["ewma"] = bars["close"].ewm(span=best_window).mean()
            bars["ew_vol"] = bars["close"].ewm(span=best_window).std()
            bars["z_score"] = (bars["close"] - bars["ewma"]) / bars["ew_vol"].replace(0.0, np.nan)

            z = float(bars["z_score"].iloc[-1])
            last_price = float(bars["close"].iloc[-1])

            desired = int(-round(2.0 * z)) if abs(z) > best_std else 0
            desired = clamp_position(desired, cfg.max_position_shares)

            current = safe_get_position_qty(api, cfg.symbol)
            delta = desired - current

            if delta != 0:
                qty = abs(delta)
                if delta > 0:
                    submit_ioc_limit(api, cfg.symbol, qty, "buy", last_price * cfg.buy_price_pad)
                else:
                    submit_ioc_limit(api, cfg.symbol, qty, "sell", last_price * cfg.sell_price_pad)

            # persist bars to local pickle (paper’s “append + dedupe + save” idea)
            try:
                if os.path.exists(cfg.data_path):
                    existing = load_pickle(cfg.data_path)
                    merged = pd.concat([existing, bars]).sort_index()
                    merged = merged[~merged.index.duplicated(keep="last")]
                    save_pickle(merged, cfg.data_path)
                else:
                    save_pickle(bars, cfg.data_path)
            except Exception as e:
                log.warning("data save failed: %s", e)

            log.info("equity=%.2f z=%.3f pos=%s cur=%s delta=%s price=%.2f", equity, z, desired, current, delta, last_price)
            time.sleep(cfg.interval_sec)

        except Exception as e:
            log.exception("loop error: %s", e)
            time.sleep(10)


def main() -> None:
    cfg = config()

    # optional: download fresh history if env flags set
    if os.getenv("download_history", "false").lower() in ("1", "true", "yes"):
        start_date = os.getenv("start_date", "2024-06-01")
        end_date = os.getenv("end_date", "2024-08-01")
        download_and_store(cfg.symbol, start_date, end_date, cfg.data_path)

    if not os.path.exists(cfg.data_path):
        log.error("missing %s. set download_history=true or place your pickle file there.", cfg.data_path)
        return

    data = load_pickle(cfg.data_path).sort_index()
    log.info("loaded %s rows from %s", f"{len(data):,}", cfg.data_path)

    best_w, best_s, scores = grid_search_best(data, cfg)
    log.info("best params | window=%s std=%.3f", best_w, best_s)

    # show top 5
    top5 = sorted(scores.items(), key=lambda kv: (np.nan_to_num(kv[1], nan=-np.inf)), reverse=True)[:5]
    for k, v in top5:
        log.info("top | %s | sharpe=%.4f", k, v)

    if os.getenv("run_live", "false").lower() in ("1", "true", "yes"):
        live_loop(best_w, best_s, cfg)


if __name__ == "__main__":
    main()
