"""
ewma bollinger bands trading system
- downloads minute bars and stores them locally (pickle)
- grid-search backtest to pick best params on a train period
- walk-forward evaluation on a test period (date-based split)
- includes simple transaction cost model, turnover, max drawdown
- optional paper/live trading loop with drawdown stop + flatten before close

notes
- do not hardcode api keys in a public repo
- set env vars: alpaca_api_key, alpaca_api_secret
- optional env var: alpaca_base_url (defaults to paper trading)
- optional env vars for history download: download_history, start_date, end_date
- optional env var for date split: split_ts (e.g., "2024-07-15 00:00:00")
"""

from __future__ import annotations

import os
import time
import math
import logging
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
from alpaca_trade_api.rest import REST, TimeFrame


@dataclass(frozen=True)
class config:
    symbol: str = "MSFT"
    data_path: str = "msft.pickle"

    windows: Tuple[int, ...] = (5, 10, 15, 30, 60, 120, 180, 360)
    z_entry: Tuple[float, ...] = tuple(np.linspace(0.1, 1.0, 10))

    interval_sec: int = 60
    live_bars_limit: int = 60

    max_position_shares: int = 50
    drawdown_stop: float = 0.20
    flatten_minutes_before_close: int = 5

    buy_price_pad: float = 1.005
    sell_price_pad: float = 0.995

    annualize: bool = True
    minutes_per_year: int = 252 * 390

    cost_bps_per_share: float = 1.0
    default_train_frac_for_split_fallback: float = 0.6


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
            "  alpaca_base_url\n"
        )

    return REST(api_key, api_secret, base_url, api_version="v2")


def save_pickle(df: pd.DataFrame, path: str) -> None:
    df.to_pickle(path)


def load_pickle(path: str) -> pd.DataFrame:
    return pd.read_pickle(path)


def _clean_bars(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame()
    out = df.copy()
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def fetch_minute_history(api: REST, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    df = api.get_bars(symbol, TimeFrame.Minute, start_date, end_date).df
    return _clean_bars(df)


def download_and_store(symbol: str, start_date: str, end_date: str, path: str) -> pd.DataFrame:
    api = get_api()
    df = fetch_minute_history(api, symbol, start_date, end_date)
    if df.empty:
        raise RuntimeError("no data returned from alpaca")
    save_pickle(df, path)
    log.info("saved %s rows to %s", f"{len(df):,}", path)
    return df


def clamp_position(x: int, limit: int) -> int:
    return max(-limit, min(limit, x))


def compute_features(df: pd.DataFrame, window: int, z_entry: float, max_pos: int) -> pd.DataFrame:
    out = df.copy()

    out["ewma"] = out["close"].ewm(span=window).mean()
    out["ew_vol"] = out["close"].ewm(span=window).std()
    out["z_score"] = (out["close"] - out["ewma"]) / out["ew_vol"].replace(0.0, np.nan)

    pos_raw = np.where(np.abs(out["z_score"]) > z_entry, -np.round(out["z_score"] * 2.0), 0.0)
    out["position"] = np.clip(pos_raw, -max_pos, max_pos).astype(float)

    out["signal"] = out["position"].diff()
    out["ret"] = out["close"].pct_change()

    return out


def apply_costs(out: pd.DataFrame, cost_bps_per_share: float) -> pd.DataFrame:
    cost = (cost_bps_per_share / 10_000.0) * out["signal"].abs().fillna(0.0)
    out["strategy_ret_gross"] = out["ret"] * out["position"].shift(1)
    out["strategy_ret_net"] = out["strategy_ret_gross"].fillna(0.0) - cost
    out["equity_curve"] = (1.0 + out["strategy_ret_net"]).cumprod()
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


def max_drawdown(equity_curve: pd.Series) -> float:
    x = equity_curve.dropna()
    if x.empty:
        return float("nan")
    peak = x.cummax()
    dd = (x / peak) - 1.0
    return float(dd.min())


def turnover(signal: pd.Series) -> float:
    s = signal.dropna()
    if s.empty:
        return float("nan")
    return float(s.abs().mean())


def backtest(df: pd.DataFrame, window: int, z_entry: float, cfg: config) -> pd.DataFrame:
    out = compute_features(df, window, z_entry, cfg.max_position_shares)
    out = apply_costs(out, cfg.cost_bps_per_share)
    return out


def score_params(df: pd.DataFrame, window: int, z_entry: float, cfg: config) -> float:
    bt = backtest(df, window, z_entry, cfg)
    return sharpe(bt["strategy_ret_net"], cfg)


def grid_search_best(train: pd.DataFrame, cfg: config) -> Tuple[int, float, Dict[str, float]]:
    scores: Dict[str, float] = {}
    best_score = -np.inf
    best_w = cfg.windows[0]
    best_z = float(cfg.z_entry[0])

    for w in cfg.windows:
        for z in cfg.z_entry:
            z = float(z)
            sc = score_params(train, w, z, cfg)
            key = f"window={w}, z_entry={z:.3f}"
            scores[key] = sc
            if np.isfinite(sc) and sc > best_score:
                best_score = sc
                best_w, best_z = w, z

    return best_w, best_z, scores


def summarize(bt: pd.DataFrame, cfg: config) -> Dict[str, float]:
    sr = sharpe(bt["strategy_ret_net"], cfg)
    mdd = max_drawdown(bt["equity_curve"])
    to = turnover(bt["signal"])
    total_return = float(bt["equity_curve"].iloc[-1] - 1.0) if len(bt) else float("nan")
    return {"sharpe": sr, "max_drawdown": mdd, "turnover": to, "total_return": total_return}


def split_walk_forward_by_date(df: pd.DataFrame, split_ts: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df, df

    x = df.copy()
    if x.index.tz is not None:
        x = x.tz_convert("utc").tz_localize(None)

    split = pd.to_datetime(split_ts)
    train = x.loc[x.index < split].copy()
    test = x.loc[x.index >= split].copy()
    return train, test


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
        return True


def minutes_to_close(api: REST) -> Optional[float]:
    try:
        clock = api.get_clock()
        next_close = pd.to_datetime(clock.next_close)
        now = pd.to_datetime(clock.timestamp)
        delta = next_close - now
        return float(delta.total_seconds() / 60.0)
    except Exception:
        return None


def cancel_all(api: REST) -> None:
    try:
        api.cancel_all_orders()
    except Exception:
        pass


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


def flatten_position(api: REST, cfg: config, last_price: float) -> None:
    current = safe_get_position_qty(api, cfg.symbol)
    if current == 0:
        return
    cancel_all(api)
    qty = abs(current)
    if current > 0:
        submit_ioc_limit(api, cfg.symbol, qty, "sell", last_price * cfg.sell_price_pad)
    else:
        submit_ioc_limit(api, cfg.symbol, qty, "buy", last_price * cfg.buy_price_pad)


def live_loop(best_window: int, best_z_entry: float, cfg: config) -> None:
    api = get_api()

    acct = api.get_account()
    equity = float(acct.equity)
    peak_equity = equity

    log.info(
        "starting live loop | symbol=%s | equity=%.2f | window=%s | z_entry=%.3f",
        cfg.symbol,
        equity,
        best_window,
        best_z_entry,
    )

    while True:
        try:
            if not market_open(api):
                log.info("market closed; sleeping")
                time.sleep(cfg.interval_sec)
                continue

            bars = api.get_bars(cfg.symbol, TimeFrame.Minute, limit=cfg.live_bars_limit).df
            bars = _clean_bars(bars)
            if bars.empty:
                log.warning("no bars returned; sleeping")
                time.sleep(cfg.interval_sec)
                continue

            last_price = float(bars["close"].iloc[-1])

            mtc = minutes_to_close(api)
            if mtc is not None and mtc <= cfg.flatten_minutes_before_close:
                flatten_position(api, cfg, last_price)
                log.info("flattening before close | minutes_to_close=%.2f", mtc)
                time.sleep(cfg.interval_sec)
                continue

            acct = api.get_account()
            equity = float(acct.equity)
            peak_equity = max(peak_equity, equity)
            dd = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
            if dd <= -cfg.drawdown_stop:
                log.warning("drawdown stop hit | equity=%.2f peak=%.2f dd=%.2f%%", equity, peak_equity, dd * 100)
                flatten_position(api, cfg, last_price)
                break

            tmp = bars.copy()
            tmp["ewma"] = tmp["close"].ewm(span=best_window).mean()
            tmp["ew_vol"] = tmp["close"].ewm(span=best_window).std()
            tmp["z_score"] = (tmp["close"] - tmp["ewma"]) / tmp["ew_vol"].replace(0.0, np.nan)

            z = float(tmp["z_score"].iloc[-1])
            desired = int(-round(2.0 * z)) if abs(z) > best_z_entry else 0
            desired = clamp_position(desired, cfg.max_position_shares)

            current = safe_get_position_qty(api, cfg.symbol)
            delta = desired - current

            if delta != 0:
                cancel_all(api)
                qty = abs(delta)
                if delta > 0:
                    submit_ioc_limit(api, cfg.symbol, qty, "buy", last_price * cfg.buy_price_pad)
                else:
                    submit_ioc_limit(api, cfg.symbol, qty, "sell", last_price * cfg.sell_price_pad)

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

    if os.getenv("download_history", "false").lower() in ("1", "true", "yes"):
        start_date = os.getenv("start_date", "2024-06-01")
        end_date = os.getenv("end_date", "2024-08-01")
        download_and_store(cfg.symbol, start_date, end_date, cfg.data_path)

    if not os.path.exists(cfg.data_path):
        log.error("missing %s. set download_history=true or place your pickle file there.", cfg.data_path)
        return

    data = load_pickle(cfg.data_path)
    data = _clean_bars(data)
    if data.empty:
        log.error("loaded data is empty")
        return

    split_ts = os.getenv("split_ts", "").strip()
    if not split_ts:
        split_ts = str(data.index[int(len(data) * cfg.default_train_frac_for_split_fallback)])

    train, test = split_walk_forward_by_date(data, split_ts)
    log.info("split_ts=%s | rows | train=%s test=%s", split_ts, f"{len(train):,}", f"{len(test):,}")

    if len(train) < 10 or len(test) < 10:
        log.warning("train/test split is very small; choose a different split_ts")

    best_w, best_z, scores = grid_search_best(train, cfg)
    log.info("best params (train) | window=%s z_entry=%.3f", best_w, best_z)

    top5 = sorted(scores.items(), key=lambda kv: (np.nan_to_num(kv[1], nan=-np.inf)), reverse=True)[:5]
    for k, v in top5:
        log.info("top | %s | sharpe=%.4f", k, v)

    bt_train = backtest(train, best_w, best_z, cfg)
    bt_test = backtest(test, best_w, best_z, cfg)
    bt_full = backtest(data, best_w, best_z, cfg)

    s_train = summarize(bt_train, cfg)
    s_test = summarize(bt_test, cfg)
    s_full = summarize(bt_full, cfg)

    log.info(
        "train summary | sharpe=%.3f mdd=%.3f turnover=%.3f total_return=%.3f",
        s_train["sharpe"],
        s_train["max_drawdown"],
        s_train["turnover"],
        s_train["total_return"],
    )
    log.info(
        "test  summary | sharpe=%.3f mdd=%.3f turnover=%.3f total_return=%.3f",
        s_test["sharpe"],
        s_test["max_drawdown"],
        s_test["turnover"],
        s_test["total_return"],
    )
    log.info(
        "full  summary | sharpe=%.3f mdd=%.3f turnover=%.3f total_return=%.3f",
        s_full["sharpe"],
        s_full["max_drawdown"],
        s_full["turnover"],
        s_full["total_return"],
    )

    if os.getenv("run_live", "false").lower() in ("1", "true", "yes"):
        live_loop(best_w, best_z, cfg)


if __name__ == "__main__":
    main()
