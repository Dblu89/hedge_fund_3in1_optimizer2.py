import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# =========================================================
# GLOBALS
# =========================================================
G_ARR = None


# =========================================================
# DATA LOADING / FEATURES
# =========================================================
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower_map = {c.lower().strip(): c for c in df.columns}
    rename_map = {}

    aliases = {
        "open": ["open", "abertura"],
        "high": ["high", "max", "maximum", "alta"],
        "low": ["low", "min", "minimum", "baixa"],
        "close": ["close", "fechamento"],
        "volume": ["volume", "tick_volume", "vol"],
        "time": ["time", "datetime", "date", "timestamp"],
    }

    for target, candidates in aliases.items():
        for c in candidates:
            if c in lower_map:
                rename_map[lower_map[c]] = target
                break

    df = df.rename(columns=rename_map)

    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV sem colunas obrigatórias: {missing}")

    if "volume" not in df.columns:
        df["volume"] = 0

    if "time" in df.columns:
        try:
            df["time"] = pd.to_datetime(df["time"])
        except Exception:
            pass

    return df.reset_index(drop=True)


def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV não encontrado: {path}")
    df = pd.read_csv(path)
    return normalize_columns(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["range"] = out["high"] - out["low"]
    out["body"] = (out["close"] - out["open"]).abs()
    out["body_dir"] = np.sign(out["close"] - out["open"])

    prev_close = out["close"].shift(1)
    tr = np.maximum(
        out["high"] - out["low"],
        np.maximum((out["high"] - prev_close).abs(), (out["low"] - prev_close).abs()),
    )
    out["tr"] = tr
    out["atr_14"] = out["tr"].rolling(14, min_periods=1).mean()
    out["atr_50"] = out["tr"].rolling(50, min_periods=1).mean()
    out["atr_ratio"] = (
        (out["atr_14"] / out["atr_50"].replace(0, np.nan))
        .replace([np.inf, -np.inf], np.nan)
        .fillna(1.0)
    )

    for span in [5, 9, 13, 21, 34, 50, 100]:
        out[f"ema_{span}"] = out["close"].ewm(span=span, adjust=False).mean()

    out["ema_21_slope"] = out["ema_21"].diff().fillna(0.0)
    out["ema_50_slope"] = out["ema_50"].diff().fillna(0.0)

    for lb in [3, 5, 8, 13, 21, 34]:
        out[f"hh_{lb}"] = out["high"].rolling(lb, min_periods=1).max().shift(1)
        out[f"ll_{lb}"] = out["low"].rolling(lb, min_periods=1).min().shift(1)

    out["vol_ma_20"] = out["volume"].rolling(20, min_periods=1).mean()
    out["recent_high_10"] = out["high"].rolling(10, min_periods=1).max().shift(1)
    out["recent_low_10"] = out["low"].rolling(10, min_periods=1).min().shift(1)

    return out


def build_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    arr = {}

    numeric_cols = [
        "open", "high", "low", "close", "volume",
        "range", "body", "body_dir", "tr",
        "atr_14", "atr_50", "atr_ratio",
        "ema_5", "ema_9", "ema_13", "ema_21", "ema_34", "ema_50", "ema_100",
        "ema_21_slope", "ema_50_slope",
        "vol_ma_20", "recent_high_10", "recent_low_10",
        "hh_3", "hh_5", "hh_8", "hh_13", "hh_21", "hh_34",
        "ll_3", "ll_5", "ll_8", "ll_13", "ll_21", "ll_34",
    ]

    for c in numeric_cols:
        arr[c] = df[c].astype(float).to_numpy()

    if "time" in df.columns:
        arr["hour"] = pd.to_datetime(df["time"]).dt.hour.to_numpy()
    else:
        arr["hour"] = np.full(len(df), 12, dtype=int)

    arr["n"] = np.array([len(df)], dtype=int)
    return arr


# =========================================================
# HELPERS
# =========================================================
def split_walkforward(n: int, train_pct: float = 0.60, valid_pct: float = 0.20) -> Dict[str, Tuple[int, int]]:
    train_end = int(n * train_pct)
    valid_end = int(n * (train_pct + valid_pct))
    return {
        "train": (0, train_end),
        "valid": (train_end, valid_end),
        "test": (valid_end, n),
    }


def in_session(hour: int, start_hour: int, end_hour: int) -> bool:
    return start_hour <= hour <= end_hour


# =========================================================
# SIGNALS
# =========================================================
def calc_breakout_signal(arr: Dict[str, np.ndarray], i: int, p: Dict):
    if i < p["bo_lookback"] + 2:
        return None

    hour = int(arr["hour"][i])
    if p["use_session"] and not in_session(hour, p["session_start"], p["session_end"]):
        return None

    prev = i - 1

    if arr["range"][prev] < p["bo_min_range"]:
        return None
    if arr["body"][prev] < p["bo_min_body"]:
        return None
    if arr["atr_ratio"][prev] < p["bo_min_atr_ratio"]:
        return None

    fast = arr[f"ema_{p['ema_fast']}"][prev]
    slow = arr[f"ema_{p['ema_slow']}"][prev]
    slope = arr["ema_21_slope"][prev]

    hh = arr[f"hh_{p['bo_lookback']}"][prev]
    ll = arr[f"ll_{p['bo_lookback']}"][prev]

    score = 0.0
    if fast > slow:
        score += 1.5
    elif fast < slow:
        score += 1.5

    if abs(slope) >= p["bo_slope_min"]:
        score += 1.0

    if arr["body"][prev] >= arr["atr_14"][prev] * p["bo_expansion_body_atr"]:
        score += 2.0

    if arr["volume"][prev] >= arr["vol_ma_20"][prev] * p["bo_vol_mult"]:
        score += 0.5

    # long
    if arr["high"][i] >= hh + p["bo_buffer"]:
        if p["bo_require_trend"] and not (fast > slow):
            return None
        entry = hh + p["bo_buffer"] + p["slippage"]
        stop = entry - p["bo_stop_points"]
        target = entry + p["bo_stop_points"] * p["bo_rr"]
        return ("breakout", 1, score, entry, stop, target, "breakout_long")

    # short
    if arr["low"][i] <= ll - p["bo_buffer"]:
        if p["bo_require_trend"] and not (fast < slow):
            return None
        entry = ll - p["bo_buffer"] - p["slippage"]
        stop = entry + p["bo_stop_points"]
        target = entry - p["bo_stop_points"] * p["bo_rr"]
        return ("breakout", -1, score, entry, stop, target, "breakout_short")

    return None


def calc_sweep_signal(arr: Dict[str, np.ndarray], i: int, p: Dict):
    if i < 12:
        return None

    hour = int(arr["hour"][i])
    if p["use_session"] and not in_session(hour, p["session_start"], p["session_end"]):
        return None

    recent_high = arr["recent_high_10"][i]
    recent_low = arr["recent_low_10"][i]
    atr = arr["atr_14"][i]

    if np.isnan(recent_high) or np.isnan(recent_low) or np.isnan(atr):
        return None

    score = 0.0

    # topo -> short
    if arr["high"][i] > recent_high + p["sw_sweep_buffer"] and arr["close"][i] < recent_high:
        score += 2.0
        if arr["body"][i] >= atr * p["sw_rejection_body_atr"]:
            score += 1.5
        if arr["close"][i] < arr["open"][i]:
            score += 1.5

        entry = arr["close"][i] - p["slippage"]
        stop = arr["high"][i] + p["sw_stop_buffer"]
        risk = stop - entry
        if risk <= 0:
            return None
        target = entry - risk * p["sw_rr"]
        return ("sweep", -1, score, entry, stop, target, "sweep_short")

    # fundo -> long
    if arr["low"][i] < recent_low - p["sw_sweep_buffer"] and arr["close"][i] > recent_low:
        score += 2.0
        if arr["body"][i] >= atr * p["sw_rejection_body_atr"]:
            score += 1.5
        if arr["close"][i] > arr["open"][i]:
            score += 1.5

        entry = arr["close"][i] + p["slippage"]
        stop = arr["low"][i] - p["sw_stop_buffer"]
        risk = entry - stop
        if risk <= 0:
            return None
        target = entry + risk * p["sw_rr"]
        return ("sweep", 1, score, entry, stop, target, "sweep_long")

    return None


def calc_smc_signal(arr: Dict[str, np.ndarray], i: int, p: Dict):
    if i < 25:
        return None

    hour = int(arr["hour"][i])
    if p["use_session"] and not in_session(hour, p["session_start"], p["session_end"]):
        return None

    prev = i - 1
    fast = arr[f"ema_{p['ema_fast']}"][prev]
    slow = arr[f"ema_{p['ema_slow']}"][prev]

    hh = arr[f"hh_{p['smc_bos_lookback']}"][prev]
    ll = arr[f"ll_{p['smc_bos_lookback']}"][prev]

    if np.isnan(hh) or np.isnan(ll):
        return None

    bullish_bias = fast > slow
    bearish_bias = fast < slow
    bullish_bos = arr["close"][i] > hh + p["smc_bos_buffer"]
    bearish_bos = arr["close"][i] < ll - p["smc_bos_buffer"]
    displacement = arr["body"][i] >= arr["atr_14"][i] * p["smc_displacement_body_atr"]
    near_ema = abs(arr["close"][i] - arr["ema_21"][prev]) <= arr["atr_14"][i] * p["smc_pullback_atr"]

    score = 0.0
    if bullish_bias:
        score += 1.5
    if bearish_bias:
        score += 1.5
    if displacement:
        score += 1.5
    if near_ema:
        score += 1.5

    if bullish_bias and bullish_bos and near_ema:
        entry = arr["close"][i] + p["slippage"]
        stop = arr["low"][i] - p["smc_stop_buffer"]
        risk = entry - stop
        if risk <= 0:
            return None
        target = entry + risk * p["smc_rr"]
        return ("smc", 1, score, entry, stop, target, "smc_long")

    if bearish_bias and bearish_bos and near_ema:
        entry = arr["close"][i] - p["slippage"]
        stop = arr["high"][i] + p["smc_stop_buffer"]
        risk = stop - entry
        if risk <= 0:
            return None
        target = entry - risk * p["smc_rr"]
        return ("smc", -1, score, entry, stop, target, "smc_short")

    return None


def choose_best_signal(signals, p: Dict):
    valid = [s for s in signals if s is not None]
    if not valid:
        return None

    filtered = []
    for s in valid:
        family = s[0]
        score = s[2]
        threshold = p[f"{family}_min_score"]
        if score >= threshold:
            filtered.append(s)

    if not filtered:
        return None

    filtered.sort(key=lambda x: x[2], reverse=True)
    return filtered[0]


# =========================================================
# BACKTEST
# =========================================================
def manage_trade(arr: Dict[str, np.ndarray], signal, i: int, end_idx: int, p: Dict):
    family, direction, score, entry_price, stop_price, target_price, reason = signal
    max_hold = p["global_max_hold_bars"]
    last_idx = min(i + max_hold, end_idx - 1)

    exit_price = None
    exit_reason = None
    exit_idx = None

    for j in range(i + 1, last_idx + 1):
        high = arr["high"][j]
        low = arr["low"][j]

        if direction == 1:
            if low <= stop_price:
                exit_price = stop_price
                exit_reason = "stop"
                exit_idx = j
                break
            if high >= target_price:
                exit_price = target_price
                exit_reason = "target"
                exit_idx = j
                break
        else:
            if high >= stop_price:
                exit_price = stop_price
                exit_reason = "stop"
                exit_idx = j
                break
            if low <= target_price:
                exit_price = target_price
                exit_reason = "target"
                exit_idx = j
                break

    if exit_price is None:
        exit_idx = last_idx
        exit_price = arr["close"][last_idx]
        exit_reason = "timeout"

    if direction == 1:
        result_points = exit_price - entry_price
        risk = entry_price - stop_price
    else:
        result_points = entry_price - exit_price
        risk = stop_price - entry_price

    result_r = result_points / risk if risk > 0 else 0.0

    return {
        "family": family,
        "entry_idx": i,
        "exit_idx": exit_idx,
        "direction": direction,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "stop_price": stop_price,
        "target_price": target_price,
        "result_points": result_points,
        "result_r": result_r,
        "exit_reason": exit_reason,
        "reason": reason,
    }


def run_backtest_multi_setup(arr: Dict[str, np.ndarray], start_idx: int, end_idx: int, p: Dict) -> List[Dict]:
    trades: List[Dict] = []
    i = max(35, start_idx + 1)

    while i < end_idx - 2:
        old_i = i

        bo = calc_breakout_signal(arr, i, p)
        sw = calc_sweep_signal(arr, i, p)
        smc = calc_smc_signal(arr, i, p)

        best = choose_best_signal([bo, sw, smc], p)

        if best is None:
            i += 1
            continue

        trade = manage_trade(arr, best, i, end_idx, p)
        trades.append(trade)
        i = trade["exit_idx"] + 1

        if i == old_i:
            i += 1

    return trades


# =========================================================
# METRICS / SCORE
# =========================================================
def calc_metrics(trades: List[Dict]) -> Dict:
    if not trades:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "timeouts": 0,
            "win_rate": 0.0,
            "total_points": 0.0,
            "total_r": 0.0,
            "avg_r": 0.0,
            "expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_dd_r": 0.0,
            "avg_hold_bars": 0.0,
        }

    arr_r = np.array([t["result_r"] for t in trades], dtype=float)
    arr_p = np.array([t["result_points"] for t in trades], dtype=float)
    holds = np.array([t["exit_idx"] - t["entry_idx"] for t in trades], dtype=float)

    wins = int(np.sum(arr_r > 0))
    losses = int(np.sum(arr_r < 0))
    timeouts = int(sum(1 for t in trades if t["exit_reason"] == "timeout"))

    gross_profit = float(np.sum(arr_r[arr_r > 0])) if np.any(arr_r > 0) else 0.0
    gross_loss = abs(float(np.sum(arr_r[arr_r < 0]))) if np.any(arr_r < 0) else 0.0
    pf = gross_profit / gross_loss if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)

    equity = np.cumsum(arr_r)
    peaks = np.maximum.accumulate(equity) if len(equity) else np.array([0.0])
    dd = peaks - equity if len(equity) else np.array([0.0])
    max_dd_r = float(np.max(dd)) if len(dd) else 0.0

    total_r = float(np.sum(arr_r))
    avg_r = float(np.mean(arr_r))
    total_points = float(np.sum(arr_p))
    expectancy_r = avg_r
    win_rate = (wins / len(trades)) * 100.0

    return {
        "trades": len(trades),
        "wins": wins,
        "losses": losses,
        "timeouts": timeouts,
        "win_rate": win_rate,
        "total_points": total_points,
        "total_r": total_r,
        "avg_r": avg_r,
        "expectancy_r": expectancy_r,
        "profit_factor": pf,
        "max_dd_r": max_dd_r,
        "avg_hold_bars": float(np.mean(holds)) if len(holds) else 0.0,
    }


def robust_score(train_m: Dict, valid_m: Dict, test_m: Dict) -> float:
    if train_m["trades"] < 8:
        return -2000 + train_m["trades"]
    if valid_m["trades"] < 3:
        return -1000 + valid_m["trades"]
    if test_m["trades"] < 3:
        return -1000 + test_m["trades"]

    score = 0.0
    score += min(valid_m["profit_factor"], 4.0) * 18.0
    score += min(test_m["profit_factor"], 4.0) * 22.0
    score += valid_m["total_r"] * 1.5
    score += test_m["total_r"] * 2.0
    score += valid_m["avg_r"] * 25.0
    score += test_m["avg_r"] * 30.0
    score += (valid_m["win_rate"] / 100.0) * 4.0
    score += (test_m["win_rate"] / 100.0) * 4.0
    score -= valid_m["max_dd_r"] * 1.5
    score -= test_m["max_dd_r"] * 2.0

    pf_gap = abs(valid_m["profit_factor"] - test_m["profit_factor"])
    score -= pf_gap * 6.0

    r_gap = abs(valid_m["total_r"] - test_m["total_r"])
    score -= r_gap * 1.0

    return score


# =========================================================
# PARAM SPACE
# =========================================================
def sample_params(rng: random.Random) -> Dict:
    session_start = rng.randint(8, 12)
    session_end = rng.randint(max(13, session_start + 1), 18)
    ema_pairs = [(5, 13), (5, 21), (9, 21), (9, 34), (13, 34), (21, 50)]
    ema_fast, ema_slow = rng.choice(ema_pairs)

    return {
        "use_session": rng.choice([True, False]),
        "session_start": session_start,
        "session_end": session_end,
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "slippage": rng.randint(0, 5),
        "global_max_hold_bars": rng.randint(3, 80),

        "bo_lookback": rng.choice([5, 8, 13, 21]),
        "bo_buffer": rng.randint(0, 20),
        "bo_min_range": rng.randint(0, 20),
        "bo_min_body": rng.randint(0, 20),
        "bo_min_atr_ratio": round(rng.uniform(0.0, 1.2), 2),
        "bo_expansion_body_atr": round(rng.uniform(0.0, 1.2), 2),
        "bo_vol_mult": round(rng.uniform(0.0, 1.3), 2),
        "bo_slope_min": round(rng.uniform(0.0, 1.0), 4),
        "bo_require_trend": rng.choice([True, False]),
        "bo_stop_points": rng.randint(10, 150),
        "bo_rr": round(rng.uniform(0.8, 5.0), 2),
        "breakout_min_score": round(rng.uniform(0.0, 4.0), 2),

        "sw_sweep_buffer": rng.randint(0, 15),
        "sw_rejection_body_atr": round(rng.uniform(0.0, 1.0), 2),
        "sw_stop_buffer": rng.randint(1, 20),
        "sw_rr": round(rng.uniform(0.8, 5.0), 2),
        "sweep_min_score": round(rng.uniform(0.0, 4.0), 2),

        "smc_bos_lookback": rng.choice([5, 8, 13, 21]),
        "smc_bos_buffer": rng.randint(0, 15),
        "smc_displacement_body_atr": round(rng.uniform(0.0, 1.2), 2),
        "smc_pullback_atr": round(rng.uniform(0.0, 1.2), 2),
        "smc_stop_buffer": rng.randint(1, 20),
        "smc_rr": round(rng.uniform(0.8, 6.0), 2),
        "smc_min_score": round(rng.uniform(0.0, 5.0), 2),
    }


# =========================================================
# WORKERS
# =========================================================
def worker_init(csv_path: str):
    global G_ARR
    base_df = load_csv(csv_path)
    feat_df = add_features(base_df)
    G_ARR = build_arrays(feat_df)


def evaluate_candidate(candidate_id: int, params: Dict) -> Dict:
    global G_ARR
    arr = G_ARR
    n = int(arr["n"][0])

    splits = split_walkforward(n, train_pct=0.60, valid_pct=0.20)

    train_trades = run_backtest_multi_setup(arr, *splits["train"], params)
    valid_trades = run_backtest_multi_setup(arr, *splits["valid"], params)
    test_trades = run_backtest_multi_setup(arr, *splits["test"], params)

    train_m = calc_metrics(train_trades)
    valid_m = calc_metrics(valid_trades)
    test_m = calc_metrics(test_trades)

    score = robust_score(train_m, valid_m, test_m)

    return {
        "candidate_id": candidate_id,
        "score": score,
        **params,

        "train_trades": train_m["trades"],
        "train_pf": train_m["profit_factor"],
        "train_total_r": train_m["total_r"],
        "train_avg_r": train_m["avg_r"],
        "train_win_rate": train_m["win_rate"],
        "train_max_dd_r": train_m["max_dd_r"],

        "valid_trades": valid_m["trades"],
        "valid_pf": valid_m["profit_factor"],
        "valid_total_r": valid_m["total_r"],
        "valid_avg_r": valid_m["avg_r"],
        "valid_win_rate": valid_m["win_rate"],
        "valid_max_dd_r": valid_m["max_dd_r"],

        "test_trades": test_m["trades"],
        "test_pf": test_m["profit_factor"],
        "test_total_r": test_m["total_r"],
        "test_avg_r": test_m["avg_r"],
        "test_win_rate": test_m["win_rate"],
        "test_max_dd_r": test_m["max_dd_r"],
    }


def evaluate_batch(batch: List[Tuple[int, Dict]]) -> List[Dict]:
    out = []
    for candidate_id, params in batch:
        out.append(evaluate_candidate(candidate_id, params))
    return out


# =========================================================
# SAVE / AUTOSAVE
# =========================================================
def save_all_results(rows: List[Dict], path: str):
    if not rows:
        return
    pd.DataFrame(rows).to_csv(path, index=False)


def save_top_results(rows: List[Dict], path: str, top_k: int):
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values("score", ascending=False).head(top_k)
    df.to_csv(path, index=False)


def save_best_json(best_row: Dict, path: str):
    if not best_row:
        return
    with open(path, "w", encoding="utf-8") as f:
        json.dump(best_row, f, indent=2, ensure_ascii=False)


def chunk_candidates(candidates: List[Tuple[int, Dict]], batch_size: int) -> List[List[Tuple[int, Dict]]]:
    return [candidates[i:i + batch_size] for i in range(0, len(candidates), batch_size)]


# =========================================================
# MAIN
# =========================================================
def main():
    parser = argparse.ArgumentParser(description="3-in-1 Hedge Fund Optimizer Optimized")
    parser.add_argument("--csv", type=str, default="wdo_m5.csv")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--all-out", type=str, default="optimizer_results_all.csv")
    parser.add_argument("--top-out", type=str, default="optimizer_results_top.csv")
    parser.add_argument("--best-out", type=str, default="best_result.json")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV não encontrado: {args.csv}")

    print("=" * 80)
    print("3-IN-1 HEDGE FUND OPTIMIZER OPTIMIZED START")
    print(f"CSV: {args.csv}")
    print(f"ITERATIONS: {args.iterations}")
    print(f"WORKERS: {args.workers}")
    print(f"BATCH_SIZE: {args.batch_size}")
    print("=" * 80)

    rng = random.Random(args.seed)
    candidates = [(i, sample_params(rng)) for i in range(args.iterations)]
    batches = chunk_candidates(candidates, args.batch_size)

    results: List[Dict] = []
    best_row: Optional[Dict] = None
    best_score = -1e18
    processed = 0
    started = time.time()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=worker_init,
        initargs=(args.csv,),
    ) as ex:
        futures = [ex.submit(evaluate_batch, batch) for batch in batches]

        for fut in as_completed(futures):
            batch_rows = fut.result()
            results.extend(batch_rows)
            processed += len(batch_rows)

            batch_best = max(batch_rows, key=lambda x: x["score"])
            if batch_best["score"] > best_score:
                best_score = batch_best["score"]
                best_row = batch_best
                save_best_json(best_row, args.best_out)
                print(f"NEW BEST | score={best_score:.2f} | candidate_id={best_row['candidate_id']}")

            if processed % 100 == 0 or processed >= args.iterations:
                elapsed = time.time() - started
                rate = processed / elapsed if elapsed > 0 else 0.0
                print(f"[{processed}/{args.iterations}] done | best_score={best_score:.2f} | {rate:.2f} eval/s")

            if processed % args.save_every == 0 or processed >= args.iterations:
                save_all_results(results, args.all_out)
                save_top_results(results, args.top_out, args.top_k)

    save_all_results(results, args.all_out)
    save_top_results(results, args.top_out, args.top_k)
    if best_row is not None:
        save_best_json(best_row, args.best_out)

    print("\nFINAL TOP 10")
    top_df = pd.DataFrame(results).sort_values("score", ascending=False).head(10)
    print(top_df.to_string(index=False))

    print("\nArquivos salvos:")
    print(f"- {args.all_out}")
    print(f"- {args.top_out}")
    print(f"- {args.best_out}")


if __name__ == "__main__":
    main()