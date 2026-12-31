#!/usr/bin/env python3
"""
Bitcoin Composite Bottom & Cycle Board v2 - Daily Free API Fetcher
Outputs: btc_bottom_data.json
"""

import json
import os
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import pandas as pd
import requests

ICT = timezone(timedelta(hours=7))
OUTPUT_FILE = "btc_bottom_data.json"
TIMEOUT = 25


# ==============================================================================
# 1. SCORING ENGINE (BOTTOM SCORE + TOP RISK SCORE)
# ==============================================================================

def score_lower_is_better(
    val: Optional[float],
    bottom_th: float,
    watch_th: float,
    neutral_th: float,
    max_pts: float,
) -> Optional[float]:
    """ให้คะแนนเต็มเมื่อ <= bottom_th, ครึ่งคะแนนที่ watch_th, และ 0 เมื่อ >= neutral_th"""
    if val is None or pd.isna(val):
        return None
    if val <= bottom_th:
        return round(max_pts, 2)
    if val >= neutral_th:
        return 0.0
    if val <= watch_th:
        ratio = (watch_th - val) / (watch_th - bottom_th)
        return round((0.5 + 0.5 * ratio) * max_pts, 2)
    ratio = (neutral_th - val) / (neutral_th - watch_th)
    return round((0.5 * ratio) * max_pts, 2)


def score_higher_is_better(
    val: Optional[float],
    top_th: float,
    watch_th: float,
    neutral_th: float,
    max_pts: float,
) -> Optional[float]:
    """ให้คะแนนเต็มเมื่อ >= top_th, ครึ่งคะแนนที่ watch_th, และ 0 เมื่อ <= neutral_th"""
    if val is None or pd.isna(val):
        return None
    if val >= top_th:
        return round(max_pts, 2)
    if val <= neutral_th:
        return 0.0
    if val >= watch_th:
        ratio = (val - watch_th) / (top_th - watch_th)
        return round((0.5 + 0.5 * ratio) * max_pts, 2)
    ratio = (val - neutral_th) / (watch_th - neutral_th)
    return round((0.5 * ratio) * max_pts, 2)


def score_lower_vec(s: pd.Series, bottom_th: float, watch_th: float, neutral_th: float, max_pts: float) -> pd.Series:
    out = pd.Series(np.nan, index=s.index, dtype=float)
    valid = s.notna()
    v = s[valid]
    res = np.where(
        v <= bottom_th,
        max_pts,
        np.where(
            v >= neutral_th,
            0.0,
            np.where(
                v <= watch_th,
                (0.5 + 0.5 * (watch_th - v) / (watch_th - bottom_th)) * max_pts,
                (0.5 * (neutral_th - v) / (neutral_th - watch_th)) * max_pts,
            ),
        ),
    )
    out.loc[valid] = res
    return out


def score_hash_ribbons(state: Optional[str], max_pts: float = 7.5) -> Optional[float]:
    if state == "recovery_cross":
        return max_pts
    if state == "capitulating":
        return round(max_pts * 0.5, 2)
    if state == "healthy":
        return 0.0
    return None


def score_mayer_and_200w(
    price: Optional[float],
    ma_200w: Optional[float],
    mayer: Optional[float],
    max_pts: float = 15.0,
) -> Optional[float]:
    if price is None or mayer is None:
        return None
    if ma_200w and not pd.isna(ma_200w) and price <= ma_200w:
        return max_pts
    return score_lower_is_better(mayer, bottom_th=0.70, watch_th=0.85, neutral_th=1.10, max_pts=max_pts)


def score_derivatives(
    funding_8h_pct: Optional[float],
    oi_drawdown_pct: Optional[float],
    max_pts: float = 10.0,
) -> Optional[float]:
    if funding_8h_pct is None and oi_drawdown_pct is None:
        return None
    s_fund = score_lower_is_better(funding_8h_pct, bottom_th=0.0, watch_th=0.005, neutral_th=0.015, max_pts=max_pts * 0.5)
    s_oi = score_higher_is_better(oi_drawdown_pct, top_th=25.0, watch_th=15.0, neutral_th=5.0, max_pts=max_pts * 0.5)
    if s_fund is not None and s_oi is not None:
        return round(s_fund + s_oi, 2)
    valid = s_fund if s_fund is not None else s_oi
    return round(valid * 2.0, 2)


def compute_composite(metrics_scores: Dict[str, Tuple[Optional[float], float]]) -> Tuple[float, float, int, int]:
    earned = 0.0
    active_max = 0.0
    active_cnt = 0
    for sc, max_p in metrics_scores.values():
        if sc is not None:
            earned += sc
            active_max += max_p
            active_cnt += 1
    normalized = round((earned / active_max) * 100.0, 1) if active_max > 0 else 0.0
    coverage = round(active_max, 1)
    return normalized, coverage, active_cnt, len(metrics_scores)


# ==============================================================================
# 2. DATA FETCHERS
# ==============================================================================

def fetch_coinmetrics_btc() -> pd.DataFrame:
    """ดึงข้อมูลประวัติศาสตร์ BTC ฟรีจาก CoinMetrics Community API"""
    base_url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    params = {
        "assets": "btc",
        "metrics": "PriceUSD,CapMrktCurUSD,CapMVRVCur,IssTotUSD,HashRate",
        "frequency": "1d",
        "start_time": "2011-01-01",
        "page_size": 10000,
    }
    rows = []
    url = base_url
    while url:
        resp = requests.get(url, params=params if url == base_url else None, timeout=TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
        rows.extend(payload.get("data", []))
        url = payload.get("next_page_url")

    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    for col in ["PriceUSD", "CapMrktCurUSD", "CapMVRVCur", "IssTotUSD", "HashRate"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("time").dropna(subset=["PriceUSD", "CapMrktCurUSD", "CapMVRVCur"]).reset_index(drop=True)

    # Core On-Chain & Moving Averages (Zero Look-Ahead)
    df["RealizedCap"] = df["CapMrktCurUSD"] / df["CapMVRVCur"]
    df["RealizedPrice"] = df["PriceUSD"] / df["CapMVRVCur"]
    df["StdMcap"] = df["CapMrktCurUSD"].expanding(min_periods=30).std(ddof=0)
    df["MVRV_Z"] = (df["CapMrktCurUSD"] - df["RealizedCap"]) / df["StdMcap"]

    df["Iss_365MA"] = df["IssTotUSD"].rolling(365, min_periods=180).mean()
    df["Puell"] = df["IssTotUSD"] / df["Iss_365MA"]

    df["HR_30"] = df["HashRate"].rolling(30, min_periods=15).mean()
    df["HR_60"] = df["HashRate"].rolling(60, min_periods=30).mean()
    df["HR_Cap"] = df["HR_30"] < df["HR_60"]
    df["HR_RecentCap"] = df["HR_Cap"].shift(1).rolling(30, min_periods=1).max().fillna(0) > 0

    df["MA_200D"] = df["PriceUSD"].rolling(200, min_periods=100).mean()
    df["MA_200W"] = df["PriceUSD"].rolling(1400, min_periods=700).mean()
    df["Mayer"] = df["PriceUSD"] / df["MA_200D"]

    # Vectorized Historical Core Bottom Score (for 30D / 1Y / 4Y & Days-in-Zone)
    s_mvrv = score_lower_vec(df["MVRV_Z"], 0.0, 1.0, 2.0, 20.0)
    s_rp = score_lower_vec(df["CapMVRVCur"], 1.0, 1.15, 1.50, 15.0)
    s_puell = score_lower_vec(df["Puell"], 0.50, 0.70, 1.00, 7.5)

    s_hr = pd.Series(np.nan, index=df.index, dtype=float)
    hr_valid = df["HR_30"].notna() & df["HR_60"].notna()
    s_hr.loc[hr_valid] = np.where(
        df.loc[hr_valid, "HR_Cap"], 3.75,
        np.where(df.loc[hr_valid, "HR_RecentCap"], 7.5, 0.0)
    )

    s_mayer_raw = score_lower_vec(df["Mayer"], 0.70, 0.85, 1.10, 15.0)
    below_200w = df["MA_200W"].notna() & (df["PriceUSD"] <= df["MA_200W"])
    s_mayer = pd.Series(np.where(below_200w, 15.0, s_mayer_raw), index=df.index)

    earned = pd.Series(0.0, index=df.index)
    active_max = pd.Series(0.0, index=df.index)
    for sc, w in [(s_mvrv, 20.0), (s_rp, 15.0), (s_puell, 7.5), (s_hr, 7.5), (s_mayer, 15.0)]:
        mask = sc.notna()
        earned = earned + sc.fillna(0.0)
        active_max = active_max + np.where(mask, w, 0.0)

    df["CoreScore"] = np.where(active_max > 0, (earned / active_max) * 100.0, np.nan).round(1)
    return df


def classify_hash_ribbons(df: pd.DataFrame, idx: int) -> str:
    if pd.isna(df.loc[idx, "HR_30"]) or pd.isna(df.loc[idx, "HR_60"]):
        return "healthy"
    if bool(df.loc[idx, "HR_Cap"]):
        return "capitulating"
    return "recovery_cross" if bool(df.loc[idx, "HR_RecentCap"]) else "healthy"


def fetch_derivatives() -> Tuple[Optional[float], Optional[float], str]:
    """ดึง 30D Avg Funding Rate (%) และ 30D OI Drawdown (%) จาก Binance -> OKX"""
    try:
        r_fund = requests.get(
            "https://fapi.binance.com/fapi/v1/fundingRate",
            params={"symbol": "BTCUSDT", "limit": 90},
            timeout=TIMEOUT,
        )
        r_fund.raise_for_status()
        avg_fund_pct = float(np.mean([float(x["fundingRate"]) for x in r_fund.json()]) * 100.0)

        r_oi = requests.get(
            "https://fapi.binance.com/futures/data/openInterestHist",
            params={"symbol": "BTCUSDT", "period": "1d", "limit": 30},
            timeout=TIMEOUT,
        )
        r_oi.raise_for_status()
        oi_vals = [float(x["sumOpenInterestValue"]) for x in r_oi.json()]
        peak_oi, curr_oi = max(oi_vals), oi_vals[-1]
        oi_dd_pct = max(0.0, (peak_oi - curr_oi) / peak_oi * 100.0)
        return round(avg_fund_pct, 4), round(oi_dd_pct, 2), "Binance Futures API"
    except Exception:
        pass

    try:
        r_fund = requests.get(
            "https://www.okx.com/api/v5/public/funding-rate-history",
            params={"instId": "BTC-USDT-SWAP", "limit": "90"},
            timeout=TIMEOUT,
        )
        r_fund.raise_for_status()
        fund_rows = r_fund.json().get("data", [])
        avg_fund_pct = float(np.mean([float(x["fundingRate"]) for x in fund_rows]) * 100.0)

        r_oi = requests.get(
            "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume",
            params={"ccy": "BTC", "period": "1D"},
            timeout=TIMEOUT,
        )
        r_oi.raise_for_status()
        oi_rows = r_oi.json().get("data", [])[:30]
        oi_vals = [float(x[1]) for x in oi_rows]
        peak_oi, curr_oi = max(oi_vals), oi_vals[0]
        oi_dd_pct = max(0.0, (peak_oi - curr_oi) / peak_oi * 100.0)
        return round(avg_fund_pct, 4), round(oi_dd_pct, 2), "OKX Public API (Fallback)"
    except Exception:
        return None, None, "Unavailable"


def _extract_bg_numeric(row: Any) -> Optional[float]:
    """ดึงค่าตัวเลขหลักจาก JSON ของ BGeometrics โดยไม่พึ่งลำดับคอลัมน์สุดท้าย"""
    if isinstance(row, list) and row:
        row = row[-1]
    if not isinstance(row, dict):
        return None
    skip = {"d", "date", "unixts", "timestamp", "t"}
    for k, v in row.items():
        if k.lower() not in skip:
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return None


def _parse_etf_flow_btc(rows: Any) -> Dict[str, Any]:
    """คำนวณ Spot ETF Net Flow วันทำการล่าสุด และยอดสะสม 7 วัน (หน่วย BTC)"""
    out = {"latest_btc": None, "sum_7d_btc": None, "latest_date": None, "source": "Unavailable"}
    if not isinstance(rows, list) or not rows:
        return out

    skip_keys = {"d", "date", "unixts", "timestamp", "t", "price", "btcprice", "btc_price"}
    parsed = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        dt_str = row.get("d") or row.get("date")
        if not dt_str:
            continue

        day_flow = None
        for k, v in row.items():
            kl = k.lower()
            if any(tok in kl for tok in ("etfflow", "etf_flow", "netflow", "net_flow", "flow")) and "usd" not in kl:
                try:
                    day_flow = float(v)
                    break
                except (TypeError, ValueError):
                    pass

        if day_flow is None:
            vals = []
            for k, v in row.items():
                kl = k.lower()
                if kl in skip_keys or "usd" in kl or "total" in kl or "balance" in kl:
                    continue
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    pass
            if vals:
                day_flow = sum(vals)

        if day_flow is not None:
            parsed.append((pd.to_datetime(dt_str), day_flow))

    if not parsed:
        return out

    parsed.sort(key=lambda x: x[0])

    latest_dt, latest_val = parsed[-1]
    for dt, val in reversed(parsed[-5:]):
        if abs(val) > 1e-9:
            latest_dt, latest_val = dt, val
            break

    cutoff = latest_dt - pd.Timedelta(days=6)
    sum_7d = sum(val for dt, val in parsed if cutoff <= dt <= latest_dt)

    out["latest_btc"] = round(float(latest_val), 1)
    out["sum_7d_btc"] = round(float(sum_7d), 1)
    out["latest_date"] = latest_dt.strftime("%Y-%m-%d")
    out["source"] = "BGeometrics Free API"
    return out


def fetch_bgeometrics_metrics() -> Dict[str, Any]:
    """
    ดึง LTH-SOPR (7D-EMA), % Supply in Profit, Spot ETF Flow และ STH Realized Price
    ใช้โควตาฟรี 5 req/วัน (จากโควตา 10/ชม., 15/วัน)
    """
    token = os.getenv("BGEOMETRICS_TOKEN", "").strip()
    result = {
        "lth_sopr_7d": None,
        "supply_in_profit_pct": None,
        "sth_realized_price": None,
        "etf_flow": {"latest_btc": None, "sum_7d_btc": None, "latest_date": None, "source": "No Token"},
        "source": "Manual / No Token",
    }
    if not token:
        return result

    def get_bg(endpoint: str):
        url = f"https://api.bgeometrics.com/v1/{endpoint}"
        r = requests.get(url, params={"token": token}, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    try:
        sopr_data = get_bg("lth-sopr")
        if isinstance(sopr_data, list) and len(sopr_data) >= 7:
            vals = [v for row in sopr_data[-30:] if (v := _extract_bg_numeric(row)) is not None]
            if len(vals) >= 7:
                ema7 = pd.Series(vals).ewm(span=7, adjust=False).mean().iloc[-1]
                result["lth_sopr_7d"] = round(float(ema7), 4)

        sp_val = _extract_bg_numeric(get_bg("supply-profit/last"))
        sl_val = _extract_bg_numeric(get_bg("supply-loss/last"))
        if sp_val is not None and sl_val is not None and (sp_val + sl_val) > 0:
            result["supply_in_profit_pct"] = round(sp_val / (sp_val + sl_val) * 100.0, 2)

        result["source"] = "BGeometrics Free API"
    except Exception as e:
        result["source"] = f"BGeometrics Error ({type(e).__name__})"

    try:
        etf_rows = get_bg("etf-flow-btc")
        result["etf_flow"] = _parse_etf_flow_btc(etf_rows)
    except Exception as e:
        result["etf_flow"]["source"] = f"ETF Error ({type(e).__name__})"

    try:
        sth_raw = get_bg("sth-realized-price/last")
        sth_val = _extract_bg_numeric(sth_raw)
        if sth_val is not None and sth_val > 1000:
            result["sth_realized_price"] = round(float(sth_val), 2)
    except Exception:
        pass

    return result


def fetch_stablecoin_liquidity() -> Dict[str, Any]:
    """ดึงสภาพคล่อง Stablecoin (USDT + USDC 30D Change) ฟรีจาก DefiLlama"""
    out = {
        "total_b": None,
        "change_30d_b": None,
        "change_30d_pct": None,
        "latest_date": None,
        "source": "Unavailable",
    }

    def _parse_llama(url: str) -> Dict[int, float]:
        r = requests.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        series = {}
        for row in r.json():
            ts = int(row.get("date", 0))
            circ = row.get("totalCirculatingUSD") or row.get("totalCirculating") or {}
            val = circ.get("peggedUSD")
            if ts > 0 and val is not None:
                series[ts] = float(val)
        return series

    try:
        usdt = _parse_llama("https://stablecoins.llama.fi/stablecoincharts/all?stablecoin=1")
        usdc = _parse_llama("https://stablecoins.llama.fi/stablecoincharts/all?stablecoin=2")
        common_ts = sorted(set(usdt.keys()) & set(usdc.keys()))
        if len(common_ts) >= 31:
            latest_ts = common_ts[-1]
            target_ts = latest_ts - 30 * 86400
            prev_ts = min(common_ts, key=lambda t: abs(t - target_ts))
            curr = usdt[latest_ts] + usdc[latest_ts]
            prev = usdt[prev_ts] + usdc[prev_ts]
            out["total_b"] = round(curr / 1e9, 2)
            out["change_30d_b"] = round((curr - prev) / 1e9, 2)
            out["change_30d_pct"] = round((curr / prev - 1.0) * 100.0, 2) if prev > 0 else 0.0
            out["latest_date"] = datetime.fromtimestamp(latest_ts, tz=timezone.utc).strftime("%Y-%m-%d")
            out["source"] = "DefiLlama (USDT+USDC)"
            return out
    except Exception:
        pass

    # Fallback: Total All Stablecoins
    try:
        tot = _parse_llama("https://stablecoins.llama.fi/stablecoincharts/all")
        ts_list = sorted(tot.keys())
        if len(ts_list) >= 31:
            latest_ts = ts_list[-1]
            target_ts = latest_ts - 30 * 86400
            prev_ts = min(ts_list, key=lambda t: abs(t - target_ts))
            curr, prev = tot[latest_ts], tot[prev_ts]
            out["total_b"] = round(curr / 1e9, 2)
            out["change_30d_b"] = round((curr - prev) / 1e9, 2)
            out["change_30d_pct"] = round((curr / prev - 1.0) * 100.0, 2) if prev > 0 else 0.0
            out["latest_date"] = datetime.fromtimestamp(latest_ts, tz=timezone.utc).strftime("%Y-%m-%d")
            out["source"] = "DefiLlama (All Stables)"
    except Exception:
        pass

    return out


def fetch_macro_overlay() -> Dict[str, Optional[float]]:
    out = {"us10y": None, "dxy": None}
    try:
        import yfinance as yf
        for key, ticker in [("us10y", "^TNX"), ("dxy", "DX-Y.NYB")]:
            hist = yf.Ticker(ticker).history(period="5d")
            if not hist.empty:
                out[key] = round(float(hist["Close"].dropna().iloc[-1]), 2)
    except Exception:
        pass
    return out


# ==============================================================================
# 3. HISTORY & ZONE STATS BUILDERS
# ==============================================================================

def build_sampled_history(df: pd.DataFrame, lookback_days: int, step: int, latest_score: float) -> List[Dict[str, Any]]:
    latest_idx = len(df) - 1
    start_idx = max(0, latest_idx - lookback_days + 1)
    idxs = list(range(start_idx, latest_idx, step))
    if not idxs or idxs[-1] != latest_idx:
        idxs.append(latest_idx)

    series = []
    for i in idxs:
        row = df.iloc[i]
        sc = latest_score if i == latest_idx else float(row["CoreScore"])
        if pd.isna(sc):
            continue
        series.append({
            "date": row["time"].strftime("%Y-%m-%d"),
            "price": round(float(row["PriceUSD"]), 0),
            "score": round(sc, 1),
        })
    return series


def compute_zone_stats(df: pd.DataFrame, latest_score: float) -> Dict[str, int]:
    scores = df["CoreScore"].copy()
    scores.iloc[-1] = latest_score

    def streak_ge(th: float) -> int:
        cnt = 0
        for v in reversed(scores.tolist()):
            if pd.notna(v) and v >= th:
                cnt += 1
            else:
                break
        return cnt

    last_365 = scores.iloc[-365:]
    return {
        "streak_76": streak_ge(76.0),
        "streak_56": streak_ge(56.0),
        "days_76_1y": int((last_365 >= 76.0).sum()),
        "days_56_1y": int((last_365 >= 56.0).sum()),
    }


# ==============================================================================
# 4. MAIN PIPELINE & JSON EXPORT
# ==============================================================================

def main():
    print("[1/5] Fetching CoinMetrics BTC history...")
    df = fetch_coinmetrics_btc()
    latest_idx = len(df) - 1
    latest = df.iloc[latest_idx]

    print("[2/5] Fetching Derivatives (Funding & OI)...")
    funding_pct, oi_dd_pct, deriv_src = fetch_derivatives()

    print("[3/5] Fetching BGeometrics (LTH-SOPR, Supply, ETF Flow, STH RP)...")
    bg = fetch_bgeometrics_metrics()

    print("[4/5] Fetching Stablecoin Liquidity (DefiLlama)...")
    stables = fetch_stablecoin_liquidity()

    print("[5/5] Fetching Macro Overlay (US10Y & DXY)...")
    macro = fetch_macro_overlay()

    # Latest Raw Values
    price = round(float(latest["PriceUSD"]), 2)
    realized_price = round(float(latest["RealizedPrice"]), 2)
    ma_200d = round(float(latest["MA_200D"]), 2)
    ma_200w = round(float(latest["MA_200W"]), 2)
    mvrv_z = round(float(latest["MVRV_Z"]), 3)
    price_rp_ratio = round(float(latest["CapMVRVCur"]), 3)
    puell = round(float(latest["Puell"]), 3)
    hr_state = classify_hash_ribbons(df, latest_idx)
    mayer = round(float(latest["Mayer"]), 3)

    # Bottom Composite Score (0-100)
    bottom_scores = {
        "mvrv_z": (score_lower_is_better(mvrv_z, 0.0, 1.0, 2.0, 20.0), 20.0),
        "price_rp": (score_lower_is_better(price_rp_ratio, 1.0, 1.15, 1.50, 15.0), 15.0),
        "lth_sopr": (score_lower_is_better(bg["lth_sopr_7d"], 0.98, 1.05, 1.25, 15.0), 15.0),
        "supply_profit": (score_lower_is_better(bg["supply_in_profit_pct"], 50.0, 60.0, 75.0, 10.0), 10.0),
        "puell": (score_lower_is_better(puell, 0.50, 0.70, 1.00, 7.5), 7.5),
        "hash_ribbons": (score_hash_ribbons(hr_state, 7.5), 7.5),
        "mayer_200w": (score_mayer_and_200w(price, ma_200w, mayer, 15.0), 15.0),
        "deriv": (score_derivatives(funding_pct, oi_dd_pct, 10.0), 10.0),
    }
    comp_score, coverage_weight, active_cnt, total_cnt = compute_composite(bottom_scores)

    # Euphoria / Top Risk Score (0-100)
    top_scores = {
        "mvrv_z": (score_higher_is_better(mvrv_z, 5.5, 3.2, 1.8, 30.0), 30.0),
        "mayer": (score_higher_is_better(mayer, 2.4, 1.8, 1.3, 25.0), 25.0),
        "puell": (score_higher_is_better(puell, 2.5, 1.7, 1.2, 20.0), 20.0),
        "supply_profit": (score_higher_is_better(bg["supply_in_profit_pct"], 98.0, 93.0, 85.0, 15.0), 15.0),
        "funding": (score_higher_is_better(funding_pct, 0.045, 0.025, 0.012, 10.0), 10.0),
    }
    top_risk_score, _, _, _ = compute_composite(top_scores)

    # Multi-Timeframe History & Zone Stats
    history_30d = build_sampled_history(df, lookback_days=30, step=1, latest_score=comp_score)
    history_1y = build_sampled_history(df, lookback_days=365, step=3, latest_score=comp_score)
    history_4y = build_sampled_history(df, lookback_days=1460, step=7, latest_score=comp_score)
    zone_stats = compute_zone_stats(df, comp_score)

    delta_7d = round(history_30d[-1]["score"] - history_30d[-8]["score"], 1) if len(history_30d) >= 8 else 0.0
    delta_30d = round(history_30d[-1]["score"] - history_30d[0]["score"], 1) if len(history_30d) >= 2 else 0.0

    missing_keys = [k for k, (sc, _) in bottom_scores.items() if sc is None]

    payload = {
        "schema_version": 2,
        "updated_at_ict": datetime.now(ICT).strftime("%Y-%m-%d %H:%M ICT"),
        "data_date": latest["time"].strftime("%Y-%m-%d"),
        "spot_price": price,
        "composite_score": comp_score,
        "top_risk_score": top_risk_score,
        "delta_7d": delta_7d,
        "delta_30d": delta_30d,
        "zone_stats": zone_stats,
        "coverage_weight": coverage_weight,
        "active_metrics": f"{active_cnt}/{total_cnt}",
        "missing_metrics": missing_keys,
        "macro": macro,
        "etf_flow": bg["etf_flow"],
        "stablecoin": stables,
        "floors": {
            "realized_price": realized_price,
            "sth_realized_price": bg["sth_realized_price"],
            "ma_200w": ma_200w,
            "ma_200d": ma_200d,
        },
        "metrics": {
            "mvrv_z": {"value": mvrv_z, "source": "CoinMetrics"},
            "price_rp": {"value": price_rp_ratio, "source": "CoinMetrics"},
            "lth_sopr": {"value": bg["lth_sopr_7d"], "source": bg["source"]},
            "supply_profit": {"value": bg["supply_in_profit_pct"], "source": bg["source"]},
            "puell": {"value": puell, "source": "CoinMetrics"},
            "hash_ribbons": {"value": hr_state, "source": "CoinMetrics"},
            "mayer_200w": {"value": mayer, "source": "CoinMetrics"},
            "deriv": {
                "funding_8h_pct": funding_pct,
                "oi_drawdown_pct": oi_dd_pct,
                "source": deriv_src,
            },
        },
        "history_30d": history_30d,
        "history_1y": history_1y,
        "history_4y": history_4y,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"Done! Saved {OUTPUT_FILE} | BTC=${price:,.0f} | Bottom={comp_score}/100 "
        f"| TopRisk={top_risk_score}/100 | Streak>=76={zone_stats['streak_76']}d | Stables30D={stables['change_30d_pct']}%"
    )


if __name__ == "__main__":
    main()
