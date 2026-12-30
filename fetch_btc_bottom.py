#!/usr/bin/env python3
"""
Bitcoin Composite Bottom Score - Daily Free API Fetcher
Outputs: btc_bottom_data.json
"""

import json
import os
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd
import requests

ICT = timezone(timedelta(hours=7))
OUTPUT_FILE = "btc_bottom_data.json"
TIMEOUT = 25


# ==============================================================================
# 1. SCORING ENGINE (0-100 Normalized Composite)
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
    bottom_th: float,
    watch_th: float,
    neutral_th: float,
    max_pts: float,
) -> Optional[float]:
    """ให้คะแนนเต็มเมื่อ >= bottom_th (เช่น % OI Drawdown ยิ่งลึกยิ่งได้คะแนน)"""
    if val is None or pd.isna(val):
        return None
    if val >= bottom_th:
        return round(max_pts, 2)
    if val <= neutral_th:
        return 0.0
    if val >= watch_th:
        ratio = (val - watch_th) / (bottom_th - watch_th)
        return round((0.5 + 0.5 * ratio) * max_pts, 2)
    ratio = (val - neutral_th) / (watch_th - neutral_th)
    return round((0.5 * ratio) * max_pts, 2)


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
    if ma_200w and price <= ma_200w:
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
    s_oi = score_higher_is_better(oi_drawdown_pct, bottom_th=25.0, watch_th=15.0, neutral_th=5.0, max_pts=max_pts * 0.5)
    if s_fund is not None and s_oi is not None:
        return round(s_fund + s_oi, 2)
    valid = s_fund if s_fund is not None else s_oi
    return round(valid * 2.0, 2)


# ==============================================================================
# 2. DATA FETCHERS
# ==============================================================================

def fetch_coinmetrics_btc() -> pd.DataFrame:
    """ดึงข้อมูลประวัติศาสตร์ BTC ฟรีจาก CoinMetrics Community API (ไม่ต้องใช้ Key)"""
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

    # Derived On-Chain Metrics
    df["RealizedCap"] = df["CapMrktCurUSD"] / df["CapMVRVCur"]
    df["RealizedPrice"] = df["PriceUSD"] / df["CapMVRVCur"]
    df["StdMcap"] = df["CapMrktCurUSD"].expanding(min_periods=30).std(ddof=0)
    df["MVRV_Z"] = (df["CapMrktCurUSD"] - df["RealizedCap"]) / df["StdMcap"]

    # Puell Multiple
    df["Iss_365MA"] = df["IssTotUSD"].rolling(365, min_periods=180).mean()
    df["Puell"] = df["IssTotUSD"] / df["Iss_365MA"]

    # Hash Ribbons (30D vs 60D SMA)
    df["HR_30"] = df["HashRate"].rolling(30, min_periods=15).mean()
    df["HR_60"] = df["HashRate"].rolling(60, min_periods=30).mean()
    df["HR_Cap"] = df["HR_30"] < df["HR_60"]

    # Moving Averages & Mayer Multiple
    df["MA_200D"] = df["PriceUSD"].rolling(200, min_periods=100).mean()
    df["MA_200W"] = df["PriceUSD"].rolling(1400, min_periods=700).mean()
    df["Mayer"] = df["PriceUSD"] / df["MA_200D"]

    return df


def classify_hash_ribbons(df: pd.DataFrame, idx: int) -> str:
    """ตรวจสอบสถานะ Hash Ribbons ณ index ที่ระบุ (ตรวจย้อนหลัง 30 วันหา Recovery Cross)"""
    if pd.isna(df.loc[idx, "HR_30"]) or pd.isna(df.loc[idx, "HR_60"]):
        return "healthy"
    if bool(df.loc[idx, "HR_Cap"]):
        return "capitulating"
    start = max(0, idx - 30)
    recent_cap = df.loc[start:idx - 1, "HR_Cap"].any() if idx > 0 else False
    return "recovery_cross" if recent_cap else "healthy"


def fetch_derivatives() -> Tuple[Optional[float], Optional[float], str]:
    """
    ดึง 30D Avg Funding Rate (%) และ 30D OI Drawdown (%)
    ลอง Binance Futures ก่อน หากติด Geo-block จะสลับไปใช้ OKX Public API อัตโนมัติ
    """
    # --- Primary: Binance Futures ---
    try:
        r_fund = requests.get(
            "https://fapi.binance.com/fapi/v1/fundingRate",
            params={"symbol": "BTCUSDT", "limit": 90},
            timeout=TIMEOUT,
        )
        r_fund.raise_for_status()
        fund_data = r_fund.json()
        avg_fund_pct = float(np.mean([float(x["fundingRate"]) for x in fund_data]) * 100.0)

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

    # --- Fallback: OKX Public API ---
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
        peak_oi, curr_oi = max(oi_vals), oi_vals[0]  # OKX เรียงล่าสุดขึ้นก่อน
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

        # 1) มองหาคีย์ยอดรวมรายวันก่อน (เช่น etfFlow, netFlow)
        day_flow = None
        for k, v in row.items():
            kl = k.lower()
            if any(tok in kl for tok in ("etfflow", "etf_flow", "netflow", "net_flow", "flow")) and "usd" not in kl:
                try:
                    day_flow = float(v)
                    break
                except (TypeError, ValueError):
                    pass

        # 2) หากไม่มีคีย์ผลรวม ให้บวกยอดรายกองทุน (IBIT, FBTC, GBTC ฯลฯ)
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

    # หาวันทำการล่าสุด (ข้ามแถววันหยุดเสาร์-อาทิตย์ที่เป็น 0)
    latest_dt, latest_val = parsed[-1]
    for dt, val in reversed(parsed[-5:]):
        if abs(val) > 1e-9:
            latest_dt, latest_val = dt, val
            break

    # สะสมย้อนหลัง 7 วันปฏิทิน (ครอบคลุม 5 วันทำการเต็ม)
    cutoff = latest_dt - pd.Timedelta(days=6)
    sum_7d = sum(val for dt, val in parsed if cutoff <= dt <= latest_dt)

    out["latest_btc"] = round(float(latest_val), 1)
    out["sum_7d_btc"] = round(float(sum_7d), 1)
    out["latest_date"] = latest_dt.strftime("%Y-%m-%d")
    out["source"] = "BGeometrics Free API"
    return out


def fetch_bgeometrics_metrics() -> Dict[str, Any]:
    """
    ดึง LTH-SOPR (7D-EMA), % Supply in Profit และ Spot ETF Net Flow จาก BGeometrics Free API
    """
    token = os.getenv("BGEOMETRICS_TOKEN", "").strip()
    result = {
        "lth_sopr_7d": None,
        "supply_in_profit_pct": None,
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
        # 1) LTH-SOPR -> คำนวณ 7D EMA
        sopr_data = get_bg("lth-sopr")
        if isinstance(sopr_data, list) and len(sopr_data) >= 7:
            vals = [v for row in sopr_data[-30:] if (v := _extract_bg_numeric(row)) is not None]
            if len(vals) >= 7:
                ema7 = pd.Series(vals).ewm(span=7, adjust=False).mean().iloc[-1]
                result["lth_sopr_7d"] = round(float(ema7), 4)

        # 2) Supply in Profit / Loss -> คำนวณ %
        sp_val = _extract_bg_numeric(get_bg("supply-profit/last"))
        sl_val = _extract_bg_numeric(get_bg("supply-loss/last"))
        if sp_val is not None and sl_val is not None and (sp_val + sl_val) > 0:
            result["supply_in_profit_pct"] = round(sp_val / (sp_val + sl_val) * 100.0, 2)

        result["source"] = "BGeometrics Free API"
    except Exception as e:
        result["source"] = f"BGeometrics Error ({type(e).__name__})"

    # 3) Spot Bitcoin ETF Net Flow (แยก try/except เพื่อไม่ให้กระทบตัวอื่น)
    try:
        etf_rows = get_bg("etf-flow-btc")
        result["etf_flow"] = _parse_etf_flow_btc(etf_rows)
    except Exception as e:
        result["etf_flow"]["source"] = f"ETF Error ({type(e).__name__})"

    return result

    def get_bg(endpoint: str):
        url = f"https://api.bgeometrics.com/v1/{endpoint}"
        r = requests.get(url, params={"token": token}, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    try:
        # 1) LTH-SOPR -> คำนวณ 7D EMA
        sopr_data = get_bg("lth-sopr")
        if isinstance(sopr_data, list) and len(sopr_data) >= 7:
            vals = [float(list(row.values())[-1]) for row in sopr_data[-30:]]
            ema7 = pd.Series(vals).ewm(span=7, adjust=False).mean().iloc[-1]
            result["lth_sopr_7d"] = round(float(ema7), 4)

        # 2) Supply in Profit / Loss -> คำนวณ %
        sp_data = get_bg("supply-profit/last")
        sl_data = get_bg("supply-loss/last")
        sp_val = float(list(sp_data.values())[-1]) if isinstance(sp_data, dict) else float(list(sp_data[-1].values())[-1])
        sl_val = float(list(sl_data.values())[-1]) if isinstance(sl_data, dict) else float(list(sl_data[-1].values())[-1])
        if (sp_val + sl_val) > 0:
            result["supply_in_profit_pct"] = round(sp_val / (sp_val + sl_val) * 100.0, 2)

        result["source"] = "BGeometrics Free API"
    except Exception as e:
        result["source"] = f"BGeometrics Error ({type(e).__name__})"

    return result


def fetch_macro_overlay() -> Dict[str, Optional[float]]:
    """ดึง US 10Y Yield และ DXY จาก Yahoo Finance เป็นตัวกรองมหภาค"""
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
# 3. MAIN PIPELINE & JSON EXPORT
# ==============================================================================

def compute_composite(metrics_scores: Dict[str, Tuple[Optional[float], float]]) -> Tuple[float, float, int, int]:
    """คำนวณคะแนนรวมแบบ Normalized 0-100 กรณีบางตัวชี้วัดยังไม่มีข้อมูล"""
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


def main():
    print("[1/4] Fetching CoinMetrics BTC history...")
    df = fetch_coinmetrics_btc()
    latest_idx = len(df) - 1
    latest = df.iloc[latest_idx]

    print("[2/4] Fetching Derivatives (Funding & OI)...")
    funding_pct, oi_dd_pct, deriv_src = fetch_derivatives()

    print("[3/4] Fetching BGeometrics (LTH-SOPR & Supply in Profit)...")
    bg = fetch_bgeometrics_metrics()

    print("[4/4] Fetching Macro Overlay (US10Y & DXY)...")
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

    # Latest Scores
    scores_map = {
        "mvrv_z": (score_lower_is_better(mvrv_z, 0.0, 1.0, 2.0, 20.0), 20.0),
        "price_rp": (score_lower_is_better(price_rp_ratio, 1.0, 1.15, 1.50, 15.0), 15.0),
        "lth_sopr": (score_lower_is_better(bg["lth_sopr_7d"], 0.98, 1.05, 1.25, 15.0), 15.0),
        "supply_profit": (score_lower_is_better(bg["supply_in_profit_pct"], 50.0, 60.0, 75.0, 10.0), 10.0),
        "puell": (score_lower_is_better(puell, 0.50, 0.70, 1.00, 7.5), 7.5),
        "hash_ribbons": (score_hash_ribbons(hr_state, 7.5), 7.5),
        "mayer_200w": (score_mayer_and_200w(price, ma_200w, mayer, 15.0), 15.0),
        "deriv": (score_derivatives(funding_pct, oi_dd_pct, 10.0), 10.0),
    }
    comp_score, coverage_weight, active_cnt, total_cnt = compute_composite(scores_map)

    # Build 30-Day Historical Score Trend (from Core On-Chain history for consistent momentum)
    history_30d = []
    start_hist = max(0, latest_idx - 29)
    for i in range(start_hist, latest_idx + 1):
        row = df.iloc[i]
        h_state = classify_hash_ribbons(df, i)
        h_map = {
            "mvrv_z": (score_lower_is_better(float(row["MVRV_Z"]), 0.0, 1.0, 2.0, 20.0), 20.0),
            "price_rp": (score_lower_is_better(float(row["CapMVRVCur"]), 1.0, 1.15, 1.50, 15.0), 15.0),
            "puell": (score_lower_is_better(float(row["Puell"]), 0.50, 0.70, 1.00, 7.5), 7.5),
            "hash_ribbons": (score_hash_ribbons(h_state, 7.5), 7.5),
            "mayer_200w": (score_mayer_and_200w(float(row["PriceUSD"]), float(row["MA_200W"]), float(row["Mayer"]), 15.0), 15.0),
        }
        # ใช้ค่าล่าสุดในวันสุดท้ายเพื่อให้กราฟจบตรงกับคะแนนปัจจุบัน
        if i == latest_idx:
            day_score = comp_score
        else:
            day_score, _, _, _ = compute_composite(h_map)
        history_30d.append({
            "date": row["time"].strftime("%Y-%m-%d"),
            "price": round(float(row["PriceUSD"]), 0),
            "score": day_score,
        })

    delta_7d = round(history_30d[-1]["score"] - history_30d[-8]["score"], 1) if len(history_30d) >= 8 else 0.0
    delta_30d = round(history_30d[-1]["score"] - history_30d[0]["score"], 1) if len(history_30d) >= 2 else 0.0

    payload = {
        "updated_at_ict": datetime.now(ICT).strftime("%Y-%m-%d %H:%M ICT"),
        "data_date": latest["time"].strftime("%Y-%m-%d"),
        "spot_price": price,
        "composite_score": comp_score,
        "delta_7d": delta_7d,
        "delta_30d": delta_30d,
        "coverage_weight": coverage_weight,
        "active_metrics": f"{active_cnt}/{total_cnt}",
        "macro": macro,
        "etf_flow": bg["etf_flow"],
        "floors": {
            "realized_price": realized_price,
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
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"Done! Saved {OUTPUT_FILE} | BTC=${price:,.0f} | Score={comp_score}/100 ({active_cnt}/{total_cnt} metrics)")


if __name__ == "__main__":
    main()
