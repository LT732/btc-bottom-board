#!/usr/bin/env python3
"""
BTC Composite Bottom Dashboard - Anti-Lookahead Backtester & Data Auditor
Evaluates 2015-Present using CoinMetrics (+ optional BGeometrics history).
"""

import os
from typing import Optional
import numpy as np
import pandas as pd
import requests

TIMEOUT = 30
BACKTEST_START = "2015-01-01"


# ==============================================================================
# 1. SCORING FUNCTIONS (IDENTICAL TO LIVE DASHBOARD)
# ==============================================================================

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


# ==============================================================================
# 2. DATA FETCHERS (WITH SAFE KEY EXTRACTION)
# ==============================================================================

def fetch_coinmetrics_history() -> pd.DataFrame:
    base_url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    params = {
        "assets": "btc",
        "metrics": "PriceUSD,CapMrktCurUSD,CapMVRVCur,IssTotUSD,HashRate",
        "frequency": "1d",
        "start_time": "2011-01-01",
        "page_size": 10000,
    }
    rows, url = [], base_url
    while url:
        r = requests.get(url, params=params if url == base_url else None, timeout=TIMEOUT)
        r.raise_for_status()
        payload = r.json()
        rows.extend(payload.get("data", []))
        url = payload.get("next_page_url")

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize()
    for c in ["PriceUSD", "CapMrktCurUSD", "CapMVRVCur", "IssTotUSD", "HashRate"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values("date").dropna(subset=["PriceUSD", "CapMrktCurUSD", "CapMVRVCur"]).reset_index(drop=True)

    # Zero Look-Ahead Indicators (expanding / backward-looking rolling only)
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
    return df


def _parse_bg_series(rows: list, label: str) -> Optional[pd.DataFrame]:
    """อ่านค่าจาก BGeometrics โดยตรวจชื่อคีย์จริง ไม่พึ่งลำดับคอลัมน์สุดท้าย"""
    if not isinstance(rows, list) or not rows:
        return None
    sample = rows[-1]
    date_key = next((k for k in ["d", "date"] if k in sample), None)
    val_keys = [k for k in sample.keys() if k not in {"d", "date", "unixTs", "timestamp", "t"}]
    if not date_key or not val_keys:
        return None
    vkey = val_keys[0]
    print(f"  [Audit] BGeometrics '{label}' parsed keys -> date='{date_key}', value='{vkey}' (sample={sample})")
    tmp = pd.DataFrame({
        "date": pd.to_datetime([r.get(date_key) for r in rows], errors="coerce").normalize(),
        label: pd.to_numeric([r.get(vkey) for r in rows], errors="coerce"),
    }).dropna().drop_duplicates(subset=["date"])
    return tmp


def merge_bgeometrics_history(df: pd.DataFrame) -> pd.DataFrame:
    token = os.getenv("BGEOMETRICS_TOKEN", "").strip()
    df["LTH_SOPR_7D"] = np.nan
    df["Supply_Profit_Pct"] = np.nan
    if not token:
        print("[Info] No BGEOMETRICS_TOKEN set -> Backtesting with 5 Core On-Chain/Price metrics (65% normalized to 100).")
        return df

    def get_bg(ep: str):
        r = requests.get(f"https://api.bgeometrics.com/v1/{ep}", params={"token": token}, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    try:
        sopr_df = _parse_bg_series(get_bg("lth-sopr"), "lth_sopr_raw")
        if sopr_df is not None:
            sopr_df = sopr_df.sort_values("date")
            sopr_df["LTH_SOPR_7D"] = sopr_df["lth_sopr_raw"].ewm(span=7, adjust=False).mean()
            df = df.merge(sopr_df[["date", "LTH_SOPR_7D"]], on="date", how="left", suffixes=("", "_bg"))
            df["LTH_SOPR_7D"] = df["LTH_SOPR_7D_bg"].combine_first(df["LTH_SOPR_7D"])
            df.drop(columns=["LTH_SOPR_7D_bg"], inplace=True)

        sp_df = _parse_bg_series(get_bg("supply-profit"), "sp")
        sl_df = _parse_bg_series(get_bg("supply-loss"), "sl")
        if sp_df is not None and sl_df is not None:
            sup = sp_df.merge(sl_df, on="date", how="inner")
            sup["Supply_Profit_Pct"] = sup["sp"] / (sup["sp"] + sup["sl"]) * 100.0
            df = df.merge(sup[["date", "Supply_Profit_Pct"]], on="date", how="left", suffixes=("", "_bg"))
            df["Supply_Profit_Pct"] = df["Supply_Profit_Pct_bg"].combine_first(df["Supply_Profit_Pct"])
            df.drop(columns=["Supply_Profit_Pct_bg"], inplace=True)
    except Exception as e:
        print(f"[Warn] BGeometrics historical fetch skipped: {e}")

    return df


# ==============================================================================
# 3. BACKTEST ENGINE (ZERO LOOK-AHEAD, T+1 EXECUTION)
# ==============================================================================

def compute_historical_scores(df: pd.DataFrame) -> pd.DataFrame:
    s_mvrv = score_lower_vec(df["MVRV_Z"], 0.0, 1.0, 2.0, 20.0)
    s_rp = score_lower_vec(df["CapMVRVCur"], 1.0, 1.15, 1.50, 15.0)
    s_sopr = score_lower_vec(df["LTH_SOPR_7D"], 0.98, 1.05, 1.25, 15.0)
    s_sup = score_lower_vec(df["Supply_Profit_Pct"], 50.0, 60.0, 75.0, 10.0)
    s_puell = score_lower_vec(df["Puell"], 0.50, 0.70, 1.00, 7.5)

    s_hr = pd.Series(np.nan, index=df.index, dtype=float)
    hr_valid = df["HR_30"].notna() & df["HR_60"].notna()
    s_hr.loc[hr_valid] = np.where(
        df.loc[hr_valid, "HR_Cap"], 3.75,
        np.where(df.loc[hr_valid, "HR_RecentCap"], 7.5, 0.0)
    )

    s_mayer_raw = score_lower_vec(df["Mayer"], 0.70, 0.85, 1.10, 15.0)
    below_200w = df["MA_200W"].notna() & (df["PriceUSD"] <= df["MA_200W"])
    s_mayer = np.where(below_200w, 15.0, s_mayer_raw)
    s_mayer = pd.Series(s_mayer, index=df.index)

    weights = [
        (s_mvrv, 20.0), (s_rp, 15.0), (s_sopr, 15.0),
        (s_sup, 10.0), (s_puell, 7.5), (s_hr, 7.5), (s_mayer, 15.0)
    ]
    earned = pd.Series(0.0, index=df.index)
    active_max = pd.Series(0.0, index=df.index)
    for sc, w in weights:
        mask = sc.notna()
        earned = earned + sc.fillna(0.0)
        active_max = active_max + np.where(mask, w, 0.0)

    df["Score"] = np.where(active_max > 0, (earned / active_max) * 100.0, np.nan)
    df["Coverage_Pct"] = active_max

    # T+1 Entry Price & Forward Returns (No Look-Ahead)
    entry = df["PriceUSD"].shift(-1)
    df["Entry_T1"] = entry
    df["Ret_180D"] = (df["PriceUSD"].shift(-181) / entry - 1.0) * 100.0
    df["Ret_365D"] = (df["PriceUSD"].shift(-366) / entry - 1.0) * 100.0
    df["Ret_730D"] = (df["PriceUSD"].shift(-731) / entry - 1.0) * 100.0

    # Max Adverse Excursion (Worst Drawdown in next 180D from T+1 entry)
    fut_min_180 = df["PriceUSD"].iloc[::-1].rolling(180, min_periods=180).min().iloc[::-1].shift(-1)
    df["MAE_180D"] = (fut_min_180 / entry - 1.0) * 100.0
    return df


def run_dca_simulation(bt: pd.DataFrame, weekly_budget: float = 100.0):
    """เทียบ Standard DCA vs Score-Weighted Scale-In (เงินต้นรายสัปดาห์เท่ากัน 100%)"""
    wk = bt.iloc[::7].dropna(subset=["Entry_T1", "Score"]).copy()
    final_px = bt["PriceUSD"].iloc[-1]

    # Strategy A: Standard DCA ($100 every week)
    dca_btc = (weekly_budget / wk["Entry_T1"]).sum()
    total_in = weekly_budget * len(wk)

    # Strategy B: Score-Weighted Scale-In (Same $100/week inflow, excess kept in Cash Reserve)
    cash_pool = 0.0
    dyn_btc = 0.0
    for _, row in wk.iterrows():
        px = row["Entry_T1"]
        sc = row["Score"]
        cash_pool += weekly_budget
        if sc < 36:
            spend = min(cash_pool, weekly_budget * 0.25)        # ซื้อ 25% เก็บ 75% ไว้รอลง
        elif sc < 56:
            spend = min(cash_pool, weekly_budget * 1.00)        # ซื้อปกติ 100%
        elif sc < 76:
            spend = min(cash_pool, weekly_budget + cash_pool * 0.10)  # อัดเพิ่ม 10% ของเงินสำรอง
        else:
            spend = min(cash_pool, weekly_budget + cash_pool * 0.25)  # Deep Bottom: อัด 25% ของเงินสำรอง
        dyn_btc += spend / px
        cash_pool -= spend

    dca_val = dca_btc * final_px
    dyn_val = dyn_btc * final_px + cash_pool
    dca_cost = total_in / dca_btc
    dyn_cost = (total_in - cash_pool) / dyn_btc

    print("\n" + "=" * 78)
    print(f"3. PORTFOLIO SIMULATION ({wk['date'].iloc[0].date()} -> {bt['date'].iloc[-1].date()} | ${weekly_budget:.0f}/wk)")
    print("=" * 78)
    print(f"{'Strategy':<28} {'Invested':>10} {'Cash Left':>10} {'Total BTC':>10} {'Avg Cost':>10} {'Total Value':>12}")
    print("-" * 78)
    print(f"{'A. Standard DCA':<28} ${total_in:>9,.0f} ${0:>9,.0f} {dca_btc:>10.4f} ${dca_cost:>9,.0f} ${dca_val:>11,.0f}")
    print(f"{'B. Score-Weighted Scale-In':<28} ${total_in:>9,.0f} ${cash_pool:>9,.0f} {dyn_btc:>10.4f} ${dyn_cost:>9,.0f} ${dyn_val:>11,.0f}")
    print("-" * 78)
    diff_btc_pct = (dyn_btc / dca_btc - 1.0) * 100.0
    diff_val_pct = (dyn_val / dca_val - 1.0) * 100.0
    print(f"Outcome: Score-Weighted holds {diff_btc_pct:+.1f}% BTC and {diff_val_pct:+.1f}% Total Value vs Standard DCA.")


def main():
    print("Fetching CoinMetrics history...")
    df = fetch_coinmetrics_history()
    df = merge_bgeometrics_history(df)
    df = compute_historical_scores(df)

    bt = df[df["date"] >= BACKTEST_START].copy()

    # 1. Zone Performance Table
    bins = [-1, 35.999, 55.999, 75.999, 101]
    labels = ["0-35 (Wait)", "36-55 (Early)", "56-75 (Accum)", "76-100 (Bottom)"]
    bt["Zone"] = pd.cut(bt["Score"], bins=bins, labels=labels)

    print("\n" + "=" * 86)
    print(f"1. ZONE FORWARD PERFORMANCE ({BACKTEST_START} -> {bt['date'].iloc[-1].date()} | T+1 Execution)")
    print("=" * 86)
    print(f"{'Zone':<18} {'Days':>6} {'Med 180D':>10} {'Med 365D':>10} {'Win 365D':>10} {'Med 730D':>10} {'Med MAE180':>12}")
    print("-" * 86)
    for lbl in labels:
        sub = bt[bt["Zone"] == lbl]
        n = len(sub)
        m180 = sub["Ret_180D"].median()
        m365 = sub["Ret_365D"].median()
        w365 = (sub["Ret_365D"].dropna() > 0).mean() * 100.0 if sub["Ret_365D"].notna().any() else np.nan
        m730 = sub["Ret_730D"].median()
        mae = sub["MAE_180D"].median()
        print(f"{lbl:<18} {n:>6} {m180:>9.1f}% {m365:>9.1f}% {w365:>9.1f}% {m730:>9.1f}% {mae:>11.1f}%")

    # 2. Historical Cycle Bottoms Audit
    cycles = [
        ("2015 Bear Bottom", "2015-01-01", "2015-12-31"),
        ("2018-19 Bear Bottom", "2018-10-01", "2019-06-30"),
        ("2020 COVID Crash", "2020-03-01", "2020-06-30"),
        ("2022-23 Bear Bottom", "2022-05-01", "2023-06-30"),
        ("2025-26 Recent Period", "2025-01-01", "2026-12-31"),
    ]
    print("\n" + "=" * 86)
    print("2. MAJOR CYCLE AUDIT (Peak Score & Price at Peak Score)")
    print("=" * 86)
    print(f"{'Cycle Window':<22} {'Days >=76':>10} {'Peak Score':>11} {'Peak Date':>12} {'BTC @ Peak':>12} {'Cycle Low $':>12}")
    print("-" * 86)
    for name, s_dt, e_dt in cycles:
        c = bt[(bt["date"] >= s_dt) & (bt["date"] <= e_dt)]
        if c.empty:
            continue
        idx_max = c["Score"].idxmax()
        pk = c.loc[idx_max]
        d76 = int((c["Score"] >= 76).sum())
        c_low = c["PriceUSD"].min()
        print(f"{name:<22} {d76:>10} {pk['Score']:>10.1f} {str(pk['date'].date()):>12} ${pk['PriceUSD']:>11,.0f} ${c_low:>11,.0f}")

    # 3. Portfolio DCA Simulation
    run_dca_simulation(bt, weekly_budget=100.0)

    # 4. Latest Data Audit
    last = bt.iloc[-1]
    print("\n" + "=" * 78)
    print(f"4. LATEST DATA AUDIT ({last['date'].date()} | Coverage: {last['Coverage_Pct']:.1f}%)")
    print("=" * 78)
    print(f"Price=${last['PriceUSD']:,.2f} | RealizedPx=${last['RealizedPrice']:,.2f} | 200W MA=${last['MA_200W']:,.2f}")
    print(f"MVRV-Z={last['MVRV_Z']:.3f} | Price/RP={last['CapMVRVCur']:.3f} | Puell={last['Puell']:.3f} | Mayer={last['Mayer']:.3f}")
    print(f"LTH-SOPR(7D)={last['LTH_SOPR_7D']:.4f} | SupplyProfit={last['Supply_Profit_Pct']:.2f}% | Composite={last['Score']:.1f}")


if __name__ == "__main__":
    main()
