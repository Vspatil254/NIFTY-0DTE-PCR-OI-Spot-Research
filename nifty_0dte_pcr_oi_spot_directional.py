import datetime as dt
import glob
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

from fyers_apiv3 import fyersModel
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

# ==============================================================================
# 1. CONFIGURATION (0-DTE PCR/OI + SPOT TREND — 1 DIRECTIONAL SETUP/DAY, 3-4 TRANCHES)
# ==============================================================================
OBSERVE_TIME = "09:20"
EXIT_TIME = "15:25"
ATM_STEP = 50

# Choose execution style:
#   "SHORT_OPPOSITE" -> Short PE on Bullish PCR/OI+Spot, Short CE on Bearish PCR/OI+Spot
#   "BUY_ALIGNED"    -> Buy CE on Bullish PCR/OI+Spot, Buy PE on Bearish PCR/OI+Spot
TRADE_SIDE = "SHORT_OPPOSITE"

# Staggered windows (Morning, Pre-Noon, Mid-Day, Early-Afternoon) — max 1 tranche per window
ENTRY_WINDOWS: List[Tuple[str, str, str]] = [
    ("W1_Morning", "09:30", "10:29"),
    ("W2_PreNoon", "10:30", "11:44"),
    ("W3_MidDay", "11:45", "13:09"),
    ("W4_EarlyPM", "13:10", "14:15"),
]
MAX_TRANCHES_PER_DAY = 4          # 3 to 4 staggered tranches on the same daily directional bias
MIN_SPOT_MOVE_PCT = 0.12          # Minimum % spot move from 09:20 open to confirm trend
LEG_SL_PCT = 30.0                 # Stop-loss per tranche (30% adverse move on the traded leg)
HALT_NEW_TRANCHES_ON_SL = True    # Stop adding tranches for the day if any tranche hits SL

# Lot size, capital & Indian F&O cost model
LOT_SIZE = 65
BASE_CAPITAL = 230000.0
BROKERAGE_PER_TRANCHE_RS = 40.0   # Rs 20 buy + Rs 20 sell per single-leg tranche
SLIPPAGE_PER_TRANCHE_RS = 15.0    # Per-tranche execution slippage
TAX_RATE = 0.0016

# FYERS v3 Credentials & Local Folders
FYERS_APP_ID = os.environ.get("FYERS_APP_ID", "LT6U3GHYWR-200").strip()
FYERS_SECRET_ID = os.environ.get("FYERS_SECRET_ID", "lJsDcdVrhDa6aWe1").strip()
FYERS_REDIRECT_URI = os.environ.get(
    "FYERS_REDIRECT_URI",
    "https://trade.fyers.in/api-login/redirect-uri/index.html",
).strip()
FYERS_ACCESS_TOKEN = os.environ.get("FYERS_ACCESS_TOKEN", "").strip()

INDEX_SYMBOL = "NSE:NIFTY50-INDEX"
SESSION_DIR = os.path.join("nifty_0dte_0920_data", "intraday_0920_to_1525")
CACHE_DIR = "fyers_nifty_0dte_cache"
OI_CACHE_DIR = os.path.join(CACHE_DIR, "oi_1m_legs")
TOKEN_FILES = [".fyers_backtest_token.json", ".fyers_nifty_0dte_token.json"]
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OI_CACHE_DIR, exist_ok=True)

OUT_XLSX = f"NIFTY_0DTE_PCR_OI_Spot_{TRADE_SIDE}_SL{int(LEG_SL_PCT)}_{dt.date.today().strftime('%Y-%m-%d')}.xlsx"


# ==============================================================================
# 2. FYERS V3 AUTHENTICATION & 1-MIN INDEX / OPTION OI FETCHERS
# ==============================================================================
def get_fyers_client_optional() -> Optional[fyersModel.FyersModel]:
    today_str = dt.date.today().strftime("%Y-%m-%d")
    candidates: List[str] = []
    if FYERS_ACCESS_TOKEN:
        tok = FYERS_ACCESS_TOKEN.split(":", 1)[1].strip() if ":" in FYERS_ACCESS_TOKEN else FYERS_ACCESS_TOKEN
        candidates.append(tok)

    for tf in TOKEN_FILES:
        if os.path.exists(tf):
            try:
                with open(tf, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if saved.get("date") == today_str and saved.get("access_token"):
                    raw = str(saved["access_token"]).strip()
                    candidates.append(raw.split(":", 1)[1].strip() if ":" in raw else raw)
            except Exception:
                pass

    for tok in candidates:
        if not tok:
            continue
        cli = fyersModel.FyersModel(client_id=FYERS_APP_ID, token=tok, is_async=False, log_path="")
        prof = cli.get_profile()
        if isinstance(prof, dict) and prof.get("s") == "ok":
            return cli
    return None


def _candles_to_ist_df(candles: list, has_oi: bool = False) -> pd.DataFrame:
    cols_out = ["date", "time", "open", "high", "low", "close", "volume"] + (["oi"] if has_oi else [])
    if not candles:
        return pd.DataFrame(columns=cols_out)

    n_cols = 7 if has_oi else 6
    trimmed = [c[:n_cols] for c in candles if len(c) >= n_cols]
    raw_cols = ["epoch", "open", "high", "low", "close", "volume"] + (["oi"] if has_oi else [])
    df = pd.DataFrame(trimmed, columns=raw_cols)
    df = df.drop_duplicates(subset=["epoch"]).sort_values("epoch").reset_index(drop=True)
    dt_ist = (
        pd.to_datetime(df["epoch"], unit="s", utc=True)
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )
    df["date"] = dt_ist.dt.strftime("%Y-%m-%d")
    df["time"] = dt_ist.dt.strftime("%H:%M")
    return df[cols_out]


def load_or_fetch_index_1min(
    fyers: Optional[fyersModel.FyersModel], start_str: str, end_str: str
) -> pd.DataFrame:
    existing = sorted(glob.glob(os.path.join(CACHE_DIR, "NSE_NIFTY50_INDEX_1m_*.parquet")))
    if existing:
        df = pd.concat([pd.read_parquet(p) for p in existing], ignore_index=True)
        df = df.drop_duplicates(subset=["date", "time"]).sort_values(["date", "time"]).reset_index(drop=True)
        if df["date"].min() <= start_str and df["date"].max() >= end_str:
            return df

    cpath = os.path.join(CACHE_DIR, f"NSE_NIFTY50_INDEX_1m_{start_str}_{end_str}.parquet")
    if os.path.exists(cpath):
        return pd.read_parquet(cpath)

    if fyers is None:
        raise RuntimeError(
            "NIFTY 1-minute index cache not found and no active FYERS token available. "
            "Set $env:FYERS_ACCESS_TOKEN or refresh .fyers_backtest_token.json."
        )

    d_start = dt.date.fromisoformat(start_str)
    d_end = dt.date.fromisoformat(end_str)
    all_c: List[list] = []
    cur = d_start
    while cur <= d_end:
        nxt = min(d_end, cur + dt.timedelta(days=95))
        resp = fyers.history(data={
            "symbol": INDEX_SYMBOL,
            "resolution": "1",
            "date_format": "1",
            "range_from": cur.strftime("%Y-%m-%d"),
            "range_to": nxt.strftime("%Y-%m-%d"),
            "cont_flag": "1",
        })
        if isinstance(resp, dict) and resp.get("s") == "ok" and resp.get("candles"):
            all_c.extend(resp["candles"])
        cur = nxt + dt.timedelta(days=1)
        time.sleep(0.12)

    out = _candles_to_ist_df(all_c, has_oi=False)
    if not out.empty:
        out.to_parquet(cpath, index=False)
    return out


def fetch_leg_oi_1min(
    fyers: Optional[fyersModel.FyersModel], symbol: str, d_str: str
) -> pd.DataFrame:
    safe_s = symbol.replace(":", "_").replace("-", "_")
    cpath = os.path.join(OI_CACHE_DIR, f"{safe_s}_oi_{d_str}.parquet")
    if os.path.exists(cpath):
        return pd.read_parquet(cpath)

    if fyers is None or not symbol:
        return pd.DataFrame(columns=["time", "oi"])

    resp = fyers.fno_historical_data(data={
        "symbol": symbol,
        "resolution": "1",
        "date_format": "1",
        "range_from": d_str,
        "range_to": d_str,
        "include_oi": 1,
        "include_greeks": 0,
    })
    candles = resp.get("candles") if isinstance(resp, dict) and resp.get("s") == "ok" else []
    df = _candles_to_ist_df(candles, has_oi=True)
    out = df[["time", "oi"]].copy() if not df.empty else pd.DataFrame(columns=["time", "oi"])
    out.to_parquet(cpath, index=False)
    time.sleep(0.06)
    return out


# ==============================================================================
# 3. DISCOVER LOCAL 0-DTE FILES & BUILD INTRADAY SPOT + PCR/OI SIGNALS
# ==============================================================================
def discover_session_files() -> List[Tuple[str, Optional[int], str]]:
    found: Dict[str, Tuple[str, Optional[int], str]] = {}
    for pat in [
        os.path.join(SESSION_DIR, "NIFTY_0DTE_ATM_*_*.csv"),
        os.path.join(SESSION_DIR, "*.csv"),
    ]:
        for fp in sorted(glob.glob(pat)):
            base = os.path.basename(fp)
            m_date = re.search(r"(\d{4}-\d{2}-\d{2})", base)
            if not m_date:
                continue
            d_str = m_date.group(1)
            m_atm = re.search(r"_ATM_(\d+)_", base)
            atm = int(m_atm.group(1)) if m_atm else None
            if d_str not in found:
                found[d_str] = (fp, atm, base)
    return [found[k] for k in sorted(found.keys())]


def load_symbol_map() -> Dict[str, Tuple[str, str]]:
    sym_map: Dict[str, Tuple[str, str]] = {}
    for p in sorted(glob.glob(os.path.join("nifty_0dte_0920_data", "NIFTY_0DTE_0920_Straddles_*.parquet"))):
        df = pd.read_parquet(p)
        if {"Date", "CE_Symbol", "PE_Symbol"}.issubset(df.columns):
            for _, r in df.iterrows():
                sym_map[str(r["Date"])] = (str(r["CE_Symbol"]), str(r["PE_Symbol"]))
    return sym_map


def prepare_intraday_frame(
    d_str: str,
    fp: str,
    spot_day: pd.DataFrame,
    ce_sym: str,
    pe_sym: str,
    fyers: Optional[fyersModel.FyersModel],
) -> pd.DataFrame:
    opt = pd.read_csv(fp)
    if "time" not in opt.columns and "dt_ist" in opt.columns:
        opt["time"] = pd.to_datetime(opt["dt_ist"]).dt.strftime("%H:%M")

    req = {"time", "open_ce", "high_ce", "low_ce", "close_ce", "open_pe", "high_pe", "low_pe", "close_pe"}
    if not req.issubset(opt.columns):
        return pd.DataFrame()

    opt = opt[(opt["time"] >= OBSERVE_TIME) & (opt["time"] <= EXIT_TIME)].copy()
    opt = opt.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    if opt.empty or opt.iloc[0]["time"] != OBSERVE_TIME:
        return pd.DataFrame()

    # Merge NIFTY Spot 1-min bars
    sp = spot_day[(spot_day["time"] >= OBSERVE_TIME) & (spot_day["time"] <= EXIT_TIME)][
        ["time", "open", "high", "low", "close"]
    ].rename(columns={"open": "spot_open", "high": "spot_high", "low": "spot_low", "close": "spot_close"})
    m = pd.merge(opt, sp, on="time", how="inner").sort_values("time").reset_index(drop=True)
    if m.empty or m.iloc[0]["time"] != OBSERVE_TIME:
        return pd.DataFrame()

    # Merge 1-min CE & PE Open Interest if available (or fetch & cache once)
    if "oi_ce" not in m.columns or "oi_pe" not in m.columns:
        ce_oi_df = fetch_leg_oi_1min(fyers, ce_sym, d_str).rename(columns={"oi": "oi_ce"})
        pe_oi_df = fetch_leg_oi_1min(fyers, pe_sym, d_str).rename(columns={"oi": "oi_pe"})
        if not ce_oi_df.empty:
            m = pd.merge(m, ce_oi_df, on="time", how="left")
        else:
            m["oi_ce"] = 0.0
        if not pe_oi_df.empty:
            m = pd.merge(m, pe_oi_df, on="time", how="left")
        else:
            m["oi_pe"] = 0.0

    m["oi_ce"] = pd.to_numeric(m["oi_ce"], errors="coerce").fillna(0.0)
    m["oi_pe"] = pd.to_numeric(m["oi_pe"], errors="coerce").fillna(0.0)

    # Intraday Spot Benchmark (09:20 open + running typical-price anchor)
    spot_0920 = float(m.iloc[0]["spot_open"])
    m["spot_move_pct"] = ((m["spot_close"] - spot_0920) / spot_0920) * 100.0
    m["spot_anchor"] = ((m["spot_high"] + m["spot_low"] + m["spot_close"]) / 3.0).expanding().mean()

    # Intraday PCR / OI Flow Alignment
    has_live_oi = (m["oi_ce"].max() > 0) and (m["oi_pe"].max() > 0)
    if has_live_oi:
        m["pcr_oi"] = np.where(m["oi_ce"] > 0, m["oi_pe"] / m["oi_ce"], np.nan)
        pcr_0920 = float(m["pcr_oi"].dropna().iloc[0]) if not m["pcr_oi"].dropna().empty else 1.0
        oi_ce_0920 = float(m.iloc[0]["oi_ce"])
        oi_pe_0920 = float(m.iloc[0]["oi_pe"])
        m["pcr_delta"] = m["pcr_oi"] - pcr_0920
        m["net_put_minus_call_oi_chg"] = (m["oi_pe"] - oi_pe_0920) - (m["oi_ce"] - oi_ce_0920)
        m["oi_signal"] = np.where(
            (m["pcr_delta"] > 0) & (m["net_put_minus_call_oi_chg"] > 0),
            "BULLISH",
            np.where((m["pcr_delta"] < 0) & (m["net_put_minus_call_oi_chg"] < 0), "BEARISH", "NEUTRAL"),
        )
        m["signal_source"] = "PCR_OI"
    else:
        # Fallback when historical OI is unavailable: option premium decay + volume flow PCR
        ce_0920 = float(m.iloc[0]["open_ce"])
        pe_0920 = float(m.iloc[0]["open_pe"])
        ce_decay = (ce_0920 - m["close_ce"]) / max(ce_0920, 0.05)
        pe_decay = (pe_0920 - m["close_pe"]) / max(pe_0920, 0.05)
        m["pcr_oi"] = np.nan
        m["pcr_delta"] = (pe_decay - ce_decay).round(4)
        m["oi_signal"] = np.where(
            pe_decay > ce_decay + 0.05,
            "BULLISH",
            np.where(ce_decay > pe_decay + 0.05, "BEARISH", "NEUTRAL"),
        )
        m["signal_source"] = "PREMIUM_FLOW_PROXY"

    bull_cond = (
        (m["spot_close"] > spot_0920)
        & (m["spot_close"] > m["spot_anchor"])
        & (m["spot_move_pct"] >= MIN_SPOT_MOVE_PCT)
        & (m["oi_signal"] == "BULLISH")
    )
    bear_cond = (
        (m["spot_close"] < spot_0920)
        & (m["spot_close"] < m["spot_anchor"])
        & (m["spot_move_pct"] <= -MIN_SPOT_MOVE_PCT)
        & (m["oi_signal"] == "BEARISH")
    )
    m["aligned_bias"] = np.where(bull_cond, "BULLISH", np.where(bear_cond, "BEARISH", "NONE"))
    return m


# ==============================================================================
# 4. SIMULATE 1 DIRECTIONAL CAMPAIGN/DAY WITH 3-4 STAGGERED TRANCHES & LEG SL
# ==============================================================================
def simulate_daily_campaign(
    d_str: str, atm: Optional[int], m: pd.DataFrame
) -> Tuple[Optional[dict], List[dict]]:
    locked_bias: Optional[str] = None
    traded_leg: Optional[str] = None
    tranches: List[dict] = []
    halt_further_entries = False

    final_bar = m.iloc[-1]
    final_time = str(final_bar["time"])

    for win_name, w_start, w_end in ENTRY_WINDOWS:
        if len(tranches) >= MAX_TRANCHES_PER_DAY or halt_further_entries:
            break

        w_bars = m[(m["time"] >= w_start) & (m["time"] <= w_end)]
        if w_bars.empty:
            continue

        if locked_bias is None:
            sig_bars = w_bars[w_bars["aligned_bias"].isin(["BULLISH", "BEARISH"])]
        else:
            sig_bars = w_bars[w_bars["aligned_bias"] == locked_bias]

        if sig_bars.empty:
            continue

        eb = sig_bars.iloc[0]
        eb_idx = int(eb.name)
        if eb_idx >= len(m) - 2:
            continue

        if locked_bias is None:
            locked_bias = str(eb["aligned_bias"])
            if TRADE_SIDE == "SHORT_OPPOSITE":
                traded_leg = "PE" if locked_bias == "BULLISH" else "CE"
            else:
                traded_leg = "CE" if locked_bias == "BULLISH" else "PE"

        leg_col_close = "close_pe" if traded_leg == "PE" else "close_ce"
        leg_col_high = "high_pe" if traded_leg == "PE" else "high_ce"
        leg_col_low = "low_pe" if traded_leg == "PE" else "low_ce"

        entry_time = str(eb["time"])
        entry_px = round(float(eb[leg_col_close]), 2)
        if entry_px <= 0.5:
            continue

        post_bars = m.iloc[eb_idx + 1:].reset_index(drop=True)
        if TRADE_SIDE == "SHORT_OPPOSITE":
            sl_px = round(entry_px * (1.0 + LEG_SL_PCT / 100.0), 2)
            sl_hits = post_bars[post_bars[leg_col_high] >= sl_px]
            if not sl_hits.empty:
                exit_px = sl_px
                exit_time = str(sl_hits.iloc[0]["time"])
                exit_reason = f"SL_{int(LEG_SL_PCT)}Pct"
            else:
                exit_px = round(float(final_bar[leg_col_close]), 2)
                exit_time = final_time
                exit_reason = "EXIT_1525"
            gross_pts = round(entry_px - exit_px, 2)
        else:
            sl_px = round(entry_px * (1.0 - LEG_SL_PCT / 100.0), 2)
            sl_hits = post_bars[post_bars[leg_col_low] <= sl_px]
            if not sl_hits.empty:
                exit_px = sl_px
                exit_time = str(sl_hits.iloc[0]["time"])
                exit_reason = f"SL_{int(LEG_SL_PCT)}Pct"
            else:
                exit_px = round(float(final_bar[leg_col_close]), 2)
                exit_time = final_time
                exit_reason = "EXIT_1525"
            gross_pts = round(exit_px - entry_px, 2)

        if exit_reason != "EXIT_1525" and HALT_NEW_TRANCHES_ON_SL:
            halt_further_entries = True

        gross_rs = round(gross_pts * LOT_SIZE, 2)
        turnover_rs = (entry_px + exit_px) * LOT_SIZE
        costs_rs = round(BROKERAGE_PER_TRANCHE_RS + SLIPPAGE_PER_TRANCHE_RS + (turnover_rs * TAX_RATE), 2)
        net_rs = round(gross_rs - costs_rs, 2)

        tranches.append({
            "Date": d_str,
            "Tranche_No": len(tranches) + 1,
            "Window": win_name,
            "Daily_Bias": locked_bias,
            "Action": f"{'SHORT' if TRADE_SIDE == 'SHORT_OPPOSITE' else 'BUY'}_{traded_leg}",
            "Traded_Leg": traded_leg,
            "Signal_Source": str(eb["signal_source"]),
            "Spot_At_Entry": round(float(eb["spot_close"]), 2),
            "Spot_Move_Pct": round(float(eb["spot_move_pct"]), 2),
            "PCR_At_Entry": round(float(eb["pcr_oi"]), 3) if not pd.isna(eb["pcr_oi"]) else None,
            "Entry_Time": entry_time,
            "Entry_Price": entry_px,
            "SL_Price": sl_px,
            "Exit_Time": exit_time,
            "Exit_Price": exit_px,
            "Exit_Reason": exit_reason,
            "Gross_Pts": gross_pts,
            "Gross_PnL_Rs": gross_rs,
            "Costs_Rs": costs_rs,
            "Net_PnL_Rs": net_rs,
        })

    if not tranches:
        return None, []

    d_obj = dt.date.fromisoformat(d_str)
    tot_gross = round(sum(t["Gross_PnL_Rs"] for t in tranches), 2)
    tot_costs = round(sum(t["Costs_Rs"] for t in tranches), 2)
    tot_net = round(sum(t["Net_PnL_Rs"] for t in tranches), 2)
    sl_count = sum(1 for t in tranches if t["Exit_Reason"] != "EXIT_1525")

    daily_rec = {
        "Date": d_str,
        "Year": d_obj.year,
        "Month": d_str[:7],
        "Weekday": d_obj.strftime("%A"),
        "ATM_Strike": atm,
        "Daily_Bias": locked_bias,
        "Trade_Action": f"{'SHORT' if TRADE_SIDE == 'SHORT_OPPOSITE' else 'BUY'}_{traded_leg}",
        "Signal_Source": tranches[0]["Signal_Source"],
        "Tranches_Entered": len(tranches),
        "Tranches_Stopped": sl_count,
        "First_Entry_Time": tranches[0]["Entry_Time"],
        "Last_Entry_Time": tranches[-1]["Entry_Time"],
        "Avg_Entry_Px": round(float(np.mean([t["Entry_Price"] for t in tranches])), 2),
        "Avg_Exit_Px": round(float(np.mean([t["Exit_Price"] for t in tranches])), 2),
        "Gross_PnL_Rs": tot_gross,
        "Costs_Rs": tot_costs,
        "Net_PnL_Rs": tot_net,
        "Return_On_230k_Pct": round((tot_net / BASE_CAPITAL) * 100.0, 2),
    }
    return daily_rec, tranches


def run_backtest() -> Tuple[pd.DataFrame, pd.DataFrame]:
    sessions = discover_session_files()
    if not sessions:
        raise FileNotFoundError(f"No downloaded 09:20–15:25 session CSVs found in {SESSION_DIR}/.")

    dates = [re.search(r"(\d{4}-\d{2}-\d{2})", f).group(1) for _, _, f in sessions]
    min_d, max_d = min(dates), max(dates)

    fyers = get_fyers_client_optional()
    spot_all = load_or_fetch_index_1min(fyers, min_d, max_d)
    spot_by_day = {d: g.reset_index(drop=True) for d, g in spot_all.groupby("date")}
    sym_map = load_symbol_map()

    daily_rows: List[dict] = []
    tranche_rows: List[dict] = []

    for fp, atm, fname in sessions:
        d_str = re.search(r"(\d{4}-\d{2}-\d{2})", fname).group(1)
        sp_day = spot_by_day.get(d_str)
        if sp_day is None or sp_day.empty:
            continue

        ce_sym, pe_sym = sym_map.get(d_str, ("", ""))
        m = prepare_intraday_frame(d_str, fp, sp_day, ce_sym, pe_sym, fyers)
        if m.empty:
            continue

        d_rec, t_list = simulate_daily_campaign(d_str, atm, m)
        if d_rec is not None:
            daily_rows.append(d_rec)
            tranche_rows.extend(t_list)

    day_df = pd.DataFrame(daily_rows).sort_values("Date").reset_index(drop=True)
    if day_df.empty:
        raise RuntimeError("No 0-DTE directional campaigns triggered.")

    day_df["Cum_Net_PnL_Rs"] = day_df["Net_PnL_Rs"].cumsum().round(2)
    day_df["Account_Equity_Rs"] = (BASE_CAPITAL + day_df["Cum_Net_PnL_Rs"]).round(2)
    peak = np.maximum(BASE_CAPITAL, np.maximum.accumulate(day_df["Account_Equity_Rs"]))
    day_df["Drawdown_Rs"] = (peak - day_df["Account_Equity_Rs"]).round(2)
    day_df["Drawdown_Pct"] = ((day_df["Drawdown_Rs"] / peak) * 100.0).round(2)

    tranche_df = pd.DataFrame(tranche_rows)
    return day_df, tranche_df


# ==============================================================================
# 5. EXPORT EXCEL REPORT
# ==============================================================================
def style_sheet(ws) -> None:
    hdr_fill = PatternFill("solid", fgColor="1E293B")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    thin = Side(style="thin", color="CBD5E1")
    bdr = Border(left=thin, right=thin, top=thin, bottom=thin)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for c in ws[1]:
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = bdr
    for col_i in range(1, ws.max_column + 1):
        col_let = get_column_letter(col_i)
        ws.column_dimensions[col_let].width = max(len(str(ws.cell(1, col_i).value or "")) + 4, 15)


def main() -> None:
    day_df, tranche_df = run_backtest()
    net = day_df["Net_PnL_Rs"]
    wins = net[net > 0]
    losses = net[net <= 0]
    pf = round(float(wins.sum() / abs(losses.sum())), 2) if len(losses) and losses.sum() < 0 else np.inf

    summary_df = pd.DataFrame([{
        "Trade_Side": TRADE_SIDE,
        "Leg_SL_Pct": LEG_SL_PCT,
        "Max_Tranches_Per_Day": MAX_TRANCHES_PER_DAY,
        "Lot_Size_Per_Tranche": LOT_SIZE,
        "Base_Capital_Rs": BASE_CAPITAL,
        "Active_0DTE_Days": len(day_df),
        "Total_Tranches_Executed": len(tranche_df),
        "Avg_Tranches_Per_Day": round(float(day_df["Tranches_Entered"].mean()), 2),
        "Bullish_Days": int((day_df["Daily_Bias"] == "BULLISH").sum()),
        "Bearish_Days": int((day_df["Daily_Bias"] == "BEARISH").sum()),
        "Daily_Win_Rate_Pct": round(float((net > 0).mean() * 100.0), 2),
        "Gross_PnL_Rs": round(float(day_df["Gross_PnL_Rs"].sum()), 2),
        "Total_Costs_Rs": round(float(day_df["Costs_Rs"].sum()), 2),
        "Net_PnL_Rs": round(float(net.sum()), 2),
        "ROI_Pct": round(float((net.sum() / BASE_CAPITAL) * 100.0), 2),
        "Max_DD_Rs": round(float(day_df["Drawdown_Rs"].max()), 2),
        "Max_DD_Pct": round(float(day_df["Drawdown_Pct"].max()), 2),
        "Profit_Factor": pf,
    }])

    yearly_df = day_df.groupby("Year", as_index=False).agg(
        Days=("Net_PnL_Rs", "count"),
        Total_Tranches=("Tranches_Entered", "sum"),
        Win_Rate_Pct=("Net_PnL_Rs", lambda s: round(float((s > 0).mean() * 100.0), 2)),
        Gross_PnL_Rs=("Gross_PnL_Rs", lambda s: round(float(s.sum()), 2)),
        Costs_Rs=("Costs_Rs", lambda s: round(float(s.sum()), 2)),
        Net_PnL_Rs=("Net_PnL_Rs", lambda s: round(float(s.sum()), 2)),
    )

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        yearly_df.to_excel(writer, sheet_name="Yearly_Summary", index=False)
        day_df.to_excel(writer, sheet_name="Daily_Campaign_Summary", index=False)
        tranche_df.to_excel(writer, sheet_name="Staggered_Tranches_Log", index=False)

    wb = openpyxl.load_workbook(OUT_XLSX)
    for ws in wb.worksheets:
        style_sheet(ws)
    wb.save(OUT_XLSX)

    print(f"=== 0-DTE PCR/OI + SPOT DIRECTIONAL ({TRADE_SIDE}, 1 CAMPAIGN/DAY, UP TO 4 TRANCHES) ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print(f"\n[SAVED] Workbook -> {OUT_XLSX}", flush=True)


if __name__ == "__main__":
    main()