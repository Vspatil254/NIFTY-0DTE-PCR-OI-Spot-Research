import datetime as dt
import glob
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

# ==============================================================================
# 1. CONFIGURATION (MULTI-SCENARIO RUNNER: DELAYED START + BUY_ALIGNED)
# ==============================================================================
OBSERVE_TIME = "09:20"
EXIT_TIME = "15:25"
MIN_SPOT_MOVE_PCT = 0.12
LEG_SL_PCT = 30.0
MAX_TRANCHES_PER_DAY = 4
HALT_NEW_TRANCHES_ON_SL = True

LOT_SIZE = 65
BASE_CAPITAL = 230000.0
BROKERAGE_PER_TRANCHE_RS = 40.0
SLIPPAGE_PER_TRANCHE_RS = 15.0
TAX_RATE = 0.0016

SESSION_DIR = os.path.join("nifty_0dte_0920_data", "intraday_0920_to_1525")
CACHE_DIR = "fyers_nifty_0dte_cache"
OI_CACHE_DIR = os.path.join(CACHE_DIR, "oi_1m_legs")
OUT_XLSX = f"NIFTY_0DTE_PCR_OI_DelayedStart_And_BuyAligned_{dt.date.today().strftime('%Y-%m-%d')}.xlsx"

WINDOWS_0930 = [
    ("W1_Morning", "09:30", "10:29"),
    ("W2_PreNoon", "10:30", "11:44"),
    ("W3_MidDay", "11:45", "13:09"),
    ("W4_EarlyPM", "13:10", "14:15"),
]

WINDOWS_1000 = [
    ("W1_LateAM", "10:00", "10:59"),
    ("W2_PreNoon", "11:00", "12:09"),
    ("W3_MidDay", "12:10", "13:19"),
    ("W4_EarlyPM", "13:20", "14:20"),
]

WINDOWS_1030 = [
    ("W1_PostOR", "10:30", "11:29"),
    ("W2_MidDay", "11:30", "12:29"),
    ("W3_EarlyPM", "12:30", "13:29"),
    ("W4_LatePM", "13:30", "14:30"),
]

SCENARIOS = [
    ("SHORT_OPPOSITE_0930", "SHORT_OPPOSITE", WINDOWS_0930),
    ("SHORT_OPPOSITE_1000", "SHORT_OPPOSITE", WINDOWS_1000),
    ("SHORT_OPPOSITE_1030", "SHORT_OPPOSITE", WINDOWS_1030),
    ("BUY_ALIGNED_0930", "BUY_ALIGNED", WINDOWS_0930),
    ("BUY_ALIGNED_1000", "BUY_ALIGNED", WINDOWS_1000),
    ("BUY_ALIGNED_1030", "BUY_ALIGNED", WINDOWS_1030),
]


# ==============================================================================
# 2. LOAD CACHED SPOT, OPTION BARS & INTRADAY PCR/OI SIGNALS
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


def load_cached_spot() -> Dict[str, pd.DataFrame]:
    spot_files = sorted(glob.glob(os.path.join(CACHE_DIR, "NSE_NIFTY50_INDEX_1m_*.parquet")))
    if not spot_files:
        raise FileNotFoundError(f"Cached 1-min spot parquet not found in {CACHE_DIR}/.")
    df = pd.concat([pd.read_parquet(p) for p in spot_files], ignore_index=True)
    df = df.drop_duplicates(subset=["date", "time"]).sort_values(["date", "time"]).reset_index(drop=True)
    return {d: g.reset_index(drop=True) for d, g in df.groupby("date")}


def load_symbol_map() -> Dict[str, Tuple[str, str]]:
    sym_map: Dict[str, Tuple[str, str]] = {}
    for p in sorted(glob.glob(os.path.join("nifty_0dte_0920_data", "NIFTY_0DTE_0920_Straddles_*.parquet"))):
        df = pd.read_parquet(p)
        if {"Date", "CE_Symbol", "PE_Symbol"}.issubset(df.columns):
            for _, r in df.iterrows():
                sym_map[str(r["Date"])] = (str(r["CE_Symbol"]), str(r["PE_Symbol"]))
    return sym_map


def load_cached_oi(symbol: str, d_str: str) -> pd.DataFrame:
    if not symbol:
        return pd.DataFrame(columns=["time", "oi"])
    safe_s = symbol.replace(":", "_").replace("-", "_")
    cpath = os.path.join(OI_CACHE_DIR, f"{safe_s}_oi_{d_str}.parquet")
    if os.path.exists(cpath):
        return pd.read_parquet(cpath)
    return pd.DataFrame(columns=["time", "oi"])


def prepare_all_days() -> List[Tuple[str, Optional[int], pd.DataFrame]]:
    sessions = discover_session_files()
    spot_by_day = load_cached_spot()
    sym_map = load_symbol_map()
    prepared: List[Tuple[str, Optional[int], pd.DataFrame]] = []

    for fp, atm, fname in sessions:
        d_str = re.search(r"(\d{4}-\d{2}-\d{2})", fname).group(1)
        sp_day = spot_by_day.get(d_str)
        if sp_day is None or sp_day.empty:
            continue

        opt = pd.read_csv(fp)
        if "time" not in opt.columns and "dt_ist" in opt.columns:
            opt["time"] = pd.to_datetime(opt["dt_ist"]).dt.strftime("%H:%M")
        opt = opt[(opt["time"] >= OBSERVE_TIME) & (opt["time"] <= EXIT_TIME)].copy()
        opt = opt.sort_values("time").drop_duplicates("time").reset_index(drop=True)
        if opt.empty or opt.iloc[0]["time"] != OBSERVE_TIME:
            continue

        sp = sp_day[(sp_day["time"] >= OBSERVE_TIME) & (sp_day["time"] <= EXIT_TIME)][
            ["time", "open", "high", "low", "close"]
        ].rename(columns={"open": "spot_open", "high": "spot_high", "low": "spot_low", "close": "spot_close"})
        m = pd.merge(opt, sp, on="time", how="inner").sort_values("time").reset_index(drop=True)
        if m.empty or m.iloc[0]["time"] != OBSERVE_TIME:
            continue

        ce_sym, pe_sym = sym_map.get(d_str, ("", ""))
        ce_oi = load_cached_oi(ce_sym, d_str).rename(columns={"oi": "oi_ce"})
        pe_oi = load_cached_oi(pe_sym, d_str).rename(columns={"oi": "oi_pe"})
        m = pd.merge(m, ce_oi, on="time", how="left") if not ce_oi.empty else m.assign(oi_ce=0.0)
        m = pd.merge(m, pe_oi, on="time", how="left") if not pe_oi.empty else m.assign(oi_pe=0.0)
        m["oi_ce"] = pd.to_numeric(m["oi_ce"], errors="coerce").fillna(0.0)
        m["oi_pe"] = pd.to_numeric(m["oi_pe"], errors="coerce").fillna(0.0)

        spot_0920 = float(m.iloc[0]["spot_open"])
        m["spot_move_pct"] = ((m["spot_close"] - spot_0920) / spot_0920) * 100.0
        m["spot_anchor"] = ((m["spot_high"] + m["spot_low"] + m["spot_close"]) / 3.0).expanding().mean()

        if (m["oi_ce"].max() > 0) and (m["oi_pe"].max() > 0):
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
        else:
            ce_0920 = float(m.iloc[0]["open_ce"])
            pe_0920 = float(m.iloc[0]["open_pe"])
            ce_decay = (ce_0920 - m["close_ce"]) / max(ce_0920, 0.05)
            pe_decay = (pe_0920 - m["close_pe"]) / max(pe_0920, 0.05)
            m["oi_signal"] = np.where(
                pe_decay > ce_decay + 0.05,
                "BULLISH",
                np.where(ce_decay > pe_decay + 0.05, "BEARISH", "NEUTRAL"),
            )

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
        prepared.append((d_str, atm, m))

    return prepared


# ==============================================================================
# 3. SIMULATE EACH SCENARIO
# ==============================================================================
def simulate_scenario(
    prepared_days: List[Tuple[str, Optional[int], pd.DataFrame]],
    trade_side: str,
    windows: List[Tuple[str, str, str]],
) -> pd.DataFrame:
    daily_rows: List[dict] = []

    for d_str, atm, m in prepared_days:
        locked_bias: Optional[str] = None
        traded_leg: Optional[str] = None
        tranches: List[dict] = []
        halt = False

        final_bar = m.iloc[-1]
        final_time = str(final_bar["time"])

        for win_name, w_start, w_end in windows:
            if len(tranches) >= MAX_TRANCHES_PER_DAY or halt:
                break

            w_bars = m[(m["time"] >= w_start) & (m["time"] <= w_end)]
            if w_bars.empty:
                continue

            sig_bars = (
                w_bars[w_bars["aligned_bias"].isin(["BULLISH", "BEARISH"])]
                if locked_bias is None
                else w_bars[w_bars["aligned_bias"] == locked_bias]
            )
            if sig_bars.empty:
                continue

            eb = sig_bars.iloc[0]
            eb_idx = int(eb.name)
            if eb_idx >= len(m) - 2:
                continue

            if locked_bias is None:
                locked_bias = str(eb["aligned_bias"])
                if trade_side == "SHORT_OPPOSITE":
                    traded_leg = "PE" if locked_bias == "BULLISH" else "CE"
                else:
                    traded_leg = "CE" if locked_bias == "BULLISH" else "PE"

            c_close = "close_pe" if traded_leg == "PE" else "close_ce"
            c_high = "high_pe" if traded_leg == "PE" else "high_ce"
            c_low = "low_pe" if traded_leg == "PE" else "low_ce"

            entry_px = round(float(eb[c_close]), 2)
            if entry_px <= 0.5:
                continue

            post_bars = m.iloc[eb_idx + 1:].reset_index(drop=True)
            if trade_side == "SHORT_OPPOSITE":
                sl_px = round(entry_px * (1.0 + LEG_SL_PCT / 100.0), 2)
                sl_hits = post_bars[post_bars[c_high] >= sl_px]
                if not sl_hits.empty:
                    exit_px = sl_px
                    exit_reason = f"SL_{int(LEG_SL_PCT)}Pct"
                else:
                    exit_px = round(float(final_bar[c_close]), 2)
                    exit_reason = "EXIT_1525"
                gross_pts = round(entry_px - exit_px, 2)
            else:
                sl_px = round(entry_px * (1.0 - LEG_SL_PCT / 100.0), 2)
                sl_hits = post_bars[post_bars[c_low] <= sl_px]
                if not sl_hits.empty:
                    exit_px = sl_px
                    exit_reason = f"SL_{int(LEG_SL_PCT)}Pct"
                else:
                    exit_px = round(float(final_bar[c_close]), 2)
                    exit_reason = "EXIT_1525"
                gross_pts = round(exit_px - entry_px, 2)

            if exit_reason != "EXIT_1525" and HALT_NEW_TRANCHES_ON_SL:
                halt = True

            gross_rs = round(gross_pts * LOT_SIZE, 2)
            costs_rs = round(
                BROKERAGE_PER_TRANCHE_RS + SLIPPAGE_PER_TRANCHE_RS + ((entry_px + exit_px) * LOT_SIZE * TAX_RATE),
                2,
            )
            net_rs = round(gross_rs - costs_rs, 2)
            tranches.append({
                "Entry_Time": str(eb["time"]),
                "Exit_Reason": exit_reason,
                "Gross_PnL_Rs": gross_rs,
                "Costs_Rs": costs_rs,
                "Net_PnL_Rs": net_rs,
            })

        if not tranches:
            continue

        d_obj = dt.date.fromisoformat(d_str)
        tot_gross = round(sum(t["Gross_PnL_Rs"] for t in tranches), 2)
        tot_costs = round(sum(t["Costs_Rs"] for t in tranches), 2)
        tot_net = round(sum(t["Net_PnL_Rs"] for t in tranches), 2)

        daily_rows.append({
            "Date": d_str,
            "Year": d_obj.year,
            "ATM_Strike": atm,
            "Daily_Bias": locked_bias,
            "Trade_Action": f"{'SHORT' if trade_side == 'SHORT_OPPOSITE' else 'BUY'}_{traded_leg}",
            "Tranches_Entered": len(tranches),
            "Tranches_Stopped": sum(1 for t in tranches if t["Exit_Reason"] != "EXIT_1525"),
            "First_Entry": tranches[0]["Entry_Time"],
            "Last_Entry": tranches[-1]["Entry_Time"],
            "Gross_PnL_Rs": tot_gross,
            "Costs_Rs": tot_costs,
            "Net_PnL_Rs": tot_net,
        })

    df = pd.DataFrame(daily_rows).sort_values("Date").reset_index(drop=True)
    df["Cum_Net_PnL_Rs"] = df["Net_PnL_Rs"].cumsum().round(2)
    df["Account_Equity_Rs"] = (BASE_CAPITAL + df["Cum_Net_PnL_Rs"]).round(2)
    pk = np.maximum(BASE_CAPITAL, np.maximum.accumulate(df["Account_Equity_Rs"]))
    df["Drawdown_Rs"] = (pk - df["Account_Equity_Rs"]).round(2)
    df["Drawdown_Pct"] = ((df["Drawdown_Rs"] / pk) * 100.0).round(2)
    return df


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
        ws.column_dimensions[get_column_letter(col_i)].width = max(len(str(ws.cell(1, col_i).value or "")) + 4, 15)


def main() -> None:
    prepared = prepare_all_days()
    comp_rows: List[dict] = []
    sheet_map: Dict[str, pd.DataFrame] = {}

    for label, side, win_cfg in SCENARIOS:
        df_s = simulate_scenario(prepared, side, win_cfg)
        sheet_map[label] = df_s
        net = df_s["Net_PnL_Rs"]
        wins = net[net > 0]
        losses = net[net <= 0]
        pf = round(float(wins.sum() / abs(losses.sum())), 2) if len(losses) and losses.sum() < 0 else np.inf
        comp_rows.append({
            "Scenario": label,
            "Trade_Side": side,
            "Start_Window": win_cfg[0][1],
            "Active_Days": len(df_s),
            "Total_Tranches": int(df_s["Tranches_Entered"].sum()),
            "SL_Hits": int(df_s["Tranches_Stopped"].sum()),
            "Daily_Win_Rate_Pct": round(float((net > 0).mean() * 100.0), 2),
            "Gross_PnL_Rs": round(float(df_s["Gross_PnL_Rs"].sum()), 2),
            "Costs_Rs": round(float(df_s["Costs_Rs"].sum()), 2),
            "Net_PnL_Rs": round(float(net.sum()), 2),
            "ROI_Pct": round(float((net.sum() / BASE_CAPITAL) * 100.0), 2),
            "Max_DD_Rs": round(float(df_s["Drawdown_Rs"].max()), 2),
            "Max_DD_Pct": round(float(df_s["Drawdown_Pct"].max()), 2),
            "Profit_Factor": pf,
        })

    comp_df = pd.DataFrame(comp_rows)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        comp_df.to_excel(writer, sheet_name="Scenario_Comparison", index=False)
        for sname, sdf in sheet_map.items():
            sdf.to_excel(writer, sheet_name=sname[:31], index=False)

    wb = openpyxl.load_workbook(OUT_XLSX)
    for ws in wb.worksheets:
        style_sheet(ws)
    wb.save(OUT_XLSX)

    print("=== 0-DTE PCR/OI + SPOT: DELAYED START (10:00/10:30) & BUY_ALIGNED COMPARISON ===", flush=True)
    print(comp_df.to_string(index=False), flush=True)
    print(f"\n[SAVED] Workbook -> {OUT_XLSX}", flush=True)


if __name__ == "__main__":
    main()