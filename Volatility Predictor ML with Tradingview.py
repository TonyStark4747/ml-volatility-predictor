"""
QUANT-DESK HARQ + TAIL-QUANTILE VOLATILITY FORECASTER (GOLD H4) - v6
- Target upgraded to >= 2.0x normal session range (HIGH_MULT = 2.0).
- All chart timestamps & tables converted to UTC+5:30 (Asia/Kolkata / IST).
- Adds Bipower Jump Variation, Rogers-Satchell Drift-Free Vol, HARQ Quarticity,
  US CPI/NFP/FOMC shock bars, and an 80th-Percentile Tail Quantile Ensemble.
"""
import warnings
warnings.filterwarnings("ignore")
import json
import numpy as np
import pandas as pd
import yfinance as yf
from xgboost import XGBRegressor, XGBClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from google.colab import files

# =========================================================
# SETTINGS
# =========================================================
HIGH_MULT      = 2.0     # UPGRADED: "HIT" now requires >= 2.0x the normal range for that session slot!
BASE_WINDOW    = 20      # 20-day session slot median
N_WINDOWS      = 5       # Unseen walk-forward windows
PURGE          = 6       # 24h purge gap between train and test
COOLDOWN_BARS  = 12      # 48-hour (12 H4 bars) cooldown so alerts never cluster side-by-side
ROLL_WINDOW    = 150     # Rolling 25 trading days to normalize regime shifts
TOP_PCT_ALERT  = 0.955   # Top 4.5% setups within rolling window (~1 alert/week)

FOMC_DATES = pd.to_datetime([
    "2024-11-07", "2024-12-18", "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10", "2026-01-28", "2026-03-18",
    "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
])

# US CPI Release Dates (08:30 NY / 18:00 or 19:00 IST) - major 2.0x+ Gold catalyst
CPI_DATES = pd.to_datetime([
    "2024-11-13", "2024-12-11", "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10",
    "2025-05-13", "2025-06-11", "2025-07-15", "2025-08-12", "2025-09-10", "2025-10-14",
    "2025-11-12", "2025-12-10", "2026-01-14", "2026-02-11", "2026-03-11", "2026-04-14",
    "2026-05-12", "2026-06-10", "2026-07-14", "2026-08-12", "2026-09-11", "2026-10-14",
    "2026-11-12", "2026-12-10",
])

# =========================================================
# 1. SAFE SEQUENTIAL MACRO DOWNLOAD (VIX, DXY, US10Y)
# =========================================================
def get_1d(ticker):
    d = yf.download(ticker, period="3y", interval="1d", auto_adjust=True, progress=False, threads=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.droplevel(1)
    if d.index.tz is not None:
        d.index = d.index.tz_localize(None)
    d.index = pd.to_datetime(d.index).normalize().astype("datetime64[ns]")
    return d[~d.index.duplicated(keep="first")].dropna(subset=["Close"])

vix = get_1d("^VIX")
dxy = get_1d("DX-Y.NYB")
if len(dxy) < 100:
    dxy = get_1d("DX=F")
tnx = get_1d("^TNX")

dxy_rng = (dxy["High"] - dxy["Low"]) / dxy["Close"]
mac = pd.DataFrame({
    "VIX_Level":     vix["Close"],
    "VIX_Chg":       vix["Close"].pct_change(),
    "VIX_Z20":       (vix["Close"] - vix["Close"].rolling(20).mean()) / (vix["Close"].rolling(20).std() + 1e-8),
    "DXY_Range_Rel": dxy_rng / dxy_rng.rolling(20).mean(),
    "TNX_Chg":       tnx["Close"].diff(),
}).ffill().shift(1).dropna().sort_index()
MACRO_FEATS = list(mac.columns)

# =========================================================
# 2. DOWNLOAD GOLD 1H -> BUILD H4 (NY SESSION ALIGNED + IST CLOCK)
# =========================================================
raw = yf.download("GC=F", period="730d", interval="1h", auto_adjust=True, progress=False, threads=False)
if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.droplevel(1)

idx_utc = raw.index.tz_localize("UTC") if raw.index.tz is None else raw.index.tz_convert("UTC")
raw["UTC_Dt"] = idx_utc.tz_localize(None)                          # True UTC time (for exact IST conversion)
raw.index = idx_utc.tz_convert("America/New_York").tz_localize(None) # NY clock for 18:00 session bins
raw = raw[~raw.index.duplicated(keep="first")][["UTC_Dt", "Open", "High", "Low", "Close"]].dropna().sort_index()

# 1H Micro-Structure: Realized Variance, Bipower Variation (Jumps), & Quarticity (HARQ)
raw["ret1h"]   = np.log(raw["Close"]).diff()
raw["hr2"]     = raw["ret1h"] ** 2
raw["hr4"]     = raw["ret1h"] ** 4                                 # Realized Quarticity (Vol-of-Vol)
raw["bpv_1h"]  = (np.pi / 2.0) * raw["ret1h"].abs() * raw["ret1h"].abs().shift(1) # Bipower continuous vol
raw["hr2_dn"]  = np.where(raw["ret1h"] < 0, raw["hr2"], 0.0)
raw["h_range"] = (raw["High"] - raw["Low"]) / raw["Close"]

h4 = raw.resample("4h", offset="2h").agg(
    UTC_Dt=("UTC_Dt", "first"),
    Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"),
    n_bars=("Close", "count"),
    RV=("hr2", "sum"),
    BPV=("bpv_1h", "sum"),
    RQ=("hr4", "sum"),
    RV_Down=("hr2_dn", "sum"),
    Last1h=("h_range", "last"),
    Max1h=("h_range", "max"),
)
df = h4[h4["n_bars"] >= 3].rename_axis("NY_Datetime").reset_index()

# Convert UTC -> Exact UTC+5:30 Kolkata (IST) Timezone
df["IST_Datetime"] = df["UTC_Dt"] + pd.Timedelta(hours=5, minutes=30)
df = df.sort_values("UTC_Dt").reset_index(drop=True)

# Merge Macro and sort strictly by true UTC/IST chronological order
df["Trade_Date"] = (df["NY_Datetime"] + pd.Timedelta(hours=6)).dt.normalize().astype("datetime64[ns]")
df = pd.merge_asof(df.sort_values("Trade_Date"), mac, left_on="Trade_Date",
                   right_index=True, direction="backward")
df = df.sort_values("UTC_Dt").reset_index(drop=True)

# =========================================================
# 3. QUANT-DESK FEATURE ENGINEERING (HARQ + JUMPS + ROGERS-SATCHELL)
# =========================================================
df["Return"]    = np.log(df["Close"] / df["Close"].shift(1))
df["Range_Pct"] = (df["High"] - df["Low"]) / df["Close"]
df["Slot"]      = df["NY_Datetime"].dt.hour

df["Slot_Base"] = df.groupby("Slot")["Range_Pct"].transform(
    lambda s: s.rolling(BASE_WINDOW, min_periods=10).median().shift(1))
df["Rel"]       = df["Range_Pct"] / df["Slot_Base"]
df["Log_Rel"]   = np.log(df["Rel"].clip(lower=0.05))

# 1. Multi-Horizon HAR Lags + Rolling Volatility Regime
for k in range(6):
    df[f"Log_Rel_{k}"] = df["Log_Rel"].shift(k)
df["HAR_Day"]    = df["Log_Rel"].rolling(6).mean()
df["HAR_Week"]   = df["Log_Rel"].rolling(30).mean()
df["HAR_Month"]  = df["Log_Rel"].rolling(120).mean()
df["Vol_Of_Vol"] = df["Log_Rel"].rolling(12).std()                 # 48h regime instability

# 2. Garman-Klass (GK) + Rogers-Satchell (RS Drift-Independent) Estimators
log_hl = np.log(df["High"] / df["Low"])
log_co = np.log(df["Close"] / df["Open"])
df["GK_Vol"] = np.sqrt((0.5 * (log_hl ** 2) - (2 * np.log(2) - 1) * (log_co ** 2)).clip(lower=1e-10))
rs_var = (np.log(df["High"] / df["Close"]) * np.log(df["High"] / df["Open"]) +
          np.log(df["Low"] / df["Close"])  * np.log(df["Low"] / df["Open"])).clip(lower=1e-10)
df["RS_Vol"]   = np.sqrt(rs_var)
df["GK_Ratio"] = df["GK_Vol"] / df["GK_Vol"].rolling(30).mean()
df["RS_Ratio"] = df["RS_Vol"] / df["RS_Vol"].rolling(30).mean()

# 3. Barndorff-Nielsen Jump Component + Bollerslev HARQ (Quarticity)
df["Jump_Var"]   = np.maximum(df["RV"] - df["BPV"], 0.0)
df["Jump_Share"] = df["Jump_Var"] / (df["RV"] + 1e-10)             # Pure discrete jump ratio inside H4 bar
df["RQ_Rel"]     = np.log((np.sqrt(df["RQ"].clip(lower=1e-16)) /
                           np.sqrt(df["RQ"].clip(lower=1e-16)).rolling(30).mean()).clip(lower=0.05))
df["HARQ_Term"]  = df["Log_Rel_0"] * df["RQ_Rel"]                  # HARQ interaction term

# 4. Patton-Sheppard Downside Semivariance & Final-Hour Wake-Up
df["Down_Share"]    = df["RV_Down"] / (df["RV"] + 1e-10)
df["Neg_Ret_0"]     = np.minimum(df["Return"] / df["Slot_Base"], 0.0)
df["Last1h_vs_Bar"] = df["Last1h"] / (df["Range_Pct"] + 1e-8)
df["Last1h_Rel"]    = df["Last1h"] / df["Last1h"].rolling(30).mean()
df["RV_Rel"]        = np.log((df["RV"] / df["RV"].rolling(30).mean()).clip(lower=0.05))

# 5. Next-Bar Session Structure + Full Institutional Macro Calendar (NFP, FOMC, CPI)
df["Next_NY_Dt"]          = df["NY_Datetime"].shift(-1)
df["Next_Slot"]           = df["Next_NY_Dt"].dt.hour
df["Next_Dow"]            = (df["Next_NY_Dt"] + pd.Timedelta(hours=6)).dt.dayofweek
df["Hours_To_Next"]       = (df["UTC_Dt"].shift(-1) - df["UTC_Dt"]).dt.total_seconds() / 3600
df["Next_Base"]           = df["Slot_Base"].shift(-1)
df["Range_MA30"]          = df["Range_Pct"].rolling(30).mean()
df["Next_Base_vs_Recent"] = np.log((df["Next_Base"] / df["Range_MA30"]).clip(lower=0.1))

next_td = (df["Next_NY_Dt"] + pd.Timedelta(hours=6)).dt.normalize()
days = pd.date_range(df["NY_Datetime"].min().normalize(), df["NY_Datetime"].max().normalize() + pd.Timedelta(days=7))
nfp_days = pd.DatetimeIndex([d for d in days if d.dayofweek == 4 and d.day <= 7])

df["Ev_NFP_Day"]   = next_td.isin(nfp_days).astype(int)
df["Ev_FOMC_Day"]  = next_td.isin(FOMC_DATES).astype(int)
df["Ev_CPI_Day"]   = next_td.isin(CPI_DATES).astype(int)
df["Ev_NFP_Bar"]   = ((df["Ev_NFP_Day"] == 1)  & (df["Next_Slot"] == 6)).astype(int)
df["Ev_CPI_Bar"]   = ((df["Ev_CPI_Day"] == 1)  & (df["Next_Slot"] == 6)).astype(int)
df["Ev_FOMC_Bar"]  = ((df["Ev_FOMC_Day"] == 1) & (df["Next_Slot"] == 14)).astype(int)
df["Ev_Macro_Bar"] = ((df["Ev_NFP_Bar"] == 1) | (df["Ev_CPI_Bar"] == 1) | (df["Ev_FOMC_Bar"] == 1)).astype(int)

# =========================================================
# 4. TARGET: 2.0x EXPANSION HIT
# =========================================================
df["Next_Range"] = df["Range_Pct"].shift(-1)
df["Next_Mult"]  = df["Next_Range"] / df["Next_Base"]
df["Y_Reg"]      = np.log(df["Next_Mult"].clip(lower=0.05, upper=12.0))
df["Target_Hit"] = (df["Next_Mult"] >= HIGH_MULT).astype(int)      # >= 2.0x HIT!

FEATS = (["Log_Rel_0", "Log_Rel_1", "Log_Rel_2", "Log_Rel_3", "Log_Rel_4", "Log_Rel_5",
          "HAR_Day", "HAR_Week", "HAR_Month", "Vol_Of_Vol",
          "GK_Ratio", "RS_Ratio", "Jump_Share", "RQ_Rel", "HARQ_Term",
          "Down_Share", "Neg_Ret_0", "Last1h_vs_Bar", "Last1h_Rel", "RV_Rel",
          "Next_Slot", "Next_Dow", "Hours_To_Next", "Next_Base_vs_Recent",
          "Ev_NFP_Day", "Ev_FOMC_Day", "Ev_CPI_Day",
          "Ev_NFP_Bar", "Ev_FOMC_Bar", "Ev_CPI_Bar", "Ev_Macro_Bar"] + MACRO_FEATS)

df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATS + ["Y_Reg", "Target_Hit"]).sort_values("UTC_Dt").reset_index(drop=True)

# =========================================================
# 5. WALK-FORWARD QUANT ENSEMBLE:
#    Mean Regressor + 80th-Percentile Tail Quantile + 2.0x Tail Classifier
# =========================================================
n = len(df)
start_test = int(n * 0.40)
win = (n - start_test) // N_WINDOWS
rows, imps = [], []

for w in range(N_WINDOWS):
    t_start = start_test + w * win
    t_end = n if w == N_WINDOWS - 1 else t_start + win
    train = df.iloc[:t_start - PURGE]
    test = df.iloc[t_start:t_end]

    # 1. Mean Log-Volatility Regressor
    xgb_mean = XGBRegressor(
        n_estimators=250, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=12,
        reg_lambda=8.0, random_state=42
    )
    xgb_mean.fit(train[FEATS], train["Y_Reg"])

    # 2. 80th-Percentile Tail Quantile Regressor (hunts specifically for 2.0x+ fat tails)
    xgb_tail = XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=0.80,
        n_estimators=250, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=15,
        reg_lambda=10.0, random_state=42
    )
    xgb_tail.fit(train[FEATS], train["Y_Reg"])

    # 3. Econometric HARQ-Ridge Baseline
    har_ridge = make_pipeline(StandardScaler(), Ridge(alpha=60.0))
    har_ridge.fit(train[FEATS], train["Y_Reg"])

    # 4. Direct 2.0x Tail Probability Classifier
    xgb_cls = XGBClassifier(
        n_estimators=220, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=12,
        reg_lambda=8.0, random_state=42, eval_metric="logloss"
    )
    xgb_cls.fit(train[FEATS], train["Target_Hit"])

    imps.append(pd.Series(0.5 * xgb_mean.feature_importances_ + 0.5 * xgb_cls.feature_importances_, index=FEATS))

    # Expected Size Multiplier + 80th Percentile Tail Size + Direct 2.0x Probability
    pred_mean_mult = np.exp(0.55 * xgb_mean.predict(test[FEATS]) + 0.45 * har_ridge.predict(test[FEATS]))
    pred_q80_mult  = np.exp(xgb_tail.predict(test[FEATS]))
    prob_2x        = xgb_cls.predict_proba(test[FEATS])[:, 1]

    # Composite Institutional Tail Score (combines expected size, 80th-pct tail, and 2x probability)
    quant_score = 0.40 * pred_mean_mult + 0.30 * (pred_q80_mult / 1.35) + 0.30 * (prob_2x * 3.0)

    rows.append(pd.DataFrame({
        "df_idx": test.index.values,
        "win": w,
        "y_hit": test["Target_Hit"].values,
        "actual_mult": test["Next_Mult"].values,
        "pred_mult": pred_mean_mult,
        "pred_q80": pred_q80_mult,
        "prob_2x": prob_2x,
        "quant_score": quant_score,
    }))

P = pd.concat(rows, ignore_index=True)
for col in ["pred_mult", "pred_q80", "prob_2x", "quant_score"]:
    df[col] = np.nan
    df.loc[P["df_idx"], col] = P[col].values

# =========================================================
# 6. ROLLING 25-DAY SELECTION + 48H COOLDOWN (IST CLOCK)
# =========================================================
chart_df = df.iloc[int(P["df_idx"].min()):].copy().sort_values("UTC_Dt").reset_index(drop=True)

roll_q = chart_df["quant_score"].rolling(ROLL_WINDOW, min_periods=40).quantile(TOP_PCT_ALERT).shift(1)
roll_q = roll_q.fillna(chart_df["quant_score"].quantile(TOP_PCT_ALERT))
chart_df["Trigger_Lvl"] = roll_q

is_sniper = np.zeros(len(chart_df), dtype=bool)
last_idx = -999

for i in range(len(chart_df)):
    qs = chart_df.loc[i, "quant_score"]
    trig = chart_df.loc[i, "Trigger_Lvl"]
    pm = chart_df.loc[i, "pred_mult"]
    # Require 48h cooldown, top 4.5% rolling quant score, and solid base forecast
    if (i - last_idx >= COOLDOWN_BARS) and (qs >= trig) and (pm >= 1.15):
        is_sniper[i] = True
        last_idx = i

chart_df["is_sniper"] = is_sniper
alerts_df = chart_df[chart_df["is_sniper"]].copy()
weeks = max(len(chart_df) * 4 / (24 * 5), 1)
base_2x = chart_df["Target_Hit"].mean() * 100

# High-Conviction Sniper Tier (where 80th-percentile tail forecast >= 2.0x OR prob_2x >= 0.40)
high_conv = alerts_df[(alerts_df["pred_q80"] >= 2.0) | (alerts_df["prob_2x"] >= 0.40)]
ultra_conv = alerts_df[alerts_df["prob_2x"] >= 0.50]

print("=== 1. QUANT-DESK v6 RESULTS (STRICT >= 2.0x TARGET | UTC+5:30 IST) ===")
print(f"2.0x Base Rate (Random Guessing)      : {base_2x:.1f}% of candles reach >= 2.0x")
print(f"Unseen Walk-Forward Ranking AUC (2.0x): {roc_auc_score(chart_df['Target_Hit'], chart_df['quant_score']):.3f}")
print(f"All-Month Isolated Alerts (48h Cool)  : {len(alerts_df)} (~{len(alerts_df)/weeks:.2f}/wk) | >=2.0x Win Rate: {alerts_df['Target_Hit'].mean()*100:.1f}% (Avg Size: {alerts_df['Next_Mult'].mean():.2f}x)")
if len(high_conv) >= 5:
    print(f"High-Conviction Tier (Q80 >= 2.0x)    : {len(high_conv)} alerts | >=2.0x Win Rate: {high_conv['Target_Hit'].mean()*100:.1f}% (Avg Size: {high_conv['Next_Mult'].mean():.2f}x)")
if len(ultra_conv) >= 5:
    print(f"Ultra-Sniper Tier (Prob_2x >= 50%)    : {len(ultra_conv)} alerts | >=2.0x Win Rate: {ultra_conv['Target_Hit'].mean()*100:.1f}% (Avg Size: {ultra_conv['Next_Mult'].mean():.2f}x)\n")

alerts_df["Month_IST"] = alerts_df["IST_Datetime"].dt.to_period("M")
m_tab = alerts_df.groupby("Month_IST").agg(
    Alerts=("Target_Hit", "count"),
    Hits_2_0x=("Target_Hit", "sum"),
    Win_2x_Pct=("Target_Hit", lambda s: round(s.mean()*100, 1)),
    Avg_Size_Mult=("Next_Mult", lambda s: round(s.mean(), 2))
)
print("=== 2. MONTH-BY-MONTH BREAKDOWN (STRICT >= 2.0x HITS | IST CALENDAR) ===")
print(m_tab.to_string(), "\n")

print("=== 3. RECENT 12 ALERTS IN KOLKATA TIME (UTC+5:30 IST) ===")
recent_cols = alerts_df[["IST_Datetime", "prob_2x", "pred_q80", "Next_Mult", "Target_Hit"]].tail(12).copy()
recent_cols["IST_Signal_Close"] = (recent_cols["IST_Datetime"] + pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d %H:%M IST")
recent_cols["Prob_2x_%"] = (recent_cols["prob_2x"] * 100).round(1)
recent_cols["Tail_Q80_Fcst"] = recent_cols["pred_q80"].round(2).astype(str) + "x"
recent_cols["Actual_Next_Bar"] = recent_cols["Next_Mult"].round(2).astype(str) + "x"
recent_cols["Result_2x"] = np.where(recent_cols["Target_Hit"] == 1, "HIT (>=2x)", "MISS (<2x)")
print(recent_cols[["IST_Signal_Close", "Prob_2x_%", "Tail_Q80_Fcst", "Actual_Next_Bar", "Result_2x"]].to_string(index=False), "\n")

print("=== 4. TOP QUANT DRIVERS (%) ===")
print((pd.concat(imps, axis=1).mean(axis=1) * 100).sort_values(ascending=False).head(10).round(1).to_string(), "\n")

# =========================================================
# 7. GENERATE TRADINGVIEW HTML CHART IN UTC+5:30 (ASIA/KOLKATA) TIME
# =========================================================
# Passing IST_Datetime seconds to Lightweight Charts makes the x-axis & crosshair display exact IST!
chart_df["ist_unix"] = ((chart_df["IST_Datetime"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).astype(int)

exp_bars = {}
for idx_s in chart_df.index[chart_df["is_sniper"]]:
    if idx_s + 1 < len(chart_df):
        hit = int(chart_df.loc[idx_s, "Target_Hit"]) == 1
        mult = float(chart_df.loc[idx_s, "Next_Mult"])
        usd_rng = float(chart_df.loc[idx_s + 1, "High"] - chart_df.loc[idx_s + 1, "Low"])
        exp_bars[idx_s + 1] = (hit, mult, usd_rng)

candles_json, markers_json = [], []
for i, r in chart_df.iterrows():
    t = int(r["ist_unix"])
    c = {"time": t, "open": round(float(r["Open"]), 2), "high": round(float(r["High"]), 2),
         "low": round(float(r["Low"]), 2), "close": round(float(r["Close"]), 2)}

    if i in exp_bars:
        hit, mult, usd_rng = exp_bars[i]
        c["color"] = "#FFD700" if hit else "#AB47BC"
        c["wickColor"] = "#FFD700" if hit else "#AB47BC"
        markers_json.append({
            "time": t, "position": "aboveBar",
            "color": "#00E676" if hit else "#FF5252",
            "shape": "circle",
            "text": f"{'HIT' if hit else 'MISS'} {mult:.1f}x (${usd_rng:.0f})"
        })

    if bool(r["is_sniper"]) and (i + 1 < len(chart_df)):
        markers_json.append({
            "time": t, "position": "belowBar",
            "color": "#FFD700", "shape": "arrowUp",
            "text": f"Q80:{r['pred_q80']:.1f}x ({r['prob_2x']*100:.0f}%)"
        })

    candles_json.append(c)

html_out = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>GOLD H4 Quant-Desk v6 (IST UTC+5:30 | 2.0x Target)</title>
<script src="https://unpkg.com/lightweight-charts@4.1.0/dist/lightweight-charts.standalone.production.js"></script>
<style>
  body {{ margin:0; background:#131722; color:#d1d4dc; font-family:sans-serif; overflow:hidden; }}
  #top {{ height:44px; background:#1e222d; border-bottom:1px solid #2a2e39; display:flex; align-items:center; padding:0 16px; gap:16px; font-size:13px; }}
  #chart {{ width:100vw; height:calc(100vh - 44px); }}
  .badge {{ padding:3px 8px; border-radius:4px; font-weight:bold; font-size:12px; }}
</style>
</head>
<body>
<div id="top">
  <b style="color:#FFD700;">GOLD H4 — Quant-Desk v6 (IST UTC+5:30 Clock | Strict &ge;2.0x Target)</b>
  <span><span class="badge" style="background:#FFD700;color:#000;">▲ Q80 / Prob%</span> Signal Bar (IST)</span>
  <span><span class="badge" style="background:#00E676;color:#000;">■ Gold Candle / HIT</span> Next Bar &ge;2.0x Normal</span>
  <span><span class="badge" style="background:#AB47BC;color:#fff;">■ Purple Candle / MISS</span> Next Bar &lt;2.0x</span>
  <button onclick="chart.timeScale().fitContent()" style="margin-left:auto;background:#2962FF;color:#fff;border:none;padding:5px 12px;border-radius:4px;cursor:pointer;">Show Full Year</button>
</div>
<div id="chart"></div>
<script>
  const candles = {json.dumps(candles_json)};
  const markers = {json.dumps(markers_json)};
  const container = document.getElementById('chart');
  const chart = LightweightCharts.createChart(container, {{
    width: window.innerWidth, height: window.innerHeight - 44,
    layout: {{ background: {{ color: '#131722' }}, textColor: '#d1d4dc' }},
    grid: {{ vertLines: {{ color: '#1e222d' }}, horzLines: {{ color: '#1e222d' }} }},
    timeScale: {{ timeVisible: true, secondsVisible: false }}
  }});
  const series = chart.addCandlestickSeries({{
    upColor: '#089981', downColor: '#f23645', borderVisible: false,
    wickUpColor: '#089981', wickDownColor: '#f23645'
  }});
  series.setData(candles);
  series.setMarkers(markers);
  if (candles.length > 220) {{
    chart.timeScale().setVisibleRange({{
      from: candles[candles.length - 220].time,
      to: candles[candles.length - 1].time
    }});
  }}
  window.addEventListener('resize', () => chart.resize(window.innerWidth, window.innerHeight - 44));
</script>
</body>
</html>"""

with open("gold_har_ml_v6_ist.html", "w") as f:
    f.write(html_out)

files.download("gold_har_ml_v6_ist.html")