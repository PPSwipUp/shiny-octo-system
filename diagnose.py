"""
Diagnostic Script — Investigates skipped files and explains processed output.

UPDATED for v2 improvements:
  - Documents ADX-based regime detection (replaces price displacement method)
  - Documents forward return storage in metadata parquet
  - Documents SE attention gate and shared context layer in model

Run this from the same folder as feature_engineering.py:
    python diagnose.py
"""

import os
import glob
import numpy as np
import pandas as pd

RAW_DIR       = "data/raw"
PROCESSED_DIR = "data/processed"
LOOKBACK      = 60
Z_WIN         = 60
MIN_ROWS      = LOOKBACK + Z_WIN + 10   # 130

SKIPPED = [
    'ASX_ANZAX_1H_20240330_20260320.csv',
    'ASX_ANZAX_1W_20150101_20260320.csv',
    'ASX_BHPAX_1H_20240330_20260320.csv',
    'ASX_BHPAX_1W_20150101_20260320.csv',
    'ASX_CBAAX_1H_20240330_20260320.csv',
    'ASX_CBAAX_1W_20150101_20260320.csv',
    'ASX_CSLAX_1H_20240330_20260320.csv',
    'ASX_CSLAX_1W_20150101_20260320.csv',
    'ASX_WBCAX_1H_20240330_20260320.csv',
    'ASX_WBCAX_1W_20150101_20260320.csv',
    'CRYPTO_BTC-USD_1H_20240330_20260320.csv',
    'CRYPTO_ETH-USD_1H_20240330_20260320.csv',
    'CRYPTO_ETH-USD_1W_20150101_20260320.csv',
    'DAX_GDAXI_1H_20240330_20260320.csv',
    'DAX_GDAXI_1W_20150101_20260320.csv',
    'EURONEXT_ASMLAS_1H_20240330_20260320.csv',
    'EURONEXT_ASMLAS_1W_20150101_20260320.csv',
    'EURONEXT_MCPA_1H_20240330_20260320.csv',
    'EURONEXT_MCPA_1W_20150101_20260320.csv',
    'EURONEXT_SAPDE_1H_20240330_20260320.csv',
    'EURONEXT_SAPDE_1W_20150101_20260320.csv',
    'EURONEXT_SIEDE_1H_20240330_20260320.csv',
    'EURONEXT_SIEDE_1W_20150101_20260320.csv',
    'EURONEXT_TTEPA_1H_20240330_20260320.csv',
    'EURONEXT_TTEPA_1W_20150101_20260320.csv',
    'FOREXCOM_AUDNZDX_1H_20240330_20260320.csv',
    'FOREXCOM_AUDUSDX_1H_20240330_20260320.csv',
    'FOREXCOM_EURCHFX_1H_20240330_20260320.csv',
    'FOREXCOM_EURGBPX_1H_20240330_20260320.csv',
    'FOREXCOM_EURUSDX_1H_20240330_20260320.csv',
    'FOREXCOM_GBPJPYX_1H_20240330_20260320.csv',
    'FOREXCOM_GBPUSDX_1H_20240330_20260320.csv',
    'FOREXCOM_USDCADX_1H_20240330_20260320.csv',
    'FOREXCOM_USDCHFX_1H_20240330_20260320.csv',
    'FOREXCOM_USDJPYX_1H_20240330_20260320.csv',
    'FTSE_FTSE_1H_20240330_20260320.csv',
    'HSI_HSI_1H_20240330_20260320.csv',
    'HSI_HSI_1W_20150101_20260320.csv',
    'HSI_HSI_4H_20240330_20260320.csv',
    'LSE_AZNL_1H_20240330_20260320.csv',
    'LSE_BPL_1H_20240330_20260320.csv',
    'LSE_GSKL_1H_20240330_20260320.csv',
    'LSE_HSBAL_1H_20240330_20260320.csv',
    'LSE_SHELL_1H_20240330_20260320.csv',
    'NIKKEI_N225_1H_20240330_20260320.csv',
    'NIKKEI_N225_1W_20150101_20260320.csv',
    'NIKKEI_N225_4H_20240330_20260320.csv',
]

SEP = "=" * 70

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: Why files were skipped
# ─────────────────────────────────────────────────────────────────────────────

print(SEP)
print("SECTION 1 — Skipped File Diagnosis")
print(SEP)

row_counts = {}
skip_reasons = {}

for fname in SKIPPED:
    fpath = os.path.join(RAW_DIR, fname)

    if not os.path.exists(fpath):
        skip_reasons[fname] = "FILE MISSING — not in data/raw/"
        row_counts[fname]   = 0
        continue

    try:
        df = pd.read_csv(fpath)
        raw_rows = len(df)

        if "Datetime" not in df.columns:
            skip_reasons[fname] = f"NO 'Datetime' column — has: {list(df.columns)}"
            row_counts[fname]   = raw_rows
            continue

        df = pd.read_csv(fpath, parse_dates=["Datetime"])
        df = df.set_index("Datetime").sort_index()
        df = df[df["Close"] > 0].dropna(subset=["Open","High","Low","Close"])
        clean_rows = len(df)
        row_counts[fname] = clean_rows

        if clean_rows < MIN_ROWS:
            skip_reasons[fname] = (
                f"TOO FEW ROWS — {clean_rows} usable rows "
                f"(need {MIN_ROWS} minimum). "
                f"Raw file had {raw_rows} rows before cleaning."
            )
        else:
            skip_reasons[fname] = f"ENOUGH ROWS ({clean_rows}) — may be another issue"

    except Exception as e:
        skip_reasons[fname] = f"LOAD ERROR — {e}"
        row_counts[fname]   = -1

# Group by skip category
too_few_1h  = []
too_few_1w  = []
too_few_4h  = []
missing     = []
other       = []

for fname, reason in skip_reasons.items():
    res = fname.split("_")[2] if len(fname.split("_")) >= 3 else "?"
    if "MISSING" in reason:
        missing.append((fname, reason, row_counts.get(fname, 0)))
    elif "TOO FEW" in reason:
        if res == "1H":
            too_few_1h.append((fname, reason, row_counts.get(fname, 0)))
        elif res == "1W":
            too_few_1w.append((fname, reason, row_counts.get(fname, 0)))
        elif res == "4H":
            too_few_4h.append((fname, reason, row_counts.get(fname, 0)))
        else:
            other.append((fname, reason, row_counts.get(fname, 0)))
    else:
        other.append((fname, reason, row_counts.get(fname, 0)))

def print_group(label, items):
    if not items:
        return
    print(f"\n[{label}] — {len(items)} files")
    for fname, reason, rows in items:
        print(f"  {fname}")
        print(f"    → {reason}")

print_group("MISSING FILES", missing)
print_group("1H — TOO FEW ROWS", too_few_1h)
print_group("1W — TOO FEW ROWS", too_few_1w)
print_group("4H — TOO FEW ROWS", too_few_4h)
print_group("OTHER", other)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: Explain the 29 features — they ARE computed from OHLCV
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{SEP}")
print("SECTION 2 — The 29 Features ARE Computed From OHLCV (This Is Correct)")
print(SEP)
print("""
The raw CSV files in data/raw/ contain ONLY 6 columns:
    Datetime, Open, High, Low, Close, Volume

This is CORRECT and EXPECTED. The feature_engineering.py script
COMPUTES all 29 features FROM those 6 raw columns. The 29 features
are mathematical transformations — they are not downloaded separately.

Here is what gets computed from raw OHLCV:

  FROM OHLCV DIRECTLY (Section 2.2):
    log_return      = ln(Close[t] / Close[t-1])
    body_ratio      = (Close - Open) / (High - Low)
    upper_wick_ratio= (High - max(Open,Close)) / (High - Low)
    lower_wick_ratio= (min(Open,Close) - Low) / (High - Low)
    range_zscore    = rolling z-score of (High - Low)
    volume_zscore   = rolling z-score of Volume
    volume_delta    = Volume[t] / Volume[t-1] - 1
    gap             = (Open[t] - Close[t-1]) / Close[t-1]

  FROM TECHNICAL INDICATORS (Section 2.3):
    atr7/14/28_norm = ATR(7/14/28) / Close
    atr_ratio       = ATR(7) / ATR(28)
    rsi14, rsi28    = RSI(14), RSI(28) / 100
    macd_hist       = MACD histogram / ATR(14)
    roc_5/10/20/60  = log return over 5/10/20/60 bars
    bb_position     = (Close - BB_lower) / (BB_upper - BB_lower)
    dist_sma20/50   = distance from 20/50-bar SMA / ATR(14)
    range_percentile= percentile rank of bar range over 60 bars
    corr_index      = rolling 20-bar correlation to S&P 500
                      (NaN when index data unavailable — v2 fix)

  FROM CALENDAR (Section 2.4):
    dow_sin/cos     = day-of-week cyclical encoding
    month_sin/cos   = month-of-year cyclical encoding
    quarter_end_flag= 1 if within 5 days of quarter end

The processed output lives in data/processed/ as:
    *.npy    — numpy arrays of shape [n_windows, 60, 29]
               (n_windows samples, each 60 bars long, 29 features wide)
    *.parquet— metadata with columns:
               date, regime, fwd_return_1, fwd_return_5, fwd_return_20
               (forward returns are pre-computed cumulative log returns
                from window end, used for correct target construction)

v2 CHANGES:
  - Regime detection uses ADX (Average Directional Index) instead of
    raw price displacement. ADX > 25 = trending, ADX <= 25 = range.
    This should produce much more balanced regime classes.
  - Forward returns ln(Close[end+h] / Close[end]) are pre-computed
    and stored in metadata to fix the H5/H20 target construction bug.
  - Index correlation returns NaN (not 0.0) when reference is missing.
  - Window building uses np.lib.stride_tricks for 5-10x speedup.
  - Rolling z-score pipeline is fully vectorised.
""")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: Verify a processed file looks right
# ─────────────────────────────────────────────────────────────────────────────

print(SEP)
print("SECTION 3 — Verifying a Processed Output File")
print(SEP)

npy_files = glob.glob(os.path.join(PROCESSED_DIR, "*.npy"))
if npy_files:
    sample_npy = sorted(npy_files)[0]
    X = np.load(sample_npy)
    print(f"\nSample file: {os.path.basename(sample_npy)}")
    print(f"  Shape          : {X.shape}  → [{X.shape[0]} windows × {X.shape[1]} bars × {X.shape[2]} features]")
    print(f"  dtype          : {X.dtype}")
    print(f"  Min value      : {X.min():.4f}")
    print(f"  Max value      : {X.max():.4f}")
    print(f"  NaN count      : {np.isnan(X).sum()}")
    print(f"\n  First window, first 5 bars, first 8 features (sample values):")
    feature_names = [
        "log_return","body_ratio","upper_wick","lower_wick",
        "range_z","vol_z","vol_delta","gap"
    ]
    for i, name in enumerate(feature_names):
        vals = X[0, :5, i]
        print(f"    {name:<18}: {vals}")

    # Check for forward returns in metadata
    sample_pq = sample_npy.replace(".npy", ".parquet")
    if os.path.exists(sample_pq):
        meta = pd.read_parquet(sample_pq)
        print(f"\n  Metadata columns: {list(meta.columns)}")
        print(f"  Metadata rows   : {len(meta)}")
        for h in [1, 5, 20]:
            col = f"fwd_return_{h}"
            if col in meta.columns:
                vals = meta[col].dropna()
                print(f"  {col}: mean={vals.mean():.6f}  std={vals.std():.6f}  "
                      f"non-NaN={len(vals)}/{len(meta)}")
            else:
                print(f"  {col}: NOT PRESENT (legacy format)")
else:
    print("  No .npy files found in data/processed/")
    print("  Make sure feature_engineering.py ran successfully first.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: Regime imbalance — what it means and what to do
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{SEP}")
print("SECTION 4 — Regime Class Imbalance")
print(SEP)
print("""
v2 uses ADX-based regime detection. Expected distribution:

  ADX-based regime labels (v2):
    ADX > 25 → trending (classes 3, 4, 5)
    ADX ≤ 25 → range-bound (classes 0, 1, 2)

  This should produce ~30-40% trending classes, compared to the
  original method which produced only ~4% trending due to the
  misscaled threshold (1.5 × ATR vs 60-bar displacement).

  If classes are still imbalanced after re-running with ADX:
    - The WeightedRandomSampler in train.py handles it
    - No need to re-run feature_engineering.py
    - The fix is already in the training data loader

  Combined regime classes:
    Class 0 (Range,  Low-vol)    — trend=0, vol=0
    Class 1 (Range,  Normal-vol) — trend=0, vol=1
    Class 2 (Range,  High-vol)   — trend=0, vol=2
    Class 3 (Trend,  Low-vol)    — trend=1, vol=0
    Class 4 (Trend,  Normal-vol) — trend=1, vol=1
    Class 5 (Trend,  High-vol)   — trend=1, vol=2

MODEL ARCHITECTURE CHANGES (v2):
  - Temporal SE (Squeeze-and-Excitation) attention gate after TCN
    layers, before global average pooling. Lets the model weight
    recent bars more heavily. Adds ~1,920 parameters.
  - Shared context layer between encoder output and per-horizon heads.
    Linear(128→128) + GELU + LayerNorm with residual connection.
    Creates cross-horizon gradient flow so H20 trends inform H1.
  - Stochastic Weight Averaging (SWA) in last 20% of training epochs
    for flatter loss minima and better generalisation.

BUG FIXES (v2):
  - Overfitting gap check was inverted: checked train-val > 0.15
    instead of val-train > 0.15. The guard never fired.
  - H5/H20 targets used a single bar's return at the wrong offset
    instead of cumulative forward returns. Now pre-computed and stored
    in metadata parquet.
  - Platt scaling for probability calibration before Kelly sizing.
""")

# Check actual regime distribution if processed data exists
pq_files = glob.glob(os.path.join(PROCESSED_DIR, "*.parquet"))
if pq_files:
    all_regimes = []
    for pq in pq_files:
        try:
            meta = pd.read_parquet(pq)
            if "regime" in meta.columns:
                all_regimes.extend(meta["regime"].dropna().values.tolist())
        except:
            pass

    if all_regimes:
        regimes = np.array(all_regimes)
        total = len(regimes)
        print("  Current regime distribution (from processed data):")
        for cls in range(6):
            cnt = (regimes == cls).sum()
            pct = 100 * cnt / total
            flag = "  ⚠  BELOW 5%" if pct < 5 else ""
            print(f"    Class {cls}: {cnt:>6d}  ({pct:>5.1f}%){flag}")
        trend_pct = 100 * (regimes >= 3).sum() / total
        print(f"    Total trending: {trend_pct:.1f}%  "
              f"({'OK' if trend_pct > 15 else 'Still low — check ADX threshold'})")

print(f"\n{SEP}")
print("Diagnosis complete.")
print(SEP)