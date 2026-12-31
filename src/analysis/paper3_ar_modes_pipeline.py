"""86-year (1940-2025) global PanLu AR frequency, secular trends & climate-mode pipeline for Paper 3.

Uses the verified on-disk PanLu 6-hourly global AR mask (sampled once daily at 00 UTC
to keep memory small and runtime ~2 min while covering every single day of 1940-2025)
and coarsens 0.25 deg -> 2.0 deg (90 x 180) by exact spatial block averaging.

Outputs in data/processed/:
  - panlu_monthly_2deg_1940_2025.nc  (monthly AR frequency, 1032 x 90 x 180, %)
  - panlu_daily_regions_1940_2025.csv (daily regional AR area fraction for 8 regions + NH/SH/Global)
  - panlu_86yr_summary.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data/processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PANLU_PATH = Path(
    "/Users/venu/Library/CloudStorage/GoogleDrive-venux4@gmail.com/My Drive/"
    "Publishing/Working/Global-AR-Lightning-JGR/data/raw/panlu/"
    "PanLu_ERA5_0p25deg_6hourly_AR_mask_1940-2025.nc"
)

REGIONS = {
    "WNA": (25, 62, -135, -105),
    "ENA": (25, 55, -90, -58),
    "EUR": (35, 72, -15, 30),
    "HMA": (15, 42, 65, 105),
    "EA": (20, 52, 105, 148),
    "SAM": (-58, -15, -80, -45),
    "SAF": (-42, -15, 10, 45),
    "ANZ": (-50, -15, 110, 179),
}


def main() -> None:
    t0 = time.time()
    print(f"Opening {PANLU_PATH.name}...")
    ds = xr.open_dataset(PANLU_PATH)
    times = pd.to_datetime(ds["time"].values)
    # Sample once daily (00 UTC) for fast exact 86-year coverage
    daily_mask = times.hour == 0
    daily_idx = np.flatnonzero(daily_mask)
    daily_times = times[daily_idx]

    lat_full = ds["latitude"].values  # 721
    lon_full = ds["longitude"].values  # 1440
    # Drop last pole row to make 720 (divisible by 8 -> 90 bins of 2.0 deg)
    lat_720 = lat_full[:720]
    lat_2 = lat_720.reshape(90, 8).mean(axis=1)
    lon_2 = lon_full.reshape(180, 8).mean(axis=1)

    # Cosine latitude weights for exact global/regional area-weighted means
    w_lat = np.cos(np.radians(lat_2))
    w_2d = np.repeat(w_lat[:, None], 180, axis=1)

    # Precompute boolean masks on 2 deg grid
    reg_masks = {}
    for name, (la0, la1, lo0, lo1) in REGIONS.items():
        m_la = (lat_2 >= la0) & (lat_2 <= la1)
        m_lo = (lon_2 >= lo0) & (lon_2 <= lo1)
        reg_masks[name] = np.outer(m_la, m_lo)
    reg_masks["NH"] = np.outer(lat_2 >= 5.0, np.ones(180, dtype=bool))
    reg_masks["SH"] = np.outer(lat_2 <= -5.0, np.ones(180, dtype=bool))
    reg_masks["Global"] = np.outer(np.abs(lat_2) >= 5.0, np.ones(180, dtype=bool))

    reg_wsums = {k: float((w_2d * m).sum()) for k, m in reg_masks.items()}

    # Monthly output array: (1032, 90, 180)
    years = np.arange(1940, 2026)
    month_dates = pd.date_range("1940-01-01", "2025-12-01", freq="MS")
    ar_freq_m = np.zeros((len(month_dates), 90, 180), dtype=np.float32)

    field = ds["AR_01field"]
    daily_records = []

    for yi, yr in enumerate(years):
        yr_sel = daily_times.year == yr
        yr_indices = daily_idx[yr_sel]
        yr_times = daily_times[yr_sel]
        if len(yr_indices) == 0:
            continue

        # Fetch all daily slices of this year in one contiguous read
        slab = np.asarray(field.isel(time=yr_indices).values[:, :720, :], dtype=np.float32)
        # Coarsen 0.25 -> 2.0 deg: (D, 90, 8, 180, 8) -> (D, 90, 180)
        d_2deg = slab.reshape(len(yr_indices), 90, 8, 180, 8).mean(axis=(2, 4))

        # Monthly maps (percentage of days with AR)
        for mo in range(1, 13):
            mm = yr_times.month == mo
            if mm.any():
                mi = (yr - 1940) * 12 + (mo - 1)
                ar_freq_m[mi] = 100.0 * d_2deg[mm].mean(axis=0)

        # Daily regional area-weighted AR fraction (%)
        weighted = d_2deg * w_2d[None, :, :]
        reg_vals = {}
        for name, mask in reg_masks.items():
            # Sum over masked pixels / sum of weights
            reg_vals[name] = 100.0 * (weighted[:, mask].sum(axis=1) / reg_wsums[name])

        for di, ts in enumerate(yr_times):
            rec = {"date": ts.strftime("%Y-%m-%d"), "year": int(ts.year), "month": int(ts.month), "day": int(ts.day)}
            for name in reg_masks:
                rec[name] = round(float(reg_vals[name][di]), 4)
            daily_records.append(rec)

        if (yi + 1) % 10 == 0 or (yi + 1) == len(years):
            print(f"  Year {yr} ({yi + 1}/{len(years)}) elapsed={time.time() - t0:.1f}s")

    ds.close()

    # Save monthly NetCDF
    out_nc = OUT_DIR / "panlu_monthly_2deg_1940_2025.nc"
    out_ds = xr.Dataset(
        {"ar_freq_pct": (("time", "lat", "lon"), ar_freq_m)},
        coords={"time": month_dates, "lat": lat_2, "lon": lon_2},
        attrs={
            "description": "Monthly mean AR occurrence frequency (%) from PanLu ERA5 0.25 deg mask sampled daily at 00 UTC, block-averaged to 2.0 deg.",
            "years": "1940-2025",
            "source": "PanLu ERA5 global AR mask (zenodo.24423981)",
        },
    )
    out_ds.to_netcdf(out_nc)

    # Save daily regional CSV
    df_reg = pd.DataFrame(daily_records)
    out_csv = OUT_DIR / "panlu_daily_regions_1940_2025.csv"
    df_reg.to_csv(out_csv, index=False)

    summary = {
        "n_years": int(len(years)),
        "n_months": int(len(month_dates)),
        "n_days": int(len(df_reg)),
        "global_mean_ar_area_pct": round(float(df_reg["Global"].mean()), 3),
        "nh_mean_ar_area_pct": round(float(df_reg["NH"].mean()), 3),
        "sh_mean_ar_area_pct": round(float(df_reg["SH"].mean()), 3),
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "panlu_86yr_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Done ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
