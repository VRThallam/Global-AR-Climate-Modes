"""Fetch ARCO-ERA5 single-level dynamical mechanism composites for Paper 3 (Fig. 9).

Uses the public no-auth ARCO-ERA5 Zarr v3 store at 2.0 deg stride to compute
real Pos - Neg composite anomalies of:
  - Mean sea level pressure (MSL, hPa; contours)
  - Total column water vapour (TCWV, kg m-2; shading)
  - Vertically integrated moisture flux vector (IVU, IVV, kg m-1 s-1; arrows)
for ENSO (DJF), NAO (DJF), IOD (SON), and SAM (JJA) using strong-phase months
during 1980-2025 (sampled on the 15th at 00 UTC; fast single-level 2D chunks!).

Outputs:
  - figures/fig9_era5_dynamical_mechanisms.png (300 dpi, full globe, Cartopy coastlines/borders, body-matched cbars)
  - data/processed/era5_mechanisms_summary.json
"""

from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.9,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
    }
)

ROOT = Path(__file__).resolve().parents[2]
IDX_DIR = ROOT / "data/raw/indices"
DATA_DIR = ROOT / "data/processed"
FIG_DIR = ROOT / "figures"

ZARR_URL = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VARS = [
    "mean_sea_level_pressure",
    "total_column_water_vapour",
    "vertical_integral_of_eastward_water_vapour_flux",
    "vertical_integral_of_northward_water_vapour_flux",
]
N_PER_PHASE = 15  # 15 strongest Pos + 15 strongest Neg months per mode (smoother composites)


def _setup_geo(ax) -> None:
    ax.set_global()
    ax.coastlines(linewidth=0.52, color="#222222")
    ax.add_feature(cfeature.BORDERS, linewidth=0.24, edgecolor="#555555", alpha=0.62)
    gl = ax.gridlines(draw_labels=True, linewidth=0.32, color="#888888", alpha=0.40, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 6.4}
    gl.ylabel_style = {"size": 6.4}


def _inset_cbar(fig, im, ax, label: str, pad: float = 0.19) -> None:
    cax = ax.inset_axes([0.05, -pad, 0.90, 0.055])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=7.4)
    cb.ax.tick_params(labelsize=6.8)


def main() -> None:
    t0 = time.time()
    mi = pd.read_csv(IDX_DIR / "monthly_climate_indices.csv")
    mi = mi[(mi["year"] >= 1980) & (mi["year"] <= 2025)].copy()

    specs = [
        ("nino34", [12, 1, 2], "(a) ENSO DJF: El Niño − La Niña"),
        ("nao", [12, 1, 2], "(b) NAO DJF: NAO+ − NAO−"),
        ("dmi", [9, 10, 11], "(c) IOD SON: IOD+ − IOD−"),
        ("sam", [6, 7, 8], "(d) SAM JJA: SAM+ − SAM−"),
    ]

    # Collect unique timestamps needed
    plan = {}
    needed = set()
    for col, months, title in specs:
        sub = mi[mi["month"].isin(months) & mi[col].notna()].sort_values(col)
        neg_df = sub.head(N_PER_PHASE)
        pos_df = sub.tail(N_PER_PHASE)
        p_ts = [pd.Timestamp(int(r.year), int(r.month), 15, 0) for r in pos_df.itertuples()]
        n_ts = [pd.Timestamp(int(r.year), int(r.month), 15, 0) for r in neg_df.itertuples()]
        plan[col] = (p_ts, n_ts, title)
        needed.update(p_ts)
        needed.update(n_ts)

    needed = sorted(needed)
    print(f"Fetching {len(needed)} unique ERA5 single-level snapshots (stride 2 deg)...")
    ds = xr.open_zarr(ZARR_URL, consolidated=True)
    # 0.25 deg -> 2.0 deg stride (::8)
    lat = ds["latitude"].values[::8]
    lon = ds["longitude"].values[::8]
    # Shift lon 0..360 -> -180..180 for clean PlateCarree plotting
    lon_s = np.where(lon > 180, lon - 360.0, lon)
    order = np.argsort(lon_s)
    lon_s = lon_s[order]

    cache: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def fetch_one(ts: pd.Timestamp):
        sub = ds[VARS].sel(time=ts)
        msl = np.asarray(sub["mean_sea_level_pressure"].values[::8, ::8], dtype=np.float32) / 100.0  # hPa
        tcwv = np.asarray(sub["total_column_water_vapour"].values[::8, ::8], dtype=np.float32)
        ivu = np.asarray(sub["vertical_integral_of_eastward_water_vapour_flux"].values[::8, ::8], dtype=np.float32)
        ivv = np.asarray(sub["vertical_integral_of_northward_water_vapour_flux"].values[::8, ::8], dtype=np.float32)
        return ts, (msl[:, order], tcwv[:, order], ivu[:, order], ivv[:, order])

    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, (ts, arrs) in enumerate(ex.map(fetch_one, needed), 1):
            cache[ts] = arrs
            if k % 16 == 0 or k == len(needed):
                print(f"  Fetched {k}/{len(needed)} ({time.time() - t0:.1f}s)")
    ds.close()

    # Plot 2x2 mechanism composites
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.09, hspace=0.50, wspace=0.18)

    stats = {}
    for ax, (col, _, _) in zip(axes.flat, specs):
        p_ts, n_ts, title = plan[col]
        _setup_geo(ax)
        d_msl = gaussian_filter(
            np.mean([cache[t][0] for t in p_ts], axis=0) - np.mean([cache[t][0] for t in n_ts], axis=0),
            sigma=1.2, mode=("nearest", "wrap"),
        )
        d_tcwv = gaussian_filter(
            np.mean([cache[t][1] for t in p_ts], axis=0) - np.mean([cache[t][1] for t in n_ts], axis=0),
            sigma=1.0, mode=("nearest", "wrap"),
        )
        d_ivu = np.mean([cache[t][2] for t in p_ts], axis=0) - np.mean([cache[t][2] for t in n_ts], axis=0)
        d_ivv = np.mean([cache[t][3] for t in p_ts], axis=0) - np.mean([cache[t][3] for t in n_ts], axis=0)

        vlim = max(3.0, float(np.nanpercentile(np.abs(d_tcwv), 99)))
        im = ax.pcolormesh(lon_s, lat, d_tcwv, transform=ccrs.PlateCarree(), cmap="BrBG", vmin=-vlim, vmax=vlim, shading="auto", alpha=0.88)
        levels = np.array([-16, -12, -8, -4, 4, 8, 12, 16])
        cs = ax.contour(lon_s, lat, d_msl, levels=levels, transform=ccrs.PlateCarree(), colors="#111111", linewidths=0.75, alpha=0.86)
        ax.clabel(cs, inline=True, fontsize=6.1, fmt="%+d")
        # Quiver every 6th point (~12 deg)
        qs = 6
        ax.quiver(
            lon_s[::qs], lat[::qs], d_ivu[::qs, ::qs], d_ivv[::qs, ::qs],
            transform=ccrs.PlateCarree(), color="#1a202c", scale=2600, width=0.0022, alpha=0.78,
        )
        ax.set_title(f"{title}  (n+={len(p_ts)}, n−={len(n_ts)})", pad=6)
        _inset_cbar(fig, im, ax, "Δ TCWV (kg m⁻²); MSL (hPa) & IVT vectors", pad=0.19)
        stats[col] = {
            "n_pos": len(p_ts),
            "n_neg": len(n_ts),
            "msl_min_hpa": round(float(np.nanmin(d_msl)), 1),
            "msl_max_hpa": round(float(np.nanmax(d_msl)), 1),
            "tcwv_min": round(float(np.nanmin(d_tcwv)), 1),
            "tcwv_max": round(float(np.nanmax(d_tcwv)), 1),
        }

    fig.suptitle("ERA5 Dynamical Mechanism Composites: ΔTCWV, ΔMSL & ΔIVT Vectors (1980–2025)", fontsize=12.4, fontweight="bold", y=0.96)
    out_fig = FIG_DIR / "fig9_era5_dynamical_mechanisms.png"
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)

    (DATA_DIR / "era5_mechanisms_summary.json").write_text(json.dumps(stats, indent=2))
    print(f"Saved {out_fig} in {time.time() - t0:.1f}s")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
