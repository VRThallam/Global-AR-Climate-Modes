"""Spatio-temporal Mode x Season maps, decadal shifts & variance-explained attribution for Paper 3.

Produces:
  - figures/fig7_mode_season_maps.png (300 dpi, Cartopy coastlines/borders, full globe, body-matched cbars)
  - figures/fig8_decadal_and_attribution.png (300 dpi, decadal regional shifts + partial R2 modes vs trend)
  - data/processed/table_decadal_regions_86yr.csv
  - data/processed/table_variance_attribution_1979_2025.csv
"""

from __future__ import annotations

import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.9,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.75,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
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

REGIONS = ["WNA", "ENA", "EUR", "HMA", "EA", "SAM", "SAF", "ANZ"]
MODE_COLS = ["nino34", "dmi", "nao", "sam", "pna", "ao"]


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _setup_geo(ax) -> None:
    ax.set_global()
    ax.coastlines(linewidth=0.52, color="#222222")
    ax.add_feature(cfeature.BORDERS, linewidth=0.25, edgecolor="#555555", alpha=0.65)
    gl = ax.gridlines(draw_labels=True, linewidth=0.32, color="#888888", alpha=0.42, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 6.5}
    gl.ylabel_style = {"size": 6.5}


def _inset_cbar(fig, im, ax, label: str, orientation: str = "horizontal", pad: float = 0.19) -> None:
    if orientation == "horizontal":
        cax = ax.inset_axes([0.05, -pad, 0.90, 0.055])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    else:
        cax = ax.inset_axes([1.03, 0.05, 0.032, 0.90])
        cb = fig.colorbar(im, cax=cax, orientation="vertical")
    cb.set_label(label, fontsize=7.4)
    cb.ax.tick_params(labelsize=6.8)


def _ols_r2(X: np.ndarray, y: np.ndarray) -> float:
    """Return coefficient of determination R2 with intercept."""
    Xc = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    yhat = Xc @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 0.0 if ss_tot <= 1e-12 else max(0.0, 1.0 - ss_res / ss_tot)


def main() -> None:
    ds = xr.open_dataset(DATA_DIR / "panlu_monthly_2deg_1940_2025.nc")
    freq = ds["ar_freq_pct"].values  # (1032, 90, 180)
    lat = ds["lat"].values
    lon = ds["lon"].values
    times = pd.to_datetime(ds["time"].values)
    mi = pd.read_csv(IDX_DIR / "monthly_climate_indices.csv")
    idx_df = pd.DataFrame({"year": times.year, "month": times.month}).merge(mi, on=["year", "month"], how="left")
    ds.close()

    # --- Fig. 7: Mode x Season (peak season vs opposite season) ---
    # 2x2: (a) ENSO DJF, (b) NAO DJF, (c) IOD SON, (d) SAM JJA
    panels = [
        ("nino34", 0.5, [12, 1, 2], "(a) ENSO in DJF (El Niño − La Niña)"),
        ("nao", 0.5, [12, 1, 2], "(b) NAO in DJF (NAO+ − NAO−)"),
        ("dmi", 0.2, [9, 10, 11], "(c) IOD in SON (IOD+ − IOD−)"),
        ("sam", 0.5, [6, 7, 8], "(d) SAM in JJA (SAM+ − SAM−)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.09, hspace=0.50, wspace=0.18)

    for ax, (col, th, months, title) in zip(axes.flat, panels):
        _setup_geo(ax)
        ms = idx_df["month"].isin(months).values
        v = idx_df[col].values
        mp = ms & np.isfinite(v) & (v >= th)
        mn = ms & np.isfinite(v) & (v <= -th)
        diff = freq[mp].mean(axis=0) - freq[mn].mean(axis=0)
        vlim = max(1.5, float(np.nanpercentile(np.abs(diff), 99)))
        im = ax.pcolormesh(lon, lat, diff, transform=ccrs.PlateCarree(), cmap="RdBu_r", vmin=-vlim, vmax=vlim, shading="auto")
        ax.set_title(f"{title}  (n+={mp.sum()}, n−={mn.sum()})", pad=6)
        _inset_cbar(fig, im, ax, "Δ AR Frequency (% of days)", pad=0.19)

    fig.suptitle("Peak-Season Climate-Mode AR Frequency Dipoles (PanLu ERA5)", fontsize=12.6, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig7_mode_season_maps.png", dpi=300)
    plt.close(fig)

    # --- Fig. 8: Decadal progression + Variance-explained attribution (1979-2025) ---
    df_reg = pd.read_csv(DATA_DIR / "panlu_daily_regions_1940_2025.csv")
    df_reg["decade"] = pd.cut(
        df_reg["year"],
        bins=[1939, 1949, 1959, 1969, 1979, 1989, 1999, 2009, 2019, 2025],
        labels=["1940s", "1950s", "1960s", "1970s", "1980s", "1990s", "2000s", "2010s", "2020-25"],
    )
    dec_tab = df_reg.groupby("decade", observed=True)[["Global", "NH", "SH"] + REGIONS].mean().round(3)
    dec_tab.to_csv(DATA_DIR / "table_decadal_regions_86yr.csv")

    # Monthly deseasonalized anomaly variance attribution (1979-2025)
    m_reg = df_reg[df_reg["year"] >= 1979].groupby(["year", "month"])[["Global", "NH", "SH"] + REGIONS].mean().reset_index()
    m_reg = m_reg.merge(mi, on=["year", "month"], how="left").dropna(subset=MODE_COLS)
    t_yr = (m_reg["year"].values + (m_reg["month"].values - 0.5) / 12.0) - 2002.0
    X_modes = m_reg[MODE_COLS].values
    X_all = np.column_stack([t_yr, X_modes])

    attr_rows = []
    for col in ["Global", "NH", "SH"] + REGIONS:
        # Remove monthly climatology (seasonal cycle)
        anom = m_reg[col] - m_reg.groupby("month")[col].transform("mean")
        y = anom.values
        r2_all = _ols_r2(X_all, y)
        r2_trend = _ols_r2(t_yr[:, None], y)
        r2_modes = _ols_r2(X_modes, y)
        # Unique (semi-partial) R2 contributions
        uniq_trend = max(0.0, r2_all - r2_modes)
        uniq_modes = max(0.0, r2_all - r2_trend)
        shared = max(0.0, r2_all - uniq_trend - uniq_modes)
        attr_rows.append(
            {
                "domain": col,
                "r2_total_pct": round(100.0 * r2_all, 2),
                "unique_modes_pct": round(100.0 * uniq_modes, 2),
                "unique_trend_pct": round(100.0 * uniq_trend, 2),
                "shared_pct": round(100.0 * shared, 2),
                "r2_modes_only_pct": round(100.0 * r2_modes, 2),
                "r2_trend_only_pct": round(100.0 * r2_trend, 2),
            }
        )
    attr_df = pd.DataFrame(attr_rows)
    attr_df.to_csv(DATA_DIR / "table_variance_attribution_1979_2025.csv", index=False)

    # Also compute seasonal cycle comparison (1979-2002 vs 2003-2025) for Global/NH/SH
    sc_e = df_reg[(df_reg["year"] >= 1979) & (df_reg["year"] <= 2002)].groupby("month")[["NH", "SH"]].mean()
    sc_l = df_reg[df_reg["year"] >= 2003].groupby("month")[["NH", "SH"]].mean()

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    fig.subplots_adjust(left=0.05, right=0.96, top=0.84, bottom=0.16, wspace=0.28)

    # (a) Decadal AR coverage progression (key regions + Global)
    ax = axes[0]
    xd = np.arange(len(dec_tab))
    for col, color, lw in [("Global", "#222222", 2.4), ("EUR", "#1f78b4", 2.0), ("ENA", "#ff7f00", 2.0), ("SAM", "#b15928", 1.8), ("WNA", "#e31a1c", 1.8)]:
        ax.plot(xd, dec_tab[col].values, "o-", lw=lw, ms=4.2, color=color, label=col)
    ax.axvline(3.5, color="#666666", ls="--", lw=1.0, label="Satellite Era (1979)")
    ax.set_xticks(xd); ax.set_xticklabels(list(dec_tab.index), rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("Mean AR Coverage (%)")
    ax.set_title("(a) Decadal AR Area Coverage (1940–2025)", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax)
    ax.legend(fontsize=7.0, loc="upper left", ncol=2)

    # (b) Seasonal cycle shift (1979-2002 vs 2003-2025)
    ax = axes[1]
    xm = np.arange(1, 13)
    ax.plot(xm, sc_e["NH"], "o--", color="#c53030", alpha=0.7, lw=1.7, label="NH 1979–2002")
    ax.plot(xm, sc_l["NH"], "o-", color="#c53030", lw=2.2, label="NH 2003–2025")
    ax.plot(xm, sc_e["SH"], "s--", color="#2b6cb0", alpha=0.7, lw=1.7, label="SH 1979–2002")
    ax.plot(xm, sc_l["SH"], "s-", color="#2b6cb0", lw=2.2, label="SH 2003–2025")
    ax.set_xticks(xm); ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean AR Coverage (%)")
    ax.set_title("(b) Seasonal Cycle Shift (Satellite Era)", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax)
    ax.legend(fontsize=7.0, loc="center right")

    # (c) Variance explained: Unique Climate Modes vs Unique Linear Trend vs Shared
    ax = axes[2]
    xa = np.arange(len(attr_df))
    um = attr_df["unique_modes_pct"].values
    ut = attr_df["unique_trend_pct"].values
    sh = attr_df["shared_pct"].values
    ax.bar(xa, um, color="#2b6cb0", edgecolor="#222222", lw=0.4, label="Unique Climate Modes")
    ax.bar(xa, ut, bottom=um, color="#c53030", edgecolor="#222222", lw=0.4, label="Unique Linear Trend")
    ax.bar(xa, sh, bottom=um + ut, color="#a0aec0", edgecolor="#222222", lw=0.4, label="Shared")
    ax.set_xticks(xa); ax.set_xticklabels(list(attr_df["domain"]), rotation=35, ha="right", fontsize=7.6)
    ax.set_ylabel("Explained Monthly Anomaly Variance (%)")
    ax.set_title("(c) Attribution: Modes vs. Trend (1979–2025)", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax)
    ax.legend(fontsize=7.2, loc="upper right")

    fig.suptitle("Decadal Progression, Seasonal-Cycle Shifts & Variance Attribution of Global ARs", fontsize=12.4, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig8_decadal_and_attribution.png", dpi=300)
    plt.close(fig)

    print("=== Variance Attribution (1979-2025 deseasonalized monthly anomalies, %) ===")
    print(attr_df.to_string(index=False))
    print("\nSaved fig7 & fig8")


if __name__ == "__main__":
    main()
