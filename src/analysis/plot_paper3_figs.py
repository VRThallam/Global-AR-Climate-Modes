"""Generate all 6 publication-grade 300 dpi figures for Paper 3 (Global-AR-Climate-Modes-JGR).

Enforces:
  - Full globe (90S-90N) with Cartopy coastlines & subtle country borders
  - Strictly body-matched inset colorbars (90% of parent panel height/width)
  - Zero overlaps, clean spines, consistent typography
  - Output exclusively to figures/
"""

from __future__ import annotations

import json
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
from scipy.stats import kendalltau, theilslopes

warnings.filterwarnings("ignore", category=RuntimeWarning)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.9,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.75,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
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
FIG_DIR.mkdir(parents=True, exist_ok=True)

REGIONS = ["WNA", "ENA", "EUR", "HMA", "EA", "SAM", "SAF", "ANZ"]
MODE_SPECS = [
    ("nino34", "ENSO", 0.5),
    ("dmi", "IOD", 0.2),
    ("nao", "NAO", 0.5),
    ("sam", "SAM", 0.5),
    ("pna", "PNA", 0.5),
    ("ao", "AO", 0.5),
]


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _setup_geo(ax) -> None:
    ax.set_global()
    ax.coastlines(linewidth=0.55, color="#222222")
    ax.add_feature(cfeature.BORDERS, linewidth=0.28, edgecolor="#555555", alpha=0.65)
    gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="#888888", alpha=0.45, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 6.8}
    gl.ylabel_style = {"size": 6.8}


def _inset_cbar(fig, im, ax, label: str, orientation: str = "horizontal", pad: float = 0.14) -> None:
    if orientation == "horizontal":
        cax = ax.inset_axes([0.05, -pad, 0.90, 0.055])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    else:
        cax = ax.inset_axes([1.03, 0.05, 0.032, 0.90])
        cb = fig.colorbar(im, cax=cax, orientation="vertical")
    cb.set_label(label, fontsize=7.6)
    cb.ax.tick_params(labelsize=7.0)


def fig1_climatology_trends(ds: xr.Dataset) -> None:
    freq = ds["ar_freq_pct"]
    lat = ds["lat"].values
    lon = ds["lon"].values
    clim = freq.mean("time").values

    # Annual means (86, 90, 180)
    ann = freq.groupby("time.year").mean("time")
    yrs = ann["year"].values.astype(float)
    arr = ann.values
    # Fast vectorized OLS slope per decade (exact for evenly spaced years)
    x = yrs - yrs.mean()
    denom = float(np.sum(x * x))
    slope_dec = 10.0 * np.tensordot(x, arr - arr.mean(axis=0, keepdims=True), axes=([0], [0])) / denom

    # Zonal mean early (1940-1982) vs late (1983-2025)
    zm_early = arr[:43].mean(axis=(0, 2))
    zm_late = arr[43:].mean(axis=(0, 2))

    fig = plt.figure(figsize=(13.6, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85], hspace=0.40, wspace=0.20, left=0.05, right=0.95, top=0.90, bottom=0.09)

    ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    _setup_geo(ax1)
    im1 = ax1.pcolormesh(lon, lat, clim, transform=ccrs.PlateCarree(), cmap="YlGnBu", vmin=0, vmax=np.nanpercentile(clim, 99), shading="auto")
    ax1.set_title("(a) Mean AR Frequency Climatology (1940–2025)", pad=6)
    _inset_cbar(fig, im1, ax1, "AR Occurrence Frequency (% of days)", pad=0.19)

    ax2 = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
    _setup_geo(ax2)
    vlim = max(0.5, float(np.nanpercentile(np.abs(slope_dec), 99)))
    im2 = ax2.pcolormesh(lon, lat, slope_dec, transform=ccrs.PlateCarree(), cmap="RdBu_r", vmin=-vlim, vmax=vlim, shading="auto")
    ax2.set_title("(b) 86-Year AR Frequency Trend (1940–2025)", pad=6)
    _inset_cbar(fig, im2, ax2, "Trend (% of days per decade)", pad=0.19)

    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(lat, zm_early, lw=2.0, color="#2b6cb0", label="1940–1982")
    ax3.plot(lat, zm_late, lw=2.0, color="#c53030", label="1983–2025")
    ax3.fill_between(lat, zm_early, zm_late, where=(zm_late >= zm_early), color="#fc8181", alpha=0.30, label="Increase")
    ax3.fill_between(lat, zm_early, zm_late, where=(zm_late < zm_early), color="#63b3ed", alpha=0.30, label="Decrease")
    ax3.set_xlim(-85, 85)
    ax3.set_xlabel("Latitude (°N)")
    ax3.set_ylabel("Zonal-Mean AR Freq (%)")
    ax3.set_title("(c) Zonal-Mean AR Frequency Shift: Early (1940–1982) vs. Late (1983–2025)", pad=6)
    ax3.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax3)
    ax3.legend(fontsize=8.2, ncol=4, loc="upper center")

    fig.suptitle("Global Atmospheric River Climatology & 86-Year Secular Trends (PanLu ERA5, 1940–2025)", fontsize=12.6, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig1_ar_86yr_climatology_trends.png", dpi=300)
    plt.close(fig)


def fig2_regional_trends(df_reg: pd.DataFrame) -> None:
    df_reg["season"] = df_reg["month"].map({12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"})
    seasons = ["DJF", "MAM", "JJA", "SON"]

    # Compute Region x Season Theil-Sen trends (1940-2025)
    t_mat = np.zeros((len(REGIONS), 4))
    p_mat = np.zeros((len(REGIONS), 4))
    rows = []
    for ri, reg in enumerate(REGIONS):
        for si, sea in enumerate(seasons):
            s = df_reg[df_reg["season"] == sea].groupby("year")[reg].mean().reset_index()
            res = theilslopes(s[reg].values, s["year"].values.astype(float))
            _, pv = kendalltau(s["year"].values.astype(float), s[reg].values)
            t_mat[ri, si] = res.slope * 10.0
            p_mat[ri, si] = pv
            rows.append({"region": reg, "season": sea, "slope_per_dec": round(float(res.slope * 10.0), 4), "p_value": float(f"{pv:.4g}"), "mean_pct": round(float(s[reg].mean()), 3)})
    pd.DataFrame(rows).to_csv(DATA_DIR / "table_86yr_region_season_trends.csv", index=False)

    # Annual regional time series summary
    ann_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.subplots_adjust(left=0.06, right=0.94, top=0.86, bottom=0.14, wspace=0.28)

    # (a) NH / SH / Global annual time series (5-yr running mean)
    ax = axes[0]
    ann = df_reg.groupby("year")[["Global", "NH", "SH"]].mean().reset_index()
    for col, color in [("Global", "#222222"), ("NH", "#c53030"), ("SH", "#2b6cb0")]:
        res = theilslopes(ann[col].values, ann["year"].values.astype(float))
        _, pv = kendalltau(ann["year"].values.astype(float), ann[col].values)
        roll = ann[col].rolling(5, center=True, min_periods=3).mean()
        ax.plot(ann["year"], ann[col], lw=0.7, alpha=0.35, color=color)
        ax.plot(ann["year"], roll, lw=2.2, color=color, label=f"{col}: {res.slope*10:+.3f}% dec⁻¹ (p={pv:.3g})")
        ann_rows.append({"series": col, "mean_pct": round(float(ann[col].mean()), 3), "slope_per_dec": round(float(res.slope * 10.0), 4), "p_value": float(f"{pv:.4g}")})
    pd.DataFrame(ann_rows).to_csv(DATA_DIR / "table_86yr_hemispheric_trends.csv", index=False)
    ax.set_xlabel("Year")
    ax.set_ylabel("Area-Weighted AR Coverage (%)")
    ax.set_title("(a) 86-Year Annual AR Area Coverage (5-yr Mean)", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax)
    ax.legend(fontsize=7.7, loc="upper left")

    # (b) Region x Season trend heatmap
    ax = axes[1]
    vl = max(0.15, float(np.nanmax(np.abs(t_mat))))
    im = ax.imshow(t_mat, origin="upper", aspect="auto", cmap="RdBu_r", vmin=-vl, vmax=vl)
    for ri in range(len(REGIONS)):
        for si in range(4):
            star = "*" if p_mat[ri, si] < 0.05 else ""
            val = t_mat[ri, si]
            color = "white" if abs(val) > 0.58 * vl else "#111111"
            ax.text(si, ri, f"{val:+.2f}{star}", ha="center", va="center", fontsize=7.6, color=color, fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(seasons, fontsize=8.5)
    ax.set_yticks(range(len(REGIONS))); ax.set_yticklabels(REGIONS, fontsize=8.5)
    ax.set_title("(b) Region × Season Theil–Sen Trend (*p < 0.05)", pad=6)
    _inset_cbar(fig, im, ax, "% AR area / decade", orientation="vertical")

    fig.suptitle("Hemispheric & Regional 86-Year AR Frequency Trends (1940–2025)", fontsize=12.6, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig2_regional_decadal_trends_86yr.png", dpi=300)
    plt.close(fig)


def fig3_mode_freq_maps(ds: xr.Dataset, mi: pd.DataFrame) -> None:
    freq = ds["ar_freq_pct"].values  # (1032, 90, 180)
    lat = ds["lat"].values
    lon = ds["lon"].values
    times = pd.to_datetime(ds["time"].values)
    idx_df = pd.DataFrame({"year": times.year, "month": times.month}).merge(mi, on=["year", "month"], how="left")

    panels = [
        ("nino34", 0.5, "(a) ENSO: El Niño − La Niña"),
        ("dmi", 0.2, "(b) IOD: IOD+ − IOD−"),
        ("nao", 0.5, "(c) NAO: NAO+ − NAO−"),
        ("sam", 0.5, "(d) SAM: SAM+ − SAM−"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), subplot_kw={"projection": ccrs.PlateCarree()})
    fig.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.09, hspace=0.50, wspace=0.18)

    for ax, (col, th, title) in zip(axes.flat, panels):
        _setup_geo(ax)
        v = idx_df[col].values
        m_pos = np.isfinite(v) & (v >= th)
        m_neg = np.isfinite(v) & (v <= -th)
        diff = freq[m_pos].mean(axis=0) - freq[m_neg].mean(axis=0)
        vlim = max(1.0, float(np.nanpercentile(np.abs(diff), 99)))
        im = ax.pcolormesh(lon, lat, diff, transform=ccrs.PlateCarree(), cmap="RdBu_r", vmin=-vlim, vmax=vlim, shading="auto")
        ax.set_title(f"{title}  (n+={m_pos.sum()}, n−={m_neg.sum()})", pad=6)
        _inset_cbar(fig, im, ax, "Δ AR Frequency (% of days)", pad=0.19)

    fig.suptitle("Global AR Frequency Anomalies Under Major Climate Modes (PanLu ERA5)", fontsize=12.6, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig3_enso_iod_ar_freq_maps.png", dpi=300)
    plt.close(fig)


def fig4_mjo_phases(df_reg: pd.DataFrame) -> None:
    mjo = pd.read_csv(IDX_DIR / "daily_mjo.csv")
    d = df_reg.merge(mjo[["year", "month", "day", "amp", "phase"]], on=["year", "month", "day"], how="inner")
    act = d[d["amp"] >= 1.0]
    clim_g, clim_nh, clim_sh = d["Global"].mean(), d["NH"].mean(), d["SH"].mean()
    tab_mjo = pd.read_csv(DATA_DIR / "table_mjo_phases_ar.csv")
    p_rows = tab_mjo[tab_mjo["phase"].str.startswith("P")].copy()
    x = np.arange(8)
    plabs = [f"P{i}" for i in range(1, 9)]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.3))
    fig.subplots_adjust(left=0.07, right=0.93, top=0.89, bottom=0.10, hspace=0.38, wspace=0.28)

    # (a) Daily AR area anomaly by MJO phase
    ax = axes[0, 0]
    g_an = [100.0 * (act.loc[act["phase"] == i, "Global"].mean() - clim_g) / clim_g for i in range(1, 9)]
    nh_an = [100.0 * (act.loc[act["phase"] == i, "NH"].mean() - clim_nh) / clim_nh for i in range(1, 9)]
    sh_an = [100.0 * (act.loc[act["phase"] == i, "SH"].mean() - clim_sh) / clim_sh for i in range(1, 9)]
    ax.axhline(0, color="#444444", lw=0.8)
    ax.plot(x, g_an, "o-", lw=2.2, color="#222222", label="Global")
    ax.plot(x, nh_an, "s--", lw=1.9, color="#c53030", label="NH")
    ax.plot(x, sh_an, "^--", lw=1.9, color="#2b6cb0", label="SH")
    ax.set_xticks(x); ax.set_xticklabels(plabs)
    ax.set_ylabel("AR Area Anomaly (%)")
    ax.set_title("(a) PanLu AR Area Anomaly by MJO Phase (1974–2025)", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--"); _clean_spines(ax); ax.legend(fontsize=7.8)

    # (b) UU Cat 4-5 share & mean IVT
    ax = axes[0, 1]
    ax.bar(x, p_rows["cat45_pct"], color="#c53030", alpha=0.85, edgecolor="#222222", lw=0.45, width=0.55, label="UU Cat 4–5 Share (%)")
    ax2 = ax.twinx()
    ax2.plot(x, p_rows["mean_ivt"], "o-", lw=2.1, color="#2b6cb0", label="Mean IVT")
    ax2.spines["top"].set_visible(False)
    ax.set_xticks(x); ax.set_xticklabels(plabs)
    ax.set_ylabel("UU Cat 4–5 Share (%)", color="#c53030")
    ax2.set_ylabel("Mean IVT (kg m⁻¹ s⁻¹)", color="#2b6cb0")
    ax.set_title("(b) UU AR Scale (NS) Cat 4–5 Share & Mean IVT", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--")

    # (c) f_conv & 0C freezing level
    ax = axes[1, 0]
    ax.plot(x, p_rows["mean_fconv_pct"], "o-", lw=2.2, color="#dd6b20", label="Mean f_conv (%)")
    ax3 = ax.twinx()
    ax3.plot(x, p_rows["mean_deg0_m"] / 1000.0, "s--", lw=2.1, color="#2b6cb0", label="0°C Level (km)")
    ax3.spines["top"].set_visible(False)
    ax.set_xticks(x); ax.set_xticklabels(plabs)
    ax.set_ylabel("Mean f_conv (%)", color="#dd6b20")
    ax3.set_ylabel("Mean 0°C Level (km)", color="#2b6cb0")
    ax.set_title("(c) Convective Fraction & 0°C Level by MJO Phase", pad=6)
    ax.grid(True, alpha=0.28, linestyle="--")

    # (d) Compound extreme rain+wind
    ax = axes[1, 1]
    ax.bar(x, p_rows["compound_pct"], color="#805ad5", alpha=0.88, edgecolor="#222222", lw=0.45, width=0.55)
    ax.axhline(float(tab_mjo.loc[tab_mjo["phase"] == "Inactive", "compound_pct"].iloc[0]), color="#333333", ls="--", lw=1.2, label="MJO Inactive")
    ax.set_xticks(x); ax.set_xticklabels(plabs)
    ax.set_ylabel("Compound Rain+Wind (%)")
    ax.set_title("(d) Compound Extreme Hazard by MJO Phase", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax); ax.legend(fontsize=7.8)

    fig.suptitle("Intraseasonal MJO Modulation of Global ARs, UU AR Scale (NS) & Hazards", fontsize=12.6, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig4_mjo_phases_ar_modulation.png", dpi=300)
    plt.close(fig)


def fig5_modes_precip_effects() -> None:
    tab = pd.read_csv(DATA_DIR / "table_mode_precip_effects.csv")
    labels = ["ENSO", "IOD", "NAO", "SAM", "PNA", "AO"]
    x = np.arange(len(tab))
    w = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    fig.subplots_adjust(left=0.07, right=0.93, top=0.89, bottom=0.10, hspace=0.38, wspace=0.30)

    ax = axes[0, 0]
    ax.axhline(0, color="#333333", lw=0.8)
    ax.bar(x, tab["d_deg0_m"], width=0.52, color=["#c53030" if v > 0 else "#2b6cb0" for v in tab["d_deg0_m"]], edgecolor="#222222", lw=0.45)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Δ 0°C Freezing Level (m)")
    ax.set_title("(a) AR 0°C Freezing-Level Shift (Pos − Neg)", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax)

    ax = axes[0, 1]
    ax.axhline(0, color="#333333", lw=0.8)
    ax.bar(x - w / 2, tab["d_fconv_pct"], width=w, color="#dd6b20", edgecolor="#222222", lw=0.45, label="Δ f_conv (% pts)")
    ax.bar(x + w / 2, tab["d_ivt"] / 10.0, width=w, color="#2b6cb0", edgecolor="#222222", lw=0.45, label="Δ IVT (÷10 kg m⁻¹ s⁻¹)")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Difference (Pos − Neg)")
    ax.set_title("(b) Convective Mode & Moisture Transport Shift", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax); ax.legend(fontsize=7.6)

    ax = axes[1, 0]
    ax.bar(x - w / 2, tab["cat45_pos_pct"], width=w, color="#c53030", edgecolor="#222222", lw=0.45, label="Positive Phase")
    ax.bar(x + w / 2, tab["cat45_neg_pct"], width=w, color="#2b6cb0", edgecolor="#222222", lw=0.45, label="Negative Phase")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 12.2)
    ax.set_ylabel("UU Cat 4–5 Share (%)")
    ax.set_title("(c) Uppsala University AR Scale (NS) Cat 4–5 Share", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax); ax.legend(fontsize=7.6, loc="upper left", ncol=2)

    ax = axes[1, 1]
    ax.bar(x - w / 2, tab["comp_pos_pct"], width=w, color="#805ad5", edgecolor="#222222", lw=0.45, label="Positive Phase")
    ax.bar(x + w / 2, tab["comp_neg_pct"], width=w, color="#319795", edgecolor="#222222", lw=0.45, label="Negative Phase")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Compound Rain+Wind (%)")
    ax.set_title("(d) Compound Extreme Rain+Wind Hazard", pad=6)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--"); _clean_spines(ax); ax.legend(fontsize=7.6)

    fig.suptitle("Climate-Mode Modulation of Global AR Precipitation, UU Scale & Compound Hazards (1980–2025)", fontsize=12.4, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig5_modes_precip_types_uu_scale.png", dpi=300)
    plt.close(fig)


def fig6_joint_and_mode_region(df_reg: pd.DataFrame, mi: pd.DataFrame) -> None:
    tab_ei = pd.read_csv(DATA_DIR / "table_enso_iod_joint.csv")
    e_ord = ["El Nino", "Neutral", "La Nina"]
    i_ord = ["IOD+", "Neutral", "IOD-"]
    mat_c = np.full((3, 3), np.nan)
    mat_n = np.zeros((3, 3), dtype=int)
    for ei_i, e in enumerate(e_ord):
        for ii, io in enumerate(i_ord):
            row = tab_ei[(tab_ei["enso"] == e) & (tab_ei["iod"] == io)]
            if len(row):
                mat_c[ei_i, ii] = float(row["compound_pct"].iloc[0])
                mat_n[ei_i, ii] = int(row["n"].iloc[0])

    # Mode x Region AR frequency difference (Pos - Neg, relative %)
    m_df = df_reg.groupby(["year", "month"])[REGIONS].mean().reset_index().merge(mi, on=["year", "month"], how="left")
    mr_mat = np.zeros((len(REGIONS), len(MODE_SPECS)))
    rows = []
    for mi_i, (col, lbl, th) in enumerate(MODE_SPECS):
        pos = m_df[m_df[col] >= th]
        neg = m_df[m_df[col] <= -th]
        for ri, reg in enumerate(REGIONS):
            rel = 100.0 * (pos[reg].mean() - neg[reg].mean()) / max(1e-6, m_df[reg].mean())
            mr_mat[ri, mi_i] = rel
            rows.append({"region": reg, "mode": lbl, "rel_diff_pct": round(float(rel), 1)})
    pd.DataFrame(rows).to_csv(DATA_DIR / "table_mode_region_freq.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.subplots_adjust(left=0.07, right=0.92, top=0.86, bottom=0.14, wspace=0.35)

    ax = axes[0]
    im1 = ax.imshow(mat_c, origin="upper", aspect="auto", cmap="YlOrRd")
    for ei_i in range(3):
        for ii in range(3):
            v = mat_c[ei_i, ii]
            col_t = "white" if (np.isfinite(v) and v > 0.45) else "#111111"
            ax.text(ii, ei_i, f"{v:.3f}%\n(n={mat_n[ei_i, ii]:,})", ha="center", va="center", fontsize=8.0, color=col_t, fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels(i_ord, fontsize=8.6)
    ax.set_yticks(range(3)); ax.set_yticklabels(["El Niño", "Neutral", "La Niña"], fontsize=8.6)
    ax.set_title("(a) ENSO × IOD: Compound Rain+Wind (%)", pad=6)
    _inset_cbar(fig, im1, ax, "Compound Rate (%)", orientation="vertical")

    ax = axes[1]
    vl = max(10.0, float(np.nanmax(np.abs(mr_mat))))
    im2 = ax.imshow(mr_mat, origin="upper", aspect="auto", cmap="RdBu_r", vmin=-vl, vmax=vl)
    for ri in range(len(REGIONS)):
        for mi_i in range(len(MODE_SPECS)):
            v = mr_mat[ri, mi_i]
            col_t = "white" if abs(v) > 0.56 * vl else "#111111"
            ax.text(mi_i, ri, f"{v:+.0f}%", ha="center", va="center", fontsize=7.4, color=col_t, fontweight="bold")
    ax.set_xticks(range(len(MODE_SPECS))); ax.set_xticklabels([m[1] for m in MODE_SPECS], fontsize=8.3)
    ax.set_yticks(range(len(REGIONS))); ax.set_yticklabels(REGIONS, fontsize=8.5)
    ax.set_title("(b) Mode × Region: AR Area Change (Pos − Neg, %)", pad=6)
    _inset_cbar(fig, im2, ax, "Relative Change (%)", orientation="vertical")

    fig.suptitle("Joint ENSO × IOD Hazards & Regional Climate-Mode AR Sensitivity", fontsize=12.6, fontweight="bold", y=0.96)
    fig.savefig(FIG_DIR / "fig6_enso_iod_and_mode_region_heatmap.png", dpi=300)
    plt.close(fig)


def main() -> None:
    ds = xr.open_dataset(DATA_DIR / "panlu_monthly_2deg_1940_2025.nc")
    df_reg = pd.read_csv(DATA_DIR / "panlu_daily_regions_1940_2025.csv")
    mi = pd.read_csv(IDX_DIR / "monthly_climate_indices.csv")

    fig1_climatology_trends(ds)
    print("Saved fig1")
    fig2_regional_trends(df_reg)
    print("Saved fig2")
    fig3_mode_freq_maps(ds, mi)
    print("Saved fig3")
    fig4_mjo_phases(df_reg)
    print("Saved fig4")
    fig5_modes_precip_effects()
    print("Saved fig5")
    fig6_joint_and_mode_region(df_reg, mi)
    print("Saved fig6")
    ds.close()


if __name__ == "__main__":
    main()
