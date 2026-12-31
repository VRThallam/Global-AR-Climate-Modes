"""Climate-mode modulation of global AR precipitation types, UU AR scale (NS) & compound hazards (1980-2025).

Joins NOAA/PSL/CPC monthly indices (Niño 3.4/ENSO, DMI/IOD, NAO, SAM, PNA, AO) and
BoM daily MJO RMM1/RMM2 directly onto the verified 165,600 precipitating PanLu AR cells
with Uppsala University AR scale (NS) categories from Paper 2.

Outputs in data/processed/:
  - table_mode_precip_effects.csv   (Pos vs Neg phase differences across all 6 modes)
  - table_mjo_phases_ar.csv         (MJO Phases 1-8 modulation of f_conv, Cat 4-5, compound)
  - table_enso_iod_joint.csv        (ENSO x IOD joint phase summary)
  - modes_precip_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
IDX_DIR = ROOT / "data/raw/indices"
OUT_DIR = ROOT / "data/processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

P2_PARQUET = Path(
    "/Users/venu/Library/CloudStorage/GoogleDrive-venux4@gmail.com/My Drive/"
    "Publishing/Working/Global-AR-Precip-Types-JGR/data/processed/"
    "ar_precip_types_uu_ns.parquet"
)

MODE_THRESH = {
    "nino34": 0.5,   # >= +0.5 El Nino, <= -0.5 La Nina
    "dmi": 0.2,      # >= +0.2 IOD+, <= -0.2 IOD-
    "nao": 0.5,      # >= +0.5 NAO+, <= -0.5 NAO-
    "sam": 0.5,      # >= +0.5 SAM+, <= -0.5 SAM-
    "pna": 0.5,      # >= +0.5 PNA+, <= -0.5 PNA-
    "ao": 0.5,       # >= +0.5 AO+, <= -0.5 AO-
}
MODE_NAMES = {
    "nino34": "ENSO (Niño 3.4)",
    "dmi": "IOD (DMI)",
    "nao": "NAO",
    "sam": "SAM (AAO)",
    "pna": "PNA",
    "ao": "AO",
}


def _phase_label(v: float, th: float) -> str:
    if not np.isfinite(v):
        return "Missing"
    if v >= th:
        return "Pos"
    if v <= -th:
        return "Neg"
    return "Neutral"


def main() -> None:
    ar = pd.read_parquet(P2_PARQUET)
    ar["time"] = pd.to_datetime(ar["time"])
    ar["day"] = ar["time"].dt.day
    ar["non_rain"] = ar["ptype"].isin([3, 5, 6, 7, 8]).astype(int)
    ar["frz_pell"] = ar["ptype"].isin([3, 8]).astype(int)
    ar["uu_cat45"] = (ar["uu_cat"] >= 4).astype(int)

    mi = pd.read_csv(IDX_DIR / "monthly_climate_indices.csv")
    ar = ar.merge(mi, on=["year", "month"], how="left")

    # Join daily MJO (BoM RMM)
    mjo = pd.read_csv(IDX_DIR / "daily_mjo.csv")
    ar = ar.merge(mjo[["year", "month", "day", "amp", "phase"]], on=["year", "month", "day"], how="left")

    # 1. Pos vs Neg effects for each climate mode (global AR cells)
    rows = []
    for col, th in MODE_THRESH.items():
        pos = ar[ar[col] >= th]
        neg = ar[ar[col] <= -th]
        if len(pos) < 100 or len(neg) < 100:
            continue
        _, p_z0 = mannwhitneyu(pos["deg0l"].dropna(), neg["deg0l"].dropna(), alternative="two-sided")
        _, p_fc = mannwhitneyu(pos["f_conv"].dropna(), neg["f_conv"].dropna(), alternative="two-sided")
        _, p_ivt = mannwhitneyu(pos["ivt"].dropna(), neg["ivt"].dropna(), alternative="two-sided")
        rows.append(
            {
                "mode": MODE_NAMES[col],
                "code": col,
                "thresh": th,
                "n_pos": int(len(pos)),
                "n_neg": int(len(neg)),
                "d_deg0_m": round(float(pos["deg0l"].mean() - neg["deg0l"].mean()), 1),
                "p_deg0": float(f"{p_z0:.3g}"),
                "d_fconv_pct": round(100.0 * float(pos["f_conv"].mean() - neg["f_conv"].mean()), 2),
                "p_fconv": float(f"{p_fc:.3g}"),
                "d_ivt": round(float(pos["ivt"].mean() - neg["ivt"].mean()), 1),
                "p_ivt": float(f"{p_ivt:.3g}"),
                "d_nonrain_pct": round(100.0 * float(pos["non_rain"].mean() - neg["non_rain"].mean()), 2),
                "d_frz_pell_pct": round(100.0 * float(pos["frz_pell"].mean() - neg["frz_pell"].mean()), 3),
                "cat45_pos_pct": round(100.0 * float(pos["uu_cat45"].mean()), 2),
                "cat45_neg_pct": round(100.0 * float(neg["uu_cat45"].mean()), 2),
                "comp_pos_pct": round(100.0 * float(pos["compound"].mean()), 3),
                "comp_neg_pct": round(100.0 * float(neg["compound"].mean()), 3),
                "ext_tp_pos_pct": round(100.0 * float(pos["ext_tp"].mean()), 2),
                "ext_tp_neg_pct": round(100.0 * float(neg["ext_tp"].mean()), 2),
                "ext_w_pos_pct": round(100.0 * float(pos["ext_wind"].mean()), 2),
                "ext_w_neg_pct": round(100.0 * float(neg["ext_wind"].mean()), 2),
            }
        )
    tab_modes = pd.DataFrame(rows)
    tab_modes.to_csv(OUT_DIR / "table_mode_precip_effects.csv", index=False)

    # 2. MJO Phases 1-8 (active amp >= 1.0 vs inactive amp < 1.0)
    mjo_rows = []
    act = ar[ar["amp"] >= 1.0]
    inact = ar[ar["amp"] < 1.0]
    for ph in range(1, 9):
        sub = act[act["phase"] == ph]
        if len(sub) == 0:
            continue
        mjo_rows.append(
            {
                "phase": f"P{ph}",
                "n": int(len(sub)),
                "mean_ivt": round(float(sub["ivt"].mean()), 1),
                "mean_deg0_m": round(float(sub["deg0l"].mean()), 1),
                "mean_fconv_pct": round(100.0 * float(sub["f_conv"].mean()), 2),
                "nonrain_pct": round(100.0 * float(sub["non_rain"].mean()), 2),
                "cat45_pct": round(100.0 * float(sub["uu_cat45"].mean()), 2),
                "ext_tp_pct": round(100.0 * float(sub["ext_tp"].mean()), 2),
                "ext_wind_pct": round(100.0 * float(sub["ext_wind"].mean()), 2),
                "compound_pct": round(100.0 * float(sub["compound"].mean()), 3),
            }
        )
    mjo_rows.append(
        {
            "phase": "Inactive",
            "n": int(len(inact)),
            "mean_ivt": round(float(inact["ivt"].mean()), 1),
            "mean_deg0_m": round(float(inact["deg0l"].mean()), 1),
            "mean_fconv_pct": round(100.0 * float(inact["f_conv"].mean()), 2),
            "nonrain_pct": round(100.0 * float(inact["non_rain"].mean()), 2),
            "cat45_pct": round(100.0 * float(inact["uu_cat45"].mean()), 2),
            "ext_tp_pct": round(100.0 * float(inact["ext_tp"].mean()), 2),
            "ext_wind_pct": round(100.0 * float(inact["ext_wind"].mean()), 2),
            "compound_pct": round(100.0 * float(inact["compound"].mean()), 3),
        }
    )
    tab_mjo = pd.DataFrame(mjo_rows)
    tab_mjo.to_csv(OUT_DIR / "table_mjo_phases_ar.csv", index=False)

    # 3. ENSO x IOD joint modulation (global + key Indo-Pacific regions later)
    ar["enso_p"] = ar["nino34"].apply(lambda v: _phase_label(v, 0.5))
    ar["iod_p"] = ar["dmi"].apply(lambda v: _phase_label(v, 0.2))
    ei_rows = []
    for ep in ["Pos", "Neutral", "Neg"]:
        for ip in ["Pos", "Neutral", "Neg"]:
            sub = ar[(ar["enso_p"] == ep) & (ar["iod_p"] == ip)]
            if len(sub) < 100:
                continue
            ei_rows.append(
                {
                    "enso": {"Pos": "El Nino", "Neutral": "Neutral", "Neg": "La Nina"}[ep],
                    "iod": {"Pos": "IOD+", "Neutral": "Neutral", "Neg": "IOD-"}[ip],
                    "n": int(len(sub)),
                    "mean_ivt": round(float(sub["ivt"].mean()), 1),
                    "mean_deg0_m": round(float(sub["deg0l"].mean()), 1),
                    "mean_fconv_pct": round(100.0 * float(sub["f_conv"].mean()), 2),
                    "cat45_pct": round(100.0 * float(sub["uu_cat45"].mean()), 2),
                    "compound_pct": round(100.0 * float(sub["compound"].mean()), 3),
                    "ext_tp_pct": round(100.0 * float(sub["ext_tp"].mean()), 2),
                }
            )
    tab_ei = pd.DataFrame(ei_rows)
    tab_ei.to_csv(OUT_DIR / "table_enso_iod_joint.csv", index=False)

    summary = {
        "n_ar_cells": int(len(ar)),
        "mjo_active_cells": int(len(act)),
        "mjo_inactive_cells": int(len(inact)),
        "modes_analyzed": list(MODE_NAMES.values()),
    }
    (OUT_DIR / "modes_precip_summary.json").write_text(json.dumps(summary, indent=2))

    print("=== Mode Pos - Neg Effects (Global AR Cells, 1980-2025) ===")
    print(tab_modes[["mode", "n_pos", "n_neg", "d_deg0_m", "d_fconv_pct", "d_ivt", "cat45_pos_pct", "cat45_neg_pct", "comp_pos_pct", "comp_neg_pct"]].to_string(index=False))
    print("\n=== MJO Phases 1-8 (Active amp >= 1.0) ===")
    print(tab_mjo.to_string(index=False))
    print("\n=== ENSO x IOD Joint ===")
    print(tab_ei.to_string(index=False))


if __name__ == "__main__":
    main()
