"""Download and parse public monthly/daily climate mode indices for Paper 3.

Sources (all public, < 1 MB total, no API keys required):
  - ENSO (Nino 3.4 anomaly, NOAA PSL)
  - IOD (DMI HadISST, NOAA PSL)
  - NAO (NOAA PSL)
  - SAM / AAO (NOAA CPC)
  - PNA (NOAA PSL)
  - AO (NOAA PSL)
  - MJO RMM1/RMM2 (BoM; fallback NOAA PSL OMI)

Outputs clean CSV files in data/raw/indices/:
  - monthly_climate_indices.csv (year, month, nino34, dmi, nao, sam, pna, ao)
  - daily_mjo.csv (if fetched cleanly)
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data/raw/indices"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; GlobalARClimateModesResearch/1.0)"}

URLS = {
    "nina34": "https://psl.noaa.gov/data/correlation/nina34.anom.data",
    "dmi": "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data",
    "nao": "https://psl.noaa.gov/data/correlation/nao.data",
    "pna": "https://psl.noaa.gov/data/correlation/pna.data",
    "ao": "https://psl.noaa.gov/data/correlation/ao.data",
    "sam_cpc": "https://www.cpc.ncep.noaa.gov/products/precip/CWlink/daily_ao_index/aao/monthly.aao.index.b79.current.ascii",
    "mjo_bom": "https://www.bom.gov.au/climate/mjo/graphics/rmm.74toRealtime.txt",
    "mjo_omi": "https://psl.noaa.gov/mjo/mjoindex/omi.1x.txt",
}


def _fetch(name: str, url: str) -> Path | None:
    dest = OUT_DIR / f"{name}.txt"
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read()
        if len(data) < 200:
            print(f"  WARN {name}: response too short ({len(data)} B)")
            return None
        dest.write_bytes(data)
        print(f"  OK   {name}: {len(data)/1024:.1f} KB")
        return dest
    except Exception as exc:
        print(f"  FAIL {name}: {exc}")
        return None


def _parse_psl_table(path: Path, col: str, missing_vals=(-99.99, -99.9, -999.0, -9999.0)) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 13:
            continue
        try:
            y = int(parts[0])
        except ValueError:
            continue
        if not (1850 <= y <= 2030):
            continue
        for m in range(1, 13):
            try:
                v = float(parts[m])
            except ValueError:
                v = np.nan
            if any(abs(v - mv) < 1e-3 for mv in missing_vals) or v < -50 or v > 50:
                v = np.nan
            rows.append((y, m, v))
    return pd.DataFrame(rows, columns=["year", "month", col])


def _parse_cpc_ascii(path: Path, col: str) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            y, m, v = int(parts[0]), int(parts[1]), float(parts[2])
        except ValueError:
            continue
        if 1950 <= y <= 2030 and 1 <= m <= 12:
            rows.append((y, m, v))
    return pd.DataFrame(rows, columns=["year", "month", col])


def _parse_mjo_omi(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
            pc1, pc2, amp = float(parts[4]), float(parts[5]), float(parts[6])
        except ValueError:
            continue
        if 1970 <= y <= 2030:
            # OMI phase from (pc1, pc2) standard angle
            ang = (np.degrees(np.arctan2(-pc1, pc2)) + 360.0) % 360.0
            phase = int(ang // 45.0) + 1
            rows.append((y, m, d, pc1, pc2, amp, phase))
    return pd.DataFrame(rows, columns=["year", "month", "day", "rmm1", "rmm2", "amp", "phase"])


def _parse_mjo_bom(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
            rmm1, rmm2 = float(parts[3]), float(parts[4])
            phase, amp = int(parts[5]), float(parts[6])
        except ValueError:
            continue
        if 1970 <= y <= 2030 and abs(rmm1) < 100 and abs(rmm2) < 100:
            rows.append((y, m, d, rmm1, rmm2, amp, phase))
    return pd.DataFrame(rows, columns=["year", "month", "day", "rmm1", "rmm2", "amp", "phase"])


def main() -> None:
    print("Downloading public climate indices...")
    fetched = {}
    for k, u in URLS.items():
        p = _fetch(k, u)
        if p is not None:
            fetched[k] = p

    dfs = []
    for key, col in [("nina34", "nino34"), ("dmi", "dmi"), ("nao", "nao"), ("pna", "pna"), ("ao", "ao")]:
        if key in fetched:
            dfs.append(_parse_psl_table(fetched[key], col))
    if "sam_cpc" in fetched:
        dfs.append(_parse_cpc_ascii(fetched["sam_cpc"], "sam"))

    merged = dfs[0]
    for d in dfs[1:]:
        merged = merged.merge(d, on=["year", "month"], how="outer")
    merged = merged.sort_values(["year", "month"]).reset_index(drop=True)
    merged = merged[(merged["year"] >= 1940) & (merged["year"] <= 2025)].reset_index(drop=True)
    out_m = OUT_DIR / "monthly_climate_indices.csv"
    merged.to_csv(out_m, index=False)

    mjo_source = None
    if "mjo_bom" in fetched:
        mjo = _parse_mjo_bom(fetched["mjo_bom"])
        if len(mjo) > 1000:
            mjo.to_csv(OUT_DIR / "daily_mjo.csv", index=False)
            mjo_source = "BoM RMM"
    if mjo_source is None and "mjo_omi" in fetched:
        mjo = _parse_mjo_omi(fetched["mjo_omi"])
        if len(mjo) > 1000:
            mjo.to_csv(OUT_DIR / "daily_mjo.csv", index=False)
            mjo_source = "NOAA PSL OMI"

    status = {
        "monthly_rows": int(len(merged)),
        "columns": list(merged.columns),
        "coverage": {
            c: [
                int(merged.loc[merged[c].notna(), "year"].min()),
                int(merged.loc[merged[c].notna(), "year"].max()),
                int(merged[c].notna().sum()),
            ]
            for c in merged.columns
            if c not in ("year", "month")
        },
        "mjo_source": mjo_source,
        "mjo_rows": int(len(mjo)) if mjo_source else 0,
    }
    (OUT_DIR / "indices_summary.json").write_text(json.dumps(status, indent=2))
    print("\n=== Indices Summary ===")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
