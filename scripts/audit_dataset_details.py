from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(r"C:\Users\destin-mini\.t3\projects\niw")
df = pd.read_csv(ROOT / "data" / "aneurysm_cfd_2015" / "aneurysm_2015_tidy.csv")

print("=== Missingness per team_id ===")
for tid, g in df.groupby("team_id"):
    s1_ok = g["sac_awss_Pa"].notna().sum()
    s2_ok = g[["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]].notna().all(axis=1).sum()
    if s1_ok < 5 or s2_ok < 5 or str(tid) == "34":
        miss_cols = {c: int(g[c].isna().sum()) for c in ["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division", "viscosity_cP"]}
        print(f"team_id={tid} (base={g['base_team'].iloc[0] if 'base_team' in g else 'NA'}): s1_ok={s1_ok}, s2_ok={s2_ok}, miss={miss_cols}")

print("\n=== Total Stage 1 / Stage 2 counts ===")
s1 = df[df["sac_awss_Pa"].notna()]
s2 = df[df[["sac_awss_Pa", "mca_flow_rate_mLs", "mca_diameter_mm", "mca_outflow_division"]].notna().all(axis=1)]
print(f"Stage 1 Full: n={len(s1)}, clusters={s1['team_id'].nunique()}")
s1_qc = s1[s1["team_id"].astype(str) != "34"]
print(f"Stage 1 QC:   n={len(s1_qc)}, clusters={s1_qc['team_id'].nunique()}")
print(f"Stage 2 Full: n={len(s2)}, clusters={s2['team_id'].nunique()}")
s2_qc = s2[s2["team_id"].astype(str) != "34"]
print(f"Stage 2 QC:   n={len(s2_qc)}, clusters={s2_qc['team_id'].nunique()}")

print("\n=== Viscosity summary ===")
print(df.groupby("team_id")["viscosity_cP"].first().value_counts(dropna=False))
print("viscosity_cP summary across Stage 2 QC n=125:", s2_qc["viscosity_cP"].describe().to_dict())

print("\n=== Check rawdata.xlsx headers/notes for LSA and Outflow Division ===")
import openpyxl
wb = openpyxl.load_workbook(ROOT / "data" / "aneurysm_cfd_2015" / "rawdata.xlsx", data_only=False)
print("Sheets:", wb.sheetnames)
for sname in wb.sheetnames[:3]:
    ws = wb[sname]
    print(f"--- Sheet: {sname} (rows 1-4) ---")
    for r in range(1, 5):
        vals = [ws.cell(r, c).value for c in range(1, min(ws.max_column + 1, 25))]
        if any(v is not None for v in vals):
            print(f"r{r}:", [v for v in vals if v is not None][:12])
