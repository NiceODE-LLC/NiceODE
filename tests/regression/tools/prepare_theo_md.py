"""
Extract, type-cast, preprocess, and save the nlmixr2data multiple-dose theophylline dataset (theo_md).
"""
import os
from pathlib import Path
import joblib as jb
import numpy as np
import pandas as pd


def prepare_theo_md_dataset(
    output_dir: Path = Path("data/theo_md"),
) -> pd.DataFrame:
    """Load theo_md.csv, apply explicit dtypes and occasion preprocessing, and save as .jb."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_csv_path = output_dir / "theo_md.csv"
    jb_path = output_dir / "theo_md_df.jb"

    # If raw CSV does not exist in output_dir, check data/theo_md.csv or export from R
    if not raw_csv_path.exists():
        fallback_csv = Path("data/theo_md.csv")
        if fallback_csv.exists():
            import shutil
            shutil.copy(fallback_csv, raw_csv_path)
            fallback_csv.unlink()
        else:
            import subprocess
            subprocess.run(
                [
                    "Rscript",
                    "-e",
                    f'library(nlmixr2data); write.csv(theo_md, "{raw_csv_path}", row.names=FALSE)',
                ],
                check=True,
            )

    df_raw = pd.read_csv(raw_csv_path)

    # 1. Group by ID and construct dosing_occasion__OCC (1 to 7)
    # Doses in theo_md have EVID == 101 (or AMT > 0)
    is_dose = (df_raw["EVID"] != 0).astype(int)
    df_raw["dosing_occasion__OCC"] = df_raw.groupby("ID")["EVID"].transform(
        lambda s: (s != 0).astype(int).cumsum()
    )

    # 2. Dosing rows have DV=NaN (AMT contains dose mass for initial conditions)
    df_raw.loc[df_raw["EVID"] != 0, "DV"] = np.nan

    # 3. Add initial condition column for central compartment (IC_0 = 0.0)
    df_raw["IC_0"] = 0.0

    # 4. Deterministic sort: ID, occasion, TIME, with dosing rows first at tied times
    df_raw["_is_dose"] = is_dose
    df_sorted = (
        df_raw.sort_values(
            by=["ID", "dosing_occasion__OCC", "TIME", "_is_dose"],
            ascending=[True, True, True, False],
        )
        .reset_index(drop=True)
        .drop(columns=["_is_dose"])
    )

    # 5. Explicitly cast all columns to their true/correct dtypes
    type_cast_dict = {
        "ID": "int64",
        "TIME": "float64",
        "DV": "float64",
        "AMT": "float64",
        "EVID": "int64",
        "CMT": "int64",
        "WT": "float64",
        "dosing_occasion__OCC": "int64",
        "IC_0": "float64",
    }
    df_final = df_sorted.astype(type_cast_dict)

    # 6. Save as joblib (.jb) to ensure total control of types and exact values
    with open(jb_path, "wb") as f:
        jb.dump(df_final, f)

    print(f"Successfully processed theo_md dataset:")
    print(f"  Saved raw CSV: {raw_csv_path}")
    print(f"  Saved typed joblib: {jb_path}")
    print(f"  Shape: {df_final.shape}")
    print(f"  Dtypes:\n{df_final.dtypes}")
    print(f"  Subjects: {df_final['ID'].nunique()}")
    print(f"  Occasions per subject: {df_final.groupby('ID')['dosing_occasion__OCC'].nunique().to_dict()}")

    return df_final


if __name__ == "__main__":
    prepare_theo_md_dataset()
