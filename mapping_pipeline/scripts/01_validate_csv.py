#!/usr/bin/env python3

import sys
from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# AQUASENSE MAPPING WORKSPACE
# CSV INGESTION & VALIDATION
# ============================================================

REQUIRED_COLUMNS = [
    # Spatial / geometry
    "x_m",
    "y_m",
    "depth_m",
    "standoff_distance_m",

    # Magnetometer
    "mag_x_uT",
    "mag_y_uT",
    "mag_z_uT",
    "mag_total_uT",
    "mag_anomaly_uT",
    "mag_gradient",

    # PI-EM
    "pi_em_response",

    # Acoustic
    "acoustic_backscatter",
    "echo_time_ms",
    "signal_energy",
    "signal_rms",
    "dominant_frequency_hz",
    "bandwidth_hz",
    "spectral_centroid",
    "spectral_entropy",
    "snr_db",

    # Environment / uncertainty
    "pressure",
    "noise_level",
    "measurement_uncertainty",
    "sensor_noise",
]

GROUND_TRUTH_COLUMNS = [
    "target_distance_m",
    "target_material",
    "target_present",
    "target_id",
]

DERIVED_COLUMNS = [
    "magnetic_score",
    "pi_em_score",
    "acoustic_score",
    "anomaly_confidence",
    "ai_prediction",
    "fusion_status",
    "ai_status",
]


def print_header(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def main():

    if len(sys.argv) != 2:
        print("Usage:")
        print("python scripts/01_validate_csv.py <CSV_FILE>")
        print()
        print("Example:")
        print(
            "python scripts/01_validate_csv.py "
            "data/incoming/aquasense_mapping_dataset.csv"
        )
        sys.exit(1)

    csv_path = Path(sys.argv[1]).expanduser().resolve()

    print_header("AQUASENSE MAPPING CSV VALIDATION")

    print("CSV file :", csv_path)

    if not csv_path.exists():
        print()
        print("ERROR: CSV file does not exist.")
        sys.exit(1)

    if csv_path.suffix.lower() != ".csv":
        print()
        print("ERROR: Input file is not a CSV.")
        sys.exit(1)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        print()
        print("ERROR: Could not read CSV.")
        print("Reason:", exc)
        sys.exit(1)

    print()
    print("Rows    :", len(df))
    print("Columns :", len(df.columns))

    # --------------------------------------------------------
    # Column inspection
    # --------------------------------------------------------

    print_header("COLUMN CHECK")

    present_required = [
        c for c in REQUIRED_COLUMNS if c in df.columns
    ]

    missing_required = [
        c for c in REQUIRED_COLUMNS if c not in df.columns
    ]

    print("Required columns found :", len(present_required))
    print("Required columns needed :", len(REQUIRED_COLUMNS))

    if missing_required:
        print()
        print("MISSING REQUIRED COLUMNS:")
        for c in missing_required:
            print("  -", c)
    else:
        print("All required sensor columns are present.")

    # --------------------------------------------------------
    # Ground truth inspection
    # --------------------------------------------------------

    print_header("GROUND TRUTH CHECK")

    gt_present = [
        c for c in GROUND_TRUTH_COLUMNS if c in df.columns
    ]

    gt_missing = [
        c for c in GROUND_TRUTH_COLUMNS if c not in df.columns
    ]

    print("Ground-truth columns found:")
    for c in gt_present:
        print("  +", c)

    if gt_missing:
        print()
        print("Ground-truth columns currently missing:")
        for c in gt_missing:
            print("  -", c)

    print()
    print(
        "NOTE: Ground-truth columns are required for supervised "
        "RF/XGBoost training, but may not exist in an ordinary "
        "real-world survey CSV."
    )

    # --------------------------------------------------------
    # Derived / leakage inspection
    # --------------------------------------------------------

    print_header("DERIVED / POSSIBLE LEAKAGE COLUMNS")

    found_derived = [
        c for c in DERIVED_COLUMNS if c in df.columns
    ]

    if found_derived:
        print(
            "The following derived columns are present and should "
            "NOT automatically be used as ML input features:"
        )

        for c in found_derived:
            print("  !", c)
    else:
        print("No known derived AI/fusion columns detected.")

    # --------------------------------------------------------
    # Spatial validity
    # --------------------------------------------------------

    print_header("SPATIAL VALIDATION")

    spatial_columns = [
        "x_m",
        "y_m",
        "depth_m",
        "standoff_distance_m",
    ]

    for c in spatial_columns:
        if c not in df.columns:
            print(f"{c:25s}: MISSING")
            continue

        numeric = pd.to_numeric(df[c], errors="coerce")

        print(
            f"{c:25s}: "
            f"valid={numeric.notna().sum()} "
            f"missing={numeric.isna().sum()}"
        )

        valid = numeric.dropna()

        if len(valid) > 0:
            print(
                f"{'':25s}  "
                f"min={valid.min():.6f} "
                f"max={valid.max():.6f}"
            )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    print_header("MISSING VALUE CHECK")

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if len(missing) == 0:
        print("No NaN values detected.")
    else:
        print("Columns containing missing values:")
        for col, count in missing.items():
            percentage = (count / len(df)) * 100
            print(
                f"{col:30s} "
                f"{count:8d} "
                f"({percentage:6.2f}%)"
            )

    # --------------------------------------------------------
    # Infinite values
    # --------------------------------------------------------

    print_header("INFINITE VALUE CHECK")

    numeric_df = df.select_dtypes(include=[np.number])

    if numeric_df.shape[1] == 0:
        print("No numeric columns detected.")
    else:
        inf_counts = np.isinf(numeric_df).sum()
        inf_counts = inf_counts[inf_counts > 0]

        if len(inf_counts) == 0:
            print("No infinite values detected.")
        else:
            print("Infinite values detected:")
            for col, count in inf_counts.items():
                print(f"  {col}: {count}")

    # --------------------------------------------------------
    # Duplicate rows
    # --------------------------------------------------------

    print_header("DUPLICATE CHECK")

    duplicate_count = df.duplicated().sum()

    print("Duplicate rows:", duplicate_count)

    # --------------------------------------------------------
    # Constant columns
    # --------------------------------------------------------

    print_header("CONSTANT / LOW-VARIATION COLUMNS")

    constant_columns = []

    for col in df.columns:
        unique_count = df[col].nunique(dropna=False)

        if unique_count <= 1:
            constant_columns.append(col)

    if constant_columns:
        print("Constant columns:")
        for c in constant_columns:
            print("  -", c)
    else:
        print("No constant columns detected.")

    # --------------------------------------------------------
    # Numeric summary
    # --------------------------------------------------------

    print_header("NUMERIC FEATURE SUMMARY")

    if numeric_df.shape[1] > 0:

        summary = numeric_df.describe().T

        print(
            summary[
                ["count", "mean", "std", "min", "max"]
            ].to_string()
        )

    # --------------------------------------------------------
    # Data types
    # --------------------------------------------------------

    print_header("DATA TYPES")

    print(df.dtypes.to_string())

    # --------------------------------------------------------
    # Coordinate uniqueness
    # --------------------------------------------------------

    print_header("SPATIAL SAMPLE DENSITY")

    if all(c in df.columns for c in ["x_m", "y_m"]):

        xy = df[["x_m", "y_m"]].dropna()

        print("Valid XY samples :", len(xy))
        print("Unique XY points  :", len(xy.drop_duplicates()))

        if len(xy) > 0:

            x_range = xy["x_m"].max() - xy["x_m"].min()
            y_range = xy["y_m"].max() - xy["y_m"].min()

            print(f"X survey range   : {x_range:.3f} m")
            print(f"Y survey range   : {y_range:.3f} m")

    # --------------------------------------------------------
    # Target distance leakage warning
    # --------------------------------------------------------

    print_header("TARGET DISTANCE CHECK")

    if "target_distance_m" in df.columns:

        values = pd.to_numeric(
            df["target_distance_m"],
            errors="coerce"
        )

        print("target_distance_m detected.")

        if values.notna().sum() > 0:
            print(
                "Range:",
                f"{values.min():.6f}",
                "to",
                f"{values.max():.6f}",
                "m"
            )

        print()
        print(
            "WARNING: target_distance_m appears to represent "
            "simulation ground truth."
        )
        print(
            "It must NOT be used directly as an ML input feature."
        )
        print(
            "It may instead be used to construct/validate "
            "ground-truth labels."
        )

    else:

        print("target_distance_m not present.")

    # --------------------------------------------------------
    # Final status
    # --------------------------------------------------------

    print_header("VALIDATION RESULT")

    critical_missing = [
        c for c in [
            "x_m",
            "y_m",
        ]
        if c not in df.columns
    ]

    if critical_missing:

        print("STATUS: FAILED")
        print()
        print(
            "Critical spatial columns are missing:"
        )

        for c in critical_missing:
            print("  -", c)

        sys.exit(1)

    print("STATUS: PASSED WITH REPORT")

    if missing_required:
        print()
        print(
            "Some expected sensor columns are missing."
        )
        print(
            "This is acceptable for inspection, but the "
            "controlled mapping dataset should contain the "
            "complete agreed sensor feature set."
        )

    print()
    print("CSV validation completed successfully.")
    print()


if __name__ == "__main__":
    main()
