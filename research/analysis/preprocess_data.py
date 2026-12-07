import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_FILE = Path("data/aquasense_dataset_20260906_223809.csv")
OUTPUT_DIR = Path("analysis/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =================================================
# LOAD DATA
# =================================================

df = pd.read_csv(DATA_FILE)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df["elapsed_time_s"] = (
    df["timestamp"] - df["timestamp"].iloc[0]
).dt.total_seconds()

print("\n========================================")
print("AQUASENSE PREPROCESSING PIPELINE")
print("========================================")

print("\nSamples:", len(df))


# =================================================
# BASELINE REGION
# Use early stable mission data as background
# =================================================

baseline_samples = 35

mag_baseline = df["magnetic_field_uT"].iloc[:baseline_samples].median()
pi_baseline = df["pi_em_response"].iloc[:baseline_samples].median()
acoustic_baseline = df["acoustic_backscatter"].iloc[:baseline_samples].median()

print("\n========== BASELINES ==========")

print(f"Magnetic baseline: {mag_baseline:.6f} uT")
print(f"PI-EM baseline:    {pi_baseline:.6f}")
print(f"Acoustic baseline: {acoustic_baseline:.6f}")


# =================================================
# BASELINE CORRECTION
# =================================================

df["magnetic_corrected"] = (
    df["magnetic_field_uT"] - mag_baseline
)

df["pi_em_corrected"] = (
    df["pi_em_response"] - pi_baseline
)

df["acoustic_corrected"] = (
    df["acoustic_backscatter"] - acoustic_baseline
)


# =================================================
# NOISE FILTERING
# Rolling median is robust for anomaly signals
# =================================================

window = 5

df["magnetic_filtered"] = (
    df["magnetic_corrected"]
    .rolling(window=window, center=True, min_periods=1)
    .median()
)

df["pi_em_filtered"] = (
    df["pi_em_corrected"]
    .rolling(window=window, center=True, min_periods=1)
    .median()
)

df["acoustic_filtered"] = (
    df["acoustic_corrected"]
    .rolling(window=window, center=True, min_periods=1)
    .median()
)


# =================================================
# STAND-OFF COMPENSATION
#
# Simple relative compensation:
# larger stand-off reduces apparent response.
#
# Reference stand-off = median mission stand-off.
# =================================================

reference_standoff = df["standoff_distance_m"].median()

df["standoff_compensation"] = (
    reference_standoff /
    df["standoff_distance_m"]
)

# Avoid unrealistic amplification
df["standoff_compensation"] = (
    df["standoff_compensation"]
    .clip(lower=0.8, upper=1.2)
)

df["magnetic_compensated"] = (
    df["magnetic_filtered"]
    * df["standoff_compensation"]
)

df["pi_em_compensated"] = (
    df["pi_em_filtered"]
    * df["standoff_compensation"]
)

df["acoustic_compensated"] = (
    df["acoustic_filtered"]
    * df["standoff_compensation"]
)


# =================================================
# POSITIVE ANOMALY MAGNITUDE
#
# Detection strength should be positive.
# =================================================

df["magnetic_anomaly"] = (
    df["magnetic_compensated"]
    .clip(lower=0)
)

df["pi_em_anomaly"] = (
    df["pi_em_compensated"]
    .clip(lower=0)
)

df["acoustic_anomaly"] = (
    df["acoustic_compensated"]
    .clip(lower=0)
)


# =================================================
# NORMALIZATION
# Min-Max normalization
# =================================================

def normalize(series):
    minimum = series.min()
    maximum = series.max()

    if maximum == minimum:
        return pd.Series(
            np.zeros(len(series)),
            index=series.index
        )

    return (
        series - minimum
    ) / (
        maximum - minimum
    )


df["magnetic_feature"] = normalize(
    df["magnetic_anomaly"]
)

df["pi_em_feature"] = normalize(
    df["pi_em_anomaly"]
)

df["acoustic_feature"] = normalize(
    df["acoustic_anomaly"]
)


# =================================================
# PROCESSED FUSION FEATURE
#
# Current fusion:
# equal multi-modal contribution.
#
# Later Day 4:
# replace/extend with AI fusion.
# =================================================

df["processed_fusion_score"] = (
    df["magnetic_feature"]
    + df["pi_em_feature"]
    + df["acoustic_feature"]
) / 3


# =================================================
# FEATURE DOMINANCE / TARGET CLASS
# =================================================

feature_columns = [
    "magnetic_feature",
    "pi_em_feature",
    "acoustic_feature"
]

df["dominant_sensor"] = (
    df[feature_columns]
    .idxmax(axis=1)
    .replace({
        "magnetic_feature": "MAGNETIC",
        "pi_em_feature": "PI_EM",
        "acoustic_feature": "ACOUSTIC"
    })
)


# =================================================
# PRELIMINARY DETECTION LABEL
# =================================================

def classify(row):

    score = row["processed_fusion_score"]

    if score < 0.10:
        return "NORMAL"

    if score < 0.25:
        return "LOW_ANOMALY"

    if score < 0.45:
        return "MEDIUM_ANOMALY"

    return "HIGH_ANOMALY"


df["processed_status"] = df.apply(
    classify,
    axis=1
)


# =================================================
# SAVE PROCESSED DATASET
# =================================================

output_csv = (
    OUTPUT_DIR /
    "aquasense_processed_dataset.csv"
)

df.to_csv(
    output_csv,
    index=False
)


# =================================================
# VISUALIZATION
# =================================================

plt.figure(figsize=(14, 7))

plt.plot(
    df["elapsed_time_s"],
    df["magnetic_feature"],
    label="Magnetic Feature"
)

plt.plot(
    df["elapsed_time_s"],
    df["pi_em_feature"],
    label="PI-EM Feature"
)

plt.plot(
    df["elapsed_time_s"],
    df["acoustic_feature"],
    label="Acoustic Feature"
)

plt.plot(
    df["elapsed_time_s"],
    df["processed_fusion_score"],
    label="Processed Fusion",
    linewidth=2
)

plt.xlabel("Elapsed Time (s)")
plt.ylabel("Normalized Feature / Fusion Score")

plt.title(
    "AQUASENSE Processed Multi-Sensor Features"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "processed_multi_sensor_features.png",
    dpi=150
)

plt.close()


# =================================================
# INDIVIDUAL RAW VS FILTERED PLOTS
# =================================================

sensors = [
    (
        "magnetic_corrected",
        "magnetic_filtered",
        "Magnetometer"
    ),
    (
        "pi_em_corrected",
        "pi_em_filtered",
        "PI-EM"
    ),
    (
        "acoustic_corrected",
        "acoustic_filtered",
        "Acoustic"
    )
]

for raw_col, filtered_col, name in sensors:

    plt.figure(figsize=(14, 6))

    plt.plot(
        df["elapsed_time_s"],
        df[raw_col],
        label="Baseline Corrected",
        alpha=0.7
    )

    plt.plot(
        df["elapsed_time_s"],
        df[filtered_col],
        label="Filtered",
        linewidth=2
    )

    plt.xlabel("Elapsed Time (s)")
    plt.ylabel("Signal")

    plt.title(
        f"AQUASENSE {name}: Raw Corrected vs Filtered"
    )

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    filename = (
        f"{name.lower().replace('-', '_').replace(' ', '_')}"
        "_processed.png"
    )

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=150
    )

    plt.close()


# =================================================
# PRINT SUMMARY
# =================================================

print("\n========== PROCESSED DATASET ==========")

print(output_csv.resolve())

print("\n========== REFERENCE STANDOFF ==========")

print(
    f"{reference_standoff:.4f} m"
)

print("\n========== DETECTION COUNTS ==========")

print(
    df["processed_status"]
    .value_counts()
)

print("\n========== DOMINANT SENSOR COUNTS ==========")

print(
    df["dominant_sensor"]
    .value_counts()
)

print("\n========== MAXIMUM FEATURE VALUES ==========")

print(
    "Magnetic:",
    f"{df['magnetic_feature'].max():.4f}"
)

print(
    "PI-EM:",
    f"{df['pi_em_feature'].max():.4f}"
)

print(
    "Acoustic:",
    f"{df['acoustic_feature'].max():.4f}"
)

print(
    "Fusion:",
    f"{df['processed_fusion_score'].max():.4f}"
)

print("\n========== OUTPUT FILES ==========")

for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file.name)

print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
