import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# =================================================
# PATHS
# =================================================

DATA_FILE = Path(
    "analysis/model_outputs/aquasense_ai_results.csv"
)

OUTPUT_DIR = Path(
    "analysis/fusion_outputs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =================================================
# LOAD AI RESULTS
# =================================================

print("\n========================================")
print("AQUASENSE ADAPTIVE SENSOR FUSION")
print("========================================\n")

df = pd.read_csv(DATA_FILE)

print(f"Samples loaded: {len(df)}")


# =================================================
# SENSOR FEATURES
# =================================================

sensor_columns = [
    "magnetic_feature",
    "pi_em_feature",
    "acoustic_feature"
]

sensor_matrix = df[sensor_columns].to_numpy(
    dtype=float
)


# =================================================
# ADAPTIVE SENSOR WEIGHTING
# =================================================

# A sensor with a stronger anomaly response
# receives a larger weight.

epsilon = 1e-6

feature_sum = (
    sensor_matrix.sum(
        axis=1,
        keepdims=True
    )
    + epsilon
)

weights = (
    sensor_matrix /
    feature_sum
)


# =================================================
# SAVE INDIVIDUAL WEIGHTS
# =================================================

df["magnetic_weight"] = weights[:, 0]

df["pi_em_weight"] = weights[:, 1]

df["acoustic_weight"] = weights[:, 2]


# =================================================
# ADAPTIVE SENSOR FUSION
# =================================================

adaptive_sensor_fusion = np.sum(
    weights *
    sensor_matrix,
    axis=1
)


# Normalize fusion

fusion_min = adaptive_sensor_fusion.min()

fusion_max = adaptive_sensor_fusion.max()

df["adaptive_sensor_fusion"] = (
    (adaptive_sensor_fusion - fusion_min)
    /
    (fusion_max - fusion_min)
)


# =================================================
# COMBINE SENSOR FUSION + AI
# =================================================

# AI contributes 60%
# Adaptive physical sensor fusion contributes 40%

df["final_ai_confidence"] = (
    0.60 *
    df["ai_anomaly_confidence"]
    +
    0.40 *
    df["adaptive_sensor_fusion"]
)


# =================================================
# FINAL CLASSIFICATION
# =================================================

def classify_final(confidence):

    if confidence >= 0.75:
        return "HIGH_PRIORITY_TARGET"

    elif confidence >= 0.50:
        return "MEDIUM_PRIORITY_TARGET"

    elif confidence >= 0.25:
        return "LOW_PRIORITY_TARGET"

    else:
        return "NORMAL_SEAFLOOR"


df["final_detection"] = (
    df["final_ai_confidence"]
    .apply(classify_final)
)


# =================================================
# DOMINANT SENSOR
# =================================================

df["adaptive_dominant_sensor"] = np.array(
    sensor_columns
)[
    np.argmax(
        weights,
        axis=1
    )
]


# =================================================
# SAVE RESULTS
# =================================================

OUTPUT_DATA = (
    OUTPUT_DIR /
    "aquasense_final_fusion_results.csv"
)

df.to_csv(
    OUTPUT_DATA,
    index=False
)


# =================================================
# PRINT RESULTS
# =================================================

print(
    "\n========== FINAL DETECTION COUNTS =========="
)

print(
    df["final_detection"]
    .value_counts()
)


print(
    "\n========== ADAPTIVE DOMINANT SENSOR =========="
)

print(
    df["adaptive_dominant_sensor"]
    .value_counts()
)


print(
    "\n========== MAX FINAL CONFIDENCE =========="
)

print(
    f"{df['final_ai_confidence'].max():.4f}"
)


# =================================================
# PLOT 1
# SENSOR WEIGHTS
# =================================================

plt.figure(figsize=(14, 7))

plt.plot(
    df["elapsed_time_s"],
    df["magnetic_weight"],
    label="Magnetic Weight"
)

plt.plot(
    df["elapsed_time_s"],
    df["pi_em_weight"],
    label="PI-EM Weight"
)

plt.plot(
    df["elapsed_time_s"],
    df["acoustic_weight"],
    label="Acoustic Weight"
)

plt.title(
    "AQUASENSE Adaptive Sensor Weights"
)

plt.xlabel(
    "Elapsed Time (s)"
)

plt.ylabel(
    "Adaptive Weight"
)

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "adaptive_sensor_weights.png",
    dpi=150
)

plt.close()


# =================================================
# PLOT 2
# FINAL FUSION CONFIDENCE
# =================================================

plt.figure(figsize=(14, 7))

plt.plot(
    df["elapsed_time_s"],
    df["ai_anomaly_confidence"],
    label="AI Confidence"
)

plt.plot(
    df["elapsed_time_s"],
    df["adaptive_sensor_fusion"],
    label="Adaptive Sensor Fusion"
)

plt.plot(
    df["elapsed_time_s"],
    df["final_ai_confidence"],
    linewidth=3,
    label="Final AI Confidence"
)

plt.axhline(
    0.25,
    linestyle="--",
    label="Low Threshold"
)

plt.axhline(
    0.50,
    linestyle="--",
    label="Medium Threshold"
)

plt.axhline(
    0.75,
    linestyle="--",
    label="High Threshold"
)

plt.title(
    "AQUASENSE Final Intelligent Sensor Fusion"
)

plt.xlabel(
    "Elapsed Time (s)"
)

plt.ylabel(
    "Confidence"
)

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "final_ai_fusion_confidence.png",
    dpi=150
)

plt.close()


# =================================================
# PLOT 3
# SENSOR RESPONSE + FINAL CONFIDENCE
# =================================================

plt.figure(figsize=(14, 8))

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
    df["final_ai_confidence"],
    linewidth=3,
    label="Final AI Confidence"
)

plt.title(
    "AQUASENSE Multi-Sensor Response and Final Detection"
)

plt.xlabel(
    "Elapsed Time (s)"
)

plt.ylabel(
    "Normalized Response / Confidence"
)

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "multi_sensor_final_detection.png",
    dpi=150
)

plt.close()


# =================================================
# OUTPUT FILES
# =================================================

print(
    "\n========== OUTPUT FILES =========="
)

print(
    f"- {OUTPUT_DATA}"
)

print(
    "- adaptive_sensor_weights.png"
)

print(
    "- final_ai_fusion_confidence.png"
)

print(
    "- multi_sensor_final_detection.png"
)

print(
    "\nADAPTIVE SENSOR FUSION COMPLETED SUCCESSFULLY\n"
)
