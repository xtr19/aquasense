import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib


# =================================================
# PATHS
# =================================================

DATA_FILE = Path(
    "analysis/processed/aquasense_processed_dataset.csv"
)

MODEL_DIR = Path("analysis/models")
OUTPUT_DIR = Path("analysis/model_outputs")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =================================================
# LOAD DATA
# =================================================

print("\n========================================")
print("AQUASENSE AI ANOMALY DETECTION")
print("========================================\n")

df = pd.read_csv(DATA_FILE)

print(f"Dataset samples: {len(df)}")


# =================================================
# SELECT AI FEATURES
# =================================================

FEATURE_COLUMNS = [
    "magnetic_feature",
    "pi_em_feature",
    "acoustic_feature",
    "standoff_distance_m"
]

X = df[FEATURE_COLUMNS].copy()

print("\n========== AI FEATURES ==========")

for feature in FEATURE_COLUMNS:
    print(f"- {feature}")


# =================================================
# BUILD ISOLATION FOREST PIPELINE
# =================================================

model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "isolation_forest",
        IsolationForest(
            n_estimators=200,
            contamination=0.20,
            random_state=42
        )
    )
])


# =================================================
# TRAIN MODEL
# =================================================

print("\nTraining Isolation Forest...")

model.fit(X)

print("Model training completed successfully")


# =================================================
# PREDICT ANOMALIES
# =================================================

predictions = model.predict(X)

# Isolation Forest:
#  1  = normal
# -1  = anomaly

anomaly_scores = model.decision_function(X)

df["ai_prediction"] = predictions
df["ai_raw_score"] = anomaly_scores


# =================================================
# CONVERT TO POSITIVE ANOMALY CONFIDENCE
# =================================================

# Lower Isolation Forest score means more anomalous.
# Invert and normalize it to 0-1.

raw_anomaly = -anomaly_scores

minimum = raw_anomaly.min()
maximum = raw_anomaly.max()

df["ai_anomaly_confidence"] = (
    (raw_anomaly - minimum) /
    (maximum - minimum)
)


# =================================================
# CREATE AI STATUS
# =================================================

def classify_ai_status(row):

    confidence = row["ai_anomaly_confidence"]

    if confidence >= 0.75:
        return "HIGH_ANOMALY"

    elif confidence >= 0.50:
        return "MEDIUM_ANOMALY"

    elif confidence >= 0.25:
        return "LOW_ANOMALY"

    else:
        return "NORMAL"


df["ai_status"] = df.apply(
    classify_ai_status,
    axis=1
)


# =================================================
# SAVE MODEL
# =================================================

MODEL_FILE = (
    MODEL_DIR /
    "aquasense_isolation_forest.joblib"
)

joblib.dump(model, MODEL_FILE)


# =================================================
# SAVE AI RESULTS
# =================================================

OUTPUT_DATA_FILE = (
    OUTPUT_DIR /
    "aquasense_ai_results.csv"
)

df.to_csv(
    OUTPUT_DATA_FILE,
    index=False
)


# =================================================
# PRINT RESULTS
# =================================================

print("\n========== AI DETECTION COUNTS ==========")

print(
    df["ai_status"]
    .value_counts()
)


print("\n========== ISOLATION FOREST COUNTS ==========")

print(
    df["ai_prediction"]
    .value_counts()
)


print("\n========== MAX AI CONFIDENCE ==========")

print(
    f"{df['ai_anomaly_confidence'].max():.4f}"
)


# =================================================
# VISUALIZATION
# =================================================

plt.figure(figsize=(14, 6))

plt.plot(
    df["elapsed_time_s"],
    df["ai_anomaly_confidence"],
    linewidth=2,
    label="AI Anomaly Confidence"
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

plt.scatter(
    df.loc[
        df["ai_prediction"] == -1,
        "elapsed_time_s"
    ],
    df.loc[
        df["ai_prediction"] == -1,
        "ai_anomaly_confidence"
    ],
    marker="o",
    label="Isolation Forest Anomaly"
)

plt.title(
    "AQUASENSE AI-Based Anomaly Detection"
)

plt.xlabel(
    "Elapsed Time (s)"
)

plt.ylabel(
    "AI Anomaly Confidence"
)

plt.grid(True)

plt.legend()

plt.tight_layout()

PLOT_FILE = (
    OUTPUT_DIR /
    "ai_anomaly_detection.png"
)

plt.savefig(
    PLOT_FILE,
    dpi=150
)

plt.close()


# =================================================
# SENSOR FEATURE + AI COMPARISON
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
    df["ai_anomaly_confidence"],
    linewidth=3,
    label="AI Confidence"
)

plt.title(
    "AQUASENSE Sensor Features vs AI Detection"
)

plt.xlabel(
    "Elapsed Time (s)"
)

plt.ylabel(
    "Normalized Feature / AI Confidence"
)

plt.grid(True)

plt.legend()

plt.tight_layout()

COMPARISON_FILE = (
    OUTPUT_DIR /
    "sensor_vs_ai_detection.png"
)

plt.savefig(
    COMPARISON_FILE,
    dpi=150
)

plt.close()


# =================================================
# FINAL OUTPUT
# =================================================

print("\n========== OUTPUT FILES ==========")

print(f"Model:")
print(f"- {MODEL_FILE}")

print(f"\nAI Results:")
print(f"- {OUTPUT_DATA_FILE}")

print(f"\nPlots:")
print(f"- {PLOT_FILE}")
print(f"- {COMPARISON_FILE}")

print("\nAI ANOMALY DETECTION COMPLETED SUCCESSFULLY\n")
