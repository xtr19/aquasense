import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_FILE = Path("data/aquasense_dataset_20260906_223809.csv")
OUTPUT_DIR = Path("analysis/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

# Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Elapsed mission time in seconds
df["elapsed_time_s"] = (
    df["timestamp"] - df["timestamp"].iloc[0]
).dt.total_seconds()

print("\nDataset loaded successfully")
print("Samples:", len(df))
print("Mission duration:", df["elapsed_time_s"].iloc[-1], "seconds")

# -------------------------------------------------
# 1. RAW SENSOR SIGNALS
# -------------------------------------------------

plt.figure(figsize=(12, 6))
plt.plot(df["elapsed_time_s"], df["magnetic_field_uT"])
plt.xlabel("Elapsed Time (s)")
plt.ylabel("Magnetic Field (uT)")
plt.title("AQUASENSE Raw Magnetometer Signal")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_raw_magnetometer.png", dpi=150)
plt.close()


plt.figure(figsize=(12, 6))
plt.plot(df["elapsed_time_s"], df["pi_em_response"])
plt.xlabel("Elapsed Time (s)")
plt.ylabel("PI-EM Response")
plt.title("AQUASENSE Raw PI-EM Signal")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_raw_pi_em.png", dpi=150)
plt.close()


plt.figure(figsize=(12, 6))
plt.plot(df["elapsed_time_s"], df["acoustic_backscatter"])
plt.xlabel("Elapsed Time (s)")
plt.ylabel("Acoustic Backscatter")
plt.title("AQUASENSE Raw Acoustic Backscatter")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_raw_acoustic.png", dpi=150)
plt.close()


# -------------------------------------------------
# 2. SENSOR SCORES
# -------------------------------------------------

plt.figure(figsize=(12, 6))

plt.plot(
    df["elapsed_time_s"],
    df["magnetic_score"],
    label="Magnetic Score"
)

plt.plot(
    df["elapsed_time_s"],
    df["pi_em_score"],
    label="PI-EM Score"
)

plt.plot(
    df["elapsed_time_s"],
    df["acoustic_score"],
    label="Acoustic Score"
)

plt.xlabel("Elapsed Time (s)")
plt.ylabel("Anomaly Score")
plt.title("AQUASENSE Individual Sensor Anomaly Scores")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_sensor_scores.png", dpi=150)
plt.close()


# -------------------------------------------------
# 3. FUSED CONFIDENCE
# -------------------------------------------------

plt.figure(figsize=(12, 6))

plt.plot(
    df["elapsed_time_s"],
    df["anomaly_confidence"]
)

plt.xlabel("Elapsed Time (s)")
plt.ylabel("Fused Anomaly Confidence")
plt.title("AQUASENSE Multi-Sensor Fusion Confidence")
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_fusion_confidence.png", dpi=150)
plt.close()


# -------------------------------------------------
# 4. ALL RAW SENSORS TOGETHER
# -------------------------------------------------

plt.figure(figsize=(14, 8))

plt.plot(
    df["elapsed_time_s"],
    df["magnetic_score"],
    label="Magnetic"
)

plt.plot(
    df["elapsed_time_s"],
    df["pi_em_score"],
    label="PI-EM"
)

plt.plot(
    df["elapsed_time_s"],
    df["acoustic_score"],
    label="Acoustic"
)

plt.plot(
    df["elapsed_time_s"],
    df["anomaly_confidence"],
    label="Fused Confidence",
    linewidth=2
)

plt.xlabel("Elapsed Time (s)")
plt.ylabel("Normalized / Anomaly Score")
plt.title("AQUASENSE Complete Multi-Sensor Response")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "06_complete_sensor_response.png",
    dpi=150
)

plt.close()


# -------------------------------------------------
# STATUS COUNTS
# -------------------------------------------------

print("\nStatus counts:")
print(df["status"].value_counts())

print("\nPlots saved in:")
print(OUTPUT_DIR.resolve())

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.glob("*.png")):
    print("-", file.name)
