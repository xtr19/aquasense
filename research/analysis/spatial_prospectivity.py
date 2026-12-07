import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import DBSCAN


# =================================================
# PATHS
# =================================================

DATA_FILE = Path(
    "analysis/fusion_outputs/aquasense_final_fusion_results.csv"
)

OUTPUT_DIR = Path(
    "analysis/spatial_outputs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =================================================
# LOAD DATA
# =================================================

print("\n========================================")
print("AQUASENSE SPATIAL CLUSTERING")
print("AND PROSPECTIVITY MAPPING")
print("========================================\n")

df = pd.read_csv(DATA_FILE)

print(f"Samples loaded: {len(df)}")


# =================================================
# SIMULATED SURVEY TRAJECTORY
# =================================================
#
# IMPORTANT:
# These are NOT GPS coordinates.
#
# They represent a simulated underwater
# survey trajectory in metres.
#
# X = forward survey direction
# Y = lateral deviation
#
# =================================================

t = df["elapsed_time_s"].to_numpy()

# Forward movement:
# approximately 0.75 m/s

df["x_m"] = t * 0.75


# Small realistic survey-path variation

df["y_m"] = (
    4.0 * np.sin(t / 18.0)
    +
    1.5 * np.sin(t / 6.0)
)


# =================================================
# DEPTH / Z COORDINATE
# =================================================
#
# Standoff distance is the distance
# above the seafloor.
#
# We create a simulated survey depth
# coordinate relative to the mission.
#
# =================================================

df["z_m"] = -df["standoff_distance_m"]


# =================================================
# DETECTION FILTER
# =================================================

# Use medium and high confidence
# detections for spatial clustering.

detection_mask = (
    df["final_ai_confidence"] >= 0.50
)

detections = df[
    detection_mask
].copy()


print(
    f"\nDetections used for clustering: "
    f"{len(detections)}"
)


# =================================================
# DBSCAN CLUSTERING
# =================================================

coordinates = detections[
    ["x_m", "y_m"]
].to_numpy()


# eps = spatial radius in metres
# min_samples = minimum nearby detections

dbscan = DBSCAN(
    eps=6.0,
    min_samples=3
)

detections["cluster_id"] = (
    dbscan.fit_predict(
        coordinates
    )
)


# =================================================
# ASSIGN CLUSTER ID BACK
# =================================================

df["cluster_id"] = -999

df.loc[
    detections.index,
    "cluster_id"
] = detections["cluster_id"]


# =================================================
# CLUSTER STATISTICS
# =================================================

valid_clusters = sorted(
    [
        c for c in
        detections["cluster_id"].unique()
        if c != -1
    ]
)


print(
    "\n========== CLUSTER SUMMARY =========="
)

print(
    f"Clusters detected: "
    f"{len(valid_clusters)}"
)


cluster_rows = []


for cluster in valid_clusters:

    cluster_data = detections[
        detections["cluster_id"] == cluster
    ]

    sample_count = len(cluster_data)

    mean_confidence = (
        cluster_data[
            "final_ai_confidence"
        ].mean()
    )

    max_confidence = (
        cluster_data[
            "final_ai_confidence"
        ].max()
    )

    centroid_x = (
        cluster_data["x_m"].mean()
    )

    centroid_y = (
        cluster_data["y_m"].mean()
    )


    # ---------------------------------------------
    # PROSPECTIVITY SCORE
    #
    # Combination of:
    #
    # Mean AI confidence
    # Maximum AI confidence
    # Detection density
    # ---------------------------------------------

    density_score = min(
        sample_count / 10.0,
        1.0
    )


    prospectivity_score = (
        0.50 * mean_confidence
        +
        0.30 * max_confidence
        +
        0.20 * density_score
    )


    # ---------------------------------------------
    # PRIORITY CLASSIFICATION
    # ---------------------------------------------

    if prospectivity_score >= 0.75:

        priority = (
            "HIGH_PROSPECTIVITY"
        )

    elif prospectivity_score >= 0.50:

        priority = (
            "MEDIUM_PROSPECTIVITY"
        )

    else:

        priority = (
            "LOW_PROSPECTIVITY"
        )


    cluster_rows.append(
        {
            "cluster_id": cluster,
            "samples": sample_count,
            "centroid_x_m": centroid_x,
            "centroid_y_m": centroid_y,
            "mean_confidence": mean_confidence,
            "max_confidence": max_confidence,
            "density_score": density_score,
            "prospectivity_score": prospectivity_score,
            "priority": priority
        }
    )


    print(
        f"\nCluster {cluster}"
    )

    print(
        f"Samples: {sample_count}"
    )

    print(
        f"Mean confidence: "
        f"{mean_confidence:.3f}"
    )

    print(
        f"Prospectivity score: "
        f"{prospectivity_score:.3f}"
    )

    print(
        f"Priority: {priority}"
    )


# =================================================
# CREATE CLUSTER SUMMARY
# =================================================

cluster_df = pd.DataFrame(
    cluster_rows
)


# =================================================
# ASSIGN PROSPECTIVITY BACK TO DATASET
# =================================================

df["prospectivity_score"] = 0.0

df["prospectivity_priority"] = (
    "NORMAL_SEAFLOOR"
)


for _, row in cluster_df.iterrows():

    cluster = row["cluster_id"]

    mask = (
        df["cluster_id"] == cluster
    )

    df.loc[
        mask,
        "prospectivity_score"
    ] = row[
        "prospectivity_score"
    ]

    df.loc[
        mask,
        "prospectivity_priority"
    ] = row[
        "priority"
    ]


# =================================================
# SAVE OUTPUT DATA
# =================================================

OUTPUT_DATA = (
    OUTPUT_DIR /
    "aquasense_spatial_results.csv"
)

df.to_csv(
    OUTPUT_DATA,
    index=False
)


CLUSTER_OUTPUT = (
    OUTPUT_DIR /
    "aquasense_cluster_summary.csv"
)

cluster_df.to_csv(
    CLUSTER_OUTPUT,
    index=False
)


# =================================================
# PLOT 1
# SURVEY TRAJECTORY
# =================================================

plt.figure(
    figsize=(12, 8)
)

plt.plot(
    df["x_m"],
    df["y_m"],
    label="AQUASENSE Survey Path"
)


plt.scatter(
    detections["x_m"],
    detections["y_m"],
    s=50,
    label="AI Detections"
)


plt.title(
    "AQUASENSE Simulated Underwater Survey Path"
)

plt.xlabel(
    "X Position (m)"
)

plt.ylabel(
    "Y Position (m)"
)

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "survey_trajectory.png",
    dpi=150
)

plt.close()


# =================================================
# PLOT 2
# SPATIAL CLUSTERS
# =================================================

plt.figure(
    figsize=(12, 8)
)


# Background path

plt.plot(
    df["x_m"],
    df["y_m"],
    alpha=0.4,
    label="Survey Path"
)


# Plot each cluster

for cluster in valid_clusters:

    cluster_data = detections[
        detections["cluster_id"] == cluster
    ]

    plt.scatter(
        cluster_data["x_m"],
        cluster_data["y_m"],
        s=70,
        label=f"Cluster {cluster}"
    )


# DBSCAN noise points

noise = detections[
    detections["cluster_id"] == -1
]

if len(noise) > 0:

    plt.scatter(
        noise["x_m"],
        noise["y_m"],
        marker="x",
        s=70,
        label="Unclustered Detection"
    )


plt.title(
    "AQUASENSE Spatial Detection Clusters"
)

plt.xlabel(
    "X Position (m)"
)

plt.ylabel(
    "Y Position (m)"
)

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "spatial_clusters.png",
    dpi=150
)

plt.close()


# =================================================
# PLOT 3
# FINAL PROSPECTIVITY MAP
# =================================================

plt.figure(
    figsize=(13, 8)
)


# Background survey path

plt.plot(
    df["x_m"],
    df["y_m"],
    alpha=0.25,
    label="Survey Path"
)


# Plot clusters with size based on confidence

for cluster in valid_clusters:

    cluster_data = detections[
        detections["cluster_id"] == cluster
    ]

    priority = cluster_df.loc[
        cluster_df["cluster_id"] == cluster,
        "priority"
    ].iloc[0]


    sizes = (
        80
        +
        220
        *
        cluster_data[
            "final_ai_confidence"
        ]
    )


    plt.scatter(
        cluster_data["x_m"],
        cluster_data["y_m"],
        s=sizes,
        alpha=0.75,
        label=f"{priority} - Cluster {cluster}"
    )


# Cluster centroids

if not cluster_df.empty:

    plt.scatter(
        cluster_df["centroid_x_m"],
        cluster_df["centroid_y_m"],
        marker="X",
        s=220,
        label="Target Zone Centroid"
    )


plt.title(
    "AQUASENSE AI-Generated Prospectivity Map"
)

plt.xlabel(
    "Simulated Survey X Position (m)"
)

plt.ylabel(
    "Simulated Survey Y Position (m)"
)

plt.grid(True)

plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "final_prospectivity_map.png",
    dpi=150
)

plt.close()


# =================================================
# FINAL OUTPUT
# =================================================

print(
    "\n========== OUTPUT FILES =========="
)

print(
    f"- {OUTPUT_DATA}"
)

print(
    f"- {CLUSTER_OUTPUT}"
)

print(
    "- survey_trajectory.png"
)

print(
    "- spatial_clusters.png"
)

print(
    "- final_prospectivity_map.png"
)


print(
    "\nSPATIAL CLUSTERING AND "
    "PROSPECTIVITY MAPPING "
    "COMPLETED SUCCESSFULLY\n"
)
