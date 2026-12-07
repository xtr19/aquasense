#!/usr/bin/env python3

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize


DATA_DIR = Path.home() / "aquasense_ws" / "data"
OUT_DIR = (
    Path.home()
    / "aquasense_ws"
    / "analysis"
    / "deep_ocean_outputs"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_latest_csv():

    files = sorted(
        DATA_DIR.glob("aquasense_deep_ocean_mission_*.csv"),
        key=lambda p: p.stat().st_mtime
    )

    if not files:
        return None

    return files[-1]


def terrain_color(value):

    norm = Normalize(
        vmin=0.0,
        vmax=1.0
    )

    return cm.viridis(norm(value))


def calculate_prospectivity(df):

    x = df["x_m"].to_numpy()
    y = df["y_m"].to_numpy()

    # ------------------------------------------------------------
    # IMPORTANT:
    # prospectivity ONLY affects COLOR.
    # It NEVER modifies terrain_depth_m.
    # ------------------------------------------------------------

    p1 = 0.5 + 0.5 * np.sin(x / 150.0)
    p2 = 0.5 + 0.5 * np.cos(y / 180.0)
    p3 = 0.5 + 0.5 * np.sin((x + y) / 250.0)

    # Three virtual target zones
    target1 = np.exp(
        -(
            ((x - 500.0) / 120.0) ** 2
            + ((y - 300.0) / 120.0) ** 2
        )
    )

    target2 = np.exp(
        -(
            ((x + 650.0) / 150.0) ** 2
            + ((y + 600.0) / 150.0) ** 2
        )
    )

    target3 = np.exp(
        -(
            ((x - 900.0) / 180.0) ** 2
            + ((y - 200.0) / 150.0) ** 2
        )
    )

    prospectivity = (
        0.10 * p1
        + 0.10 * p2
        + 0.10 * p3
        + 0.70 * np.maximum(
            target1,
            np.maximum(target2, target3)
        )
    )

    return np.clip(
        prospectivity,
        0.0,
        1.0
    )


def create_map(df):

    if len(df) < 20:
        return

    x = df["x_m"].to_numpy()
    y = df["y_m"].to_numpy()
    z = -df["terrain_depth_m"].to_numpy()

    prospectivity = calculate_prospectivity(df)

    # ------------------------------------------------------------
    # CREATE GRID
    # ------------------------------------------------------------

    nx = 180
    ny = 180

    gx = np.linspace(
        x.min(),
        x.max(),
        nx
    )

    gy = np.linspace(
        y.min(),
        y.max(),
        ny
    )

    GX, GY = np.meshgrid(
        gx,
        gy
    )

    # ------------------------------------------------------------
    # TERRAIN INTERPOLATION
    # Nearest-neighbour accumulation.
    # Terrain Z comes ONLY from terrain_depth_m.
    # ------------------------------------------------------------

    Z = np.full(
        GX.shape,
        np.nan
    )

    P = np.full(
        GX.shape,
        np.nan
    )

    ix = np.searchsorted(
        gx,
        x
    ).clip(
        0,
        nx - 1
    )

    iy = np.searchsorted(
        gy,
        y
    ).clip(
        0,
        ny - 1
    )

    for i in range(len(x)):

        if np.isnan(Z[iy[i], ix[i]]):

            Z[iy[i], ix[i]] = z[i]
            P[iy[i], ix[i]] = prospectivity[i]

        else:

            Z[iy[i], ix[i]] = (
                Z[iy[i], ix[i]] + z[i]
            ) / 2.0

            P[iy[i], ix[i]] = (
                P[iy[i], ix[i]]
                + prospectivity[i]
            ) / 2.0

    # Fill missing terrain from nearest sample
    valid = np.isfinite(Z)

    if valid.sum() > 0:

        valid_values = Z[valid]
        mean_z = np.mean(valid_values)

        Z[~valid] = mean_z

        P[~np.isfinite(P)] = 0.0

    # ------------------------------------------------------------
    # 3D TERRAIN
    # ------------------------------------------------------------

    fig = plt.figure(
        figsize=(16, 10)
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    surface_colors = cm.viridis(
        np.clip(P, 0, 1)
    )

    ax.plot_surface(
        GX,
        GY,
        Z,
        facecolors=surface_colors,
        linewidth=0,
        antialiased=True,
        alpha=0.95,
        rcount=100,
        ccount=100
    )

    # ------------------------------------------------------------
    # AUV TRACK
    # ------------------------------------------------------------

    track_z = (
        -df["depth_m"].to_numpy()
    )

    ax.plot(
        x,
        y,
        track_z,
        linewidth=2,
        label="AUV Survey Track"
    )

    # ------------------------------------------------------------
    # HIGH PROSPECTIVITY POINTS
    # COLOR ONLY — NEVER TERRAIN Z
    # ------------------------------------------------------------

    high = prospectivity >= 0.65

    if high.any():

        ax.scatter(
            x[high],
            y[high],
            z[high],
            s=18,
            c=prospectivity[high],
            cmap="autumn",
            vmin=0,
            vmax=1,
            depthshade=False,
            label="High Prospectivity"
        )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Elevation / Seafloor Z (m)")

    ax.set_title(
        "AQUASENSE — 3D Seafloor Bathymetry + Prospectivity Overlay"
    )

    ax.legend()

    mappable = cm.ScalarMappable(
        norm=Normalize(0, 1),
        cmap="autumn"
    )

    mappable.set_array(
        prospectivity
    )

    fig.colorbar(
        mappable,
        ax=ax,
        shrink=0.55,
        pad=0.10,
        label="Sensor / AI Prospectivity"
    )

    plt.tight_layout()

    plt.savefig(
        OUT_DIR / "live_3d_seafloor_map.png",
        dpi=180
    )

    plt.pause(0.001)


def main():

    plt.ion()

    fig = None

    print(
        "[AQUASENSE] CSV-driven LIVE 3D mapper started."
    )

    while True:

        csv_file = find_latest_csv()

        if csv_file is not None:

            try:

                df = pd.read_csv(
                    csv_file
                )

                if (
                    "terrain_depth_m" in df.columns
                    and len(df) >= 20
                ):

                    plt.close("all")

                    create_map(
                        df
                    )

                    print(
                        f"[MAP] {len(df)} CSV samples | "
                        f"X={df['x_m'].iloc[-1]:.1f}m | "
                        f"Y={df['y_m'].iloc[-1]:.1f}m | "
                        f"Terrain={df['terrain_depth_m'].iloc[-1]:.1f}m"
                    )

            except Exception as e:

                print(
                    "[MAP WARNING]",
                    e
                )

        time.sleep(2.0)


if __name__ == "__main__":
    main()
