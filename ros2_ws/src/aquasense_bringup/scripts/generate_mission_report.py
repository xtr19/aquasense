#!/usr/bin/env python3

import os
import sys
from datetime import datetime

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():

    if len(sys.argv) < 2:
        print("Usage: generate_mission_report.py CSV_PATH [OUTPUT_DIR]")
        return 2

    csv_path = os.path.abspath(sys.argv[1])

    output_dir = os.path.abspath(
        sys.argv[2]
        if len(sys.argv) > 2
        else os.path.dirname(csv_path)
    )

    plot_dir = os.path.join(
        output_dir,
        "plots"
    )

    os.makedirs(
        plot_dir,
        exist_ok=True
    )

    df = pd.read_csv(
        csv_path
    )

    if df.empty:
        print("CSV is empty.")
        return 3


    # ========================================================
    # NUMERIC HELPER
    # ========================================================

    def numeric(column):

        if column not in df.columns:
            return pd.Series(
                dtype=float
            )

        return pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()


    # ========================================================
    # GENERIC LINE PLOT
    # ========================================================

    def save_line(
        x,
        y,
        title,
        xlabel,
        ylabel,
        filename
    ):

        if (
            x not in df.columns
            or
            y not in df.columns
        ):
            return

        data = df[
            [x, y]
        ].copy()

        data[x] = pd.to_numeric(
            data[x],
            errors="coerce"
        )

        data[y] = pd.to_numeric(
            data[y],
            errors="coerce"
        )

        data = data.dropna()

        if data.empty:
            return

        fig, ax = plt.subplots(
            figsize=(10, 5.5)
        )

        ax.plot(
            data[x],
            data[y],
            linewidth=1.2
        )

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(
            True,
            alpha=0.3
        )

        fig.tight_layout()

        fig.savefig(
            os.path.join(
                plot_dir,
                filename
            ),
            dpi=160
        )

        plt.close(fig)


    # ========================================================
    # PLOTS
    # ========================================================

    save_line(
        "elapsed_time_s",
        "depth_m",
        "AQUASENSE Depth vs Time",
        "Elapsed Time (s)",
        "Depth (m)",
        "depth_vs_time.png"
    )

    save_line(
        "elapsed_time_s",
        "mag_total_uT",
        "Magnetic Field vs Time",
        "Elapsed Time (s)",
        "Magnetic Field (uT)",
        "magnetic_signal.png"
    )

    save_line(
        "elapsed_time_s",
        "pi_em_response",
        "PI-EM Response vs Time",
        "Elapsed Time (s)",
        "PI-EM Response",
        "pi_em_signal.png"
    )

    save_line(
        "elapsed_time_s",
        "acoustic_backscatter",
        "Acoustic Backscatter vs Time",
        "Elapsed Time (s)",
        "Backscatter",
        "acoustic_signal.png"
    )

    save_line(
        "elapsed_time_s",
        "fusion_confidence",
        "Sensor Fusion Confidence vs Time",
        "Elapsed Time (s)",
        "Fusion Confidence",
        "fusion_confidence.png"
    )

    save_line(
        "elapsed_time_s",
        "ai_confidence",
        "AI Confidence vs Time",
        "Elapsed Time (s)",
        "AI Confidence",
        "ai_confidence.png"
    )


    # ========================================================
    # TRAJECTORY
    # ========================================================

    if {
        "x_m",
        "y_m"
    }.issubset(df.columns):

        xy = df[
            ["x_m", "y_m"]
        ].copy()

        xy["x_m"] = pd.to_numeric(
            xy["x_m"],
            errors="coerce"
        )

        xy["y_m"] = pd.to_numeric(
            xy["y_m"],
            errors="coerce"
        )

        xy = xy.dropna()

        if not xy.empty:

            fig, ax = plt.subplots(
                figsize=(7, 7)
            )

            ax.plot(
                xy["x_m"],
                xy["y_m"],
                linewidth=1.0
            )

            ax.set_title(
                "AQUASENSE AUV Trajectory"
            )

            ax.set_xlabel(
                "X (m)"
            )

            ax.set_ylabel(
                "Y (m)"
            )

            ax.axis(
                "equal"
            )

            ax.grid(
                True,
                alpha=0.3
            )

            fig.tight_layout()

            fig.savefig(
                os.path.join(
                    plot_dir,
                    "trajectory_xy.png"
                ),
                dpi=160
            )

            plt.close(fig)


    # ========================================================
    # AI ANOMALY PLOT
    # ========================================================

    required = {
        "elapsed_time_s",
        "ai_confidence",
        "ai_prediction"
    }

    if required.issubset(df.columns):

        data = df[
            [
                "elapsed_time_s",
                "ai_confidence",
                "ai_prediction"
            ]
        ].copy()

        for column in data.columns:

            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

        data = data.dropna(
            subset=[
                "elapsed_time_s",
                "ai_confidence"
            ]
        )

        if not data.empty:

            fig, ax = plt.subplots(
                figsize=(10, 5.5)
            )

            ax.plot(
                data["elapsed_time_s"],
                data["ai_confidence"],
                label="AI confidence",
                linewidth=1.2
            )

            anomaly = data[
                data["ai_prediction"] < 0
            ]

            if not anomaly.empty:

                ax.scatter(
                    anomaly["elapsed_time_s"],
                    anomaly["ai_confidence"],
                    s=14,
                    label="AI anomaly"
                )

            ax.set_title(
                "AI Anomaly Detection"
            )

            ax.set_xlabel(
                "Elapsed Time (s)"
            )

            ax.set_ylabel(
                "AI Confidence"
            )

            ax.grid(
                True,
                alpha=0.3
            )

            ax.legend()

            fig.tight_layout()

            fig.savefig(
                os.path.join(
                    plot_dir,
                    "anomaly_detection.png"
                ),
                dpi=160
            )

            plt.close(fig)


    # ========================================================
    # SUMMARY
    # ========================================================

    duration = numeric(
        "elapsed_time_s"
    )

    depth = numeric(
        "depth_m"
    )

    standoff = numeric(
        "standoff_distance_m"
    )

    fusion = numeric(
        "fusion_confidence"
    )

    ai = numeric(
        "ai_confidence"
    )

    prediction = numeric(
        "ai_prediction"
    )

    lines = [

        "AQUASENSE MISSION SUMMARY",

        "=" * 60,

        f"Generated: "
        f"{datetime.now().isoformat(timespec='seconds')}",

        f"CSV: {csv_path}",

        f"Samples: {len(df)}",

    ]


    if not duration.empty:

        lines.append(
            f"Logged duration (s): "
            f"{duration.max():.2f}"
        )


    if not depth.empty:

        lines.append(
            f"Maximum depth (m): "
            f"{depth.max():.2f}"
        )


    if not standoff.empty:

        lines.append(
            f"Mean standoff (m): "
            f"{standoff.mean():.2f}"
        )

        lines.append(
            f"Minimum standoff (m): "
            f"{standoff.min():.2f}"
        )

        lines.append(
            f"Maximum standoff (m): "
            f"{standoff.max():.2f}"
        )


    if not fusion.empty:

        lines.append(
            f"Maximum fusion confidence: "
            f"{fusion.max():.4f}"
        )


    if not ai.empty:

        lines.append(
            f"Maximum AI confidence: "
            f"{ai.max():.4f}"
        )


    if not prediction.empty:

        lines.append(
            f"AI anomaly samples "
            f"(prediction < 0): "
            f"{int((prediction < 0).sum())}"
        )


    for column, title in [

        (
            "ai_status",
            "AI status counts"
        ),

        (
            "fusion_status",
            "Fusion status counts"
        ),

        (
            "mission_phase",
            "Mission phase counts"
        ),

    ]:

        if column in df.columns:

            lines.append(
                title + ":"
            )

            counts = (
                df[column]
                .fillna("UNKNOWN")
                .value_counts()
            )

            for label, count in counts.items():

                lines.append(
                    f"  {label}: "
                    f"{int(count)}"
                )


    lines.append(
        "=" * 60
    )


    timestamp = os.path.basename(
        csv_path
    ).replace(
        "aquasense_master_mission_",
        ""
    ).replace(
        ".csv",
        ""
    )

    summary_path = os.path.join(
        output_dir,
        f"mission_summary_{timestamp}.txt"
    )


    with open(
        summary_path,
        "w"
    ) as file:

        file.write(
            "\n".join(lines)
            +
            "\n"
        )


    print(
        "REPORT_READY"
    )

    print(
        f"CSV={csv_path}"
    )

    print(
        f"SUMMARY={summary_path}"
    )

    print(
        f"PLOTS={plot_dir}"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )

