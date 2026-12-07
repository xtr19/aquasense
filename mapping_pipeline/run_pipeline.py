#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INCOMING = ROOT / "data" / "incoming"
OUTPUTS = ROOT / "data" / "outputs"

SENSOR_FEATURES = [
    "mag_x_uT",
    "mag_y_uT",
    "mag_z_uT",
    "mag_total_uT",
    "mag_anomaly_uT",
    "mag_gradient",
    "pi_em_response",
    "acoustic_amplitude",
    "acoustic_backscatter",
    "signal_energy",
    "signal_rms",
    "dominant_frequency_hz",
    "snr_db",
    "noise_level",
]

# Never use these as raw ML inputs.
LEAKAGE_OR_DERIVED = {
    "target_distance_m",
    "target_present",
    "target_id",
    "ai_prediction",
    "ai_confidence",
    "ai_raw_score",
    "ai_standoff_m",
    "ai_magnetic_feature",
    "ai_acoustic_feature",
    "ai_pi_em_feature",
    "magnetic_score",
    "pi_em_score",
    "acoustic_score",
    "fusion_confidence",
    "fusion_status",
    "ai_status",
    "status",
    "echo_time_ms",
}


def choose_dataset(cli_dataset):

    if cli_dataset:

        path = Path(cli_dataset).expanduser().resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        return path

    files = sorted(
        INCOMING.glob("*.csv")
    )

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {INCOMING}"
        )

    print()
    print("=" * 78)
    print("              AQUASENSE DATASET SELECTOR")
    print("=" * 78)

    for i, path in enumerate(files, 1):

        print(
            f"{i}. {path.name}"
        )

    print("=" * 78)

    while True:

        try:

            choice = int(
                input("Select dataset: ")
            )

            if 1 <= choice <= len(files):

                return files[choice - 1]

        except ValueError:
            pass

        print(
            "Invalid selection. Enter the dataset number."
        )


def prepare_dataset(df):

    work = df.copy()

    report = {}

    # ---------------------------------------------------------
    # Convert known numerical fields
    # ---------------------------------------------------------

    numerical = set(
        SENSOR_FEATURES
        + [
            "x_m",
            "y_m",
            "world_z_m",
            "depth_m",
            "target_distance_m",
        ]
    )

    for column in numerical:

        if column in work.columns:

            work[column] = pd.to_numeric(
                work[column],
                errors="coerce",
            )

    # ---------------------------------------------------------
    # Automatically repair depth
    # ---------------------------------------------------------

    if "world_z_m" in work.columns:

        world_z = pd.to_numeric(
            work["world_z_m"],
            errors="coerce",
        )

        if "depth_m" not in work.columns:

            work["depth_m"] = -world_z

            report["depth_action"] = (
                "created_from_world_z"
            )

        else:

            depth = pd.to_numeric(
                work["depth_m"],
                errors="coerce",
            )

            valid = (
                world_z.notna()
                & depth.notna()
            )

            if valid.sum() > 0:

                error = (
                    depth[valid]
                    + world_z[valid]
                ).abs()

                inconsistent = (
                    error.mean() > 0.05
                    or error.median() > 0.01
                )

            else:

                inconsistent = True

            if inconsistent:

                work["depth_m"] = -world_z

                report["depth_action"] = (
                    "replaced_from_world_z"
                )

            else:

                report["depth_action"] = (
                    "kept_existing_depth"
                )

    # ---------------------------------------------------------
    # Detect explicit supervised target
    # ---------------------------------------------------------

    target_candidates = [
        "target_present",
        "target_label",
        "label",
        "is_target",
    ]

    target = None

    for column in target_candidates:

        if column in work.columns:

            values = work[column].dropna()

            if (
                len(values) >= 20
                and values.nunique() >= 2
            ):

                target = column
                break

    report["target_column"] = target

    report["supervised_target_available"] = (
        target is not None
    )

    # ---------------------------------------------------------
    # Automatic sensor feature selection
    # ---------------------------------------------------------

    features = []

    for column in SENSOR_FEATURES:

        if column not in work.columns:
            continue

        if column in LEAKAGE_OR_DERIVED:
            continue

        values = pd.to_numeric(
            work[column],
            errors="coerce",
        )

        if values.notna().sum() == 0:
            continue

        if values.nunique(dropna=True) <= 1:
            continue

        features.append(column)

    # ---------------------------------------------------------
    # Remove exact duplicate features
    # ---------------------------------------------------------

    duplicate_features = []

    for i, first in enumerate(features):

        a = pd.to_numeric(
            work[first],
            errors="coerce",
        )

        for second in features[i + 1:]:

            b = pd.to_numeric(
                work[second],
                errors="coerce",
            )

            valid = (
                a.notna()
                & b.notna()
            )

            if valid.sum() < 20:
                continue

            if np.allclose(
                a[valid],
                b[valid],
                rtol=1e-10,
                atol=1e-10,
            ):

                duplicate_features.append(
                    second
                )

    features = [
        f
        for f in features
        if f not in duplicate_features
    ]

    report["selected_features"] = features

    report["removed_duplicate_features"] = (
        duplicate_features
    )

    report["removed_leakage_fields"] = sorted(
        [
            c
            for c in LEAKAGE_OR_DERIVED
            if c in work.columns
        ]
    )

    # ---------------------------------------------------------
    # Remove rows missing required mapping/features
    # ---------------------------------------------------------

    required = list(features)

    for column in [
        "x_m",
        "y_m",
        "world_z_m",
        "depth_m",
    ]:

        if column in work.columns:
            required.append(column)

    if target:

        required.append(target)

    required = list(
        dict.fromkeys(required)
    )

    clean = work.dropna(
        subset=required
    ).copy()

    report["input_rows"] = int(
        len(df)
    )

    report["clean_rows"] = int(
        len(clean)
    )

    report["removed_rows"] = int(
        len(df) - len(clean)
    )

    return clean, features, report


def run_anomaly_detection(
    df,
    features,
    output_directory,
):

    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    X = df[features].copy()

    X = X.apply(
        pd.to_numeric,
        errors="coerce",
    )

    imputer = SimpleImputer(
        strategy="median"
    )

    X = imputer.fit_transform(X)

    scaler = StandardScaler()

    X = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )

    prediction = model.fit_predict(
        X
    )

    score = -model.score_samples(
        X
    )

    result = df.copy()

    result["anomaly_score"] = score

    result["anomaly_prediction"] = np.where(
        prediction == -1,
        1,
        0,
    )

    prediction_file = (
        output_directory
        / "anomaly_predictions.csv"
    )

    result.to_csv(
        prediction_file,
        index=False,
    )

    return result, {
        "mode": "unsupervised",
        "model": "IsolationForest",
        "prediction_file": str(
            prediction_file
        ),
        "anomalies": int(
            (prediction == -1).sum()
        ),
        "normal": int(
            (prediction == 1).sum()
        ),
    }


def run_supervised(
    df,
    features,
    target,
    output_directory,
):

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    from xgboost import XGBClassifier

    import joblib

    X = df[features].copy()

    X = X.apply(
        pd.to_numeric,
        errors="coerce",
    )

    y = df[target].astype(str)

    encoder = LabelEncoder()

    y = encoder.fit_transform(y)

    imputer = SimpleImputer(
        strategy="median"
    )

    X = imputer.fit_transform(X)

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y,
        )
    )

    rf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    rf.fit(
        X_train,
        y_train,
    )

    rf_prediction = rf.predict(
        X_test
    )

    if len(encoder.classes_) == 2:

        objective = "binary:logistic"

    else:

        objective = "multi:softprob"

    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective=objective,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    xgb.fit(
        X_train,
        y_train,
    )

    xgb_prediction = xgb.predict(
        X_test
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        rf,
        output_directory
        / "random_forest.joblib",
    )

    joblib.dump(
        xgb,
        output_directory
        / "xgboost.joblib",
    )

    joblib.dump(
        encoder,
        output_directory
        / "label_encoder.joblib",
    )

    predictions = pd.DataFrame(
        {
            "actual": encoder.inverse_transform(
                y_test
            ),
            "random_forest": encoder.inverse_transform(
                rf_prediction
            ),
            "xgboost": encoder.inverse_transform(
                xgb_prediction
            ),
        }
    )

    prediction_file = (
        output_directory
        / "test_predictions.csv"
    )

    predictions.to_csv(
        prediction_file,
        index=False,
    )

    return {
        "mode": "supervised",
        "target": target,
        "classes": encoder.classes_.tolist(),
        "random_forest_accuracy": float(
            accuracy_score(
                y_test,
                rf_prediction,
            )
        ),
        "xgboost_accuracy": float(
            accuracy_score(
                y_test,
                xgb_prediction,
            )
        ),
        "prediction_file": str(
            prediction_file
        ),
    }


def create_spatial_output(
    result,
    output_directory,
):

    required = [
        "x_m",
        "y_m",
    ]

    if not all(
        column in result.columns
        for column in required
    ):

        return {
            "spatial_mapping": "skipped"
        }

    columns = [
        c
        for c in [
            "x_m",
            "y_m",
            "world_z_m",
            "depth_m",
            "anomaly_score",
            "anomaly_prediction",
        ]
        if c in result.columns
    ]

    spatial = result[columns].copy()

    spatial_file = (
        output_directory
        / "spatial_map.csv"
    )

    spatial.to_csv(
        spatial_file,
        index=False,
    )

    return {
        "spatial_mapping": "created",
        "spatial_file": str(
            spatial_file
        ),
        "spatial_rows": int(
            len(spatial)
        ),
    }


def main():

    parser = argparse.ArgumentParser(
        description=(
            "AQUASENSE automatic "
            "dataset/ML pipeline"
        )
    )

    parser.add_argument(
        "--dataset",
        help=(
            "CSV dataset path. "
            "If omitted, a selector appears."
        ),
    )

    args = parser.parse_args()

    dataset = choose_dataset(
        args.dataset
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_directory = (
        OUTPUTS
        / f"run_{timestamp}_{dataset.stem}"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("=" * 78)
    print("             AQUASENSE AUTOMATIC PIPELINE")
    print("=" * 78)
    print(
        "Dataset:",
        dataset,
    )
    print(
        "Output :",
        output_directory,
    )

    df = pd.read_csv(
        dataset
    )

    clean, features, report = (
        prepare_dataset(df)
    )

    cleaned_file = (
        output_directory
        / "cleaned_dataset.csv"
    )

    clean.to_csv(
        cleaned_file,
        index=False,
    )

    print()
    print(
        "Rows:",
        len(df),
        "->",
        len(clean),
    )

    print(
        "Depth:",
        report.get(
            "depth_action",
            "unknown",
        ),
    )

    print(
        "Features:",
        ", ".join(features),
    )

    if not features:

        print()
        print(
            "ERROR: No usable sensor features."
        )

        return 2

    # ---------------------------------------------------------
    # Automatic ML mode
    # ---------------------------------------------------------

    if report[
        "supervised_target_available"
    ]:

        print()
        print(
            "MODE: SUPERVISED"
        )

        result = run_supervised(
            clean,
            features,
            report["target_column"],
            output_directory
            / "models",
        )

        prediction_file = Path(
            result["prediction_file"]
        )

        print(
            "Random Forest accuracy:",
            f"{result['random_forest_accuracy']:.4f}",
        )

        print(
            "XGBoost accuracy:",
            f"{result['xgboost_accuracy']:.4f}",
        )

    else:

        print()
        print(
            "MODE: UNSUPERVISED"
        )

        print(
            "No explicit supervised target found."
        )

        result, anomaly_info = (
            run_anomaly_detection(
                clean,
                features,
                output_directory,
            )
        )

        prediction_file = Path(
            anomaly_info["prediction_file"]
        )

        result = anomaly_info

        print(
            "IsolationForest anomalies:",
            anomaly_info["anomalies"],
        )

    # ---------------------------------------------------------
    # Spatial mapping output
    # ---------------------------------------------------------

    prediction_df = pd.read_csv(
        prediction_file
    )

    spatial_info = create_spatial_output(
        prediction_df,
        output_directory,
    )

    report.update(
        result
    )

    report.update(
        spatial_info
    )

    report_file = (
        output_directory
        / "pipeline_report.json"
    )

    with open(
        report_file,
        "w",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            default=str,
        )

    print()
    print("=" * 78)
    print("                 PIPELINE COMPLETE")
    print("=" * 78)
    print(
        "Results:",
        output_directory,
    )
    print(
        "Clean dataset:",
        cleaned_file,
    )
    print(
        "Report:",
        report_file,
    )
    print("=" * 78)
    print()

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
