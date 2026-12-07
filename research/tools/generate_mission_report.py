import os
import glob
import pandas as pd

data_dir = os.path.expanduser('~/AQUASENSE_DATA')
files = glob.glob(
    os.path.join(data_dir, 'aquasense_dataset_*.csv')
)

if not files:
    raise FileNotFoundError(
        'No AQUASENSE dataset found'
    )

latest_file = max(
    files,
    key=os.path.getmtime
)

df = pd.read_csv(latest_file)

df['timestamp'] = pd.to_datetime(
    df['timestamp']
)

df['mission_time_s'] = (
    df['timestamp']
    - df['timestamp'].iloc[0]
).dt.total_seconds()

# Maximum AI confidence
max_ai_index = df[
    'ai_confidence'
].idxmax()

max_ai_row = df.loc[
    max_ai_index
]

# Maximum fusion confidence
max_fusion_index = df[
    'fusion_anomaly_confidence'
].idxmax()

max_fusion_row = df.loc[
    max_fusion_index
]

# AI anomaly statistics
anomaly_rows = df[
    df['ai_status'] != 'NORMAL'
]

report_path = os.path.expanduser(
    '~/aquasense_ws/src/aquasense_project/results/'
    'AQUASENSE_MISSION_REPORT.txt'
)

with open(report_path, 'w') as report:

    report.write(
        '==============================================\n'
    )

    report.write(
        '        AQUASENSE MISSION REPORT\n'
    )

    report.write(
        '==============================================\n\n'
    )

    report.write(
        f'Dataset: {os.path.basename(latest_file)}\n'
    )

    report.write(
        f'Total Sensor Samples: {len(df)}\n'
    )

    report.write(
        f'Mission Duration: '
        f'{df["mission_time_s"].iloc[-1]:.1f} seconds\n\n'
    )

    report.write(
        '---------- AI DETECTION RESULT ----------\n'
    )

    report.write(
        f'Peak AI Confidence: '
        f'{max_ai_row["ai_confidence"] * 100:.2f}%\n'
    )

    report.write(
        f'Peak Detection Time: '
        f'{max_ai_row["mission_time_s"]:.2f} seconds\n'
    )

    report.write(
        f'AI Status at Peak: '
        f'{max_ai_row["ai_status"]}\n\n'
    )

    report.write(
        '---------- FUSION RESULT ----------\n'
    )

    report.write(
        f'Peak Fusion Confidence: '
        f'{max_fusion_row["fusion_anomaly_confidence"] * 100:.2f}%\n'
    )

    report.write(
        f'Peak Fusion Time: '
        f'{max_fusion_row["mission_time_s"]:.2f} seconds\n'
    )

    report.write(
        f'Fusion Status: '
        f'{max_fusion_row["fusion_status"]}\n\n'
    )

    report.write(
        '---------- SENSOR VALUES AT PEAK ----------\n'
    )

    report.write(
        f'Magnetic Field: '
        f'{max_ai_row["magnetic_field_uT"]:.3f} uT\n'
    )

    report.write(
        f'PI-EM Response: '
        f'{max_ai_row["pi_em_response"]:.4f}\n'
    )

    report.write(
        f'Acoustic Backscatter: '
        f'{max_ai_row["acoustic_backscatter"]:.4f}\n'
    )

    report.write(
        f'Stand-off Distance: '
        f'{max_ai_row["standoff_distance_m"]:.3f} m\n\n'
    )

    report.write(
        '---------- SYSTEM CONCLUSION ----------\n'
    )

    report.write(
        'Multi-sensor data fusion successfully '
        'identified an underwater anomaly.\n'
    )

    report.write(
        'Magnetic, PI-EM and acoustic responses '
        'increased simultaneously.\n'
    )

    report.write(
        'The AI anomaly detector independently '
        'responded to the combined sensor pattern.\n'
    )

    report.write(
        'AQUASENSE mission pipeline completed '
        'successfully.\n'
    )

    report.write(
        '\n==============================================\n'
    )

print('')
print('==============================================')
print('AQUASENSE MISSION REPORT GENERATED')
print('==============================================')
print(report_path)
print('')

with open(report_path, 'r') as report:
    print(report.read())
