import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

data_dir = os.path.expanduser('~/AQUASENSE_DATA')
files = glob.glob(os.path.join(data_dir, 'aquasense_dataset_*.csv'))

if not files:
    raise FileNotFoundError('No AQUASENSE dataset CSV files found')

latest_file = max(files, key=os.path.getmtime)

print(f'Using dataset: {latest_file}')

df = pd.read_csv(latest_file)

df['timestamp'] = pd.to_datetime(df['timestamp'])
df['time_s'] = (
    df['timestamp'] - df['timestamp'].iloc[0]
).dt.total_seconds()

fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=True)

# Magnetic field
axes[0].plot(
    df['time_s'],
    df['magnetic_field_uT']
)
axes[0].set_ylabel('Magnetic Field (uT)')
axes[0].set_title('AQUASENSE Mission Sensor and AI Analysis')
axes[0].grid(True)

# PI-EM response
axes[1].plot(
    df['time_s'],
    df['pi_em_response']
)
axes[1].set_ylabel('PI-EM Response')
axes[1].grid(True)

# Acoustic backscatter
axes[2].plot(
    df['time_s'],
    df['acoustic_backscatter']
)
axes[2].set_ylabel('Acoustic Backscatter')
axes[2].grid(True)

# AI confidence
axes[3].plot(
    df['time_s'],
    df['ai_confidence'] * 100
)
axes[3].set_ylabel('AI Confidence (%)')
axes[3].set_xlabel('Mission Time (seconds)')
axes[3].grid(True)

plt.tight_layout()

output_path = os.path.expanduser(
    '~/aquasense_ws/src/aquasense_project/results/aquasense_mission_analysis.png'
)

plt.savefig(
    output_path,
    dpi=300
)

print('')
print('==============================================')
print('AQUASENSE VISUALIZATION GENERATED SUCCESSFULLY')
print('==============================================')
print(output_path)

plt.show()
