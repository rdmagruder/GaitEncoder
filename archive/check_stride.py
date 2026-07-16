import pandas as pd
import matplotlib.pyplot as plt
import os

# Path to the CSV file
folder_path = r'C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_healthy\P123_413'
# folder_path = r'C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_healthy\P009_453'
# folder_path = r'C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_healthy\SUBJ15'
filename = [f for f in os.listdir(folder_path) if f.endswith('_Dataframe.csv')][0]
file_path = os.path.join(folder_path, filename)

# Load the CSV
df = pd.read_csv(file_path)

# Identify columns
ipsi_col = 'knee_angle_ips'
contra_col = next((col for col in df.columns if 'knee_angle_contra' in col), None)

if contra_col is None:
    raise ValueError("Could not find contralateral knee angle column.")

# Determine number of strides
stride_length = 24
n_strides = len(df) // stride_length

# Create subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

# Plot ipsilateral
for i in range(n_strides):
    start = i * stride_length
    end = start + stride_length
    axes[0].plot(df[ipsi_col].iloc[start:end].values, alpha=0.6, label=f'Stride {i+1}')
axes[0].set_title('Knee Angle - Ipsilateral')
axes[0].set_xlabel('Frame')
axes[0].set_ylabel('Angle (deg)')

# Plot contralateral
for i in range(n_strides):
    start = i * stride_length
    end = start + stride_length
    axes[1].plot(df[contra_col].iloc[start:end].values, alpha=0.6, label=f'Stride {i+1}')
axes[1].set_title('Knee Angle - Contralateral')
axes[1].set_xlabel('Frame')

plt.tight_layout()
plt.show()
