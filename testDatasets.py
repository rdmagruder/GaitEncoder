# %% Imports
from utilsUniversalDatasets import makeDataset
import torch

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Parameters
batch_size = 64
time_steps = 24
chosen_angles = ['time', 'pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                 'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                 'subtalar_angle_ips', 'mtp_angle_ips', 'hip_flexion_contra', 'hip_adduction_contra',
                 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra', 'subtalar_angle_contra',
                 'mtp_angle_contra', 'lumbar_extension', 'lumbar_bending', 'lumbar_rotation', 'arm_flex_r',
                 'arm_add_r', 'arm_rot_r', 'elbow_flex_r', 'pro_sup_r', 'arm_flex_l', 'arm_add_l', 'arm_rot_l',
                 'elbow_flex_l', 'pro_sup_l', 'xAnkle_ips', 'yAnkle_ips', 'zAnkle_ips', 'xAnkle_contra', 'yAnkle_contra',
                 'zAnkle_contra']
numJoints = len(chosen_angles)
# Load all datasets using utilsUniversalDatasets
print("Loading datasets...")
dataset_paths = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\ScottNM_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_processed",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_processed",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_processed",
    r"C:\Users\MoBL2\DATA\CleanedStrides\ScottNM_processed",
    # r"C:\Users\MoBL2\DATA\ProcessedStrides\Boari_processed",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Niu_processed",
    r"C:\Users\MoBL2\DATA\CleanedStrides\OA_GaitRetraining_processed"
]
hipOA_split_ratio = (0.70, 0.15)
dataset_split_ratios = [ # Each ratio must sum to 0.85 + training (0.15) = 1
    hipOA_split_ratio,
    # (0.7, 0.15),
    # (0.7, 0.15),
    # (0.7, 0.15),
    # (0.7, 0.15),
    # (0.7, 0.15),
    # (0.7, 0.15),
    # (0.7, 0.15),
    # (0.7, 0.15),
    # (0.7, 0.15),
    # (0.7, 0.15),
]
train_loader, val_loader, test_loader = makeDataset(dataset_paths, chosen_angles, batch_size=batch_size)
input_dim = numJoints * time_steps