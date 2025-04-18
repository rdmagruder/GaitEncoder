# %% Imports
from soupsieve.util import lower

from utilsUniversalDatasets import makeDataset, makeDataset_no_split
import torch
import utilsGDI as uGDI

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Parameters
batch_size = 64
time_steps = 24
all_angles = ['time', 'pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                 'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                 'subtalar_angle_ips', 'mtp_angle_ips', 'hip_flexion_contra', 'hip_adduction_contra',
                 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra', 'subtalar_angle_contra',
                 'mtp_angle_contra', 'lumbar_extension', 'lumbar_bending', 'lumbar_rotation', 'arm_flex_r',
                 'arm_add_r', 'arm_rot_r', 'elbow_flex_r', 'pro_sup_r', 'arm_flex_l', 'arm_add_l', 'arm_rot_l',
                 'elbow_flex_l', 'pro_sup_l', 'xAnkle_ips', 'yAnkle_ips', 'zAnkle_ips', 'xAnkle_contra', 'yAnkle_contra',
                 'zAnkle_contra']
whole_body_angles = ['time', 'pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                 'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                 'hip_flexion_contra', 'hip_adduction_contra',  'hip_rotation_contra', 'knee_angle_contra', 
                 'ankle_angle_contra', 'lumbar_extension', 'lumbar_bending', 'lumbar_rotation', 'arm_flex_r',
                 'arm_add_r', 'arm_rot_r', 'elbow_flex_r', 'pro_sup_r', 'arm_flex_l', 'arm_add_l', 'arm_rot_l',
                 'elbow_flex_l', 'pro_sup_l']
lower_body_angles = ['pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                    'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                    'hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra']

# Load all datasets using utilsUniversalDatasets
print("Loading datasets...")
healthy_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\ScottNM_processed_healthy",
]
parkinson_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\Boari_processed"
OpenCap_dataset = [r"C:\Users\MoBL2\DATA\CleanedStrides\ScottNM_processed_healthy"]
NM_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\ScottNM_processed"

allTraining_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\ScottNM_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_processed", # Hip OA dataset
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_processed",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_processed",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Niu_processed",
    r"C:\Users\MoBL2\DATA\CleanedStrides\OA_GaitRetraining_processed"
]
healthy_dataset_split_ratios = [ # Each ratio must sum to 0.85 + training (0.15) = 1
    .7,
    .7,
    .7,
    .7
]
# train_loader, val_loader, test_loader = makeDataset(dataset_paths, all_angles, batch_size=batch_size, multiple_split_ratios=dataset_split_ratios)
train_loader_healthy, val_loader_healthy, test_loader_healthy = makeDataset(healthy_datasets, all_angles, batch_size=batch_size, multiple_split_ratios=healthy_dataset_split_ratios)
train_loader_all, val_loader_all, test_loader_all = makeDataset(allTraining_datasets, all_angles, batch_size=batch_size)
loader_parkinson = makeDataset_no_split(parkinson_dataset, all_angles)
train_loader_OpenCap, val_loader_OpenCap, test_loader_OpenCap = makeDataset(OpenCap_dataset, all_angles, batch_size=batch_size)
loader_NM = makeDataset_no_split(NM_dataset, all_angles)
print()



# %% Train GDI model of healthy datasets
# Determine GDI reconstruction MAE
top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_healthy, all_angles, lower_body_angles, num_vectors=15)

train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, lower_body_angles)
val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, lower_body_angles)
test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, lower_body_angles)

train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

print()
print("GDI trained with Healthy datasets:")
print("Healthy GDI Reconstruction MAE")
print(f"Training MAE: {train_mae:.3f} degrees")
print(f"Validation MAE: {val_mae:.3f} degrees")
print(f"Test MAE: {test_mae:.3f} degrees")
print()

parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, lower_body_angles)
parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")

OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_OpenCap, all_angles, lower_body_angles)
OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")

NM_original, NM_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_NM, all_angles, lower_body_angles)
NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")

# Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
print()
num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
for num_vectors in num_eigenvectors:
    top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_healthy, all_angles, lower_body_angles, num_vectors=num_vectors)

    train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, lower_body_angles)
    val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, lower_body_angles)
    test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, lower_body_angles)

    test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

    parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, lower_body_angles)
    parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)

    # Print number of eigenvectors, test MAE, and Parkinson's MAE
    print(f"Number of eigenvectors: {num_vectors}, Test MAE: {test_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")



# %% Train GDI model of all datasets
# Determine GDI reconstruction MAE
top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_all, all_angles, lower_body_angles, num_vectors=15)

train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, lower_body_angles)
val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, lower_body_angles)
test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, lower_body_angles)

train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

print()
print("GDI trained with all datasets:")
print("Healthy GDI Reconstruction MAE")
print(f"Training MAE: {train_mae:.3f} degrees")
print(f"Validation MAE: {val_mae:.3f} degrees")
print(f"Test MAE: {test_mae:.3f} degrees")
print()

parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, lower_body_angles)
parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")

OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_OpenCap, all_angles, lower_body_angles)
OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")

NM_original, NM_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_NM, all_angles, lower_body_angles)
NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")

# Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
print()
num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
for num_vectors in num_eigenvectors:
    top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_all, all_angles, lower_body_angles, num_vectors=num_vectors)

    train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, lower_body_angles)
    val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, lower_body_angles)
    test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, lower_body_angles)

    test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

    parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, lower_body_angles)
    parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)

    # Print number of eigenvectors, test MAE, and Parkinson's MAE
    print(f"Number of eigenvectors: {num_vectors}, Test MAE: {test_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")

# %% Train GDI model of healthy datasets with whole body angles
# Determine GDI reconstruction MAE
top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_healthy, all_angles, whole_body_angles, num_vectors=15)

train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)

train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

print()
print("GDI trained with Healthy datasets (Whole body angles):")
print("Healthy GDI Reconstruction MAE")
print(f"Training MAE: {train_mae:.3f} degrees")
print(f"Validation MAE: {val_mae:.3f} degrees")
print(f"Test MAE: {test_mae:.3f} degrees")
print()

parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")

OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_OpenCap, all_angles, whole_body_angles)
OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")

NM_original, NM_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_NM, all_angles, whole_body_angles)
NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")

# Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
print()
num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
for num_vectors in num_eigenvectors:
    top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_healthy, all_angles, whole_body_angles, num_vectors=num_vectors)

    train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
    val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
    test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)

    test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

    parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
    parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)

    # Print number of eigenvectors, test MAE, and Parkinson's MAE
    print(f"Number of eigenvectors: {num_vectors}, Test MAE: {test_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")

# %% Train GDI model of all datasets with whole body angles
# Determine GDI reconstruction MAE
top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_all, all_angles, whole_body_angles, num_vectors=15)

train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)

train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

print()
print("GDI trained with all datasets (Whole body angles):")
print("Healthy GDI Reconstruction MAE")
print(f"Training MAE: {train_mae:.3f} degrees")
print(f"Validation MAE: {val_mae:.3f} degrees")
print(f"Test MAE: {test_mae:.3f} degrees")
print()

parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")

OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_OpenCap, all_angles, whole_body_angles)
OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")

NM_original, NM_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_NM, all_angles, whole_body_angles)
NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")

# Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
print()
num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
for num_vectors in num_eigenvectors:
    top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_all, all_angles, whole_body_angles, num_vectors=num_vectors)

    train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
    val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
    test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)

    test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

    parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
    parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)

    # Print number of eigenvectors, test MAE, and Parkinson's MAE
    print(f"Number of eigenvectors: {num_vectors}, Test MAE: {test_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")

# %% Train GDI model of OpenCap dataset with lower body angles
# Determine GDI reconstruction MAE
top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_OpenCap, all_angles, lower_body_angles, num_vectors=15)

train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, lower_body_angles)
val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, lower_body_angles)
test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, lower_body_angles)

train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

print()
print("GDI trained with OpenCap dataset (Lower body angles):")
print("Healthy GDI Reconstruction MAE")
print(f"Training MAE: {train_mae:.3f} degrees")
print(f"Validation MAE: {val_mae:.3f} degrees")
print(f"Test MAE: {test_mae:.3f} degrees")
print()

parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, lower_body_angles)
parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")

OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_OpenCap, all_angles, lower_body_angles)
OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")

NM_original, NM_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_NM, all_angles, lower_body_angles)
NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")

# Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
print()
num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
for num_vectors in num_eigenvectors:
    top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_OpenCap, all_angles, lower_body_angles, num_vectors=num_vectors)

    train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, lower_body_angles)
    val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, lower_body_angles)
    test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, lower_body_angles)

    test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

    parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, lower_body_angles)
    parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)

    # Print number of eigenvectors, test MAE, and Parkinson's MAE
    print(f"Number of eigenvectors: {num_vectors}, Test MAE: {test_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")

# %% Train GDI model of OpenCap dataset with whole body angles
# Determine GDI reconstruction MAE
top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_OpenCap, all_angles, whole_body_angles, num_vectors=15)

train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)

train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

print()
print("GDI trained with OpenCap dataset (Whole body angles):")
print("Healthy GDI Reconstruction MAE")
print(f"Training MAE: {train_mae:.3f} degrees")
print(f"Validation MAE: {val_mae:.3f} degrees")
print(f"Test MAE: {test_mae:.3f} degrees")
print()

parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")

OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_OpenCap, all_angles, whole_body_angles)
OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")

NM_original, NM_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_NM, all_angles, whole_body_angles)
NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")

# Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
print()
num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
for num_vectors in num_eigenvectors:
    top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_OpenCap, all_angles, whole_body_angles, num_vectors=num_vectors)

    train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
    val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
    test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)

    test_mae = uGDI.calculate_mae(test_original, test_reconstructed)

    parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
    parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)

    # Print number of eigenvectors, test MAE, and Parkinson's MAE
    print(f"Number of eigenvectors: {num_vectors}, Test MAE: {test_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")

