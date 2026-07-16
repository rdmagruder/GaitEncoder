# %% Imports
from soupsieve.util import lower

from utilsUniversalDatasets import makeDataset, makeDataset_no_split
import torch
import utilsGDI as uGDI
import utilsSurgery as uSurgery
import utilsModels as uModels
import numpy as np
import torch.nn.functional as F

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
                 'mtp_angle_contra', 'lumbar_extension', 'lumbar_bending', 'lumbar_rotation', 'arm_flex_ips',
                 'arm_add_ips', 'arm_rot_ips', 'elbow_flex_ips', 'pro_sup_ips', 'arm_flex_contra', 'arm_add_contra', 'arm_rot_contra',
                 'elbow_flex_contra', 'pro_sup_contra', 'xAnkle_ips', 'yAnkle_ips', 'zAnkle_ips', 'xAnkle_contra', 'yAnkle_contra',
                 'zAnkle_contra']
whole_body_angles = ['time', 'pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                 'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                 'hip_flexion_contra', 'hip_adduction_contra',  'hip_rotation_contra', 'knee_angle_contra',
                 'ankle_angle_contra', 'lumbar_extension', 'lumbar_bending', 'lumbar_rotation', 'arm_flex_ips',
                 'arm_add_ips', 'arm_rot_ips', 'elbow_flex_ips', 'pro_sup_ips', 'arm_flex_contra', 'arm_add_contra', 'arm_rot_contra',
                 'elbow_flex_contra', 'pro_sup_contra',] # does not have subtalar and MTP
lower_body_angles = ['pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                    'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                    'hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra'] # does not have subtalar and MTP
analysis_angles = whole_body_angles

# Load all datasets using utilsUniversalDatasets
print("Loading datasets...")
training_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_HOA",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_stroke",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_CP",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Niu_elderly",
    r"C:\Users\MoBL2\DATA\CleanedStrides\GaitRetraining_KOA"
]
healthy_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_healthy"
]
HOA_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_HOA"
]
OpenCap_healthy_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_healthy"
]
# Datasets without training splits
NM_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_NM"
PD_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\Boari_PD"

# Load datasets
train_loader, val_loader = makeDataset(training_datasets, analysis_angles, batch_size=batch_size)
train_loader_healthy, val_loader_healthy = makeDataset(healthy_datasets, analysis_angles, batch_size=batch_size)
train_loader_HOA, val_loader_HOA = makeDataset(HOA_datasets, lower_body_angles, batch_size=batch_size)
train_loader_OpenCap, val_loader_OpenCap = makeDataset(OpenCap_healthy_datasets, analysis_angles, batch_size=batch_size)

# Load datasets without splits
loader_NM = makeDataset_no_split(NM_dataset, analysis_angles)
loader_parkinson = makeDataset_no_split(PD_dataset, analysis_angles)

print()

_, surgical_train_avg_pre, surgical_train_avg_post = uSurgery.compute_surgical_effect(train_loader_HOA)
_, surgical_val_avg_pre, surgical_val_avg_post = uSurgery.compute_surgical_effect(val_loader_HOA)

def mean_se(rmse_dict):
    values = np.array(list(rmse_dict.values()))
    mean = np.mean(values)
    se = np.std(values, ddof=1) / np.sqrt(len(values))  # Standard error
    return mean, se

# %% Function for evaluating GDI
def evaluate_gdi_with_svd_excel(
    train_loader,
    val_loader,
    loaders_to_evaluate,
    surgical_train_avg_pre=None,
    surgical_train_avg_post=None,
    surgical_val_avg_pre=None,
    surgical_val_avg_post=None,
    train_name="Train",
    joint_subset_name="Subset",
    all_joints=None,
    selected_joints=None,
    device=device,
    zTransistor_model_class=None,
    train_zTransistor=False,
    num_vectors_main=15,
    num_eigenvectors_list=[3, 5, 8, 12, 15, 20, 25, 40],
    save_path="GDI_SVD_Evaluation.xlsx"
):
    import pandas as pd

    main_records = []
    val_sweep_records = []
    pd_sweep_records = []

    ### === MAIN COMPONENTS (15 or 20) === ###
    components_main, _ = uGDI.get_top_eigenvectors(train_loader, all_joints, selected_joints, num_vectors=num_vectors_main)

    for label, loader in {
        f"{train_name}": train_loader,
        "Validation": val_loader,
        **loaders_to_evaluate
    }.items():
        orig, recon = uGDI.reconstruct_time_series(components_main, loader, all_joints, selected_joints)
        mae = uGDI.calculate_mae(orig, recon)

        main_records.append({
            "Train Set": train_name,
            "Joint Subset": joint_subset_name,
            "# Eigenvectors": num_vectors_main,
            "Condition": label,
            "MAE": mae
        })

    if train_zTransistor and surgical_train_avg_pre is not None:
        zTransistor = zTransistor_model_class(num_vectors_main, hidden_layers=[32], dropout=0.1).to(device)
        zTransistor_optimizer = torch.optim.Adam(zTransistor.parameters(), lr=1e-3)

        zTransistor = uSurgery.predict_recon_SVD(
            zTransistor, zTransistor_optimizer, components_main,
            surgical_train_avg_pre, surgical_train_avg_post,
            device, epochs=64, all_joints=all_joints, desired_joints=selected_joints
        )

        _, SVD_mae_train = uSurgery.evaluate_model_SVD(
            zTransistor, components_main, surgical_train_avg_pre, surgical_train_avg_post,
            device, all_joints, selected_joints
        )
        _, SVD_mae_val = uSurgery.evaluate_model_SVD(
            zTransistor, components_main, surgical_val_avg_pre, surgical_val_avg_post,
            device, all_joints, selected_joints
        )

        SVD_mean_train, SVD_se_train = mean_se(SVD_mae_train)
        SVD_mean_val, SVD_se_val = mean_se(SVD_mae_val)

        main_records.extend([
            {
                "Train Set": train_name,
                "Joint Subset": joint_subset_name,
                "# Eigenvectors": num_vectors_main,
                "Condition": "Surgical Train",
                "MAE": SVD_mean_train,
                "SE": SVD_se_train
            },
            {
                "Train Set": train_name,
                "Joint Subset": joint_subset_name,
                "# Eigenvectors": num_vectors_main,
                "Condition": "Surgical Val",
                "MAE": SVD_mean_val,
                "SE": SVD_se_val
            }
        ])

    ### === SWEEP: Only Healthy Val + Parkinson's === ###
    for num_vectors in num_eigenvectors_list:
        components, _ = uGDI.get_top_eigenvectors(train_loader, all_joints, selected_joints, num_vectors=num_vectors)

        val_orig, val_recon = uGDI.reconstruct_time_series(components, val_loader, all_joints, selected_joints)
        val_mae = uGDI.calculate_mae(val_orig, val_recon)
        val_sweep_records.append({
            "Train Set": train_name,
            "Joint Subset": joint_subset_name,
            "# Eigenvectors": num_vectors,
            "Condition": "Validation",
            "MAE": val_mae
        })

        pd_loader = loaders_to_evaluate.get("Parkinson's")
        if pd_loader is not None:
            pd_orig, pd_recon = uGDI.reconstruct_time_series(components, pd_loader, all_joints, selected_joints)
            pd_mae = uGDI.calculate_mae(pd_orig, pd_recon)
            pd_sweep_records.append({
                "Train Set": train_name,
                "Joint Subset": joint_subset_name,
                "# Eigenvectors": num_vectors,
                "Condition": "Parkinson's",
                "MAE": pd_mae
            })

    # Convert to DataFrames
    df_main = pd.DataFrame(main_records)
    df_val_sweep = pd.DataFrame(val_sweep_records)
    df_pd_sweep = pd.DataFrame(pd_sweep_records)

    # Pivot for sheets 2 & 3
    df_val_pivot = df_val_sweep.pivot_table(
        index=["Train Set", "Joint Subset"],
        columns="# Eigenvectors",
        values="MAE"
    ).reset_index()

    df_pd_pivot = df_pd_sweep.pivot_table(
        index=["Train Set", "Joint Subset"],
        columns="# Eigenvectors",
        values="MAE"
    ).reset_index()

    # Save to Excel
    with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
        df_main.to_excel(writer, sheet_name='Main Analysis', index=False)
        df_val_pivot.to_excel(writer, sheet_name='Validation MAE by Dim', index=False)
        df_pd_pivot.to_excel(writer, sheet_name='Parkinsons MAE by Dim', index=False)

    print(f"\n✅ Results saved to {save_path}")





# %% Healthy, lower body angles
evaluate_gdi_with_svd_excel(
    train_loader=train_loader_healthy,
    val_loader=val_loader_healthy,
    loaders_to_evaluate={
        "Parkinson's": loader_parkinson,
        "OpenCap": val_loader_OpenCap,
        "ScottNM": loader_NM
    },
    surgical_train_avg_pre=surgical_train_avg_pre,
    surgical_train_avg_post=surgical_train_avg_post,
    surgical_val_avg_pre=surgical_val_avg_pre,
    surgical_val_avg_post=surgical_val_avg_post,
    train_name="Healthy",
    joint_subset_name="Whole Body",
    all_joints=all_angles,
    selected_joints=whole_body_angles,
    device=device,
    zTransistor_model_class=uModels.Z_to_Zprime,
    train_zTransistor=True,
    num_vectors_main=20,  # Default main model
    num_eigenvectors_list=[3, 5, 8, 12, 15, 20, 25, 40],
    save_path="GDI_SVD.xlsx"
)

# # %% Healthy, whole body angles
# evaluate_gdi_with_svd_excel(
#     train_loader=train_loader_healthy,
#     val_loader=val_loader_healthy,
#     loaders_to_evaluate={
#         "Parkinson's": loader_parkinson,
#         "OpenCap": val_loader_OpenCap,
#         "ScottNM": loader_NM
#     },
#     surgical_train_avg_pre=surgical_train_avg_pre,
#     surgical_train_avg_post=surgical_train_avg_post,
#     surgical_val_avg_pre=surgical_val_avg_pre,
#     surgical_val_avg_post=surgical_val_avg_post,
#     train_name="Healthy",
#     joint_subset_name="Whole Body",
#     all_joints=all_angles,
#     selected_joints=whole_body_angles,
#     device=device,
#     zTransistor_model_class=uModels.Z_to_Zprime,
#     train_zTransistor=True,
#     num_vectors_main=15,  # Default main model
#     num_eigenvectors_list=[3, 5, 8, 12, 15, 20, 25, 40],
#     save_path="GDI_SVD.xlsx"
# )
#
# # %% Train GDI model of healthy datasets
# # Determine GDI reconstruction MAE
# components, singular_values = uGDI.get_top_eigenvectors(train_loader_healthy, all_angles, lower_body_angles, num_vectors=15)
#
# train_original, train_reconstructed = uGDI.reconstruct_time_series(components, train_loader_healthy, all_angles, lower_body_angles)
# val_original, val_reconstructed = uGDI.reconstruct_time_series(components, val_loader_healthy, all_angles, lower_body_angles)
#
# train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
# val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
#
# print()
# print("GDI trained with Healthy datasets:")
# print("Healthy GDI Reconstruction MAE")
# print(f"Training MAE: {train_mae:.3f} degrees")
# print(f"Validation MAE: {val_mae:.3f} degrees")
# print()
#
# parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(components, loader_parkinson, all_angles, lower_body_angles)
# parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
# print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")
#
# OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(components, val_loader_OpenCap, all_angles, lower_body_angles)
# OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
# print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")
#
# NM_original, NM_reconstructed = uGDI.reconstruct_time_series(components, loader_NM, all_angles, lower_body_angles)
# NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
# print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")
#
# zTransistor = uModels.Z_to_Zprime(15, hidden_layers=[32], dropout=0.1).to(device)
# zTransistor_optimizer = torch.optim.Adam(zTransistor.parameters(), lr=1e-3)
# zTransistor = uSurgery.predict_recon_SVD(zTransistor, zTransistor_optimizer, components, surgical_train_avg_pre, surgical_train_avg_post, device, 64, all_angles, lower_body_angles)
# zTransistor.eval()
#
# _, SVD_mae_train = uSurgery.evaluate_model_SVD(zTransistor, components, surgical_train_avg_pre, surgical_train_avg_post, device, all_angles, lower_body_angles)
# _, SVD_mae_val = uSurgery.evaluate_model_SVD(zTransistor, components, surgical_val_avg_pre, surgical_val_avg_post, device, all_angles, lower_body_angles)
#
# SVD_mean_train, SVD_se_train = mean_se(SVD_mae_train)
# SVD_mean_val, SVD_se_val = mean_se(SVD_mae_val)
#
# print(f"SVD Mean Training MAE: {SVD_mean_train:.4f} ± {SVD_se_train:.4f} degrees")
# print(f"SVD Mean Validation MAE: {SVD_mean_val:.4f} ± {SVD_se_val:.4f} degrees")
#
# # Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
# print()
# num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
# for num_vectors in num_eigenvectors:
#     components, singular_values = uGDI.get_top_eigenvectors(train_loader_healthy, all_angles, lower_body_angles, num_vectors=num_vectors)
#
#     train_original, train_reconstructed = uGDI.reconstruct_time_series(components, train_loader_healthy, all_angles, lower_body_angles)
#     val_original, val_reconstructed = uGDI.reconstruct_time_series(components, val_loader_healthy, all_angles, lower_body_angles)
#
#     val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
#
#     parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(components, loader_parkinson, all_angles, lower_body_angles)
#     parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
#
#     # Print number of eigenvectors, test MAE, and Parkinson's MAE
#     print(f"Number of eigenvectors: {num_vectors}, Val MAE: {val_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")
#
#
#
# # %% Train GDI model of all datasets
# # Determine GDI reconstruction MAE
# top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader, all_angles, lower_body_angles, num_vectors=15)
#
# train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, lower_body_angles)
# val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, lower_body_angles)
# test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, lower_body_angles)
#
# train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
# val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
# test_mae = uGDI.calculate_mae(test_original, test_reconstructed)
#
# print()
# print("GDI trained with all datasets:")
# print("Healthy GDI Reconstruction MAE")
# print(f"Training MAE: {train_mae:.3f} degrees")
# print(f"Validation MAE: {val_mae:.3f} degrees")
# print(f"Test MAE: {test_mae:.3f} degrees")
# print()
#
# parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, lower_body_angles)
# parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
# print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")
#
# OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_OpenCap, all_angles, lower_body_angles)
# OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
# print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")
#
# NM_original, NM_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_NM, all_angles, lower_body_angles)
# NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
# print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")
#
# # Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
# print()
# num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
# for num_vectors in num_eigenvectors:
#     top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader, all_angles, lower_body_angles, num_vectors=num_vectors)
#
#     train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, lower_body_angles)
#     val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, lower_body_angles)
#     test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, lower_body_angles)
#
#     test_mae = uGDI.calculate_mae(test_original, test_reconstructed)
#
#     parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, lower_body_angles)
#     parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
#
#     # Print number of eigenvectors, test MAE, and Parkinson's MAE
#     print(f"Number of eigenvectors: {num_vectors}, Test MAE: {test_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")
#
# # %% Train GDI model of healthy datasets with whole body angles
# # Determine GDI reconstruction MAE
# top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_healthy, all_angles, whole_body_angles, num_vectors=15)
#
# train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
# val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
# test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)
#
# train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
# val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
# test_mae = uGDI.calculate_mae(test_original, test_reconstructed)
#
# print()
# print("GDI trained with Healthy datasets (Whole body angles):")
# print("Healthy GDI Reconstruction MAE")
# print(f"Training MAE: {train_mae:.3f} degrees")
# print(f"Validation MAE: {val_mae:.3f} degrees")
# print(f"Test MAE: {test_mae:.3f} degrees")
# print()
#
# parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
# parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
# print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")
#
# OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_OpenCap, all_angles, whole_body_angles)
# OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
# print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")
#
# NM_original, NM_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_NM, all_angles, whole_body_angles)
# NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
# print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")
#
# # Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
# print()
# num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
# for num_vectors in num_eigenvectors:
#     top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_healthy, all_angles, whole_body_angles, num_vectors=num_vectors)
#
#     train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
#     val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
#     test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)
#
#     test_mae = uGDI.calculate_mae(test_original, test_reconstructed)
#
#     parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
#     parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
#
#     # Print number of eigenvectors, test MAE, and Parkinson's MAE
#     print(f"Number of eigenvectors: {num_vectors}, Test MAE: {test_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")
#
# # %% Train GDI model of all datasets with whole body angles
# # Determine GDI reconstruction MAE
# top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader, all_angles, whole_body_angles, num_vectors=15)
#
# train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
# val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
# test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)
#
# train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
# val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
# test_mae = uGDI.calculate_mae(test_original, test_reconstructed)
#
# print()
# print("GDI trained with all datasets (Whole body angles):")
# print("Healthy GDI Reconstruction MAE")
# print(f"Training MAE: {train_mae:.3f} degrees")
# print(f"Validation MAE: {val_mae:.3f} degrees")
# print(f"Test MAE: {test_mae:.3f} degrees")
# print()
#
# parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
# parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
# print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")
#
# OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_OpenCap, all_angles, whole_body_angles)
# OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
# print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")
#
# NM_original, NM_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_NM, all_angles, whole_body_angles)
# NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
# print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")
#
# # Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
# print()
# num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
# for num_vectors in num_eigenvectors:
#     top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader, all_angles, whole_body_angles, num_vectors=num_vectors)
#
#     train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
#     val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
#     test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)
#
#     test_mae = uGDI.calculate_mae(test_original, test_reconstructed)
#
#     parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
#     parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
#
#     # Print number of eigenvectors, test MAE, and Parkinson's MAE
#     print(f"Number of eigenvectors: {num_vectors}, Test MAE: {test_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")
#
# # %% Train GDI model of OpenCap dataset with lower body angles
# # Determine GDI reconstruction MAE
# top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_OpenCap, all_angles, lower_body_angles, num_vectors=15)
#
# train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, lower_body_angles)
# val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, lower_body_angles)
# test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, lower_body_angles)
#
# train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
# val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
# test_mae = uGDI.calculate_mae(test_original, test_reconstructed)
#
# print()
# print("GDI trained with OpenCap dataset (Lower body angles):")
# print("Healthy GDI Reconstruction MAE")
# print(f"Training MAE: {train_mae:.3f} degrees")
# print(f"Validation MAE: {val_mae:.3f} degrees")
# print(f"Test MAE: {test_mae:.3f} degrees")
# print()
#
# parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, lower_body_angles)
# parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
# print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")
#
# OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_OpenCap, all_angles, lower_body_angles)
# OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
# print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")
#
# NM_original, NM_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_NM, all_angles, lower_body_angles)
# NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
# print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")
#
# # Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
# print()
# num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
# for num_vectors in num_eigenvectors:
#     top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_OpenCap, all_angles, lower_body_angles, num_vectors=num_vectors)
#
#     train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, lower_body_angles)
#     val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, lower_body_angles)
#     test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, lower_body_angles)
#
#     test_mae = uGDI.calculate_mae(test_original, test_reconstructed)
#
#     parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, lower_body_angles)
#     parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
#
#     # Print number of eigenvectors, test MAE, and Parkinson's MAE
#     print(f"Number of eigenvectors: {num_vectors}, Test MAE: {test_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")
#
# # %% Train GDI model of OpenCap dataset with whole body angles
# # Determine GDI reconstruction MAE
# top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_OpenCap, all_angles, whole_body_angles, num_vectors=15)
#
# train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
# val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
# test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)
#
# train_mae = uGDI.calculate_mae(train_original, train_reconstructed)
# val_mae = uGDI.calculate_mae(val_original, val_reconstructed)
# test_mae = uGDI.calculate_mae(test_original, test_reconstructed)
#
# print()
# print("GDI trained with OpenCap dataset (Whole body angles):")
# print("Healthy GDI Reconstruction MAE")
# print(f"Training MAE: {train_mae:.3f} degrees")
# print(f"Validation MAE: {val_mae:.3f} degrees")
# print(f"Test MAE: {test_mae:.3f} degrees")
# print()
#
# parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
# parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
# print(f"Parkinson's GDI Reconstruction MAE: {parkinson_mae:.3f} degrees")
#
# OpenCap_original, OpenCap_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_OpenCap, all_angles, whole_body_angles)
# OpenCap_mae = uGDI.calculate_mae(OpenCap_original, OpenCap_reconstructed)
# print(f"OpenCap GDI Reconstruction MAE: {OpenCap_mae:.3f} degrees")
#
# NM_original, NM_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_NM, all_angles, whole_body_angles)
# NM_mae = uGDI.calculate_mae(NM_original, NM_reconstructed)
# print(f"ScottNM GDI Reconstruction MAE: {NM_mae:.3f} degrees")
#
# # Sweep Dimensions: 3, 5, 8, 12, 15, 20, 25, 40
# print()
# num_eigenvectors = [3, 5, 8, 12, 15, 20, 25, 40]
# for num_vectors in num_eigenvectors:
#     top_eigenvectors, singular_values = uGDI.get_top_eigenvectors(train_loader_OpenCap, all_angles, whole_body_angles, num_vectors=num_vectors)
#
#     train_original, train_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, train_loader_healthy, all_angles, whole_body_angles)
#     val_original, val_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, val_loader_healthy, all_angles, whole_body_angles)
#     test_original, test_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, test_loader_healthy, all_angles, whole_body_angles)
#
#     test_mae = uGDI.calculate_mae(test_original, test_reconstructed)
#
#     parkinson_original, parkinson_reconstructed = uGDI.reconstruct_time_series(top_eigenvectors, loader_parkinson, all_angles, whole_body_angles)
#     parkinson_mae = uGDI.calculate_mae(parkinson_original, parkinson_reconstructed)
#
#     # Print number of eigenvectors, test MAE, and Parkinson's MAE
#     print(f"Number of eigenvectors: {num_vectors}, Test MAE: {test_mae:.3f} degrees, Parkinson's MAE: {parkinson_mae:.3f} degrees")
#
