# %% Imports

from utilsUniversalDatasets import makeDataset
import utilsModels as uModels
import torch
import utilsTraining as uTraining
import utilsSurgery as uSurgery
import numpy as np
import utilsParkinsonsDisease as uPD
from ASB_plotting import plot_combined_figure, plot_combined_figure_whole_body, plot_combined_figure_raw_UPDRS, plot_separate_figures_raw_UPDRS
import utilsNeuroMuscular as uNM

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
select_angles = ['pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                    'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                    'hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra']
numJoints = len(chosen_angles)
# Load all datasets using utilsUniversalDatasets
print("Loading datasets...")
dataset_paths = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_processed_healthy",
    # r"C:\Users\MoBL2\DATA\CleanedStrides\ScottNM_processed_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_processed", # Hip OA dataset
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_processed",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_processed",
    # r"C:\Users\MoBL2\DATA\CleanedStrides\ScottNM_processed",
    # r"C:\Users\MoBL2\DATA\CleanedStrides\Boari_processed", # Parkinson's dataset
    r"C:\Users\MoBL2\DATA\CleanedStrides\Niu_processed",
    r"C:\Users\MoBL2\DATA\CleanedStrides\OA_GaitRetraining_processed"
]
hipOA_split_ratio = 0.70
dataset_split_ratios = [ # Each ratio must sum to 0.85 + training (0.15) = 1
    .7,
    .7,
    .7,
    # .7,
    hipOA_split_ratio,
    .7,
    .7,
    # .7,
    # .7,
    .7,
    .7
]
train_loader, val_loader, test_loader = makeDataset(dataset_paths, chosen_angles, batch_size=batch_size, multiple_split_ratios=dataset_split_ratios)
input_dim = numJoints * time_steps
print()

# %% Training Loop
hidden_layers = [512, 128] # hidden layers for encoder and decoder
z_dims = 20
dropout = 0.1
joint_masks = 2
timepoint_masks = .1 # percentage of timepoints to mask
alpha = 32 # weight for the reconstruction loss
beta = 2 # weight for the KL divergence
gamma = 7 # weight for the gait speed loss
loss_type = "MAE"
scale_cache = alpha, beta, gamma, loss_type
c_gs = 1
use_regression = True

num_epochs = 750
learning_rate = 1e-4
weight_decay = 1e-6
zTrans_epochs = 30

model = uModels.VariationalAutoEncoder(input_dim, hidden_layers, z_dims, dropout=dropout,
                                       num_masked=joint_masks, timepoint_mask=timepoint_masks, use_gs_regressor=use_regression).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


train_losses, val_losses = uTraining.train_vae(model, optimizer, train_loader, val_loader, device, numJoints, time_steps, num_epochs, scale_cache)
# Plot the losses
uModels.plot_losses(train_losses, val_losses)

# %% Analyse Reconstructions
uTraining.plot_reconstruction(model, train_loader, val_loader, device, chosen_angles, 16)
print()
uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, chosen_angles, 'ankle_angle_ips')
uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, chosen_angles, 'ankle_angle_contra')
uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, chosen_angles, 'knee_angle_ips')
uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, chosen_angles, 'knee_angle_contra')
uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, chosen_angles, 'hip_flexion_ips')
uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, chosen_angles, 'hip_flexion_contra')

print()
train_MAE, val_MAE = uTraining.print_joint_reconstruction_mae_list(model, train_loader, val_loader, device, chosen_angles, select_angles)
uTraining.print_joint_reconstruction_mae_list(model, train_loader, val_loader, device, chosen_angles, chosen_angles)

print()
uTraining.get_peak_angle(model, train_loader, device, chosen_angles.index('knee_angle_ips'), True)
uTraining.get_peak_angle(model, val_loader, device, chosen_angles.index('knee_angle_ips'), True)
uTraining.get_peak_angle(model, train_loader, device, chosen_angles.index('knee_angle_contra'), True)
uTraining.get_peak_angle(model, val_loader, device, chosen_angles.index('knee_angle_contra'), True)

# %% Scatterplot of distance vs actual gait speed

# train_mu_all, train_labels_all, val_mu_all, val_labels_all = uTraining.plot_distance_vs_gait_speed(model, train_loader, val_loader, device)
train_mu_all, train_labels_all, val_mu_all, val_labels_all = uTraining.plot_linear_fit(model, train_loader, val_loader, device)

# %% UMAP Visualization
uTraining.plot_latent_space(train_mu_all, train_labels_all, title="Latent Space UMAP Projection: Training")
uTraining.plot_latent_space(val_mu_all, val_labels_all, title="Latent Space UMAP Projection: Validation")

uTraining.plot_latent_space_all_disorders(model, train_loader, device)
uTraining.plot_latent_space_all_disorders(model, val_loader, device)

# %% Make Dataloaders specifically for surgical effect computation
surgical_dataset_path = [r"C:/Users/MoBL2/DATA/AddBiomechanics/Bertaux_processed"]
surgical_angles = ['pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                 'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                 'hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra']
surgical_train_loader, surgical_val_loader, surgical_test_loader = makeDataset(surgical_dataset_path, surgical_angles, batch_size=64, split_ratio=hipOA_split_ratio)

# # Define a vae model for surgical effect computation
# surgical_model = uModels.VariationalAutoEncoder(input_dim, hidden_layers, z_dims, dropout=dropout,
#                                                 num_masked=joint_masks, timepoint_mask=timepoint_masks).to(device)
# surgical_optimizer = torch.optim.Adam(surgical_model.parameters(), lr=learning_rate, weight_decay=weight_decay)
#
# # Train the model
# surgical_train_losses, surgical_val_losses = uTraining.train_vae(surgical_model, surgical_optimizer, surgical_train_loader, surgical_val_loader, device, numJoints, time_steps, num_epochs, scale_cache)
# uModels.plot_losses(surgical_train_losses, surgical_val_losses)
# uTraining.plot_reconstruction(surgical_model, surgical_train_loader, surgical_val_loader, device, surgical_angles, 16)
# train_mu_all_surgical, train_labels_all_surgical, val_mu_all_surgical, val_labels_all_surgical = uTraining.plot_linear_fit(surgical_model, surgical_train_loader, surgical_val_loader, device, subjectTags=False)
# uTraining.plot_latent_space(train_mu_all_surgical, train_labels_all_surgical, title="Hip OA Latent Space UMAP Projection: Training")
# uTraining.plot_latent_space(val_mu_all_surgical, val_labels_all_surgical, title="Hip OA Latent Space UMAP Projection: Validation")


# Compute surgical effect using only training data
surgical_effect, surgical_train_avg_pre, surgical_train_avg_post = uSurgery.compute_surgical_effect(surgical_train_loader)
_, surgical_val_avg_pre, surgical_val_avg_post = uSurgery.compute_surgical_effect(surgical_val_loader)
_, surgical_test_avg_pre, surgical_test_avg_post = uSurgery.compute_surgical_effect(surgical_test_loader)

# Compute RMSE for train, val, and test
surgical_train_rmse, surgical_train_mae = uSurgery.compute_rmse(surgical_train_loader, surgical_effect)
surgical_val_rmse, surgical_val_mae = uSurgery.compute_rmse(surgical_val_loader, surgical_effect)
surgical_test_rmse, surgical_test_mae = uSurgery.compute_rmse(surgical_test_loader, surgical_effect)

# %% Train a surgical predictor

# Define the Transistor model
zTransistor = uModels.Z_to_Zprime(z_dims, hidden_layers=[32], dropout=0.2).to(device)
zTransistor_optimizer = torch.optim.Adam(zTransistor.parameters(), lr=1e-3)
zTransistor = uSurgery.predict_reconstruction(zTransistor, zTransistor_optimizer, model, surgical_train_avg_pre, surgical_train_avg_post, device, numJoints, time_steps, zTrans_epochs, verbose=True)
zTransistor.eval()

# #Define a surgery only Transistor model
# zTransistor_surgery = uModels.Z_to_Zprime(z_dims, hidden_layers=[32], dropout=0.2).to(device)
# zTransistor_surgery_optimizer = torch.optim.Adam(zTransistor_surgery.parameters(), lr=1e-3)
# zTransistor_surgery = uSurgery.predict_reconstruction(zTransistor_surgery, zTransistor_surgery_optimizer, surgical_model, surgical_train_avg_pre, surgical_train_avg_post, device, numJoints, time_steps, zTrans_epochs, True)
# zTransistor_surgery.eval()


# %% Evaluate Surgical Predictor

z_rmse_train, z_mae_train = uSurgery.evaluate_model(zTransistor, model, surgical_train_avg_pre, surgical_train_avg_post, device)
z_rmse_val, z_mae_val = uSurgery.evaluate_model(zTransistor, model, surgical_val_avg_pre, surgical_val_avg_post, device)
z_rmse_test, z_mae_test = uSurgery.evaluate_model(zTransistor, model, surgical_test_avg_pre, surgical_test_avg_post, device)

# z_rmse_train_surgery, _ = uSurgery.evaluate_model(zTransistor_surgery, surgical_model, surgical_train_avg_pre, surgical_train_avg_post, device)
# z_rmse_val_surgery, _ = uSurgery.evaluate_model(zTransistor_surgery, surgical_model, surgical_val_avg_pre, surgical_val_avg_post, device)
# z_rmse_test_surgery, _ = uSurgery.evaluate_model(zTransistor_surgery, surgical_model, surgical_test_avg_pre, surgical_test_avg_post, device)

# %% Calculating means and standard errors for RMSE
def mean_se(rmse_dict):
    values = np.array(list(rmse_dict.values()))
    mean = np.mean(values)
    se = np.std(values, ddof=1) / np.sqrt(len(values))  # Standard error
    return mean, se

# Compute means and standard errors
surgical_train_mean, surgical_train_se = mean_se(surgical_train_rmse)
surgical_val_mean, surgical_val_se = mean_se(surgical_val_rmse)
surgical_test_mean, surgical_test_se = mean_se(surgical_test_rmse)
z_train_mean, z_train_se = mean_se(z_rmse_train)
z_val_mean, z_val_se = mean_se(z_rmse_val)
z_test_mean, z_test_se = mean_se(z_rmse_test)
# z_train_mean_surgery, z_train_se_surgery = mean_se(z_rmse_train_surgery)
# z_val_mean_surgery, z_val_se_surgery = mean_se(z_rmse_val_surgery)
# z_test_mean_surgery, z_test_se_surgery = mean_se(z_rmse_test_surgery)

# Print results
# print(f"Average Surgery Train RMSE: {surgical_train_mean:.4f} ± {surgical_train_se:.4f}")
# print(f"Average Surgery Validation RMSE: {surgical_val_mean:.4f} ± {surgical_val_se:.4f}")
# print(f"Average Surgery Test RMSE: {surgical_test_mean:.4f} ± {surgical_test_se:.4f}")
# print()
# print(f"Hip OA Model Predicted Train RMSE: {z_train_mean_surgery:.4f} ± {z_train_se_surgery:.4f}")
# print(f"Hip OA Model Predicted Validation RMSE: {z_val_mean_surgery:.4f} ± {z_val_se_surgery:.4f}")
# # print(f"Hip OA Model Predicted Test RMSE: {z_test_mean_surgery:.4f} ± {z_test_se_surgery:.4f}")
# print()
# print(f"Foundational Model Predicted Train RMSE: {z_train_mean:.4f} ± {z_train_se:.4f}")
# print(f"Foundational Model Predicted Validation RMSE: {z_val_mean:.4f} ± {z_val_se:.4f}")
# # print(f"Foundational Model Predicted Test RMSE: {z_test_mean:.4f} ± {z_test_se:.4f}")

# %% Calculating means and standard errors for MAE
surgical_train_mean_mae, surgical_train_se_mae = mean_se(surgical_train_mae)
surgical_val_mean_mae, surgical_val_se_mae = mean_se(surgical_val_mae)
surgical_test_mean_mae, surgical_test_se_mae = mean_se(surgical_test_mae)
z_train_mean_mae, z_train_se_mae = mean_se(z_mae_train)
z_val_mean_mae, z_val_se_mae = mean_se(z_mae_val)
z_test_mean_mae, z_test_se_mae = mean_se(z_mae_test)

# Print results
print()
print(f"Average Surgery Train MAE: {surgical_train_mean_mae:.4f} ± {surgical_train_se_mae:.4f}")
print(f"Average Surgery Validation MAE: {surgical_val_mean_mae:.4f} ± {surgical_val_se_mae:.4f}")
print(f"Average Surgery Test MAE: {surgical_test_mean_mae:.4f} ± {surgical_test_se_mae:.4f}")
print()
print(f"Foundational Model Predicted Train MAE: {z_train_mean_mae:.4f} ± {z_train_se_mae:.4f}")
print(f"Foundational Model Predicted Validation MAE: {z_val_mean_mae:.4f} ± {z_val_se_mae:.4f}")
# print(f"Foundational Model Predicted Test MAE: {z_test_mean_mae:.4f} ± {z_test_se_mae:.4f}")


# %% Statistical Testing

print()
print("Paired T-Test for Foundational Model and Average Surgery (MAE): Training")
df_melted_train, significance_train = uSurgery.compute_paired_ttest(surgical_train_mae, z_mae_train, "MAE", dataset_tag="Training")
print("Paired T-Test for Foundational Model and Average Surgery (MAE): Validation")
df_melted_val, significance_val = uSurgery.compute_paired_ttest(surgical_val_mae, z_mae_val, "MAE", dataset_tag="Validation")
print()
# print()
# print("Paired T-Test for Surgical Prediction (RMSE): Training")
# uSurgery.compute_paired_ttest(surgical_train_rmse, z_rmse_train, "RMSE", dataset_tag="Training")
# print("Paired T-Test for Surgical Prediction (RMSE): Validation")
# uSurgery.compute_paired_ttest(surgical_val_rmse, z_rmse_val, "RMSE", dataset_tag="Validation")
#
# print()
# print("Statistical Testing for Training Set:")
# uSurgery.compute_stats(surgical_train_rmse, z_rmse_train_surgery, z_rmse_train, dataset_tag="Training")
# print()
# print("Statistical Testing for Validation Set:")
# uSurgery.compute_stats(surgical_val_rmse, z_rmse_val_surgery, z_rmse_val, dataset_tag="Validation")
# print()

# %% Parkinsons Classification

# Load the Parkinson's dataset
parkinsons_dataset_path = [r"C:\Users\MoBL2\DATA\CleanedStrides\Boari_processed"]
parkinsons_angles = ['time', 'pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                 'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                 'subtalar_angle_ips', 'mtp_angle_ips', 'hip_flexion_contra', 'hip_adduction_contra',
                 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra', 'subtalar_angle_contra',
                 'mtp_angle_contra', 'lumbar_extension', 'lumbar_bending', 'lumbar_rotation', 'arm_flex_r',
                 'arm_add_r', 'arm_rot_r', 'elbow_flex_r', 'pro_sup_r', 'arm_flex_l', 'arm_add_l', 'arm_rot_l',
                 'elbow_flex_l', 'pro_sup_l', 'xAnkle_ips', 'yAnkle_ips', 'zAnkle_ips', 'xAnkle_contra', 'yAnkle_contra',
                 'zAnkle_contra']

parkinsons_train_loader, parkinsons_val_loader, parkinsons_test_loader = makeDataset(parkinsons_dataset_path, parkinsons_angles, batch_size=64)
mu_dict, prepost_dict = uPD.get_mu_values(model, parkinsons_train_loader, device)
mu_dict_val, prepost_dict_val = uPD.get_mu_values(model, parkinsons_val_loader, device)
mu_dict_test, prepost_dict_test = uPD.get_mu_values(model, parkinsons_test_loader, device)
kmeans_dict, all_mu_values, predicted_labels, true_labels = uPD.kmeans_clustering(mu_dict, prepost_dict, num_clusters=2)
kmeans_dict_val, all_mu_values_val, predicted_labels_val, true_labels_val = uPD.kmeans_clustering(mu_dict_val, prepost_dict_val, num_clusters=2)

# %% Visualize with UMAP
# uTraining.plot_latent_space(all_mu_values, true_labels, title="Latent Space UMAP Projection: Training True Class")
# uTraining.plot_latent_space(all_mu_values_val, true_labels_val, title="Latent Space UMAP Projection: Validation True Class")
# uTraining.plot_latent_space(all_mu_values, predicted_labels, title="Latent Space UMAP Projection: Training Pred Class")
# uTraining.plot_latent_space(all_mu_values_val, predicted_labels_val, title="Latent Space UMAP Projection: Validation Pred Class")

# %% compute on/off distance
parkinsons_metadata_path = r"C:/Users/MoBL2/DATA/Boari/Metadata.xlsx"
healthy_mu_values = uTraining.healthy_mu_values(model, train_loader, device)
prepost_mu_values = uPD.get_prepost_mu_values(model, parkinsons_train_loader, device)
prepost_mu_values_val = uPD.get_prepost_mu_values(model, parkinsons_val_loader, device)
prepost_mu_values_test = uPD.get_prepost_mu_values(model, parkinsons_test_loader, device)
distances, delta_distances = uPD.calculate_distance_to_healthy(healthy_mu_values, prepost_mu_values)
distances_val, delta_distances_val = uPD.calculate_distance_to_healthy(healthy_mu_values, prepost_mu_values_val)
distances_test, delta_distances_test = uPD.calculate_distance_to_healthy(healthy_mu_values, prepost_mu_values_test)

# concatenate train and val dicts
all_distances = {**distances, **distances_val, **distances_test}
all_delta_distances = {**delta_distances, **delta_distances_val, **delta_distances_test}
PD_dict = uPD.add_metadata(all_delta_distances, parkinsons_metadata_path)

# %% Plot distance vs UPDRS
uPD.plot_distance_vs_UPDRS(PD_dict)

# %% Plot distance vs UPDRS
PD_dict_seperate = uPD.add_metadata_separate_updrs(all_distances, parkinsons_metadata_path)
uPD.plot_off_distance_vs_updrs(PD_dict_seperate)
uPD.plot_on_distance_vs_updrs(PD_dict_seperate)
uPD.plot_both_on_off_distance_vs_updrs(PD_dict_seperate)

# %% Gait Speed vs UPDRS
patient_gait_speeds_train = uPD.get_prepost_gait_speeds(parkinsons_train_loader, device)
patient_gait_speeds_val = uPD.get_prepost_gait_speeds(parkinsons_val_loader, device)
patient_gait_speeds_test = uPD.get_prepost_gait_speeds(parkinsons_test_loader, device)
gait_speeds = {**patient_gait_speeds_train, **patient_gait_speeds_val, **patient_gait_speeds_test}

# uPD.plot_all_gait_speed_vs_updrs(PD_dict_seperate, gait_speeds)


# %% ASB Plotting
plot_combined_figure(df_melted_val, PD_dict, significance_val, distance_metric="MAE")
plot_combined_figure_whole_body(df_melted_val, PD_dict, significance_val, gait_speeds, distance_metric="MAE")
plot_combined_figure_raw_UPDRS(df_melted_val, PD_dict_seperate, significance_val, distance_metric="MAE")
fig = plot_separate_figures_raw_UPDRS(df_melted_val, PD_dict_seperate, significance_val, gait_speed_dict=gait_speeds, distance_metric="MAE")

#save fig
fig.savefig("HipOA_MAE_1.svg", format="svg", bbox_inches="tight")
# %% Neuromuscular Disorders
# Load the datasets
NM_dataset_path = [r"C:\Users\MoBL2\DATA\CleanedStrides\ScottNM_processed_healthy",
                              r"C:\Users\MoBL2\DATA\CleanedStrides\ScottNM_processed"]
NM_file_path = r"C:\Users\MoBL2\DATA\AddBiomechanics\ScottNM\Metadata.csv"
NM_angles = chosen_angles
NM_train_loader, NM_val_loader, NM_test_loader = makeDataset(NM_dataset_path, NM_angles, batch_size=64)
healthy_mu_avg_train, FSHD_mu_avg_train, DM_mu_avg_train = uNM.get_NM_mu_values(model, NM_train_loader, device)
healthy_mu_avg_val, FSHD_mu_avg_val, DM_mu_avg_val = uNM.get_NM_mu_values(model, NM_val_loader, device)
healthy_mu_avg_test, FSHD_mu_avg_test, DM_mu_avg_test = uNM.get_NM_mu_values(model, NM_test_loader, device)

# Get general healthy mu
ALL_healthy_mu = uTraining.healthy_mu_values(model, train_loader, device)

# Calculate distances
healthy_distance_train = uNM.calculate_distance_to_healthy(ALL_healthy_mu, healthy_mu_avg_train)
FSHD_distance_train = uNM.calculate_distance_to_healthy(ALL_healthy_mu, FSHD_mu_avg_train)
DM_distance_train = uNM.calculate_distance_to_healthy(ALL_healthy_mu, DM_mu_avg_train)
healthy_distance_val = uNM.calculate_distance_to_healthy(ALL_healthy_mu, healthy_mu_avg_val)
FSHD_distance_val = uNM.calculate_distance_to_healthy(ALL_healthy_mu, FSHD_mu_avg_val)
DM_distance_val = uNM.calculate_distance_to_healthy(ALL_healthy_mu, DM_mu_avg_val)
healthy_distance_test = uNM.calculate_distance_to_healthy(ALL_healthy_mu, healthy_mu_avg_test)
FSHD_distance_test = uNM.calculate_distance_to_healthy(ALL_healthy_mu, FSHD_mu_avg_test)
DM_distance_test = uNM.calculate_distance_to_healthy(ALL_healthy_mu, DM_mu_avg_test)

# uNM.plot_NM_vs_distances(healthy_distance_train, FSHD_distance_train, DM_distance_train, title="GIS Across Muscular Dystrophies: Training")
# uNM.plot_NM_vs_distances(healthy_distance_val, FSHD_distance_val, DM_distance_val, title="GIS Across Muscular Dystrophies: Validation")
# uNM.plot_NM_vs_distances(healthy_distance_test, FSHD_distance_test, DM_distance_test, title="GIS Across Muscular Dystrophies: Test")

aggregated_healthy_distance = {**healthy_distance_train, **healthy_distance_val, **healthy_distance_test}
aggregated_FSHD_distance = {**FSHD_distance_train, **FSHD_distance_val, **FSHD_distance_test}
aggregated_DM_distance = {**DM_distance_train, **DM_distance_val, **DM_distance_test}
fig = uNM.plot_NM_vs_metric(aggregated_healthy_distance, aggregated_FSHD_distance, aggregated_DM_distance, NM_file_path, metric="Deviation from Mean Unimpaired")
uNM.plot_NM_vs_metric(aggregated_healthy_distance, aggregated_FSHD_distance, aggregated_DM_distance, NM_file_path, metric="Gait Speed")
uNM.plot_NM_vs_metric(aggregated_healthy_distance, aggregated_FSHD_distance, aggregated_DM_distance, NM_file_path, metric="TFT TUG")

#save fig
fig.savefig("NM_vs_DMU_1.svg", format="svg", bbox_inches="tight")

uNM.plot_TFT_vs_distances(aggregated_healthy_distance, aggregated_FSHD_distance, aggregated_DM_distance, NM_file_path, title="TFT Across Muscular Dystrophies")

# %% Save the model
torch.save(model.state_dict(), "model_test.pth")