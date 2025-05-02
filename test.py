# %% Imports

from utilsUniversalDatasets import makeDataset, makeDataset_no_split, compute_normalization_with_subtalar_override, makeDataset_noWeighting
import utilsModels as uModels
import torch
import utilsTraining as uTraining
import utilsSurgery as uSurgery
import numpy as np
import utilsParkinsonsDisease as uPD
from ASB_plotting import plot_combined_figure, plot_combined_figure_whole_body, plot_combined_figure_raw_UPDRS, plot_separate_figures_raw_UPDRS
import utilsNeuroMuscular as uNM
from utils import save_random_stride
import utilsGDI as uGDI
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold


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
                 'subtalar_angle_ips', 'hip_flexion_contra', 'hip_adduction_contra',
                 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra', 'subtalar_angle_contra',
                 'lumbar_extension', 'lumbar_bending', 'lumbar_rotation', 'arm_flex_ips',
                 'arm_add_ips', 'arm_rot_ips', 'elbow_flex_ips', 'pro_sup_ips', 'arm_flex_contra', 'arm_add_contra', 'arm_rot_contra',
                 'elbow_flex_contra', 'pro_sup_contra']
whole_body_angles = ['time', 'pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                 'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips', #'subtalar_angle_ips',
                 'hip_flexion_contra', 'hip_adduction_contra',  'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra', #'subtalar_angle_contra',
                 'lumbar_extension', 'lumbar_bending', 'lumbar_rotation', 'arm_flex_ips',
                 'arm_add_ips', 'arm_rot_ips', 'elbow_flex_ips', 'pro_sup_ips', 'arm_flex_contra', 'arm_add_contra', 'arm_rot_contra',
                 'elbow_flex_contra', 'pro_sup_contra'] # does not have subtalar and MTP
whole_body_angles_with_subtalar = ['time', 'pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                 'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips', 'subtalar_angle_ips',
                 'hip_flexion_contra', 'hip_adduction_contra',  'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra', 'subtalar_angle_contra',
                 'lumbar_extension', 'lumbar_bending', 'lumbar_rotation', 'arm_flex_ips',
                 'arm_add_ips', 'arm_rot_ips', 'elbow_flex_ips', 'pro_sup_ips', 'arm_flex_contra', 'arm_add_contra', 'arm_rot_contra',
                 'elbow_flex_contra', 'pro_sup_contra'] # should be the same as all_angles
lower_body_angles = ['pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                    'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                    'hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra'] # does not have subtalar and MTP

analysis_angles = all_angles

numJoints = len(all_angles)

print("Loading datasets...")
# Datasets with training splits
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
train_loader_healthy_noWeighting, val_loader_healthy_noWeighting = makeDataset_noWeighting(healthy_datasets, analysis_angles, batch_size=batch_size)
train_loader_HOA, val_loader_HOA = makeDataset(HOA_datasets, analysis_angles, batch_size=batch_size)
train_loader_OpenCap, val_loader_OpenCap = makeDataset(OpenCap_healthy_datasets, analysis_angles, batch_size=batch_size)
train_loader_OpenCap_noWeighting, val_loader_OpenCap_noWeighting = makeDataset_noWeighting(OpenCap_healthy_datasets, analysis_angles, batch_size=batch_size)

# Load datasets without splits
loader_NM = makeDataset_no_split(NM_dataset, analysis_angles)
loader_parkinson = makeDataset_no_split(PD_dataset, analysis_angles)

input_dim = numJoints * time_steps
print()

# %% Calcualte the normalization params using the healthy dataset
mean, std = compute_normalization_with_subtalar_override(train_loader_healthy_noWeighting, train_loader_OpenCap_noWeighting, all_angles)
mean = mean.to(device)
# Ensure std is not zero
std = std.to(device)
std[std == 0] = 1e-6

# %% Define the model
hidden_layers = [256, 64] # hidden layers for encoder and decoder
z_dims = 16 # setting to 20 for RM ASB analysis
dropout = 0.2
joint_masks = 1
timepoint_masks = 0.1 # percentage of timepoints to mask
alpha = 8 # weight for the reconstruction loss
beta = 1 # weight for the KL divergence
gamma = 2 # weight for the gait speed loss
loss_type = "MAE"
scale_cache = alpha, beta, gamma, loss_type
c_gs = 1
use_regression = True
use_reparameterization = True

num_epochs = 250
learning_rate = 1e-4
weight_decay = 1e-6
zTrans_epochs = 64

surgical_hidden_layers = [64]

# Transformer parameters
Transformer_dims = 40
num_heads = 4
Transformer_layers = 1

# savepath = "Trans_512128_4head_mu20_WB_ver3.pth"
# savepath = "VAE_512256128_20_WB_ver2.pth"
# savepath = "VAE_withWeighting.pth"
savepath = "VAE_wW_25664_mu16_WB_1KL.pth"

normalization_params = (mean, std)

model = uModels.VariationalAutoEncoder(input_dim, hidden_layers, z_dims, dropout=dropout,
                                       num_masked=joint_masks, timepoint_mask=timepoint_masks, use_gs_regressor=use_regression,
                                       normalize=normalization_params).to(device)
# model = uModels.Transformer_VariationalAutoEncoder(input_dim, hidden_layers, z_dims, Transformer_dims, num_heads, Transformer_layers, dropout=dropout,
#                                                     num_masked=joint_masks, timepoint_mask=timepoint_masks, use_gs_regressor=use_regression,
#                                                     normalize=normalization_params).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


# %% Train the model
# train_losses, val_losses = uTraining.train_vae(model, optimizer, train_loader, val_loader, device, numJoints, time_steps, num_epochs, scale_cache)
train_losses, val_losses, loss_dict = uTraining.train_vae_save_best(model, optimizer, train_loader, val_loader, device, numJoints, time_steps, num_epochs, scale_cache, savepath)
# Plot the losses
uModels.plot_losses(train_losses, val_losses)
# Plot the loss dict
uModels.plot_loss_dict(loss_dict)



# %% Analyse Reconstructions
# Load the best model
model.load_state_dict(torch.load(savepath, weights_only=True))


# %% Plot the reconstruction of the model

print()
# uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'ankle_angle_ips')
# uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'ankle_angle_contra')
# uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'knee_angle_ips')
# uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'knee_angle_contra')
# uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'hip_flexion_ips')
# uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'hip_flexion_contra')
#
# print()
# %% Plot the reconstruction of the model for all angles
uTraining.plot_reconstruction(model, train_loader_HOA, val_loader_HOA, device, all_angles, len(all_angles))
uTraining.plot_reconstruction(model, loader_NM, loader_NM, device, all_angles, len(all_angles))
# %% Print reconstructions
print("All subjects Reconstruction MAE")
train_MAE, val_MAE = uTraining.print_joint_reconstruction_mae_list(model, train_loader, val_loader, device, all_angles, analysis_angles)
print()
print("Healthy subjects Reconstruction MAE")
train_MAE_healthy, val_MAE_healthy = uTraining.print_joint_reconstruction_mae_list(model, train_loader_healthy, val_loader_healthy, device, all_angles, analysis_angles)
print()
print("Parkinson's subjects Reconstruction MAE")
train_MAE_parkinson, val_MAE_parkinson = uTraining.print_joint_reconstruction_mae_list(model, loader_parkinson, loader_parkinson, device, all_angles, analysis_angles)
print()
print("OpenCap subjects Reconstruction MAE")
train_MAE_opencap, val_MAE_opencap = uTraining.print_joint_reconstruction_mae_list(model, train_loader_OpenCap, val_loader_OpenCap, device, all_angles, analysis_angles)
print()
print("NM subjects Reconstruction MAE")
train_MAE_NM, val_MAE_NM = uTraining.print_joint_reconstruction_mae_list(model, loader_NM, loader_NM, device, all_angles, analysis_angles)
print()

# %% Save a random stride of the dataloader

randomStridePath = r"C:\Users\MoBL2\DATA\VAE_Strides\random_stride.mot"
randomStridePath_recon = r"C:\Users\MoBL2\DATA\VAE_Strides\random_stride_recon.mot"

filter_stride = False

# Load in Meyns_healthy dataset
# train_loader_healthy_meyns, val_loader_healthy_meyns = makeDataset([r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_healthy"], analysis_angles)
# Load in Nui elderly dataset
# train_loader_elderly, val_loader_elderly = makeDataset([r"C:\Users\MoBL2\DATA\CleanedStrides\Niu_elderly"], analysis_angles)
# Load in GaitRetraining_KOA dataset
# train_loader_gait_retraining, val_loader_gait_retraining = makeDataset([r"C:\Users\MoBL2\DATA\CleanedStrides\GaitRetraining_KOA"], analysis_angles)

mu = save_random_stride(model, loader_NM, all_angles[:-6], randomStridePath, randomStridePath_recon, device, from_all_batches=True, filter=filter_stride)
# barplot of mu

plt.figure(figsize=(10, 6))
mu = mu.cpu().numpy().flatten()
sns.barplot(x=np.arange(len(mu)), y=mu, color="green")
plt.ylim(-3, 3)
plt.xlabel("Latent Dimension")
plt.ylabel("Value")
plt.title("Latent Space Representation")
plt.show()
# %% In-depth analysis of the model
# uTraining.print_joint_reconstruction_mae_list(model, train_loader, val_loader, device, all_angles, all_angles)
#
# print()
# uTraining.get_peak_angle(model, train_loader, device, all_angles.index('knee_angle_ips'), True)
# uTraining.get_peak_angle(model, val_loader, device, all_angles.index('knee_angle_ips'), True)
# uTraining.get_peak_angle(model, train_loader, device, all_angles.index('knee_angle_contra'), True)
# uTraining.get_peak_angle(model, val_loader, device, all_angles.index('knee_angle_contra'), True)
#
# # %% Scatterplot of distance vs actual gait speed
#
# train_mu_all, train_labels_all, val_mu_all, val_labels_all = uTraining.plot_linear_fit(model, train_loader, val_loader, device, subjectTags=True)
#
#
# # %% UMAP Visualization
# uTraining.plot_latent_space(val_mu_all, val_labels_all, title="Latent Space UMAP Projection: Neuromuscular Disorders")
training_mus, training_labels = uTraining.plot_latent_space_all_disorders(model, train_loader, device)
uTraining.plot_latent_space_all_disorders(model, val_loader, device)

# Save the mus and labels to a csv file
import pandas as pd
df = pd.DataFrame(training_mus)
df['labels'] = training_labels
df.to_csv(r"C:\Users\MoBL2\DATA\VAE_Strides\latent_space_training.csv", index=False)


# #
# # uTraining.plot_latent_space_all_disorders(model, train_loader, device)
# # uTraining.plot_latent_space_all_disorders(model, val_loader, device)

# %% Get all healthy mu
train_mu_healthy, train_labels_healthy, val_mu_healthy, val_labels_healthy = uTraining.plot_linear_fit(model, train_loader_healthy_noWeighting, val_loader_healthy_noWeighting, device)

# get the average and std of mu
ave_mu = np.mean(train_mu_healthy, axis=0)
std_mu = np.std(train_mu_healthy, axis=0)
# plot the average and std as a bar plot with error bars
plt.figure(figsize=(10, 6))
sns.barplot(x=np.arange(len(ave_mu)), y=ave_mu, color="blue", yerr=std_mu)
plt.ylim(-3, 3)
plt.xlabel("Latent Dimension")
plt.ylabel("Value")
plt.title("Latent Space Representation: Healthy Subjects")
plt.show()

# %% Display Latent of all Subjects
train_mu, train_labels, val_mu, val_labels = uTraining.plot_linear_fit(model, train_loader, val_loader, device)
# get the average and std of mu
ave_mu = np.mean(train_mu, axis=0)
std_mu = np.std(train_mu, axis=0)
# plot the average and std as a bar plot with error bars
plt.figure(figsize=(10, 6))
sns.barplot(x=np.arange(len(ave_mu)), y=ave_mu, color="blue", yerr=std_mu)
plt.ylim(-3, 3)
plt.xlabel("Latent Dimension")
plt.ylabel("Value")
plt.title("Latent Space Representation: All Subjects")
plt.show()

# %% Make Dataloaders specifically for surgical effect computation
# Make dataloaders for surgery
train_loader_surgery, val_loader_surgery = makeDataset(HOA_datasets, lower_body_angles, batch_size=batch_size)

# Compute surgical effect using only training data
surgical_effect, surgical_train_avg_pre, surgical_train_avg_post = uSurgery.compute_surgical_effect(train_loader_surgery)
_, surgical_val_avg_pre, surgical_val_avg_post = uSurgery.compute_surgical_effect(val_loader_surgery)

# Compute RMSE for train, val, and test
surgical_train_rmse, surgical_train_mae = uSurgery.compute_rmse(train_loader_surgery, surgical_effect)
surgical_val_rmse, surgical_val_mae = uSurgery.compute_rmse(val_loader_surgery, surgical_effect)

# %% Train a surgical predictor

# Define the Transistor model
zTransistor = uModels.Z_to_Zprime(z_dims, hidden_layers=surgical_hidden_layers, dropout=0.1).to(device)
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

# z_rmse_train_surgery, _ = uSurgery.evaluate_model(zTransistor_surgery, surgical_model, surgical_train_avg_pre, surgical_train_avg_post, device)
# z_rmse_val_surgery, _ = uSurgery.evaluate_model(zTransistor_surgery, surgical_model, surgical_val_avg_pre, surgical_val_avg_post, device)
# z_rmse_test_surgery, _ = uSurgery.evaluate_model(zTransistor_surgery, surgical_model, surgical_test_avg_pre, surgical_test_avg_post, device)

# %% Calculating means and standard errors for RMSE
def mean_se(rmse_dict):
    values = np.array(list(rmse_dict.values()))
    mean = np.mean(values)
    se = np.std(values, ddof=1) / np.sqrt(len(values))  # Standard error
    return mean, se

# # Compute means and standard errors
# surgical_train_mean, surgical_train_se = mean_se(surgical_train_rmse)
# surgical_val_mean, surgical_val_se = mean_se(surgical_val_rmse)
# z_train_mean, z_train_se = mean_se(z_rmse_train)
# z_val_mean, z_val_se = mean_se(z_rmse_val)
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
z_train_mean_mae, z_train_se_mae = mean_se(z_mae_train)
z_val_mean_mae, z_val_se_mae = mean_se(z_mae_val)

# Print results
print()
print(f"Average Surgery Train MAE: {surgical_train_mean_mae:.4f} ± {surgical_train_se_mae:.4f}")
print(f"Average Surgery Validation MAE: {surgical_val_mean_mae:.4f} ± {surgical_val_se_mae:.4f}")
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

# %% Saving a random stride of surgical effect and reconstruction
savePath_post = r"C:\Users\MoBL2\DATA\VAE_Strides\Surgery\true_post.mot"
savePath_post_recon = r"C:\Users\MoBL2\DATA\VAE_Strides\Surgery\predicted_recon.mot"
savePath_surgical = r"C:\Users\MoBL2\DATA\VAE_Strides\Surgery\gen_surgical_effect.mot"
uSurgery.save_random_post_stride(surgical_effect, surgical_train_avg_pre, surgical_train_avg_post, savePath_post, savePath_surgical, savePath_post_recon, model, zTransistor, all_angles[:-6], device)

# # %% Parkinsons Classification
#
# mu_dict, prepost_dict = uPD.get_mu_values(model, loader_parkinson, device)

# %% Visualize with UMAP
# uTraining.plot_latent_space(all_mu_values, true_labels, title="Latent Space UMAP Projection: Training True Class")
# uTraining.plot_latent_space(all_mu_values_val, true_labels_val, title="Latent Space UMAP Projection: Validation True Class")
# uTraining.plot_latent_space(all_mu_values, predicted_labels, title="Latent Space UMAP Projection: Training Pred Class")
# uTraining.plot_latent_space(all_mu_values_val, predicted_labels_val, title="Latent Space UMAP Projection: Validation Pred Class")

# %% compute on/off distance
parkinsons_metadata_path = r"C:\Users\MoBL2\DATA\CleanedStrides\Boari_PD\Metadata.xlsx"
healthy_mu_values = uTraining.healthy_mu_values(model, train_loader_healthy_noWeighting, device)
prepost_mu_values = uPD.get_prepost_mu_values(model, loader_parkinson, device)
distances, delta_distances = uPD.calculate_distance_to_healthy(healthy_mu_values, prepost_mu_values)

PD_dict = uPD.add_metadata(distances, parkinsons_metadata_path)

# # %% Plot distance vs UPDRS
# uPD.plot_distance_vs_UPDRS(PD_dict)

# %% Plot distance vs UPDRS
PD_dict_seperate = uPD.add_metadata_separate_updrs(distances, parkinsons_metadata_path)

# %%
uPD.plot_off_distance_vs_updrs(PD_dict_seperate)
uPD.plot_on_distance_vs_updrs(PD_dict_seperate)
uPD.plot_both_on_off_distance_vs_updrs(PD_dict_seperate)

# %% Gait Speed vs UPDRS
gait_speeds = uPD.get_prepost_gait_speeds(loader_parkinson, device)

uPD.plot_all_gait_speed_vs_updrs(PD_dict_seperate, gait_speeds)
#

# # %% ASB Plotting
# plot_combined_figure(df_melted_val, PD_dict, significance_val, distance_metric="MAE")
# plot_combined_figure_whole_body(df_melted_val, PD_dict, significance_val, gait_speeds, distance_metric="MAE")
# plot_combined_figure_raw_UPDRS(df_melted_val, PD_dict_seperate, significance_val, distance_metric="MAE")
# fig = plot_separate_figures_raw_UPDRS(df_melted_val, PD_dict_seperate, significance_val, gait_speed_dict=gait_speeds, distance_metric="MAE")

# %% mu vs UPDRS
uPD.leave_one_out_linear_regression_and_plot(prepost_mu_values, PD_dict_seperate)

# mu vs change UPDRS (trained on raw to predict change. is not trained on change)
uPD.leave_one_out_predict_change(prepost_mu_values, PD_dict_seperate)

# #save fig
# fig.savefig("PD_MAE_1.svg", format="svg", bbox_inches="tight")

# %% Neuromuscular Disorders
# Load the datasets
NM_file_path = r"C:\Users\MoBL2\DATA\AddBiomechanics\ScottNM\Metadata.csv"
NM_features_path = r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_NM\video_features.csv"
healthy_mu, FSHD_mu, DM_mu = uNM.get_NM_mu_values(model, loader_NM, val_loader_OpenCap_noWeighting, device, add_meta=NM_features_path)

# Get the average and std of mu
healthy_mu_list = [v['mu'] for v in healthy_mu.values()]
healthy_mu_avg = np.mean(healthy_mu_list, axis=0)
healthy_mu_std = np.std(healthy_mu_list, axis=0)
FSHD_mu_list = [v['mu'] for v in FSHD_mu.values()]
FSHD_mu_avg = np.mean(FSHD_mu_list, axis=0)
FSHD_mu_std = np.std(FSHD_mu_list, axis=0)
DM_mu_list = [v['mu'] for v in DM_mu.values()]
DM_mu_avg = np.mean(DM_mu_list, axis=0)
DM_mu_std = np.std(DM_mu_list, axis=0)

# Get general healthy mu
ALL_healthy_mu = uTraining.healthy_mu_values(model, train_loader_healthy_noWeighting, device)

# Get the average and std of mu
ALL_healthy_mu_avg = np.mean(ALL_healthy_mu, axis=0)
ALL_healthy_mu_std = np.std(ALL_healthy_mu, axis=0)

# # Display the latent space representation of reference healthy subjects with error bars
# plt.figure(figsize=(10, 6))
# sns.barplot(x=np.arange(len(ALL_healthy_mu_avg)), y=ALL_healthy_mu_avg, color="blue", yerr=ALL_healthy_mu_std)
# plt.ylim(-3, 3)
# plt.xlabel("Latent Dimension")
# plt.ylabel("Value")
# plt.title("Latent Space Representation: Reference Healthy Subjects")
# plt.show()
#
# # Display the latent space representation of OpenCap healthy subjects with error bars
# plt.figure(figsize=(10, 6))
# sns.barplot(x=np.arange(len(healthy_mu_avg)), y=healthy_mu_avg, color="blue", yerr=healthy_mu_std)
# plt.ylim(-3, 3)
# plt.xlabel("Latent Dimension")
# plt.ylabel("Value")
# plt.title("Latent Space Representation: OpenCap Healthy Subjects")
# plt.show()
#
# # Display the latent space representation of FSHD subjects with error bars
# plt.figure(figsize=(10, 6))
# sns.barplot(x=np.arange(len(FSHD_mu_avg)), y=FSHD_mu_avg, color="blue", yerr=FSHD_mu_std)
# plt.ylim(-3, 3)
# plt.xlabel("Latent Dimension")
# plt.ylabel("Value")
# plt.title("Latent Space Representation: FSHD Subjects")
# plt.show()
#
# # Display the latent space representation of DM subjects with error bars
# plt.figure(figsize=(10, 6))
# sns.barplot(x=np.arange(len(DM_mu_avg)), y=DM_mu_avg, color="blue", yerr=DM_mu_std)
# plt.ylim(-3, 3)
# plt.xlabel("Latent Dimension")
# plt.ylabel("Value")
# plt.title("Latent Space Representation: DM Subjects")
# plt.show()



# %% Plot the distance to healthy

# Calculate distances
healthy_distance = uNM.calculate_distance_to_healthy(ALL_healthy_mu, healthy_mu)
FSHD_distance = uNM.calculate_distance_to_healthy(ALL_healthy_mu, FSHD_mu)
DM_distance = uNM.calculate_distance_to_healthy(ALL_healthy_mu, DM_mu)

# uNM.plot_NM_vs_distances(healthy_distance_train, FSHD_distance_train, DM_distance_train, title="GIS Across Muscular Dystrophies: Training")
# uNM.plot_NM_vs_distances(healthy_distance_val, FSHD_distance_val, DM_distance_val, title="GIS Across Muscular Dystrophies: Validation")
# uNM.plot_NM_vs_distances(healthy_distance_test, FSHD_distance_test, DM_distance_test, title="GIS Across Muscular Dystrophies: Test")

components, _ = uGDI.get_top_eigenvectors(train_loader_healthy, all_angles, analysis_angles, num_vectors=z_dims)
healthy_svd_avg, FSHD_svd_avg, DM_svd_avg = uNM.get_NM_svd_values(components, loader_NM, val_loader_OpenCap, all_angles, analysis_angles)
ALL_healthy_svd = uTraining.healthy_svd_values(components, train_loader_healthy, all_angles, analysis_angles)

healthy_distance_svd = uNM.calculate_distance_to_healthy(ALL_healthy_svd, healthy_svd_avg)
FSHD_distance_svd = uNM.calculate_distance_to_healthy(ALL_healthy_svd, FSHD_svd_avg)
DM_distance_svd = uNM.calculate_distance_to_healthy(ALL_healthy_svd, DM_svd_avg)

fig = uNM.plot_NM_vs_metric(healthy_distance, FSHD_distance, DM_distance, NM_file_path, metric="Deviation from Mean Unimpaired")
fig2 = uNM.plot_NM_vs_metric(healthy_distance_svd, FSHD_distance_svd, DM_distance_svd, NM_file_path, metric="Deviation from Mean Unimpaired", method="SVD")
uNM.plot_NM_vs_metric(healthy_distance_svd, FSHD_distance_svd, DM_distance_svd, NM_file_path, metric="Gait Speed", method="Gait Speed")
uNM.plot_NM_vs_metric(healthy_distance_svd, FSHD_distance_svd, DM_distance_svd, NM_file_path, metric="TFT TUG", method="TFT")

#save fig
fig.savefig("DMU_VAE.svg", format="svg", bbox_inches="tight")
fig2.savefig("DMU_SVD.svg", format="svg", bbox_inches="tight")

uNM.plot_TFT_vs_distances(healthy_distance, FSHD_distance, DM_distance, NM_file_path, title="TFT Across Muscular Dystrophies")
uNM.plot_TFT_vs_distances_nonLinear(healthy_distance, FSHD_distance, DM_distance, NM_file_path, title="TFT Across Muscular Dystrophies: Non-Linear")

# uNM.plot_TFT_vs_distances(healthy_distance_svd, FSHD_distance_svd, DM_distance_svd, NM_file_path, title="TFT Across Muscular Dystrophies: SVD")
# uNM.plot_TFT_vs_distances_nonLinear(healthy_distance_svd, FSHD_distance_svd, DM_distance_svd, NM_file_path, title="TFT Across Muscular Dystrophies: Non-Linear SVD")

print()
print()

# %% Fine tuning the VAE for neuromuscular datasets
# Load the datasets
NM_and_opencap_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_NM",
    r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_healthy",
]
train_loader_fine_tune, val_loader_fine_tune = makeDataset(NM_and_opencap_datasets, analysis_angles, batch_size=batch_size)

# define a linear layer classifier of mu to 3 classes
import torch.nn as nn
import copy
class LinearClassifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearClassifier, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.fc(x)

# Define the model
classifier = LinearClassifier(z_dims, 3).to(device)
delta = 1

model_FT = copy.deepcopy(model)
model_FT.load_state_dict(torch.load(savepath, weights_only=True))
# define savepath as the old savepath with _fine_tune added before the .pth
savepath_FT = savepath.replace(".pth", "_fine_tune.pth")
uTraining.fine_tune_vae_save_best(model_FT, classifier, train_loader_fine_tune, val_loader_fine_tune, device, numJoints, time_steps, zTrans_epochs, scale_cache, savepath_FT, delta)
# load the fine-tuned model
model_FT.load_state_dict(torch.load(savepath_FT, weights_only=True))
model_FT.eval()

# %% Plot the Latent space of the model
uTraining.plot_latent_space_all_disorders(model, val_loader_fine_tune, device)
uTraining.plot_latent_space_all_disorders(model_FT, val_loader_fine_tune, device)


# %% SVM Classifying of NM
print("Classifying NM disorders using SVM")
X = []
y = []

label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 2}

for mu in healthy_mu.values():
    X.append(mu['mu'])
    y.append(label_map['Healthy'])

for mu in FSHD_mu.values():
    X.append(mu['mu'])
    y.append(label_map['FSHD'])

for mu in DM_mu.values():
    X.append(mu['mu'])
    y.append(label_map['DM'])

X = np.array(X)
y = np.array(y)

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_y_true = []
all_y_pred = []

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

# Compute and plot overall confusion matrix
cm = confusion_matrix(all_y_true, all_y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Healthy', 'FSHD', 'DM'],
            yticklabels=['Healthy', 'FSHD', 'DM'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('5-Fold Cross-Validated Confusion Matrix: mu')
sns.despine(trim=True)
plt.tight_layout()
plt.show()

# Optional: print classification report
print("Healthy vs FSHD vs DM: mu")
print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'FSHD', 'DM']))

# SVM Classifying of FSHD vs DM
X = []
y = []

label_map = {'FSHD': 0, 'DM': 1}

for mu in FSHD_mu.values():
    X.append(mu['mu'])
    y.append(label_map['FSHD'])

for mu in DM_mu.values():
    X.append(mu['mu'])
    y.append(label_map['DM'])

X = np.array(X)
y = np.array(y)

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_y_true = []
all_y_pred = []

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

# Compute and plot overall confusion matrix
cm = confusion_matrix(all_y_true, all_y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['FSHD', 'DM'],
            yticklabels=['FSHD', 'DM'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('5-Fold Cross-Validated Confusion Matrix: mu')
sns.despine(trim=True)
plt.tight_layout()
plt.show()

# Optional: print classification report
print("FSHD vs DM: mu")
print(classification_report(all_y_true, all_y_pred, target_names=['FSHD', 'DM']))

# SVM Classifying of Healthy vs DM
X = []
y = []

label_map = {'Healthy': 0, 'DM': 1}

for mu in healthy_mu.values():
    X.append(mu['mu'])
    y.append(label_map['Healthy'])

for mu in DM_mu.values():
    X.append(mu['mu'])
    y.append(label_map['DM'])

X = np.array(X)
y = np.array(y)

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_y_true = []
all_y_pred = []

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

# Compute and plot overall confusion matrix
cm = confusion_matrix(all_y_true, all_y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Healthy', 'DM'],
            yticklabels=['Healthy', 'DM'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('5-Fold Cross-Validated Confusion Matrix: mu')
sns.despine(trim=True)
plt.tight_layout()
plt.show()

# Optional: print classification report
print("Healthy vs DM: mu")
print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'DM']))


# SVM Classifying of Healthy vs DM
X = []
y = []

label_map = {'Healthy': 0, 'FSHD': 1}

for mu in healthy_mu.values():
    X.append(mu['mu'])
    y.append(label_map['Healthy'])

for mu in FSHD_mu.values():
    X.append(mu['mu'])
    y.append(label_map['FSHD'])

X = np.array(X)
y = np.array(y)

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_y_true = []
all_y_pred = []

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

# Compute and plot overall confusion matrix
cm = confusion_matrix(all_y_true, all_y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Healthy', 'FSHD'],
            yticklabels=['Healthy', 'FSHD'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('5-Fold Cross-Validated Confusion Matrix: mu')
sns.despine(trim=True)
plt.tight_layout()
plt.show()

# Optional: print classification report
print("Healthy vs FSHD: mu")
print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'FSHD']))

# SVM Classifying of unimpaired vs NM
X = []
y = []

label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 1}

for mu in healthy_mu.values():
    X.append(mu['mu'])
    y.append(label_map['Healthy'])

for mu in FSHD_mu.values():
    X.append(mu['mu'])
    y.append(label_map['FSHD'])

for mu in DM_mu.values():
    X.append(mu['mu'])
    y.append(label_map['DM'])

X = np.array(X)
y = np.array(y)

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_y_true = []
all_y_pred = []

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

# Compute and plot overall confusion matrix
cm = confusion_matrix(all_y_true, all_y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Healthy', 'NM'],
            yticklabels=['Healthy', 'NM'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('5-Fold Cross-Validated Confusion Matrix: mu')
sns.despine(trim=True)
plt.tight_layout()
plt.show()

# Optional: print classification report
print("Healthy vs NM: mu")
print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'NM']))



# %% SVM Classifying of NM with the fine-tuned model
healthy_mu, FSHD_mu, DM_mu = uNM.get_NM_mu_values(model_FT, loader_NM, val_loader_OpenCap, device, add_meta=NM_features_path)
print("Classifying NM disorders using SVM")
X = []
y = []

label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 2}

for mu in healthy_mu.values():
    X.append(mu['mu'])
    y.append(label_map['Healthy'])

for mu in FSHD_mu.values():
    X.append(mu['mu'])
    y.append(label_map['FSHD'])

for mu in DM_mu.values():
    X.append(mu['mu'])
    y.append(label_map['DM'])

X = np.array(X)
y = np.array(y)

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_y_true = []
all_y_pred = []

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

# Compute and plot overall confusion matrix
cm = confusion_matrix(all_y_true, all_y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Healthy', 'FSHD', 'DM'],
            yticklabels=['Healthy', 'FSHD', 'DM'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('5-Fold Cross-Validated Confusion Matrix: mu fine tuned')
sns.despine(trim=True)
plt.tight_layout()
plt.show()

# Optional: print classification report
print("Healthy vs FSHD vs DM: mu fine tuned")
print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'FSHD', 'DM']))

# SVM Classifying of FSHD vs DM
X = []
y = []

label_map = {'FSHD': 0, 'DM': 1}

for mu in FSHD_mu.values():
    X.append(mu['mu'])
    y.append(label_map['FSHD'])

for mu in DM_mu.values():
    X.append(mu['mu'])
    y.append(label_map['DM'])

X = np.array(X)
y = np.array(y)

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_y_true = []
all_y_pred = []

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

# Compute and plot overall confusion matrix
cm = confusion_matrix(all_y_true, all_y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['FSHD', 'DM'],
            yticklabels=['FSHD', 'DM'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('5-Fold Cross-Validated Confusion Matrix: mu fine tuned')
sns.despine(trim=True)
plt.tight_layout()
plt.show()

# Optional: print classification report
print("FSHD vs DM: mu fine tuned")
print(classification_report(all_y_true, all_y_pred, target_names=['FSHD', 'DM']))

# SVM Classifying of Healthy vs DM
X = []
y = []

label_map = {'Healthy': 0, 'DM': 1}

for mu in healthy_mu.values():
    X.append(mu['mu'])
    y.append(label_map['Healthy'])

for mu in DM_mu.values():
    X.append(mu['mu'])
    y.append(label_map['DM'])

X = np.array(X)
y = np.array(y)

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_y_true = []
all_y_pred = []

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

# Compute and plot overall confusion matrix
cm = confusion_matrix(all_y_true, all_y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Healthy', 'DM'],
            yticklabels=['Healthy', 'DM'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('5-Fold Cross-Validated Confusion Matrix: mu fine tuned')
sns.despine(trim=True)
plt.tight_layout()
plt.show()

# Optional: print classification report
print("Healthy vs DM: mu fine tuned")
print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'DM']))


# SVM Classifying of Healthy vs DM
X = []
y = []

label_map = {'Healthy': 0, 'FSHD': 1}

for mu in healthy_mu.values():
    X.append(mu['mu'])
    y.append(label_map['Healthy'])

for mu in FSHD_mu.values():
    X.append(mu['mu'])
    y.append(label_map['FSHD'])

X = np.array(X)
y = np.array(y)

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_y_true = []
all_y_pred = []

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

# Compute and plot overall confusion matrix
cm = confusion_matrix(all_y_true, all_y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Healthy', 'FSHD'],
            yticklabels=['Healthy', 'FSHD'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('5-Fold Cross-Validated Confusion Matrix: mu fine tuned')
sns.despine(trim=True)
plt.tight_layout()
plt.show()

# Optional: print classification report
print("Healthy vs FSHD: mu fine tuned")
print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'FSHD']))

# SVM Classifying of unimpaired vs NM
X = []
y = []

label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 1}

for mu in healthy_mu.values():
    X.append(mu['mu'])
    y.append(label_map['Healthy'])

for mu in FSHD_mu.values():
    X.append(mu['mu'])
    y.append(label_map['FSHD'])

for mu in DM_mu.values():
    X.append(mu['mu'])
    y.append(label_map['DM'])

X = np.array(X)
y = np.array(y)

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_y_true = []
all_y_pred = []

for train_index, test_index in skf.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred)

# Compute and plot overall confusion matrix
cm = confusion_matrix(all_y_true, all_y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Healthy', 'NM'],
            yticklabels=['Healthy', 'NM'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('5-Fold Cross-Validated Confusion Matrix: mu fine tuned')
sns.despine(trim=True)
plt.tight_layout()
plt.show()

# Optional: print classification report
print("Healthy vs NM: mu fine tuned")
print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'NM']))

# %% using parkers features
# print("Classifying NM disorders using SVM")
# X = []
# y = []
#
# label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 2}
#
# for mu in healthy_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['Healthy'])
#
# for mu in FSHD_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['FSHD'])
#
# for mu in DM_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['DM'])
#
# X = np.array(X)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['Healthy', 'FSHD', 'DM'],
#             yticklabels=['Healthy', 'FSHD', 'DM'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: parker_features')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("Healthy vs FSHD vs DM: parker_features")
# print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'FSHD', 'DM']))
#
# # SVM Classifying of FSHD vs DM
# X = []
# y = []
#
# label_map = {'FSHD': 0, 'DM': 1}
#
# for mu in FSHD_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['FSHD'])
#
# for mu in DM_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['DM'])
#
# X = np.array(X)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['FSHD', 'DM'],
#             yticklabels=['FSHD', 'DM'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: parker_features')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("FSHD vs DM: parker_features")
# print(classification_report(all_y_true, all_y_pred, target_names=['FSHD', 'DM']))
#
# # SVM Classifying of Healthy vs DM
# X = []
# y = []
#
# label_map = {'Healthy': 0, 'DM': 1}
#
# for mu in healthy_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['Healthy'])
#
# for mu in DM_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['DM'])
#
# X = np.array(X)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['Healthy', 'DM'],
#             yticklabels=['Healthy', 'DM'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: parker_features')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("Healthy vs DM: parker_features")
# print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'DM']))
#
#
# # SVM Classifying of Healthy vs DM
# X = []
# y = []
#
# label_map = {'Healthy': 0, 'FSHD': 1}
#
# for mu in healthy_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['Healthy'])
#
# for mu in FSHD_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['FSHD'])
#
# X = np.array(X)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['Healthy', 'FSHD'],
#             yticklabels=['Healthy', 'FSHD'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: parker_features')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("Healthy vs FSHD: parker_features")
# print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'FSHD']))
#
# # SVM Classifying of unimpaired vs NM
# X = []
# y = []
#
# label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 1}
#
# for mu in healthy_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['Healthy'])
#
# for mu in FSHD_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['FSHD'])
#
# for mu in DM_mu.values():
#     X.append(mu['parker_features'])
#     y.append(label_map['DM'])
#
# X = np.array(X)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['Healthy', 'NM'],
#             yticklabels=['Healthy', 'NM'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: parker_features')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("Healthy vs NM: parker_features")
# print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'NM']))
#
#
# # %% using 10mwt features
# print("Classifying NM disorders using SVM")
# X = []
# y = []
#
# label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 2}
#
# for mu in healthy_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['Healthy'])
#
# for mu in FSHD_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['FSHD'])
#
# for mu in DM_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['DM'])
#
# X = np.array(X)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['Healthy', 'FSHD', 'DM'],
#             yticklabels=['Healthy', 'FSHD', 'DM'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: 10mwt_features')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("Healthy vs FSHD vs DM: 10mwt_features")
# print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'FSHD', 'DM']))
#
# # SVM Classifying of FSHD vs DM
# X = []
# y = []
#
# label_map = {'FSHD': 0, 'DM': 1}
#
# for mu in FSHD_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['FSHD'])
#
# for mu in DM_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['DM'])
#
# X = np.array(X)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['FSHD', 'DM'],
#             yticklabels=['FSHD', 'DM'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: 10mwt_features')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("FSHD vs DM: 10mwt_features")
# print(classification_report(all_y_true, all_y_pred, target_names=['FSHD', 'DM']))
#
# # SVM Classifying of Healthy vs DM
# X = []
# y = []
#
# label_map = {'Healthy': 0, 'DM': 1}
#
# for mu in healthy_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['Healthy'])
#
# for mu in DM_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['DM'])
#
# X = np.array(X)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['Healthy', 'DM'],
#             yticklabels=['Healthy', 'DM'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: 10mwt_features')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("Healthy vs DM: 10mwt_features")
# print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'DM']))
#
#
# # SVM Classifying of Healthy vs DM
# X = []
# y = []
#
# label_map = {'Healthy': 0, 'FSHD': 1}
#
# for mu in healthy_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['Healthy'])
#
# for mu in FSHD_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['FSHD'])
#
# X = np.array(X)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['Healthy', 'FSHD'],
#             yticklabels=['Healthy', 'FSHD'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: 10mwt_features')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("Healthy vs FSHD: 10mwt_features")
# print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'FSHD']))
#
# # SVM Classifying of unimpaired vs NM
# X = []
# y = []
#
# label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 1}
#
# for mu in healthy_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['Healthy'])
#
# for mu in FSHD_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['FSHD'])
#
# for mu in DM_mu.values():
#     X.append(mu['10mwt_features'])
#     y.append(label_map['DM'])
#
# X = np.array(X)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['Healthy', 'NM'],
#             yticklabels=['Healthy', 'NM'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: 10mwt_features')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("Healthy vs NM: 10mwt_features")
# print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'NM']))


# # %% SVM with Gait speed
# X = []
# y = []
#
# label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 2}
#
# for mu in healthy_mu.values():
#     X.append(mu['gait_speed'])
#     y.append(label_map['Healthy'])
#
# for mu in FSHD_mu.values():
#     X.append(mu['gait_speed'])
#     y.append(label_map['FSHD'])
#
# for mu in DM_mu.values():
#     X.append(mu['gait_speed'])
#     y.append(label_map['DM'])
#
# X = np.array(X).reshape(-1, 1)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['Healthy', 'FSHD', 'DM'],
#             yticklabels=['Healthy', 'FSHD', 'DM'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: Gait Speed')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("Healthy vs FSHD vs DM: gait speed")
# print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'FSHD', 'DM']))
#
# # SVM Classifying of FSHD vs DM
# X = []
# y = []
#
# label_map = {'FSHD': 0, 'DM': 1}
#
# for mu in FSHD_mu.values():
#     X.append(mu['gait_speed'])
#     y.append(label_map['FSHD'])
#
# for mu in DM_mu.values():
#     X.append(mu['gait_speed'])
#     y.append(label_map['DM'])
#
# X = np.array(X).reshape(-1, 1)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['FSHD', 'DM'],
#             yticklabels=['FSHD', 'DM'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: Gait Speed')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("FSHD vs DM: gait speed")
# print(classification_report(all_y_true, all_y_pred, target_names=['FSHD', 'DM']))
#
#
# # SVM Classifying of unimpaired vs NM
# X = []
# y = []
#
# label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 1}
#
# for mu in healthy_mu.values():
#     X.append(mu['gait_speed'])
#     y.append(label_map['Healthy'])
#
# for mu in FSHD_mu.values():
#     X.append(mu['gait_speed'])
#     y.append(label_map['FSHD'])
#
# for mu in DM_mu.values():
#     X.append(mu['gait_speed'])
#     y.append(label_map['DM'])
#
# X = np.array(X).reshape(-1, 1)
# y = np.array(y)
#
# # 5-fold stratified cross-validation
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# all_y_true = []
# all_y_pred = []
#
# for train_index, test_index in skf.split(X, y):
#     X_train, X_test = X[train_index], X[test_index]
#     y_train, y_test = y[train_index], y[test_index]
#
#     clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')  # You can tune these
#     clf.fit(X_train, y_train)
#     y_pred = clf.predict(X_test)
#
#     all_y_true.extend(y_test)
#     all_y_pred.extend(y_pred)
#
# # Compute and plot overall confusion matrix
# cm = confusion_matrix(all_y_true, all_y_pred)
#
# plt.figure(figsize=(6, 5))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=['Healthy', 'NM'],
#             yticklabels=['Healthy', 'NM'])
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('5-Fold Cross-Validated Confusion Matrix: Gait Speed')
# sns.despine(trim=True)
# plt.tight_layout()
# plt.show()
#
# # Optional: print classification report
# print("Healthy vs NM: gait speed")
# print(classification_report(all_y_true, all_y_pred, target_names=['Healthy', 'NM']))


# %% Save the model
torch.save(model.state_dict(), "model_test.pth")

# %% Pie Chart
import matplotlib.pyplot as plt
labels = [
    'Pediatric', 'Young Adults', 'Geriatric',
    'Parkinson\'s', 'Stroke', 'Cerebral Palsy',
    'Hip OA', 'Knee OA', 'Neuromuscular (FSHD)', 'Neuromuscular (DM)'
]
sizes = [5, 184, 121, 26, 47, 8, 105, 82, 26, 55]

# Explode the neuromuscular disorders
explode = [0, 0, 0, 0, 0, 0, 0, 0, 0.2, 0.2]

# Colors
colors = [
    "#A8E6CF",  # Mint
    "#80D9BD", # Minty Fresh
    "#A8E6CF",  # Mint
    "#D8B4E2",  # Lilac
    "#FFF275",  # Mellow Yellow
    "#F28CAC",  # Blush Pink
    "#87CEFA",  # Sky Blue
    "#A6A1E0",  # Periwinkle
    "#FFBCB3",  # Peach
    "#FFB570",  # Apricot
]

# Compute percentages and attach to labels
total = sum(sizes)
labels_with_pct = [
    f"{label}: n={size}"
    for label, size in zip(labels, sizes)
]

# Create figure and axis
fig, ax = plt.subplots(figsize=(14, 12))

# Plot pie chart without `autopct`
wedges, texts = ax.pie(
    sizes,
    labels=labels_with_pct,
    explode=explode,
    colors=colors,
    startangle=90,
    counterclock=False,
    wedgeprops=dict(edgecolor='white', linewidth=2),
    textprops={'fontsize': 22}
)

# Optional: donut-style center
centre_circle = plt.Circle((0, 0), 0.55, fc='white')
fig.gca().add_artist(centre_circle)

# Title and layout
ax.set_title('Participant Distribution by Condition', fontsize=16, weight='bold', pad=20)
ax.axis('equal')
plt.tight_layout()
plt.savefig("pie_chart.svg", bbox_inches='tight', format='svg')

# Show
plt.show()

# %% counting ages
# Assuming the 'loader_healthy' DataLoader has a 'metadata' DataFrame with an 'age' column
metadata_df = train_loader_healthy.dataset.metadata

unique_patients = metadata_df.drop_duplicates(subset='patientId')

# Count the number of unique participants >= 65 years old
count_65_or_older = (unique_patients['age'] >= 65).sum()
count_65_or_older += (unique_patients['age'] == -1).sum()

# Count the number of unique participants < 18 years old
count_under_18 = (unique_patients['age'] < 18).sum()
count_under_18 -= (unique_patients['age'] == -1).sum()

metadata_df = val_loader_healthy.dataset.metadata
unique_patients = metadata_df.drop_duplicates(subset='patientId')
# Count the number of unique participants >= 65 years old
count_65_or_older += (unique_patients['age'] >= 65).sum()
count_65_or_older += (unique_patients['age'] == -1).sum()
# Count the number of unique participants < 18 years old
count_under_18 += (unique_patients['age'] < 18).sum()
count_under_18 -= (unique_patients['age'] == -1).sum()

# Print the results
print(f"Participants >= 65 years old: {count_65_or_older}")
print(f"Participants < 18 years old: {count_under_18}")
print(f"Participants young adults: {310 - count_65_or_older - count_under_18}")
