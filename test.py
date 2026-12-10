# %% Imports
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils"))

from utilsTraining import agematched_mu_values
from utilsUniversalDatasets import makeDataset, makeDataset_no_split, compute_normalization_with_subtalar_override, \
    makeDataset_noWeighting, makeDataset_filtered_KOA
import utilsModels as uModels
import torch
import utilsTraining as uTraining
import utilsSurgery as uSurgery
import numpy as np
import utilsParkinsonsDisease as uPD
from ASB_plotting import plot_combined_figure, plot_combined_figure_whole_body, plot_combined_figure_raw_UPDRS, plot_separate_figures_raw_UPDRS
import utilsNeuroMuscular as uNM
from utilsIO import save_random_stride, numpy_to_storage
import utilsGDI as uGDI
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
import pandas as pd
from scipy.stats import pearsonr, ttest_rel
from statsmodels.stats.anova import AnovaRM
import os
import random
import math
import copy
import matplotlib as mpl
from statsmodels.stats.contingency_tables import mcnemar


os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Parameters
batch_size = 64
time_steps = 24
all_angles = ['time',
              'pelvis_tilt', 'pelvis_list', 'pelvis_rotation',
              'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
              'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips',
              'knee_angle_ips', 'ankle_angle_ips','subtalar_angle_ips',
              'hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra',
              'knee_angle_contra', 'ankle_angle_contra', 'subtalar_angle_contra',
              'lumbar_extension', 'lumbar_bending', 'lumbar_rotation',
              'arm_add_ips', 'arm_flex_ips', 'arm_rot_ips', 'elbow_flex_ips', 'pro_sup_ips',
              'arm_add_contra', 'arm_flex_contra', 'arm_rot_contra', 'elbow_flex_contra', 'pro_sup_contra']
all_angles_no_ankle = ['time',
              'pelvis_tilt', 'pelvis_list', 'pelvis_rotation',
              'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
              'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips',
              'knee_angle_ips', 'ankle_angle_ips',
              'hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra',
              'knee_angle_contra', 'ankle_angle_contra',
              'lumbar_extension', 'lumbar_bending', 'lumbar_rotation',
              'arm_add_ips', 'arm_flex_ips', 'arm_rot_ips', 'elbow_flex_ips', 'pro_sup_ips',
              'arm_add_contra', 'arm_flex_contra', 'arm_rot_contra', 'elbow_flex_contra', 'pro_sup_contra']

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
    r"C:\Users\MoBL2\DATA\CleanedStrides\GaitRetraining_KOA",
    # r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_NM", # NM dataset
    # r"C:\Users\MoBL2\DATA\CleanedStrides\Boari_PD" # PD dataset
]
training_datasets_withoutOpenCap = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_healthy",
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
healthy_datasets_withoutOpenCap = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_healthy"
]

HOA_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_HOA"
]
KOA_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\GaitRetraining_KOA"
]
OpenCap_healthy_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_healthy"
]
stroke_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_stroke"
]
# Datasets without training splits
DM_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_DM"
NM_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_NM"
PD_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\Boari_PD"
FSHD_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_FSHD"
OpenCap_stroke_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_Stroke"

healthy_and_DM_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_DM"
]

training_datasets_withDM = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_healthy",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_HOA",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Criekinge_stroke",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_CP",
    r"C:\Users\MoBL2\DATA\CleanedStrides\Niu_elderly",
    r"C:\Users\MoBL2\DATA\CleanedStrides\GaitRetraining_KOA",
    r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_DM"
]

# %% Load datasets
train_loader, val_loader = makeDataset(training_datasets, analysis_angles, batch_size=batch_size)
train_loader_noWeighting, val_loader_noWeighting = makeDataset_noWeighting(training_datasets, analysis_angles, batch_size=batch_size)

train_loader_noOpenCap, val_loader_noOpenCap = makeDataset(training_datasets_withoutOpenCap, analysis_angles, batch_size=batch_size)

train_loader_healthy, val_loader_healthy = makeDataset(healthy_datasets, analysis_angles, batch_size=batch_size)
train_loader_healthy_noOpenCap, val_loader_healthy_noOpenCap = makeDataset(healthy_datasets_withoutOpenCap, analysis_angles, batch_size=batch_size)
train_loader_healthy_noWeighting, val_loader_healthy_noWeighting = makeDataset_noWeighting(healthy_datasets, analysis_angles, batch_size=batch_size)
train_loader_healthy_OpenCap_noWeighting, val_loader_healthy_OpenCap_noWeighting = makeDataset_noWeighting(OpenCap_healthy_datasets, analysis_angles, batch_size=batch_size)
train_loader_HOA, val_loader_HOA = makeDataset(HOA_datasets, analysis_angles, batch_size=batch_size)
train_loader_KOA, val_loader_KOA = makeDataset(KOA_datasets, analysis_angles, batch_size=batch_size)

train_loader_OpenCap, val_loader_OpenCap = makeDataset(OpenCap_healthy_datasets, analysis_angles, batch_size=batch_size)
train_loader_OpenCap_noWeighting, val_loader_OpenCap_noWeighting = makeDataset_noWeighting(OpenCap_healthy_datasets, analysis_angles, batch_size=batch_size)

train_loader_stroke, val_loader_stroke = makeDataset(stroke_datasets, analysis_angles, batch_size=batch_size)

# Load datasets without splits
loader_NM = makeDataset_no_split(NM_dataset, analysis_angles)
loader_DM = makeDataset_no_split(DM_dataset, analysis_angles)
loader_parkinson = makeDataset_no_split(PD_dataset, analysis_angles)
loader_stroke = makeDataset_no_split(stroke_datasets[0], analysis_angles)
loader_OpenCap_stroke = makeDataset_no_split(OpenCap_stroke_dataset, analysis_angles)

input_dim = numJoints * time_steps
print()


# import Path
from pathlib import Path
trc_path = r"C:\Users\MoBL2\DATA\OA_GaitRetraining"
train_loader_KOA_filtered, val_loader_KOA_filtered = makeDataset_filtered_KOA(KOA_datasets, analysis_angles, trc_path, batch_size=batch_size)

# %% Calcualte the normalization params using the healthy dataset
mean, std = compute_normalization_with_subtalar_override(train_loader_healthy_noWeighting, train_loader_OpenCap_noWeighting, all_angles)
mean = mean.to(device)
# Ensure std is not zero
std = std.to(device)
std[std == 0] = 1e-6

# Save the normalization params
if not os.path.exists("mean_v01.npy"):
    np.save("mean_v01.npy", mean.cpu().numpy())
if not os.path.exists("std_v01.npy"):
    np.save("std_v01.npy", std.cpu().numpy())

# %% Define the model
hidden_layers = [256, 128] # hidden layers for encoder and decoder
z_dims = 16 # setting to 20 for RM ASB analysis
dropout = .1
joint_masks = 0
timepoint_masks = 0 # percentage of timepoints to mask
alpha = 8 # weight for the reconstruction loss
beta = 1 # weight for the KL divergence
gamma = 1 # weight for the gait speed loss

# these were here on accident
# dropout = .1
# joint_masks = 0
# timepoint_masks = 0.1 # percentage of timepoints to mask
# alpha = 8 # weight for the reconstruction loss
# beta = 1 # weight for the KL divergence
# gamma = 4 # weight for the gait speed loss
loss_type = "MAE"
scale_cache = alpha, beta, gamma, loss_type
c_gs = 1
use_regression = True


num_epochs = 400
learning_rate = 3e-5
weight_decay = 1e-6
zTrans_epochs = 64


surgical_hidden_layers = [64]


# # Transformer parameters
# Transformer_dims = 32
# num_heads = 2
# Transformer_layers = 2

# learning rate = 5e-5

savepath = "saved_models_finegrain/vae_model_ve113tap.pth" # mu16 [256, 128]


# Starting with _3, learning rate is now 7e-5


normalization_params = (mean, std)

model = uModels.VariationalAutoEncoder(input_dim, hidden_layers, z_dims, dropout=dropout,
                                       num_masked=joint_masks, timepoint_mask=timepoint_masks, use_gs_regressor=use_regression,
                                       normalize=normalization_params).to(device)
# model = uModels.Transformer_VariationalAutoEncoder(input_dim, hidden_layers, z_dims, Transformer_dims, num_heads, Transformer_layers, dropout=dropout,
#                                                     num_masked=joint_masks, timepoint_mask=timepoint_masks, use_gs_regressor=use_regression,
#                                                     normalize=normalization_params).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


# # %% Train the model
# # train_losses, val_losses = uTraining.train_vae(model, optimizer, train_loader, val_loader, device, numJoints, time_steps, num_epochs, scale_cache)
# train_losses, val_losses, loss_dict = uTraining.train_vae_save_best(model, optimizer, train_loader, val_loader_noOpenCap, device, numJoints, time_steps, num_epochs, scale_cache, savepath)
# # Plot the losses
# uModels.plot_losses(train_losses, val_losses)
# # Plot the loss dict
# uModels.plot_loss_dict(loss_dict)



# %% Analyse Reconstructions
# Load the best model
model.load_state_dict(torch.load(savepath, weights_only=True))

# # resave the model as vae.pt
# torch.save(model.state_dict(), "vae.pth")

# uTraining.plot_hip_flexion_kinematics(model, train_loader_HOA, val_loader_HOA, device, all_angles, 'contra')

# # %% Plot the reconstruction of the model
#
# print()
# # uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'ankle_angle_ips')
# # uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'ankle_angle_contra')
# # uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'knee_angle_ips')
# # uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'knee_angle_contra')
# # uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'hip_flexion_ips')
# # uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, all_angles, 'hip_flexion_contra')
# #
# # print()
# # %% Plot the reconstruction of the model for all angles
# uTraining.plot_reconstruction(model, train_loader_healthy_noWeighting, val_loader_healthy_noOpenCap, device, all_angles, len(all_angles))
# uTraining.plot_reconstruction(model, train_loader_KOA, val_loader_KOA, device, all_angles, len(all_angles))
# # %% Print reconstructions
# print("All subjects Reconstruction MAE")
# train_MAE, val_MAE = uTraining.print_joint_reconstruction_mae_list(model, train_loader_noWeighting, val_loader_noOpenCap, device, all_angles, analysis_angles)
# print()
# print("Healthy subjects Reconstruction MAE")
# train_MAE_healthy, val_MAE_healthy = uTraining.print_joint_reconstruction_mae_list(model, train_loader_healthy_noWeighting, val_loader_healthy_noOpenCap, device, all_angles, analysis_angles)
# print()
# # print("Parkinson's subjects Reconstruction MAE")
# # train_MAE_parkinson, val_MAE_parkinson = uTraining.print_joint_reconstruction_mae_list(model, loader_parkinson, loader_parkinson, device, all_angles, analysis_angles)
# # print()
# # print("OpenCap subjects Reconstruction MAE")
# # train_MAE_opencap, val_MAE_opencap = uTraining.print_joint_reconstruction_mae_list(model, train_loader_OpenCap, val_loader_OpenCap, device, all_angles, analysis_angles)
# # print()
# # print("NM subjects Reconstruction MAE")
# # train_MAE_NM, val_MAE_NM = uTraining.print_joint_reconstruction_mae_list(model, loader_NM, loader_NM, device, all_angles, analysis_angles)
# # print()
#
# # %% Save a random stride of the dataloader
# healthy_mu = uTraining.healthy_mu_values(model, train_loader_healthy_noWeighting, device)
#
# # %%
# randomStridePath = r"C:\Users\MoBL2\DATA\VAE_Strides\random_stride.mot"
# randomStridePath_recon = r"C:\Users\MoBL2\DATA\VAE_Strides\random_stride_recon.mot"
#
# filter_stride = False
#
# stride_printing_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_NM"
# # stride_printing_dataset = NM_dataset
# stride_printing_loader = makeDataset_no_split(stride_printing_dataset, analysis_angles)
#
# mu = save_random_stride(model, stride_printing_loader, all_angles, randomStridePath, randomStridePath_recon, device, from_all_batches=True, filter=filter_stride)
# # convert mu to numpy
# mu = mu.cpu().numpy().flatten()
# # get the healthy mu set
# # print the dmu distance from healthy
# dmu_distance = uTraining.get_normalized_mahalanobis_distance(mu, healthy_mu)
# print(f"Distance from healthy mu: {dmu_distance:.2f}")
#
# # %%
# has_HeCP1 = 'HOA098' in set(val_loader.dataset.metadata['patientId'].astype(str).unique())
# print(has_HeCP1)
# %%
# # # barplot of mu
# #
# # plt.figure(figsize=(10, 6))
# # mu = mu.cpu().numpy().flatten()
# # sns.barplot(x=np.arange(len(mu)), y=mu, color="green")
# # plt.ylim(-3, 3)
# # plt.xlabel("Latent Dimension")
# # plt.ylabel("Value")
# # plt.title("Latent Space Representation")
# # plt.show()
#
#
# # %% In-depth analysis of the model
# # uTraining.print_joint_reconstruction_mae_list(model, train_loader, val_loader, device, all_angles, all_angles)
# # uTraining.print_joint_reconstruction_mae_list(model, loader_parkinson, loader_DM, device, all_angles, all_angles)
# #
# # print()
# # uTraining.get_peak_angle(model, train_loader, device, all_angles.index('knee_angle_ips'), True)
# # uTraining.get_peak_angle(model, val_loader, device, all_angles.index('knee_angle_ips'), True)
# # uTraining.get_peak_angle(model, train_loader, device, all_angles.index('knee_angle_contra'), True)
# # uTraining.get_peak_angle(model, val_loader, device, all_angles.index('knee_angle_contra'), True)
# #
# # # %% Scatterplot of distance vs actual gait speed
# #
# uTraining.plot_linear_fit(model, train_loader, val_loader_noOpenCap, device, subjectTags=True)
# #
# #
# # # %% UMAP Visualization
# # uTraining.plot_latent_space(val_mu_all, val_labels_all, title="Latent Space UMAP Projection: Neuromuscular Disorders")
# training_mus, training_labels = uTraining.plot_latent_space_all_disorders(model, train_loader, device)
# uTraining.plot_latent_space_all_disorders(model, val_loader_noOpenCap, device)
# #
# # # Save the mus and labels to a csv file
# # import pandas as pd
# # df = pd.DataFrame(training_mus)
# # df['labels'] = training_labels
# # df.to_csv(r"C:\Users\MoBL2\DATA\VAE_Strides\latent_space_training.csv", index=False)
#
#
# # #
# # # uTraining.plot_latent_space_all_disorders(model, train_loader, device)
# # # uTraining.plot_latent_space_all_disorders(model, val_loader, device)
#
# # %% Get all healthy mu
# train_mu_healthy, train_labels_healthy, val_mu_healthy, val_labels_healthy = uTraining.plot_linear_fit(model, train_loader_healthy_noWeighting, val_loader_healthy_noOpenCap, device)
#
# # get the average and std of mu
# ave_mu = np.mean(train_mu_healthy, axis=0)
# std_mu = np.std(train_mu_healthy, axis=0)
# # plot the average and std as a bar plot with error bars
# plt.figure(figsize=(10, 6))
# sns.barplot(x=np.arange(len(ave_mu)), y=ave_mu, color="blue", yerr=std_mu)
# plt.ylim(-3, 3)
# plt.xlabel("Latent Dimension")
# plt.ylabel("Value")
# plt.title("Latent Space Representation: Healthy Subjects")
# plt.show()
#
# # %% Display Latent of all Subjects
# train_mu, train_labels, val_mu, val_labels = uTraining.plot_linear_fit(model, train_loader_noWeighting, val_loader_noOpenCap, device)
# # get the average and std of mu
# ave_mu = np.mean(train_mu, axis=0)
# std_mu = np.std(train_mu, axis=0)
# # plot the average and std as a bar plot with error bars
# plt.figure(figsize=(10, 6))
# sns.barplot(x=np.arange(len(ave_mu)), y=ave_mu, color="blue", yerr=std_mu)
# plt.ylim(-3, 3)
# plt.xlabel("Latent Dimension")
# plt.ylabel("Value")
# plt.title("Latent Space Representation (Training): All Subjects")
# plt.show()
#
# ave_mu = np.mean(val_mu, axis=0)
# std_mu = np.std(val_mu, axis=0)
# # plot the average and std as a bar plot with error bars
# plt.figure(figsize=(10, 6))
# sns.barplot(x=np.arange(len(ave_mu)), y=ave_mu, color="blue", yerr=std_mu)
# plt.ylim(-3, 3)
# plt.xlabel("Latent Dimension")
# plt.ylabel("Value")
# plt.title("Latent Space Representation (Validation): All Subjects")
# plt.show()

# %% Get the normalized distance of stroke patients
# Get the average and std of mu
healthy_mus = uTraining.healthy_mu_values(model, train_loader_healthy_noWeighting, device)
stroke_mus = uTraining.stroke_mu_values(model, val_loader, device)
# normalized mahalanobis distance
for mu in stroke_mus: #stoke_mus is an array
    mu['distance'] = uTraining.get_normalized_mahalanobis_distance(mu['mu'], healthy_mus)
# print the average distance
ave_stroke_distance = np.mean([mu['distance'] for mu in stroke_mus])
std_stroke_distance = np.std([mu['distance'] for mu in stroke_mus])
print(f"Average distance: {ave_stroke_distance:.2f} ± {std_stroke_distance:.2f}")

distances =[]
for i in range(len(healthy_mus)):
    others = np.delete(healthy_mus, i, axis=0)
    distance = uTraining.get_normalized_mahalanobis_distance(healthy_mus[i], others)
    distances.append(distance)
plt.figure(figsize=(10, 6))
sns.histplot(distances, bins=30, kde=True)
plt.xlabel("Distance")
plt.ylabel("Frequency")
plt.title("Distance of Healthy Subjects")
plt.show()

threshold2 = np.percentile(distances, 95)
print(f"95th percentile DMU (unimpaired): {threshold2:.2f}")

threshold1 = np.percentile(distances, 75)
print(f"75th percentile DMU (unimpaired): {threshold1:.2f}")

mean_threshold = np.mean(distances)
print(f"Mean DMU (unimpaired training): {mean_threshold:.2f}")

mean_gait_speed = np.mean(train_loader_healthy.dataset.metadata['gait_speed'])
std_gait_speed = np.std(train_loader_healthy.dataset.metadata['gait_speed'])
print(f"Mean Gait Speed (unimpaired training): {mean_gait_speed:.2f} ± {std_gait_speed:.2f} m/s")

mean_gait_speed_stroke = np.mean(loader_stroke.dataset.metadata['gait_speed'])
std_gait_speed_stroke = np.std(loader_stroke.dataset.metadata['gait_speed'])
print(f"Mean Gait Speed (Stroke): {mean_gait_speed_stroke:.2f} ± {std_gait_speed_stroke:.2f} m/s")

#histplot for gait speed
plt.figure(figsize=(10, 6))
sns.histplot(train_loader_healthy.dataset.metadata['gait_speed'], bins=30, kde=True)
plt.xlabel("Gait Speed (m/s)")
plt.ylabel("Frequency")
plt.title("Gait Speed of Unimpaired Training Subjects")
# save the figure
plt.savefig("gait_speed_unimpaired_training_histogram.svg", format='svg', dpi=300)
plt.show()

# 95th percentile of stroke speeds
threshold_gait_speed_stroke = np.percentile(loader_stroke.dataset.metadata['gait_speed'], 95)
print(f"95th percentile Gait Speed (Stroke): {threshold_gait_speed_stroke:.2f} m/s")

# also make a histogram for the stroke mus
plt.figure(figsize=(10, 6))
sns.histplot([mu['distance'] for mu in stroke_mus], bins=30, kde=True)
plt.xlabel("Distance")
plt.ylabel("Frequency")
plt.title("Distance of Stroke Subjects")
plt.axvline(threshold2, color='r', linestyle='--')
plt.show()

# %%
healthy_mus = uTraining.healthy_mu_values(model, train_loader_healthy_noWeighting, device)
unimpaired_mus = uTraining.get_mu_values(model, val_loader_healthy_noOpenCap, device)
opencap_mus = uTraining.get_mu_values(model, val_loader_OpenCap, device)
PD_mus = uTraining.get_mu_values(model, loader_parkinson, device)
PD_on_mus = uTraining.get_mu_values(model, loader_parkinson, device, prepost='on')
PD_off_mus = uTraining.get_mu_values(model, loader_parkinson, device, prepost='off')
HOA_mus = uTraining.get_mu_values(model, val_loader_HOA, device)
stroke_mus = uTraining.get_mu_values(model, val_loader_stroke, device)
# FSHD_mus = uTraining.get_mu_values(model, loader_NM, device, '[\'FSHD\']')
DM_mus = uTraining.get_mu_values(model, loader_NM, device, '[\'DM\']')
KOA_mus = uTraining.get_mu_values(model, val_loader_KOA_filtered, device)


# print the 16 dimensions of the average healthy mu
print("Average Healthy Mu:")
for i in range(len(healthy_mus[0])):
    print(f"Dimension {i+1}: {np.mean([mu[i] for mu in healthy_mus]):.2f} ± {np.std([mu[i] for mu in healthy_mus]):.2f}")
print()
# print the 16 dimensions of the average stroke mu
print("Average Stroke Mu:")
for i in range(len(stroke_mus[0])):
    print(f"Dimension {i+1}: {np.mean([mu[i] for mu in stroke_mus]):.2f} ± {np.std([mu[i] for mu in stroke_mus]):.2f}")
print()
# print the average parkinsons off mu
print("Average Parkinson's Off Mu:")
for i in range(len(PD_off_mus[0])):
    print(f"Dimension {i+1}: {np.mean([mu[i] for mu in PD_off_mus]):.2f} ± {np.std([mu[i] for mu in PD_off_mus]):.2f}")
print()
# print the average myotonic mu
print("Average Myotonic Mu:")
for i in range(len(DM_mus[0])):
    print(f"Dimension {i+1}: {np.mean([mu[i] for mu in DM_mus]):.2f} ± {np.std([mu[i] for mu in DM_mus]):.2f}")
print()

# Compute normalized distances and label them by condition
def compute_distances(mu_array, healthy_mus, condition_name):
    distances = [
        uTraining.get_normalized_mahalanobis_distance(mu, healthy_mus)
        for mu in mu_array
    ]
    return pd.DataFrame({'distance': distances, 'Condition': condition_name})

healthy_dist_dataframe = pd.DataFrame({'distance': distances, 'Condition': 'Healthy'})

# Collect all distance distributions
dfs = []
# dfs.append(compute_distances(opencap_mus, healthy_mus, 'Unimpaired'))
dfs.append(healthy_dist_dataframe)
dfs.append(compute_distances(PD_mus, healthy_mus, 'PD'))
# dfs.append(compute_distances(PD_on_mus, healthy_mus, 'PD On'))
# dfs.append(compute_distances(PD_off_mus, healthy_mus, 'PD Off'))
dfs.append(compute_distances(HOA_mus, healthy_mus, 'HOA'))
dfs.append(compute_distances(stroke_mus, healthy_mus, 'Stroke'))
# dfs.append(compute_distances(FSHD_mus, healthy_mus, 'FSHD'))
dfs.append(compute_distances(DM_mus, healthy_mus, 'DM'))
dfs.append(compute_distances(KOA_mus, healthy_mus, 'KOA'))

# Combine into a single DataFrame
all_distances_df = pd.concat(dfs, ignore_index=True)
condition_colors = {
    'Healthy': '#1fa760',    # More saturated green
    'HOA':     '#a08c37',    # Richer tan/gold
    'KOA':     '#464bbd',    # Deeper blue-violet
    'Stroke':  '#e3427e',    # Stronger pink
    'DM':      '#f6921e',    # Deeper orange
    'PD':      '#2297d3',    # Strong blue
}

# Plot KDE curves
plt.figure(figsize=(7.2, 4))
ax = sns.kdeplot(data=all_distances_df, x='distance', hue='Condition', common_norm=False, linewidth=2, palette=condition_colors, alpha=1)


# Add 95% Mahalanobis threshold line
ax.axvspan(threshold1, threshold2, color='gray', alpha=0.4, label='Potentially Impaired')


# Labels and formatting
plt.xlabel("Distance from Mean Unimpaired (DMU)")
plt.ylabel("Probability Density")

sns.despine(trim=True)
plt.tight_layout()
# save as svg
plt.savefig("DMU_KDE_plot.svg", format='svg', dpi=300)
plt.show()

## a little bit of analysis: print unimpaired training DMU at 50, 75 and 95 percentiles
training_patient_distances = uTraining.get_patient_mean_distances(
    model, train_loader_healthy_noWeighting, device,
    healthy_mus, condition="healthy", prepost=None, agg="median"
)

print()
print(f"DMU P50 (unimpaired training, patient-level): {np.percentile(training_patient_distances, 50):.2f}")
print(f"DMU P25 (unimpaired training, patient-level): {np.percentile(training_patient_distances, 25):.2f}")
print(f"DMU P5  (unimpaired training, patient-level): {np.percentile(training_patient_distances, 5):.2f}")

## and doing the same for unimpaired training gait speeds
training_gait_speeds = uTraining.get_gait_speeds(train_loader_healthy_noWeighting)
print(f"50th percentile Gait Speed (unimpaired training): {np.percentile(training_gait_speeds, 50):.2f} m/s")
print(f"75th percentile Gait Speed (unimpaired training): {np.percentile(training_gait_speeds, 75):.2f} m/s")
print(f"95th percentile Gait Speed (unimpaired training): {np.percentile(training_gait_speeds, 95):.2f} m/s")
print()

#both again, but this time use agematched_mu_values
age_patient_distances = uTraining.get_patient_mean_distances_agematched(
    model, train_loader_healthy_noWeighting, device,
    healthy_mus, agg="median"
)

print(f"DMU P50 (age-matched unimpaired, patient-level): {np.percentile(age_patient_distances, 50):.2f}")
print(f"DMU P25 (age-matched unimpaired, patient-level): {np.percentile(age_patient_distances, 25):.2f}")
print(f"DMU P5  (age-matched unimpaired, patient-level): {np.percentile(age_patient_distances, 5):.2f}")

age_matched_gait_speeds = uTraining.get_agematched_gait_speeds(train_loader_healthy_noWeighting)
print(f"50th percentile Gait Speed (age-matched unimpaired): {np.percentile(age_matched_gait_speeds, 50):.2f} m/s")
print(f"75th percentile Gait Speed (age-matched unimpaired): {np.percentile(age_matched_gait_speeds, 75):.2f} m/s")
print(f"95th percentile Gait Speed (age-matched unimpaired): {np.percentile(age_matched_gait_speeds, 95):.2f} m/s")
print()


# %% Make Dataloaders specifically for surgical effect computation
# Make dataloaders for surgery
train_loader_surgery, val_loader_surgery = makeDataset_noWeighting(HOA_datasets, lower_body_angles, batch_size=batch_size)

# Compute surgical effect using only training data
surgical_effect, surgical_train_avg_pre, surgical_train_avg_post = uSurgery.compute_surgical_effect(train_loader_surgery)
_, surgical_val_avg_pre, surgical_val_avg_post = uSurgery.compute_surgical_effect(val_loader_surgery)

# Apply train surgical effect to patient-mean pre kinematics (train + val)
surgical_train_rmse, surgical_train_mae = uSurgery.apply_surgical_effect_to_patient_means(
    surgical_effect, surgical_train_avg_pre, surgical_train_avg_post
)
surgical_val_rmse, surgical_val_mae = uSurgery.apply_surgical_effect_to_patient_means(
    surgical_effect, surgical_val_avg_pre, surgical_val_avg_post
)

# %% Calculating means and standard errors for RMSE
def mean_se(rmse_dict):
    values = np.array(list(rmse_dict.values()))
    mean = np.mean(values)
    se = np.std(values, ddof=1) / np.sqrt(len(values))  # Standard error
    return mean, se


# %% Neuromuscular Disorders
# Load the datasets
NM_file_path = r"C:\Users\MoBL2\DATA\AddBiomechanics\ScottNM\Metadata.csv"
NM_features_path = r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_NM\video_features.csv"
healthy_mu, FSHD_mu, DM_mu = uNM.get_NM_mu_values(model, loader_NM, val_loader_OpenCap_noWeighting, device, add_meta=NM_features_path)


# Get general healthy mu
ALL_healthy_mu = uTraining.healthy_mu_values(model, train_loader_healthy_noWeighting, device)
#
components, _ = uGDI.get_top_eigenvectors(train_loader_healthy_noWeighting, all_angles, all_angles_no_ankle, num_vectors=16)
healthy_svd_avg, FSHD_svd_avg, DM_svd_avg = uNM.get_NM_svd_values(components, loader_NM, val_loader_OpenCap, all_angles, all_angles_no_ankle)
ALL_healthy_svd = uTraining.healthy_svd_values(components, train_loader_healthy, all_angles, all_angles_no_ankle)
#
# # %% Plot the distance to healthy
#
# Combine distance dictionaries
def combine_distance_dicts(distance_dicts, labels):
    data = []
    for d, label in zip(distance_dicts, labels):
        for pid, vals in d.items():
            data.append({
                'patient_id': pid,
                'group': label,
                'gait_speed': vals['avg_gait_speed'],
                'distance': vals['distance']
            })
    return pd.DataFrame(data)



# %% Redoing this with averaging distance not mu
# Calculate distances
healthy_mus, FSHD_mus, DM_mus = uNM.get_NM_mu_strides(model, loader_NM, val_loader_OpenCap, device, add_meta=NM_features_path)
healthy_svds, FSHD_svds, DM_svds = uNM.get_NM_svd_strides(components, loader_NM, val_loader_OpenCap, all_angles, all_angles_no_ankle)

healthy_distance_avg = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_mu, healthy_mus)
FSHD_distance_avg = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_mu, FSHD_mus)
DM_distance_avg = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_mu, DM_mus)
#
healthy_distance_svd_avg = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_svd, healthy_svds)
FSHD_distance_svd_avg = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_svd, FSHD_svds)
DM_distance_svd_avg = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_svd, DM_svds)

mpl.rcParams['svg.fonttype'] = 'none'  # To keep text as text in Illustrator
mpl.rcParams['pdf.fonttype'] = 42

fig = uNM.plot_NM_vs_metric(healthy_distance_avg, FSHD_distance_avg, DM_distance_avg, NM_file_path, metric="Deviation from Mean Unimpaired")
fig2 = uNM.plot_NM_vs_metric(healthy_distance_svd_avg, FSHD_distance_svd_avg, DM_distance_svd_avg, NM_file_path, metric="Deviation from Mean Unimpaired", method="SVD")
uNM.plot_NM_vs_metric(healthy_distance_avg, FSHD_distance_avg, DM_distance_avg, NM_file_path, metric="Gait Speed", method="Gait Speed")
# uNM.plot_NM_vs_metric(healthy_distance_svd_avg, FSHD_distance_svd_avg, DM_distance_svd_avg, NM_file_path, metric="TFT TUG", method="TFT")

# save fig
fig.savefig("DMU_VAE_avg.svg", format="svg", bbox_inches="tight")

# fig2.savefig("DMU_SVD_avg.svg", format="svg", bbox_inches="tight")

uNM.plot_TFT_vs_distances(healthy_distance_avg, FSHD_distance_avg, DM_distance_avg, NM_file_path, title="TFT Across Muscular Dystrophies")

# %%
# Create DataFrame
distance_dicts = [healthy_distance_svd_avg, FSHD_distance_svd_avg, DM_distance_svd_avg]
labels = ['Healthy', 'FSHD', 'DM']
df = combine_distance_dicts(distance_dicts, labels)

# Plot
plt.figure(figsize=(8, 6))
sns.set_theme(style="whitegrid")
sns.despine(trim=True)

# Scatter plot with group coloring
scatter = sns.scatterplot(data=df, x='gait_speed', y='distance', hue='group', s=70)

# Add single overall regression line (black)
sns.regplot(data=df, x='gait_speed', y='distance', scatter=False, color='black', line_kws={'label': 'Overall Regression'})

# Compute and display Pearson r
r, p = pearsonr(df['gait_speed'], df['distance'])
plt.text(0.05, 0.95, f"Pearson r = {r:.2f}", transform=plt.gca().transAxes,
         fontsize=12, verticalalignment='top', bbox=dict(boxstyle="round", facecolor="white", edgecolor="black"))

# Labels and legend
plt.title("Gait Speed vs Distance (Grouped by Condition): SVD")
plt.xlabel("Average Gait Speed (m/s)")
plt.ylabel("Distance from Healthy Distribution")
plt.legend()
plt.tight_layout()
plt.show()

# %% Train SVMs for healthy vs DM
subject_dicts = [
    ('Healthy', healthy_mu),
    ('DM', DM_mu),
]
class_mapping = {
        '[\'healthy\']': 0,
        '[\'DM\']': 1
    }
label_map = {'Healthy': 0, 'DM': 1}
class_names = ['Healthy', 'DM']

#ensure the classifier is initialized deterministically by setting the seeds again
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
classifier_DM = uModels.LinearClassifier(z_dims, 2).to(device)

acc_10mwt, df_10mwt = uNM.run_feature_svm_cv(subject_dicts, feature_key="10mwt_features", label_map=label_map, class_names=class_names)
acc_parker, df_parker = uNM.run_feature_svm_cv(subject_dicts, feature_key="parker_features", label_map=label_map, class_names=class_names)
acc_mu, df_mu = uNM.run_feature_svm_cv(subject_dicts, feature_key="mu", label_map=label_map, class_names=class_names)
acc_muFT, df_muFT = uNM.run_finetune_and_svm_on_mu(subject_dicts, label_map=label_map, class_names=class_names,
                                                    dataset_paths=[DM_dataset, OpenCap_healthy_datasets[0]], joint_names=all_angles, vae=model,
                                                    classifier=classifier_DM, device=device, numJoints=numJoints,
                                                    num_epochs=64, scale_cache=scale_cache, save_base_path="models/neuromuscular/NM_finetune_Healthy_DM",
                                                    batch_size= batch_size, val_loader_OpenCap=val_loader_OpenCap,
                                                    feature_key="mu", delta=8, time_steps=time_steps,
                                                    use_class_loss=False, class_mapping=class_mapping) # use_class_loss=True to select best model based on classification loss

df_10mwt = df_10mwt.sort_values("pid")
df_parker = df_parker.sort_values("pid")
df_mu = df_mu.sort_values("pid")
df_muFT = df_muFT.sort_values("pid")

assert np.all(df_10mwt.pid.values == df_parker.pid.values)
assert np.all(df_parker.pid.values == df_mu.pid.values)
assert np.all(df_mu.pid.values == df_muFT.pid.values)
a = (df_10mwt.y_pred == df_10mwt.y_true)
b1 = (df_parker.y_pred == df_parker.y_true)
b2 = (df_mu.y_pred == df_mu.y_true)
b3 = (df_muFT.y_pred == df_muFT.y_true)

table1 = [
    [np.sum(a & b1),  np.sum(a & ~b1)],
    [np.sum(~a & b1), np.sum(~a & ~b1)]
]
table2 = [
    [np.sum(a & b2),  np.sum(a & ~b2)],
    [np.sum(~a & b2), np.sum(~a & ~b2)]
]
table3 = [
    [np.sum(a & b3),  np.sum(a & ~b3)],
    [np.sum(~a & b3), np.sum(~a & ~b3)]
]


result = mcnemar(table1, exact=False, correction=True)
print("McNemar's test result for 10mwt vs Parker SVM classifiers:")
print(result)
result = mcnemar(table2, exact=False, correction=True)
print("McNemar's test result for 10mwt vs zero-shot SVM classifiers:")
print(result)
result = mcnemar(table3, exact=False, correction=True)
print("McNemar's test result for 10mwt vs Fine-tuned SVM classifiers:")
print(result)


sns.reset_defaults()
plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})
mpl.rcParams['svg.fonttype'] = 'none'  # To keep text as text in Illustrator
mpl.rcParams['pdf.fonttype'] = 42
df = pd.DataFrame({
    'Feature': ['10mwt', 'mu', 'mu_FT', 'SPACER', 'parker'],
    'Balanced Accuracy': [acc_10mwt, acc_mu, acc_muFT, 0, acc_parker]
})
# Set color palette by feature
feature_palette = {
    '10mwt': '#FFD100',
    'mu': '#43D1AD',
    'mu_FT': '#B4656F',
    'parker': '#034C3C',
    'SPACER': 'white'  # make the bar invisible
}
plt.figure(figsize=(3.5, 3.5))
ax = sns.barplot(data=df, x='Feature', y='Balanced Accuracy', palette=feature_palette)
# Remove the white bar’s edge
for patch, label in zip(ax.patches, df['Feature']):
    if label == 'SPACER':
        patch.set_linewidth(0)
# Add value annotations (skip the spacer)
for patch, label in zip(ax.patches, df['Feature']):
    if label != 'SPACER':
        height = patch.get_height()
        ax.annotate(f"{height:.2f}", (patch.get_x() + patch.get_width()/2, height + 0.01),
                    ha='center', va='bottom', fontsize=8)
# Adjust x-tick labels to hide the SPACER
ax.set_xticks([0, 1, 2, 4])
ax.set_xticklabels(['', '', '', ''])
# Add group labels under the x-axis
plt.text(1, -0.04, 'Walking Features', ha='center', va='top', fontsize=10)
plt.text(4, -0.04, 'Multi-Activity\nFeatures', ha='center', va='top', fontsize=10)
# Final plot formatting
plt.ylim(0, 1)
plt.ylabel('Balanced Accuracy', fontsize=10)
plt.xlabel('')
plt.title('Control vs DM Classification')
sns.despine(trim=True)
plt.tight_layout()
# Custom legend (only show the relevant features, skip spacer)
handles = [
    plt.Rectangle((0,0),1,1, color=feature_palette[feat]) for feat in ['10mwt', 'mu', 'mu_FT', 'parker']
]
labels = ['10m Walk', 'VAE', 'VAE (FT)', 'Multi-Activity']
plt.legend(
    handles,
    labels,
    title='Feature',
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),  # Pushes it just outside the plot on the right
    borderaxespad=0
)
plt.savefig("Healthy_DM_SVM_Classification.svg", format="svg", bbox_inches="tight", dpi=300)
plt.show()

# %% training on all data for healthy vs DM
final_save_path = "models/neuromuscular/NM_finetune_Healthy_DM_FINAL.pth"

vae_final_DM = uNM.finetune_final_model_all_data(
    dataset_paths=[DM_dataset, OpenCap_healthy_datasets[0]],
    joint_names=all_angles,
    vae=model,
    classifier=classifier_DM,
    device=device,
    numJoints=numJoints,
    time_steps=time_steps,
    num_epochs=64,
    scale_cache=scale_cache,
    save_path=final_save_path,
    batch_size=batch_size,
    delta=8,
    use_class_loss=False,
    class_mapping=class_mapping,
)

# print the reconstruction MAE for loader_DM
# # train_MAE_NM, val_MAE_NM = uTraining.print_joint_reconstruction_mae_list(model, loader_NM, loader_NM, device, all_angles, analysis_angles)
MAE_DM_pretrained, _ = uTraining.print_joint_reconstruction_mae_list(model, loader_DM, loader_DM, device, all_angles, analysis_angles)
MAE_DM_finetuned, _ = uTraining.print_joint_reconstruction_mae_list(vae_final_DM, loader_DM, loader_DM, device, all_angles, analysis_angles)


healthy_mus, FSHD_mus, DM_mus = uNM.get_NM_mu_strides(
    vae_final_DM, loader_NM, val_loader_OpenCap, device, add_meta=NM_features_path
)

# ALL_healthy_mu_ft = uTraining.healthy_mu_values(
#     vae_final_DM, train_loader_healthy_noWeighting, device
# )
ALL_healthy_mu_ft = uTraining.get_mu_values(
    vae_final_DM, train_loader_healthy_OpenCap_noWeighting, device
)
healthy_distance_avg_DM = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_mu_ft, healthy_mus)
DM_distance_avg      = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_mu_ft, DM_mus)



fig = uNM.plot_oneNM_vs_metric(
    healthy_distance_avg_DM,
    DM_distance_avg,
    NM_file_path,
    metric="Deviation from Mean Unimpaired",
    tag="DM"
)
fig.savefig("DMU_VAE_fine_tuned.svg", format="svg", bbox_inches="tight")

# %% Train SVMs for healthy vs FSHD
subject_dicts = [
    ('Healthy', healthy_mu),
    ('FSHD', FSHD_mu),
]
class_mapping = {
        '[\'healthy\']': 0,
        '[\'FSHD\']': 1
    }
label_map = {'Healthy': 0, 'FSHD': 1}
class_names = ['Healthy', 'FSHD']

# ensure the classifier is initialized deterministically by setting the seeds again
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
classifier_FSHD = uModels.LinearClassifier(z_dims, 2).to(device)

acc_10mwt, df_10mwt = uNM.run_feature_svm_cv(subject_dicts, feature_key="10mwt_features", label_map=label_map, class_names=class_names)
acc_parker, df_parker = uNM.run_feature_svm_cv(subject_dicts, feature_key="parker_features", label_map=label_map, class_names=class_names)
acc_mu, df_mu = uNM.run_feature_svm_cv(subject_dicts, feature_key="mu", label_map=label_map, class_names=class_names)
acc_muFT, df_muFT = uNM.run_finetune_and_svm_on_mu(subject_dicts, label_map=label_map, class_names=class_names,
                                                    dataset_paths=[FSHD_dataset, OpenCap_healthy_datasets[0]], joint_names=all_angles, vae=model,
                                                    classifier=classifier_FSHD, device=device, numJoints=numJoints,
                                                    num_epochs=64, scale_cache=scale_cache, save_base_path="models/neuromuscular/NM_finetune_Healthy_FSHD",
                                                    batch_size= batch_size, val_loader_OpenCap=val_loader_OpenCap,
                                                    feature_key="mu", delta=8, time_steps=time_steps,
                                                    use_class_loss=False, class_mapping=class_mapping) # use_class_loss=True to select best model based on classification loss

df_10mwt = df_10mwt.sort_values("pid")
df_parker = df_parker.sort_values("pid")
df_mu = df_mu.sort_values("pid")
df_muFT = df_muFT.sort_values("pid")

assert np.all(df_10mwt.pid.values == df_parker.pid.values)
assert np.all(df_parker.pid.values == df_mu.pid.values)
assert np.all(df_mu.pid.values == df_muFT.pid.values)
a = (df_10mwt.y_pred == df_10mwt.y_true)
b1 = (df_parker.y_pred == df_parker.y_true)
b2 = (df_mu.y_pred == df_mu.y_true)
b3 = (df_muFT.y_pred == df_muFT.y_true)

table1 = [
    [np.sum(a & b1),  np.sum(a & ~b1)],
    [np.sum(~a & b1), np.sum(~a & ~b1)]
]
table2 = [
    [np.sum(a & b2),  np.sum(a & ~b2)],
    [np.sum(~a & b2), np.sum(~a & ~b2)]
]
table3 = [
    [np.sum(a & b3),  np.sum(a & ~b3)],
    [np.sum(~a & b3), np.sum(~a & ~b3)]
]


result = mcnemar(table1, exact=False, correction=True)
print("McNemar's test result for 10mwt vs Parker SVM classifiers:")
print(result)
result = mcnemar(table2, exact=False, correction=True)
print("McNemar's test result for 10mwt vs zero-shot SVM classifiers:")
print(result)
result = mcnemar(table3, exact=False, correction=True)
print("McNemar's test result for 10mwt vs Fine-tuned SVM classifiers:")
print(result)

sns.reset_defaults()
plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})
mpl.rcParams['svg.fonttype'] = 'none'  # To keep text as text in Illustrator
mpl.rcParams['pdf.fonttype'] = 42
df = pd.DataFrame({
    'Feature': ['10mwt', 'mu', 'mu_FT', 'SPACER', 'parker'],
    'Balanced Accuracy': [acc_10mwt, acc_mu, acc_muFT, 0, acc_parker]
})
# Set color palette by feature
feature_palette = {
    '10mwt': '#FFD100',
    'mu': '#43D1AD',
    'mu_FT': '#B4656F',
    'parker': '#034C3C',
    'SPACER': 'white'  # make the bar invisible
}
plt.figure(figsize=(3.5, 3.5))
ax = sns.barplot(data=df, x='Feature', y='Balanced Accuracy', palette=feature_palette)
# Remove the white bar’s edge
for patch, label in zip(ax.patches, df['Feature']):
    if label == 'SPACER':
        patch.set_linewidth(0)
# Add value annotations (skip the spacer)
for patch, label in zip(ax.patches, df['Feature']):
    if label != 'SPACER':
        height = patch.get_height()
        ax.annotate(f"{height:.2f}", (patch.get_x() + patch.get_width()/2, height + 0.01),
                    ha='center', va='bottom', fontsize=8)
# Adjust x-tick labels to hide the SPACER
ax.set_xticks([0, 1, 2, 4])
ax.set_xticklabels(['', '', '', ''])
# Add group labels under the x-axis
plt.text(1, -0.04, 'Walking Features', ha='center', va='top', fontsize=10)
plt.text(4, -0.04, 'Multi-Activity\nFeatures', ha='center', va='top', fontsize=10)
# Final plot formatting
plt.ylim(0, 1)
plt.ylabel('Balanced Accuracy', fontsize=10)
plt.xlabel('')
plt.title('Control vs FSHD Classification')
sns.despine(trim=True)
plt.tight_layout()
# Custom legend (only show the relevant features, skip spacer)
handles = [
    plt.Rectangle((0,0),1,1, color=feature_palette[feat]) for feat in ['10mwt', 'mu', 'mu_FT', 'parker']
]
labels = ['10m Walk', 'VAE', 'VAE (FT)', 'Multi-Activity']
plt.legend(
    handles,
    labels,
    title='Feature',
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),  # Pushes it just outside the plot on the right
    borderaxespad=0
)
plt.savefig("Healthy_FSHD_SVM_Classification.svg", format="svg", bbox_inches="tight", dpi=300)
plt.show()

# %% training on all data for healthy vs FSHD
final_save_path = "models/neuromuscular/NM_finetune_Healthy_FSHD_FINAL.pth"

vae_final_FSHD = uNM.finetune_final_model_all_data(
    dataset_paths=[FSHD_dataset, OpenCap_healthy_datasets[0]],
    joint_names=all_angles,
    vae=model,
    classifier=classifier_FSHD,
    device=device,
    numJoints=numJoints,
    time_steps=time_steps,
    num_epochs=64,
    scale_cache=scale_cache,
    save_path=final_save_path,
    batch_size=batch_size,
    delta=8,
    use_class_loss=False,
    class_mapping=class_mapping,
)

# print the reconstruction MAE for loader_FSHD
# # train_MAE_NM, val_MAE_NM = uTraining.print_joint_reconstruction_mae_list(model, loader_NM, loader_NM, device, all_angles, analysis_angles)
loader_FSHD = makeDataset_no_split(FSHD_dataset, analysis_angles)
MAE_FSHD_pretrained, _ = uTraining.print_joint_reconstruction_mae_list(model, loader_FSHD, loader_FSHD, device, all_angles, analysis_angles)
MAE_FSHD_finetuned, _ = uTraining.print_joint_reconstruction_mae_list(vae_final_FSHD, loader_FSHD, loader_FSHD, device, all_angles, analysis_angles)


healthy_mus, FSHD_mus, DMU_mus = uNM.get_NM_mu_strides(
    vae_final_FSHD, loader_NM, val_loader_OpenCap, device, add_meta=NM_features_path
)

# ALL_healthy_mu_ft = uTraining.healthy_mu_values(
#     vae_final_FSHD, train_loader_healthy_noWeighting, device
# )
#

# %% Train SVMs for healthy vs fshd vs DM
subject_dicts = [
    ('Healthy', healthy_mu),
    ('FSHD', FSHD_mu),
    ('DM', DM_mu),
]
class_mapping = {
        '[\'healthy\']': 0,
        '[\'FSHD\']': 1,
        '[\'DM\']': 2
    }
label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 2}
class_names = ['Healthy', 'FSHD', 'DM']
# ensure the classifier is initialized deterministically by setting the seeds again
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
classifier_FSHD_DM = uModels.LinearClassifier(z_dims, 3).to(device)
acc_10mwt, df_10mwt = uNM.run_feature_svm_cv(subject_dicts, feature_key="10mwt_features", label_map=label_map, class_names=class_names)
acc_parker, df_parker = uNM.run_feature_svm_cv(subject_dicts, feature_key="parker_features", label_map=label_map, class_names=class_names)
acc_mu, df_mu = uNM.run_feature_svm_cv(subject_dicts, feature_key="mu", label_map=label_map, class_names=class_names)
acc_muFT, df_muFT = uNM.run_finetune_and_svm_on_mu(subject_dicts, label_map=label_map, class_names=class_names,
                                                    dataset_paths=[FSHD_dataset, DM_dataset, OpenCap_healthy_datasets[0]], joint_names=all_angles, vae=model,
                                                    classifier=classifier_FSHD_DM, device=device, numJoints=numJoints,
                                                    num_epochs=64, scale_cache=scale_cache, save_base_path="models/neuromuscular/NM_finetune_Healthy_FSHD_DM",
                                                    batch_size= batch_size, val_loader_OpenCap=val_loader_OpenCap,
                                                    feature_key="mu", delta=8, time_steps=time_steps,
                                                    use_class_loss=False, class_mapping=class_mapping) # use_class_loss=True to select best model based on classification loss

df_10mwt = df_10mwt.sort_values("pid")
df_parker = df_parker.sort_values("pid")
df_mu = df_mu.sort_values("pid")
df_muFT = df_muFT.sort_values("pid")

assert np.all(df_10mwt.pid.values == df_parker.pid.values)
assert np.all(df_parker.pid.values == df_mu.pid.values)
assert np.all(df_mu.pid.values == df_muFT.pid.values)
a = (df_10mwt.y_pred == df_10mwt.y_true)
b1 = (df_parker.y_pred == df_parker.y_true)
b2 = (df_mu.y_pred == df_mu.y_true)
b3 = (df_muFT.y_pred == df_muFT.y_true)

table1 = [
    [np.sum(a & b1),  np.sum(a & ~b1)],
    [np.sum(~a & b1), np.sum(~a & ~b1)]
]
table2 = [
    [np.sum(a & b2),  np.sum(a & ~b2)],
    [np.sum(~a & b2), np.sum(~a & ~b2)]
]
table3 = [
    [np.sum(a & b3),  np.sum(a & ~b3)],
    [np.sum(~a & b3), np.sum(~a & ~b3)]
]


result = mcnemar(table1, exact=False, correction=True)
print("McNemar's test result for 10mwt vs Parker SVM classifiers:")
print(result)
result = mcnemar(table2, exact=False, correction=True)
print("McNemar's test result for 10mwt vs zero-shot SVM classifiers:")
print(result)
result = mcnemar(table3, exact=False, correction=True)
print("McNemar's test result for 10mwt vs Fine-tuned SVM classifiers:")
print(result)

sns.reset_defaults()
plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})
mpl.rcParams['svg.fonttype'] = 'none'  # To keep text as text in Illustrator
mpl.rcParams['pdf.fonttype'] = 42
df = pd.DataFrame({
    'Feature': ['10mwt', 'mu', 'mu_FT', 'SPACER', 'parker'],
    'Balanced Accuracy': [acc_10mwt, acc_mu, acc_muFT, 0, acc_parker]
})
# Set color palette by feature
feature_palette = {
    '10mwt': '#FFD100',
    'mu': '#43D1AD',
    'mu_FT': '#B4656F',
    'parker': '#034C3C',
    'SPACER': 'white'  # make the bar invisible
}
plt.figure(figsize=(3.5, 3.5))
ax = sns.barplot(data=df, x='Feature', y='Balanced Accuracy', palette=feature_palette)
# Remove the white bar’s edge
for patch, label in zip(ax.patches, df['Feature']):
    if label == 'SPACER':
        patch.set_linewidth(0)
# Add value annotations (skip the spacer)
for patch, label in zip(ax.patches, df['Feature']):
    if label != 'SPACER':
        height = patch.get_height()
        ax.annotate(f"{height:.2f}", (patch.get_x() + patch.get_width()/2, height + 0.01),
                    ha='center', va='bottom', fontsize=8)
# Adjust x-tick labels to hide the SPACER
ax.set_xticks([0, 1, 2, 4])
ax.set_xticklabels(['', '', '', ''])
# Add group labels under the x-axis
plt.text(1, -0.04, 'Walking Features', ha='center', va='top', fontsize=10)
plt.text(4, -0.04, 'Multi-Activity\nFeatures', ha='center', va='top', fontsize=10)
# Final plot formatting
plt.ylim(0, 1)
plt.ylabel('Balanced Accuracy', fontsize=10)
plt.xlabel('')
plt.title('Control vs FSHD vs DM Classification')
sns.despine(trim=True)
plt.tight_layout()
# Custom legend (only show the relevant features, skip spacer)
handles = [
    plt.Rectangle((0,0),1,1, color=feature_palette[feat]) for feat in ['10mwt', 'mu', 'mu_FT', 'parker']
]
labels = ['10m Walk', 'VAE', 'VAE (FT)', 'Multi-Activity']
plt.legend(
    handles,
    labels,
    title='Feature',
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),  # Pushes it just outside the plot on the right
    borderaxespad=0
)
plt.savefig("Healthy_NM_SVM_Classification.svg", format="svg", bbox_inches="tight", dpi=300)
plt.show()

# %% training on all data for healthy vs fshd vs DM`
final_save_path = "models/neuromuscular/NM_finetune_Healthy_FSHD_DM_FINAL.pth"
vae_final_FSHD_DM = uNM.finetune_final_model_all_data(
    dataset_paths=[FSHD_dataset, DM_dataset, OpenCap_healthy_datasets[0]],
    joint_names=all_angles,
    vae=model,
    classifier=classifier_FSHD_DM,
    device=device,
    numJoints=numJoints,
    time_steps=time_steps,
    num_epochs=64,
    scale_cache=scale_cache,
    save_path=final_save_path,
    batch_size=batch_size,
    delta=8,
    use_class_loss=False,
    class_mapping=class_mapping,
)
# print the reconstruction MAE for loader_FSHD and loader_DM
MAE_DM_pretrained, _ = uTraining.print_joint_reconstruction_mae_list(model, loader_DM, loader_DM, device, all_angles, analysis_angles)
MAE_DM_finetuned, _ = uTraining.print_joint_reconstruction_mae_list(vae_final_FSHD_DM, loader_DM, loader_DM, device, all_angles, analysis_angles)
MAE_FSHD_pretrained, _ = uTraining.print_joint_reconstruction_mae_list(model, loader_FSHD, loader_FSHD, device, all_angles, analysis_angles)
MAE_FSHD_finetuned, _ = uTraining.print_joint_reconstruction_mae_list(vae_final_FSHD_DM, loader_FSHD, loader_FSHD, device, all_angles, analysis_angles)

healthy_mus, FSHD_mus, DM_mus = uNM.get_NM_mu_strides(
    vae_final_FSHD_DM, loader_NM, val_loader_OpenCap, device, add_meta=NM_features_path
)

ALL_healthy_mu_ft = uTraining.get_mu_values(
    vae_final_FSHD_DM, train_loader_OpenCap_noWeighting, device
)
healthy_distance_avg_FSHD = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_mu_ft, healthy_mus)
FSHD_distance_avg      = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_mu_ft, FSHD_mus)
DM_distance_avg      = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_mu_ft, DM_mus)
fig = uNM.plot_NM_vs_metric(
    healthy_distance_avg_FSHD,
    FSHD_distance_avg,
    DM_distance_avg,
    NM_file_path,
    metric="Deviation from Mean Unimpaired",
)
fig.savefig("DMU_VAE_fine_tuned_FSHD_DM.svg", format="svg", bbox_inches="tight")


# %%
parkinsons_metadata_path = r"C:\Users\MoBL2\DATA\CleanedStrides\Boari_PD\Metadata.xlsx"
healthy_mu_values = uTraining.healthy_mu_values(model, train_loader_healthy_noWeighting, device)

prepost_mu_strides = uPD.get_prepost_mu_strides(model, loader_parkinson, device)
PD_distances_avg, PD_distances_diff_avg = uPD.calculate_average_stride_distance_to_healthy(healthy_mu_values, prepost_mu_strides)
# doing version 2 with no exclusion
PD_dict_avg_seperate_v2 = uPD.add_metadata_separate_updrs_v2(PD_distances_avg, parkinsons_metadata_path)
# These are to show that UPDRS III is similarly tracked by DMU
uPD.plot_off_distance_vs_updrs_v2(PD_dict_avg_seperate_v2)
uPD.plot_on_distance_vs_updrs_v2(PD_dict_avg_seperate_v2)
uPD.plot_both_on_off_distance_vs_updrs_v2(PD_dict_avg_seperate_v2)

uPD.plot_updrs_iii_on_off_both(PD_dict_avg_seperate_v2)

# These are the actual results by predicting UPDRS scores
uPD.plot_LOSO_distance_vs_updrs(PD_dict_avg_seperate_v2)
# uPD.olr_classification_DMU(PD_dict_avg_seperate_v2)

PD_mu_dict = uPD.add_metadata_to_mu_dict(prepost_mu_strides, parkinsons_metadata_path)

uPD.regress_mu_to_updrs_multivariate_LOSO(PD_mu_dict)

# %% making a bar graph
# DMU goes from .37 and .43 to .63 and .65 for UPDRS II and III respectively. group by UPDRS II and III
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sns.reset_defaults()
plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})
# Create a DataFrame for the bar graph
data = {
    'Features': ['DMU', 'DMU', 'mu', 'mu'],
    'UPDRS': ['UPDRS-II', 'UPDRS-III', 'UPDRS-II', 'UPDRS-III'],
    'Balanced Accuracy': [0.37, 0.43, 0.63, 0.65]
}
df = pd.DataFrame(data)
# Create a bar plot
plt.figure(figsize=(4, 3.5))
sns.barplot(data=df, x='UPDRS', y='Balanced Accuracy', hue='Features', palette=['#2892D7', '#034C3C'])
plt.ylabel('UPDRS Correlation Coefficient')
# no x label
plt.xlabel('')
plt.title('')
plt.ylim(0, 0.8)
plt.legend(title='Features', loc='upper left')
plt.tight_layout()
# take out the top, right and bottom spines
sns.despine(trim=True, top=True, right=True, bottom=True)
plt.savefig("DMU_mu_UPDRS_bar_graph.svg", format="svg", bbox_inches="tight")
plt.show()


# uNM.plot_DM_vs_metric_and_accuracies(
#     healthy_dict=healthy_distance_avg_DM,
#     # healthy_dict=healthy_distance_ft,
#     DM_dict=DM_distance_avg,
#     # DM_dict=DM_distance_ft,
#     path_to_metadata_csv=NM_file_path,
#     acc_10mwt=acc_10mwt,
#     acc_mu=acc_mu,
#     acc_muFT=acc_muFT,
#     acc_parker=acc_parker,
# )

uPD.plot_updrs_bar_and_loso_regression(PD_mu_dict)

# %% Surgical zTransistor Training + Evaluation redo
model.eval()
for p in model.parameters():
    p.requires_grad = False

train_loader_surgery, val_loader_surgery = makeDataset_noWeighting(HOA_datasets, lower_body_angles, batch_size=batch_size)

# --- compute mean μ per patient (TRAIN + VAL separately)
train_mu_pre_mean, train_mu_post_mean, _, _ = uSurgery.compute_surgical_mu_means(train_loader_surgery, model, device)
val_mu_pre_mean,   val_mu_post_mean,   _, _ = uSurgery.compute_surgical_mu_means(val_loader_surgery,   model, device)

# --- define + train zTransistor
zTransistor_path = r"Final_zTransistor_muLevel.pth"
zTransistor = uModels.Z_to_Zprime(z_dims, hidden_layers=surgical_hidden_layers, dropout=0.1).to(device)
zTransistor_optimizer = torch.optim.Adam(zTransistor.parameters(), lr=1e-3)

if os.path.exists(zTransistor_path):
    zTransistor.load_state_dict(torch.load(zTransistor_path, weights_only=True))
    zTransistor.eval()
    print("Loaded zTransistor model")
else:
    zTransistor = uSurgery.train_ztransistor_on_mu_means(
        zTransistor,
        zTransistor_optimizer,
        train_mu_pre_mean,
        train_mu_post_mean,
        device,
        epochs=zTrans_epochs,
        verbose=True
    )
    zTransistor.eval()
    torch.save(zTransistor.state_dict(), zTransistor_path)

# --- latent-space eval
z_rmse_train_lat, z_mae_train_lat = uSurgery.eval_ztransistor_latent(zTransistor, train_mu_pre_mean, train_mu_post_mean, device)
z_rmse_val_lat,   z_mae_val_lat   = uSurgery.eval_ztransistor_latent(zTransistor, val_mu_pre_mean,   val_mu_post_mean,   device)

print("Train latent MAE (mean over patients):", np.mean(list(z_mae_train_lat.values())))
print("Val latent MAE (mean over patients):",   np.mean(list(z_mae_val_lat.values())))

# --- optional decoded eval against mean post kinematics
train_x_pre_mean, train_x_post_mean = uSurgery.compute_surgical_x_means(train_loader_surgery, device)
val_x_pre_mean,   val_x_post_mean   = uSurgery.compute_surgical_x_means(val_loader_surgery,   device)

z_rmse_train_x, z_mae_train_x = uSurgery.eval_ztransistor_decoded(
    zTransistor, model,
    train_mu_pre_mean,
    train_x_post_mean,
    device,
    unnormalize=False  # likely correct if loader outputs normalized
)
z_rmse_val_x, z_mae_val_x = uSurgery.eval_ztransistor_decoded(
    zTransistor, model,
    val_mu_pre_mean,
    val_x_post_mean,
    device,
    unnormalize=False
)

def mean_se(x):
    """
    x can be:
      - dict of pid -> value
      - list/np array of values
    Returns: mean, SE
    """
    if isinstance(x, dict):
        vals = np.array(list(x.values()), dtype=float)
    else:
        vals = np.array(x, dtype=float)

    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan, np.nan

    mean = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return mean, se

surgical_train_mean_mae, surgical_train_se_mae = mean_se(surgical_train_mae)
surgical_val_mean_mae,   surgical_val_se_mae   = mean_se(surgical_val_mae)

z_train_mean_mae, z_train_se_mae = mean_se(z_mae_train_x)
z_val_mean_mae,   z_val_se_mae   = mean_se(z_mae_val_x)

print()
print("Paired T-Test (MAE): Training")
df_melted_train, significance_train, stats_train = uSurgery.compute_paired_ttest_muLevel(surgical_train_mae, z_mae_train_x, "MAE",
                                     dataset_tag="Training", n_comparisons=2, dispersion="SD")

print("Paired T-Test (MAE): Validation")
df_melted_val, significance_val, stats_val = uSurgery.compute_paired_ttest_muLevel(surgical_val_mae, z_mae_val_x, "MAE",
                                        dataset_tag="Validation", n_comparisons=2, dispersion="SD",
                                        savepath="zTransistor_vs_surgical_muLevel_comparison_Validation.svg")

# %% Surgical linear μ->μ baseline (no learned linear layers)
linear_model = uSurgery.train_multivariate_linear_on_mu_means(
    train_mu_pre_mean,
    train_mu_post_mean,
    fit_intercept=True,
    ridge_lambda=0.0,
)

z_rmse_train_x_lin, z_mae_train_x_lin = uSurgery.eval_multivariate_linear_on_decoded_kinematics(
    linear_model,
    model,
    train_mu_pre_mean,
    train_x_post_mean,
    device,
    unnormalize=False,  # keep consistent with your existing decoded eval
)
z_rmse_val_x_lin, z_mae_val_x_lin = uSurgery.eval_multivariate_linear_on_decoded_kinematics(
    linear_model,
    model,
    val_mu_pre_mean,
    val_x_post_mean,
    device,
    unnormalize=False,
)

z_train_mean_mae_lin, z_train_se_mae_lin = mean_se(z_mae_train_x_lin)
z_val_mean_mae_lin, z_val_se_mae_lin = mean_se(z_mae_val_x_lin)
print("Train decoded MAE (mean over patients) [Linear]:", z_train_mean_mae_lin)
print("Val decoded MAE (mean over patients) [Linear]:", z_val_mean_mae_lin)

print()
print("Paired T-Test (MAE): Training (Linear)")
df_melted_train_lin, significance_train_lin, stats_train_lin = uSurgery.compute_paired_ttest_muLevel(
    surgical_train_mae,
    z_mae_train_x_lin,
    "MAE",
    dataset_tag="Training (Linear)",
    n_comparisons=2,
    dispersion="SD",
    method_labels=("Average Effect \nof Surgery", "Linear \nPrediction"),
)

print("Paired T-Test (MAE): Validation (Linear)")
df_melted_val_lin, significance_val_lin, stats_val_lin = uSurgery.compute_paired_ttest_muLevel(
    surgical_val_mae,
    z_mae_val_x_lin,
    "MAE",
    dataset_tag="Validation (Linear)",
    n_comparisons=2,
    dispersion="SD",
    method_labels=("Average Effect \nof Surgery", "Linear \nPrediction"),
    savepath="linear_zTransistor_vs_surgical_muLevel_comparison_Validation.svg",
)

# %% stroke longitudinal analysis
# go through the OpenCap_stroke dataset and compute distances for each subject
healthy_mus = uTraining.healthy_mu_values(model, train_loader_healthy_noWeighting, device)
stroke_subject_distances = uTraining.get_patient_mean_distances(
    model, loader_OpenCap_stroke, device,
    healthy_mus, condition="stroke", prepost=None, agg="mean")
ordering = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, 1, 2, 3, 4]
# inverse mapping: week -> index in distances
inv_order = {week: i for i, week in enumerate(ordering)}
# reorder distances into week order
distances_by_week = [stroke_subject_distances[inv_order[w]]
                     for w in sorted(inv_order)]
print("Stroke Subject Distances by Week:")
for week, dist in enumerate(distances_by_week):
    print(f"Week {week}: {dist}")

# get age_matched mu values for the healthy subjects
age_matched_mus = uTraining.agematched_mu_values(model, train_loader_healthy_noWeighting, device)
# use get the mahalnobis distance from the age-matched mus for the stroke subjects
stroke_age_matched_distances = uTraining.get_patient_mean_distances(
    model, loader_OpenCap_stroke, device,
    age_matched_mus, condition="stroke", prepost=None, agg="mean")
# reorder distances into week order
age_matched_distances_by_week = [stroke_age_matched_distances[inv_order[w]]
                        for w in sorted(inv_order)]
print("Stroke Subject Distances from Age-Matched Mus by Week:")
for week, dist in enumerate(age_matched_distances_by_week):
    print(f"Week {week}: {dist}")

actual_weeks = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]
# print a graph of the distances by week with the actual weeks on the x-axis, and spaced out accordingly
plt.figure(figsize=(10, 6))
plt.plot(actual_weeks, distances_by_week, marker='o', label='From Mean Unimpaired Mus')
plt.plot(actual_weeks, age_matched_distances_by_week, marker='o', label='From Age-Matched Mus')
plt.xticks(actual_weeks)
plt.xlabel("Week")
plt.ylabel("Distance")
plt.title("Stroke Subject Distances Over Weeks")
plt.legend()
plt.show()

# make a casual moving average of 3 points for both distance sets and plot them
window_size = 3
def causal_moving_average(data, window_size):
    data = np.asarray(data)
    out = np.zeros_like(data, dtype=float)

    for t in range(len(data)):
        start = max(0, t - window_size + 1)
        out[t] = data[start:t+1].mean()

    return out
smoothed_distances = causal_moving_average(distances_by_week, window_size)
smoothed_age_matched_distances = causal_moving_average(age_matched_distances_by_week, window_size)
plt.figure(figsize=(10, 6))
plt.plot(actual_weeks, smoothed_distances, marker='o', label='Smoothed From Mean Unimpaired Mus')
plt.plot(actual_weeks, smoothed_age_matched_distances, marker='o', label='Smoothed From Age-Matched Mus')
plt.xticks(actual_weeks)
plt.xlabel("Week")
plt.ylabel("Distance")
plt.title("Smoothed Stroke Subject Distances Over Weeks")
plt.legend()
plt.show()

# %% stroke longitudinal greedy joint impact analysis (OpenCap stroke only)
healthy_mus_longitudinal = uTraining.healthy_mu_values(model, train_loader_healthy_noWeighting, device)

# Build normative donor template: mean healthy trajectory at each time point/joint.
healthy_feature_batches = []
for healthy_batch in train_loader_healthy_noWeighting:
    healthy_feature_batches.append(healthy_batch['features'])
healthy_feature_tensor = torch.cat(healthy_feature_batches, dim=0)  # (N, T, J)
healthy_mean_trajectory = healthy_feature_tensor.mean(dim=0).to(device)  # (T, J)
healthy_std_trajectory = healthy_feature_tensor.std(dim=0, unbiased=True).to(device)  # (T, J)

stroke_metadata = loader_OpenCap_stroke.dataset.metadata.reset_index(drop=True).copy()
stroke_features_np = loader_OpenCap_stroke.dataset.features

if 'prepost' not in stroke_metadata.columns:
    raise ValueError("Longitudinal stroke metadata must include 'prepost' for week selection.")

stroke_metadata['prepost_numeric'] = pd.to_numeric(stroke_metadata['prepost'], errors='coerce')
if stroke_metadata['prepost_numeric'].isna().all():
    raise ValueError("Could not parse any numeric longitudinal weeks from 'prepost'.")

def compute_stride_dmu(feature_stride, vae_model, healthy_reference):
    with torch.no_grad():
        if feature_stride.ndim != 2:
            raise ValueError(f"Expected feature_stride shape (T, J), got {tuple(feature_stride.shape)}")

        feature_stride_batched = feature_stride.unsqueeze(0).contiguous()  # (1, T, J)

        _, _, mu_stride, _, _ = vae_model(feature_stride_batched, use_reparam=False)

    mu_np = mu_stride[0].detach().cpu().numpy()
    return float(uTraining.get_normalized_mahalanobis_distance(mu_np, healthy_reference))


# Reference stride shape from any longitudinal sample (same T, J for all weeks)
_ref_shape = (time_steps, len(all_angles))
if healthy_mean_trajectory.shape != _ref_shape:
    raise ValueError(
        f"Healthy mean trajectory shape {tuple(healthy_mean_trajectory.shape)} does not match expected {_ref_shape}"
    )

candidate_joint_indices = list(range(len(all_angles)))
max_rounds = len(candidate_joint_indices)
top_kinematic_joints = 6

# Week 5 is the first longitudinal time point in this protocol; repeat greedy DMU analysis for selected weeks.
greedy_analysis_weeks = [5, 16]
weekly_greedy_results = {}

for target_week in greedy_analysis_weeks:
    week_indices = stroke_metadata.index[stroke_metadata['prepost_numeric'] == target_week].tolist()
    if len(week_indices) == 0:
        print(f"Greedy joint analysis: no strides found for week {target_week}; skipping.")
        continue

    baseline_stride_idx = week_indices[0]
    baseline_stride = torch.tensor(
        stroke_features_np[baseline_stride_idx], dtype=torch.float32, device=device
    )

    if baseline_stride.shape != _ref_shape:
        raise ValueError(f"Week {target_week}: unexpected baseline stride shape {tuple(baseline_stride.shape)}")

    current_stride = baseline_stride.clone()
    baseline_dmu = compute_stride_dmu(current_stride, model, healthy_mus_longitudinal)

    print()
    print("Greedy Joint Impact Analysis (Longitudinal OpenCap Stroke)")
    print(f"Week (prepost): {target_week}")
    print(f"Baseline stride index within longitudinal dataset: {baseline_stride_idx}")
    print(f"Baseline DMU: {baseline_dmu:.4f}")

    first_pass_history = []
    for joint_idx in candidate_joint_indices:
        candidate_stride = baseline_stride.clone()
        candidate_stride[:, joint_idx] = healthy_mean_trajectory[:, joint_idx]
        candidate_dmu = compute_stride_dmu(candidate_stride, model, healthy_mus_longitudinal)
        first_pass_history.append({
            "joint_idx": joint_idx,
            "joint_name": all_angles[joint_idx],
            "new_dmu": candidate_dmu,
            "delta_dmu": baseline_dmu - candidate_dmu,
        })
    first_pass_history = sorted(first_pass_history, key=lambda x: x["new_dmu"])
    first_pass_top = first_pass_history[:top_kinematic_joints]

    selected_joint_indices = []
    greedy_history = []

    for round_idx in range(max_rounds):
        best_joint_idx = None
        best_dmu = None

        for joint_idx in candidate_joint_indices:
            if joint_idx in selected_joint_indices:
                continue

            candidate_stride = current_stride.clone()
            candidate_stride[:, joint_idx] = healthy_mean_trajectory[:, joint_idx]
            candidate_dmu = compute_stride_dmu(candidate_stride, model, healthy_mus_longitudinal)

            if best_dmu is None or candidate_dmu < best_dmu:
                best_dmu = candidate_dmu
                best_joint_idx = joint_idx

        if best_joint_idx is None:
            break

        previous_dmu = baseline_dmu if len(greedy_history) == 0 else greedy_history[-1]['new_dmu']
        delta_dmu = previous_dmu - best_dmu

        current_stride[:, best_joint_idx] = healthy_mean_trajectory[:, best_joint_idx]
        selected_joint_indices.append(best_joint_idx)
        greedy_history.append({
            'round': round_idx + 1,
            'joint_idx': best_joint_idx,
            'joint_name': all_angles[best_joint_idx],
            'previous_dmu': previous_dmu,
            'new_dmu': best_dmu,
            'delta_dmu': delta_dmu
        })

        print(
            f"Round {round_idx + 1}: selected {all_angles[best_joint_idx]}, "
            f"DMU {previous_dmu:.4f} -> {best_dmu:.4f} (delta {delta_dmu:+.4f})"
        )

    print()
    print(f"Top impactful joints over greedy rounds (week {target_week}):")
    for item in greedy_history:
        print(
            f"  {item['round']}. {item['joint_name']} | "
            f"new DMU: {item['new_dmu']:.4f} | delta: {item['delta_dmu']:+.4f}"
        )

    if len(greedy_history) > 0:
        print(f"Final DMU after {len(greedy_history)} rounds (week {target_week}): {greedy_history[-1]['new_dmu']:.4f}")

    if len(first_pass_top) > 0:
        print(f"Top {len(first_pass_top)} first-pass joints (no sequential replacement) for week {target_week}:")
        for rank_idx, item in enumerate(first_pass_top, start=1):
            print(
                f"  {rank_idx}. {item['joint_name']} | "
                f"new DMU: {item['new_dmu']:.4f} | delta: {item['delta_dmu']:+.4f}"
            )

    weekly_greedy_results[target_week] = {
        "baseline_dmu": baseline_dmu,
        "history": greedy_history,
    }

    # First-pass ranking plot: top joints from independent single-joint tests (no sequential replacement).
    if len(first_pass_top) > 0:
        x_pct = np.linspace(0, 100, time_steps)
        baseline_np = baseline_stride.detach().cpu().numpy()
        mean_np = healthy_mean_trajectory.detach().cpu().numpy()
        std_np = healthy_std_trajectory.detach().cpu().numpy()

        n_plots = len(first_pass_top)
        ncols = 3
        nrows = int(np.ceil(n_plots / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
        axes_flat = axes.flatten()

        for ax_idx, item in enumerate(first_pass_top):
            ax = axes_flat[ax_idx]
            j = item["joint_idx"]
            joint_name = item["joint_name"]
            y_mean = mean_np[:, j]
            y_std = std_np[:, j]
            y_lo = y_mean - y_std
            y_hi = y_mean + y_std
            y_stroke = baseline_np[:, j]

            ax.fill_between(x_pct, y_lo, y_hi, color="C2", alpha=0.20, label="Normative ±1 SD")
            ax.plot(x_pct, y_mean, color="C2", linewidth=2, label="Normative mean")
            ax.plot(x_pct, y_stroke, color="C3", linewidth=2, label=f"Stroke (week {target_week} stride)")
            ax.set_title(f"{ax_idx + 1}. {joint_name}\n(ΔDMU {item['delta_dmu']:+.3f})")
            if joint_name in ("pelvis_tx", "pelvis_ty", "pelvis_tz"):
                ax.set_ylabel("Translation (m)")
            elif joint_name == "time":
                ax.set_ylabel("Time (s)")
            else:
                ax.set_ylabel("Angle (deg)")
            ax.legend(loc="best", fontsize=7)
            sns.despine(ax=ax, trim=True)

        for k in range(n_plots, len(axes_flat)):
            axes_flat[k].set_visible(False)

        fig.suptitle(
            f"Normative vs stroke: week {target_week} baseline stride (top {top_kinematic_joints} first-pass joints)",
            fontsize=12,
            y=1.02,
        )
        plt.tight_layout()
        plot_path = f"stroke_longitudinal_firstpass_week_{target_week:02d}_normative_vs_stride.svg"
        plt.savefig(plot_path, format="svg", dpi=300, bbox_inches="tight")
        plt.show()

    # Normative mean ± std vs this week's baseline stride for the greedy joints (DMU importance order)
    if len(greedy_history) > 0:
        x_pct = np.linspace(0, 100, time_steps)
        baseline_np = baseline_stride.detach().cpu().numpy()
        mean_np = healthy_mean_trajectory.detach().cpu().numpy()
        std_np = healthy_std_trajectory.detach().cpu().numpy()

        kinematic_history = greedy_history[:top_kinematic_joints]
        n_plots = len(kinematic_history)
        ncols = 3
        nrows = int(np.ceil(n_plots / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
        axes_flat = axes.flatten()

        for ax_idx, item in enumerate(kinematic_history):
            ax = axes_flat[ax_idx]
            j = item['joint_idx']
            joint_name = item['joint_name']
            y_mean = mean_np[:, j]
            y_std = std_np[:, j]
            y_lo = y_mean - y_std
            y_hi = y_mean + y_std
            y_stroke = baseline_np[:, j]

            ax.fill_between(x_pct, y_lo, y_hi, color="C0", alpha=0.25, label="Normative ±1 SD")
            ax.plot(x_pct, y_mean, color="C0", linewidth=2, label="Normative mean")
            ax.plot(x_pct, y_stroke, color="C3", linewidth=2, label=f"Stroke (week {target_week} stride)")
            ax.set_title(f"{item['round']}. {joint_name}\n(ΔDMU {item['delta_dmu']:+.3f})")
            ax.set_xlabel("% gait cycle")
            if joint_name in ("pelvis_tx", "pelvis_ty", "pelvis_tz"):
                ax.set_ylabel("Translation (m)")
            elif joint_name == "time":
                ax.set_ylabel("Time (s)")
            else:
                ax.set_ylabel("Angle (deg)")
            ax.legend(loc="best", fontsize=7)
            sns.despine(ax=ax, trim=True)

        for k in range(n_plots, len(axes_flat)):
            axes_flat[k].set_visible(False)

        fig.suptitle(
            f"Normative vs stroke: week {target_week} baseline stride (top {top_kinematic_joints} greedy DMU joints)",
            fontsize=12,
            y=1.02,
        )
        plt.tight_layout()
        plot_path = f"stroke_longitudinal_greedy_week_{target_week:02d}_normative_vs_stride.svg"
        plt.savefig(plot_path, format="svg", dpi=300, bbox_inches="tight")
        plt.show()

# Weekly cumulative stacked joint-impact bars with a DMU=1.0 cutoff marker.
if len(weekly_greedy_results) > 0:
    ordered_weeks = [wk for wk in greedy_analysis_weeks if wk in weekly_greedy_results]
    if len(ordered_weeks) > 0:
        week_segments = {}
        joint_labels_in_order = []
        for wk in ordered_weeks:
            baseline_dmu = weekly_greedy_results[wk]["baseline_dmu"]
            history = weekly_greedy_results[wk]["history"]

            cutoff_idx = None
            for idx, item in enumerate(history):
                if item["new_dmu"] < 1.0:
                    cutoff_idx = idx
                    break

            if cutoff_idx is None:
                included = history
                remaining_contribution = 0.0
            else:
                included = history[:cutoff_idx + 1]
                remaining_contribution = float(sum(max(0.0, item["delta_dmu"]) for item in history[cutoff_idx + 1:]))

            segments = {}
            for item in included:
                joint_name = item["joint_name"]
                contribution = max(0.0, float(item["delta_dmu"]))
                segments[joint_name] = contribution
                if joint_name not in joint_labels_in_order:
                    joint_labels_in_order.append(joint_name)

            if remaining_contribution > 0:
                segments["remaining joints"] = remaining_contribution

            total_contribution = float(sum(segments.values()))
            unresolved_dmu = max(0.0, baseline_dmu - total_contribution)
            segments["unresolved DMU"] = unresolved_dmu
            week_segments[wk] = segments

        palette = sns.color_palette("tab20", n_colors=max(1, len(joint_labels_in_order)))
        joint_colors = {name: palette[idx] for idx, name in enumerate(joint_labels_in_order)}
        joint_colors["remaining joints"] = (0.6, 0.6, 0.6)
        joint_colors["unresolved DMU"] = (0.85, 0.85, 0.85)

        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(ordered_weeks))
        bottoms = np.zeros(len(ordered_weeks), dtype=float)

        stacked_keys = ["unresolved DMU", "remaining joints"] + list(reversed(joint_labels_in_order))
        for key in stacked_keys:
            heights = np.array([week_segments[wk].get(key, 0.0) for wk in ordered_weeks], dtype=float)
            if np.allclose(heights, 0.0):
                continue
            ax.bar(
                x,
                heights,
                bottom=bottoms,
                color=joint_colors[key],
                edgecolor="white",
                linewidth=0.8,
                label=key,
            )
            bottoms = bottoms + heights

        ax.set_xticks(x)
        ax.set_xticklabels([f"Week {wk}" for wk in ordered_weeks])
        ax.set_ylabel("DMU")
        ax.set_title("Weekly cumulative DMU impact by greedy-selected joints")
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="DMU=1.0")
        ax.legend(loc="upper right", fontsize=8)
        sns.despine(ax=ax, trim=True)
        plt.tight_layout()
        plt.savefig("stroke_longitudinal_greedy_cumulative_weekly.svg", format="svg", dpi=300, bbox_inches="tight")
        plt.show()

# %% Criekinge stroke train/val deltaDMU asymmetry (sagittal independent + 3-DOF)
print("\n=== Criekinge stroke deltaDMU asymmetry (train / val) ===")


def compute_batch_dmu(features_batched, vae_model, healthy_reference):
    """Normalized DMU for each stride in features_batched (N, T, J)."""
    with torch.no_grad():
        vae_model.eval()
        _, _, mu, _, _ = vae_model(features_batched.contiguous(), use_reparam=False)
    mus = mu.detach().cpu().numpy()
    return np.array(
        [uTraining.get_normalized_mahalanobis_distance(mus[i], healthy_reference) for i in range(mus.shape[0])],
        dtype=np.float64,
    )


def replace_joints_batch(base_features, joint_indices, norm_mean_traj):
    """Clone batch and set listed joints to normative mean trajectory."""
    out = base_features.clone()
    for j in joint_indices:
        out[:, :, j] = norm_mean_traj[:, j].unsqueeze(0).expand(out.shape[0], -1)
    return out.contiguous()


SAGITTAL_JOINTS_BY_SIDE = {
    "paretic": {
        "hip": "hip_flexion_ips",
        "knee": "knee_angle_ips",
        "ankle": "ankle_angle_ips",
    },
    "non_paretic": {
        "hip": "hip_flexion_contra",
        "knee": "knee_angle_contra",
        "ankle": "ankle_angle_contra",
    },
}


def compute_criekinge_stroke_delta_dmu_rows(stroke_dataset, split_name, encode_batch_size=64):
    features_np = stroke_dataset.features
    metadata = stroke_dataset.metadata.reset_index(drop=True)
    n_strides = len(features_np)

    stride_rows = []
    scenario_builders = []
    for side, joint_map in SAGITTAL_JOINTS_BY_SIDE.items():
        for joint_label, joint_name in joint_map.items():
            j_idx = all_angles.index(joint_name)
            col = f"delta_{side}_{joint_label}"
            scenario_builders.append((col, [j_idx]))
        dof3_indices = [all_angles.index(joint_map[k]) for k in ("hip", "knee", "ankle")]
        scenario_builders.append((f"delta_{side}_3dof", dof3_indices))

    for start in range(0, n_strides, encode_batch_size):
        end = min(start + encode_batch_size, n_strides)
        batch = torch.tensor(
            features_np[start:end], dtype=torch.float32, device=device
        ).contiguous()
        baseline_dmu = compute_batch_dmu(batch, model, healthy_mus_longitudinal)

        scenario_delta = {}
        for col_name, joint_indices in scenario_builders:
            replaced = replace_joints_batch(batch, joint_indices, healthy_mean_trajectory)
            new_dmu = compute_batch_dmu(replaced, model, healthy_mus_longitudinal)
            scenario_delta[col_name] = baseline_dmu - new_dmu

        for local_i in range(end - start):
            global_i = start + local_i
            row = {
                "patient_id": metadata.loc[global_i, "patientId"],
                "split": split_name,
                "stride_index": global_i,
                "baseline_dmu": float(baseline_dmu[local_i]),
            }
            for col_name in scenario_delta:
                row[col_name] = float(scenario_delta[col_name][local_i])
            stride_rows.append(row)

    stride_df = pd.DataFrame(stride_rows)
    value_cols = ["baseline_dmu"] + [col for col, _ in scenario_builders]
    patient_df = (
        stride_df.groupby(["patient_id", "split"], as_index=False)[value_cols]
        .mean()
        .sort_values(["split", "patient_id"])
        .reset_index(drop=True)
    )
    return patient_df, stride_df


stroke_delta_patient_parts = []
stroke_delta_stride_parts = []
for split_name, stroke_dataset in (
    ("train", train_loader_stroke.dataset),
    ("val", val_loader_stroke.dataset),
):
    print(f"Computing independent sagittal deltaDMU for Criekinge stroke ({split_name})...")
    p_df, s_df = compute_criekinge_stroke_delta_dmu_rows(stroke_dataset, split_name)
    stroke_delta_patient_parts.append(p_df)
    stroke_delta_stride_parts.append(s_df)
    print(f"  Participants: {len(p_df)}, strides: {len(s_df)}")

stroke_delta_patient_df = pd.concat(stroke_delta_patient_parts, ignore_index=True)
stroke_delta_stride_df = pd.concat(stroke_delta_stride_parts, ignore_index=True)
stroke_delta_patient_df.to_csv("stroke_delta_dmu_patient_level.csv", index=False)
stroke_delta_stride_df.to_csv("stroke_delta_dmu_stride_level.csv", index=False)
print(f"Saved stroke_delta_dmu_patient_level.csv ({len(stroke_delta_patient_df)} rows)")


def patient_df_to_joint_long(patient_subset):
    """Long format for AnovaRM: one row per participant x side x joint (independent replacements)."""
    records = []
    for _, row in patient_subset.iterrows():
        for side in ("paretic", "non_paretic"):
            for joint in ("hip", "knee", "ankle"):
                records.append(
                    {
                        "patient_id": row["patient_id"],
                        "side": "paretic" if side == "paretic" else "non_paretic",
                        "joint": joint,
                        "delta_dmu": row[f"delta_{side}_{joint}"],
                    }
                )
    return pd.DataFrame(records)


stats_summary_rows = []

for split_label in ("train", "val"):
    subset = stroke_delta_patient_df[stroke_delta_patient_df["split"] == split_label].copy()
    n_participants = len(subset)
    print(f"\n--- Split: {split_label} (n={n_participants}) ---")

    # Paired t-test: paretic vs non-paretic 3-DOF deltaDMU
    if n_participants < 2:
        print("  Paired t-test (3-DOF): skipped (insufficient participants).")
    else:
        paretic_3 = subset["delta_paretic_3dof"].to_numpy(dtype=float)
        non_paretic_3 = subset["delta_non_paretic_3dof"].to_numpy(dtype=float)
        t_stat, p_val = ttest_rel(paretic_3, non_paretic_3)
        mean_diff = float(np.mean(paretic_3 - non_paretic_3))
        print(
            f"  Paired t-test (3-DOF deltaDMU): "
            f"paretic mean={paretic_3.mean():.4f}, non-paretic mean={non_paretic_3.mean():.4f}, "
            f"mean paired diff (paretic - non-paretic)={mean_diff:+.4f}, t={t_stat:.4f}, p={p_val:.4g}"
        )
        stats_summary_rows.append(
            {
                "split": split_label,
                "test": "paired_ttest_3dof",
                "n": n_participants,
                "statistic": float(t_stat),
                "p_value": float(p_val),
                "mean_paretic_3dof": float(paretic_3.mean()),
                "mean_non_paretic_3dof": float(non_paretic_3.mean()),
                "mean_paired_diff_paretic_minus_non_paretic": mean_diff,
            }
        )

    long_joint_df = patient_df_to_joint_long(subset)
    print(f"\n  Mean independent deltaDMU by side and joint ({split_label}):")
    mean_table = (
        long_joint_df.groupby(["side", "joint"])["delta_dmu"]
        .agg(mean="mean", std="std", count="count")
        .reset_index()
    )
    print(mean_table.to_string(index=False))

    if n_participants < 2:
        print("  Repeated-measures ANOVA: skipped (insufficient participants).")
        continue

    try:
        rm_model = AnovaRM(long_joint_df, depvar="delta_dmu", subject="patient_id", within=["side", "joint"])
        rm_results = rm_model.fit()
        print(f"\n  Repeated-measures ANOVA (independent joints, {split_label}):")
        print(rm_results.anova_table.to_string())
        for effect_name, row in rm_results.anova_table.iterrows():
            stats_summary_rows.append(
                {
                    "split": split_label,
                    "test": "AnovaRM_independent_joints",
                    "effect": str(effect_name),
                    "n": n_participants,
                    "statistic": float(row["F Value"]) if "F Value" in row.index else np.nan,
                    "p_value": float(row["Pr > F"]) if "Pr > F" in row.index else np.nan,
                }
            )
    except Exception as exc:
        print(f"  Repeated-measures ANOVA failed for {split_label}: {exc}")

if stats_summary_rows:
    pd.DataFrame(stats_summary_rows).to_csv("stroke_delta_dmu_stats_by_split.csv", index=False)
    print("\nSaved stroke_delta_dmu_stats_by_split.csv")


def plot_3dof_paretic_vs_nonparetic_by_split(patient_df, savepath):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    side_x = {"paretic": 0, "non_paretic": 1}
    side_labels = ["Paretic", "Non-paretic"]

    for ax, split_label in zip(axes, ("train", "val")):
        subset = patient_df[patient_df["split"] == split_label]
        for _, row in subset.iterrows():
            y0, y1 = row["delta_paretic_3dof"], row["delta_non_paretic_3dof"]
            ax.plot([side_x["paretic"], side_x["non_paretic"]], [y0, y1], color="0.75", linewidth=1, zorder=1)
            ax.scatter(side_x["paretic"], y0, color="C3", s=28, alpha=0.85, zorder=2)
            ax.scatter(side_x["non_paretic"], y1, color="C0", s=28, alpha=0.85, zorder=2)

        if len(subset) > 0:
            means = [subset["delta_paretic_3dof"].mean(), subset["delta_non_paretic_3dof"].mean()]
            stds = [subset["delta_paretic_3dof"].std(), subset["delta_non_paretic_3dof"].std()]
            for xi, m, s in zip([0, 1], means, stds):
                ax.plot([xi, xi], [m - s, m + s], color="black", linewidth=2, zorder=3)
                ax.plot([-0.12, 0.12], [m, m], color="black", linewidth=2, zorder=3)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(side_labels)
        ax.set_title(f"{split_label.capitalize()} (n={len(subset)})")
        sns.despine(ax=ax, trim=True)

    axes[0].set_ylabel("ΔDMU (3-DOF sagittal replacement)")
    fig.suptitle("Criekinge stroke: 3-DOF deltaDMU by limb", fontsize=12, y=1.02)
    plt.tight_layout()
    fig.savefig(savepath, format="svg", dpi=300, bbox_inches="tight")
    plt.show()


plot_3dof_paretic_vs_nonparetic_by_split(
    stroke_delta_patient_df,
    "stroke_delta_dmu_3dof_paretic_vs_nonparetic_by_split.svg",
)

# %% age sanity check for DMU
# get all the mus for the health val loader no opencap
all_healthy_mus = uTraining.get_mu_values(
    model, val_loader_healthy_noOpenCap, device
)
# get the distances for each subject
val_subject_distances = uTraining.get_patient_mean_distances(
    model, val_loader_noOpenCap, device,
    all_healthy_mus, condition="stroke", prepost=None, agg="mean")

# %% plot the distances against age for the healthy subjects in the val loader no opencap
dist_and_age_dict = uTraining.get_patient_mean_distances_and_ages(model, train_loader_noWeighting, device, all_healthy_mus)
# should be organized like: patient_data[pid] = (mean_distance, age_by_pid[pid])
ages = []
distances = []
for pid, (dist, age) in dist_and_age_dict.items():
    ages.append(age)
    distances.append(dist)
plt.figure(figsize=(10, 6))
plt.scatter(ages, distances)
plt.xlabel("Age")
plt.ylabel("Distance from Mean Unimpaired Mus")
plt.title("Distance from Mean Unimpaired Mus vs Age for Healthy Subjects")
plt.show()


# %% saving a prosthetic stride for visualization
finetuned_ckpt = "finetuned_model.pth"
prosthetic_path = r"C:\Users\MoBL2\DATA\CleanedStrides_Downhill_nocross_HRnorm"
prosthetic_loader = makeDataset_no_split(prosthetic_path, all_angles)
prosthetic_model = uModels.VariationalAutoEncoder(
    input_dim, hidden_layers, z_dims,
    dropout=dropout,
    num_masked=joint_masks,
    timepoint_mask=timepoint_masks,
    use_gs_regressor=use_regression,
    normalize=normalization_params
).to(device)

prosthetic_model.load_state_dict(torch.load(finetuned_ckpt, weights_only=True))
out_dir = "prosthetic_stride_visualization"
os.makedirs(out_dir, exist_ok=True)
savepath_stride = os.path.join(out_dir, "prosthetic_stride.mot")
savepath_recon = os.path.join(out_dir, "prosthetic_stride_reconstruction.mot")
prosthetic_mu = save_random_stride(
    model=prosthetic_model,
    dataloader=prosthetic_loader,
    joints=analysis_angles,          # IMPORTANT: include "time" as first column (your helper expects that)
    savepath=savepath_stride,
    savepath_recon=savepath_recon,
    device=device,
    from_all_batches=False,          # faster; samples from dataset directly
    filter=False                     # set True if you want lowpass, but see note below
)

print("Saved:", savepath_stride)
print("Saved:", savepath_recon)
# print("mu shape:", tuple(prosthetic_mu.shape))
# print("mu:", prosthetic_mu.detach().cpu().numpy())

# %% visualizing the stroke reconstructions
out_dir = "stroke_opencap_visualization"
os.makedirs(out_dir, exist_ok=True)
savepath_stride = os.path.join(out_dir, "stroke_stride.mot")
savepath_recon = os.path.join(out_dir, "stroke_stride_reconstruction.mot")
stroke_mu = save_random_stride(
    model=model,
    dataloader=loader_OpenCap_stroke,
    joints=analysis_angles,          # IMPORTANT: include "time" as first column (your helper expects that)
    savepath=savepath_stride,
    savepath_recon=savepath_recon,
    device=device,
    from_all_batches=True,           # samples from the already-loaded batches; slower but allows filtering
    filter=True                     # set True to lowpass filter the reconstructions; helps with OpenCap noise
)
print("Saved:", savepath_stride)
print("Saved:", savepath_recon)

# %% export average and week-16 overlay-ready kinematics to .mot
overlay_dir = "stroke_opencap_visualization"
os.makedirs(overlay_dir, exist_ok=True)

# 1) Normative average kinematic curves across healthy training strides.
normative_mean_np = healthy_mean_trajectory.detach().cpu().numpy()
mot_joint_labels = [j.replace('_ips', '_r').replace('_contra', '_l') for j in all_angles]
normative_avg_mot_path = os.path.join(overlay_dir, "normative_average_kinematics.mot")
numpy_to_storage(mot_joint_labels, normative_mean_np, normative_avg_mot_path, datatype='IK')
print("Saved:", normative_avg_mot_path)

# 2) Week 16 stride with only time + pelvis translations replaced by normative averages.
week16_indices = stroke_metadata.index[stroke_metadata['prepost_numeric'] == 16].tolist()
if len(week16_indices) == 0:
    print("Week 16 overlay export skipped: no week 16 strides found.")
else:
    week16_stride_idx = week16_indices[0]
    week16_stride = stroke_features_np[week16_stride_idx].copy()

    replacement_joints = ["time", "pelvis_ty", "pelvis_tx", "pelvis_tz"]
    replacement_joint_indices = [all_angles.index(joint_name) for joint_name in replacement_joints]
    for joint_idx in replacement_joint_indices:
        week16_stride[:, joint_idx] = normative_mean_np[:, joint_idx]

    week16_overlay_mot_path = os.path.join(overlay_dir, "stroke_week16_time_pelvis_from_normative.mot")
    numpy_to_storage(mot_joint_labels, week16_stride, week16_overlay_mot_path, datatype='IK')
    print("Saved:", week16_overlay_mot_path)
    print(f"Week 16 source stride index: {week16_stride_idx}")

