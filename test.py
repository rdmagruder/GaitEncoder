# %% Imports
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
from utils import save_random_stride
import utilsGDI as uGDI
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
import pandas as pd
from scipy.stats import pearsonr
import os
import random
import math
import copy
import matplotlib as mpl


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

# Load datasets
train_loader, val_loader = makeDataset(training_datasets, analysis_angles, batch_size=batch_size)
train_loader_noWeighting, val_loader_noWeighting = makeDataset_noWeighting(training_datasets, analysis_angles, batch_size=batch_size)

train_loader_noOpenCap, val_loader_noOpenCap = makeDataset(training_datasets_withoutOpenCap, analysis_angles, batch_size=batch_size)

train_loader_healthy, val_loader_healthy = makeDataset(healthy_datasets, analysis_angles, batch_size=batch_size)
train_loader_healthy_noOpenCap, val_loader_healthy_noOpenCap = makeDataset(healthy_datasets_withoutOpenCap, analysis_angles, batch_size=batch_size)
train_loader_healthy_noWeighting, val_loader_healthy_noWeighting = makeDataset_noWeighting(healthy_datasets, analysis_angles, batch_size=batch_size)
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
# torch.save(model.state_dict(), "vae.pt")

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
train_loader_surgery, val_loader_surgery = makeDataset(HOA_datasets, lower_body_angles, batch_size=batch_size)

# Compute surgical effect using only training data
surgical_effect, surgical_train_avg_pre, surgical_train_avg_post = uSurgery.compute_surgical_effect(train_loader_surgery)
_, surgical_val_avg_pre, surgical_val_avg_post = uSurgery.compute_surgical_effect(val_loader_surgery)

# Compute RMSE for train, val, and test
surgical_train_rmse, surgical_train_mae = uSurgery.compute_rmse(train_loader_surgery, surgical_effect)
surgical_val_rmse, surgical_val_mae = uSurgery.compute_rmse(val_loader_surgery, surgical_effect)

# %% Train a surgical predictor

# Define the Transistor model
zTransistor_path = r"Final_zTransistor.pth"
zTransistor = uModels.Z_to_Zprime(z_dims, hidden_layers=surgical_hidden_layers, dropout=0.1).to(device)
zTransistor_optimizer = torch.optim.Adam(zTransistor.parameters(), lr=1e-3)
if os.path.exists(zTransistor_path):
    zTransistor.load_state_dict(torch.load(zTransistor_path, weights_only=True))
    zTransistor.eval()
    print("Loaded zTransistor model")
else:
    zTransistor = uSurgery.predict_reconstruction(zTransistor, zTransistor_optimizer, model, surgical_train_avg_pre, surgical_train_avg_post, device, numJoints, time_steps, zTrans_epochs, verbose=True)
    zTransistor.eval()
    torch.save(zTransistor.state_dict(), zTransistor_path)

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
df_melted_val, significance_val = uSurgery.compute_paired_ttest(surgical_val_mae, z_mae_val, "MAE", dataset_tag="Validation", savepath="surgery_validation_ttest.svg")
print()

uSurgery.plot_ztransistor_hip_prediction(zTransistor, model, surgical_train_avg_pre, surgical_train_avg_post, surgical_val_avg_pre, surgical_val_avg_post, all_angles, device, 'contra')


# %% Neuromuscular Disorders
# Load the datasets
NM_file_path = r"C:\Users\MoBL2\DATA\AddBiomechanics\ScottNM\Metadata.csv"
NM_features_path = r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_NM\video_features.csv"
healthy_mu, FSHD_mu, DM_mu = uNM.get_NM_mu_values(model, loader_NM, val_loader_OpenCap_noWeighting, device, add_meta=NM_features_path)

# Get the average and std of mu
# healthy_mu_list = [v['mu'] for v in healthy_mu.values()]
# healthy_mu_avg = np.mean(healthy_mu_list, axis=0)
# healthy_mu_std = np.std(healthy_mu_list, axis=0)
# FSHD_mu_list = [v['mu'] for v in FSHD_mu.values()]
# FSHD_mu_avg = np.mean(FSHD_mu_list, axis=0)
# FSHD_mu_std = np.std(FSHD_mu_list, axis=0)
# DM_mu_list = [v['mu'] for v in DM_mu.values()]
# DM_mu_avg = np.mean(DM_mu_list, axis=0)
# DM_mu_std = np.std(DM_mu_list, axis=0)

# Get general healthy mu
ALL_healthy_mu = uTraining.healthy_mu_values(model, train_loader_healthy_noWeighting, device)
#
# # # Get the average and std of mu
# # ALL_healthy_mu_avg = np.mean(ALL_healthy_mu, axis=0)
# # ALL_healthy_mu_std = np.std(ALL_healthy_mu, axis=0)
#
# # # %% Plot the distance to healthy
# #
# # # Calculate distances
# # healthy_distance = uNM.calculate_distance_to_healthy(ALL_healthy_mu, healthy_mu)
# # FSHD_distance = uNM.calculate_distance_to_healthy(ALL_healthy_mu, FSHD_mu)
# # DM_distance = uNM.calculate_distance_to_healthy(ALL_healthy_mu, DM_mu)
# #
components, _ = uGDI.get_top_eigenvectors(train_loader_healthy_noWeighting, all_angles, all_angles_no_ankle, num_vectors=16)
healthy_svd_avg, FSHD_svd_avg, DM_svd_avg = uNM.get_NM_svd_values(components, loader_NM, val_loader_OpenCap, all_angles, all_angles_no_ankle)
ALL_healthy_svd = uTraining.healthy_svd_values(components, train_loader_healthy, all_angles, all_angles_no_ankle)
#
# healthy_distance_svd = uNM.calculate_distance_to_healthy(ALL_healthy_svd, healthy_svd_avg)
# FSHD_distance_svd = uNM.calculate_distance_to_healthy(ALL_healthy_svd, FSHD_svd_avg)
# DM_distance_svd = uNM.calculate_distance_to_healthy(ALL_healthy_svd, DM_svd_avg)
#
# fig = uNM.plot_NM_vs_metric(healthy_distance, FSHD_distance, DM_distance, NM_file_path, metric="Deviation from Mean Unimpaired")
# fig2 = uNM.plot_NM_vs_metric(healthy_distance_svd, FSHD_distance_svd, DM_distance_svd, NM_file_path, metric="Deviation from Mean Unimpaired", method="SVD")
# uNM.plot_NM_vs_metric(healthy_distance_svd, FSHD_distance_svd, DM_distance_svd, NM_file_path, metric="Gait Speed", method="Gait Speed")
# uNM.plot_NM_vs_metric(healthy_distance_svd, FSHD_distance_svd, DM_distance_svd, NM_file_path, metric="TFT TUG", method="TFT")
#
# #save fig
# fig.savefig("DMU_VAE.svg", format="svg", bbox_inches="tight")
# fig2.savefig("DMU_SVD.svg", format="svg", bbox_inches="tight")
#
# uNM.plot_TFT_vs_distances(healthy_distance, FSHD_distance, DM_distance, NM_file_path, title="TFT Across Muscular Dystrophies")
# # uNM.plot_TFT_vs_distances_nonLinear(healthy_distance, FSHD_distance, DM_distance, NM_file_path, title="TFT Across Muscular Dystrophies: Non-Linear")
#
# # uNM.plot_TFT_vs_distances(healthy_distance_svd, FSHD_distance_svd, DM_distance_svd, NM_file_path, title="TFT Across Muscular Dystrophies: SVD")
# # uNM.plot_TFT_vs_distances_nonLinear(healthy_distance_svd, FSHD_distance_svd, DM_distance_svd, NM_file_path, title="TFT Across Muscular Dystrophies: Non-Linear SVD")
#
# print()
# print()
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
#
# # Create DataFrame
# distance_dicts = [healthy_distance, FSHD_distance, DM_distance]
# labels = ['Healthy', 'FSHD', 'DM']
# df = combine_distance_dicts(distance_dicts, labels)
#
# # Plot
# plt.figure(figsize=(8, 6))
# sns.set_theme(style="whitegrid")
# sns.despine(trim=True)
#
# # Scatter plot with group coloring
# scatter = sns.scatterplot(data=df, x='gait_speed', y='distance', hue='group', s=70)
#
# # Add single overall regression line (black)
# sns.regplot(data=df, x='gait_speed', y='distance', scatter=False, color='black', line_kws={'label': 'Overall Regression'})
#
# # Compute and display Pearson r
# r, p = pearsonr(df['gait_speed'], df['distance'])
# plt.text(0.05, 0.95, f"Pearson r = {r:.2f}", transform=plt.gca().transAxes,
#          fontsize=12, verticalalignment='top', bbox=dict(boxstyle="round", facecolor="white", edgecolor="black"))
#
# # Labels and legend
# plt.title("Gait Speed vs Distance (Grouped by Condition)")
# plt.xlabel("Average Gait Speed (m/s)")
# plt.ylabel("Distance from Healthy Distribution")
# plt.legend()
# plt.tight_layout()
# plt.show()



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
# uNM.plot_NM_vs_metric(healthy_distance_svd_avg, FSHD_distance_svd_avg, DM_distance_svd_avg, NM_file_path, metric="Gait Speed", method="Gait Speed")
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

# # # %% Fine tuning the VAE for neuromuscular datasets
# # train_loader_fine_tune, val_loader_fine_tune = makeDataset([NM_dataset], analysis_angles, batch_size=batch_size)
# # define a linear layer classifier of mu to 2 classes
#
#
# # Define the model
# # classifier = uModels.LinearClassifier(z_dims, 2).to(device)
# # delta = 0
# # #
# # # # model_FT = copy.deepcopy(model)
# # # # model_FT.load_state_dict(torch.load(savepath, weights_only=True))
# # # # # define savepath as the old savepath with _fine_tune added before the .pth
# # # # savepath_FT = savepath.replace(".pth", "_fine_tune.pth")
# # # # uTraining.fine_tune_vae_save_best(model_FT, classifier, train_loader_fine_tune, val_loader_fine_tune, device, numJoints, time_steps, zTrans_epochs, scale_cache, savepath_FT, delta)
# # # # # load the fine-tuned model
# # # # model_FT.load_state_dict(torch.load(savepath_FT, weights_only=True))
# # # # model_FT.eval()
# # #
# # # # %% Plot the Latent space of the model
# # # # uTraining.plot_latent_space_all_disorders(model, val_loader_fine_tune, device)
# # # # uTraining.plot_latent_space_all_disorders(model_FT, val_loader_fine_tune, device)
# # # #
# # # # healthy_mu_FT, FSHD_mu_FT, DM_mu_FT = uNM.get_NM_mu_values(model_FT, loader_NM, val_loader_OpenCap, device, add_meta=NM_features_path)
# # # #
# # # # healthy_distance_FT = uNM.calculate_distance_to_healthy(ALL_healthy_mu, healthy_mu_FT)
# # # # FSHD_distance_FT = uNM.calculate_distance_to_healthy(ALL_healthy_mu, FSHD_mu_FT)
# # # # DM_distance_FT = uNM.calculate_distance_to_healthy(ALL_healthy_mu, DM_mu_FT)
# # # # fig = uNM.plot_NM_vs_metric(healthy_distance_FT, FSHD_distance_FT, DM_distance_FT, NM_file_path, metric="Deviation from Mean Unimpaired")
# # #
# # # # %% Train SVMs
# # # subject_dicts = [
# # #     ('Healthy', healthy_mu),
# # #     ('FSHD', FSHD_mu),
# # #     ('DM', DM_mu),
# # # ]
# # # # subject_dicts_FT = [
# # # #     ('Healthy', healthy_mu_FT),
# # # #     ('FSHD', FSHD_mu_FT),
# # # #     ('DM', DM_mu_FT),
# # # # ]
# # # label_map = {'Healthy': 0, 'FSHD': 1, 'DM': 2}
# # # class_names = ['Healthy', 'FSHD', 'DM']
# # #
# # # acc_10mwt, f1_10mwt = uNM.run_feature_svm_cv(subject_dicts, feature_key="10mwt_features", label_map=label_map, class_names=class_names)
# # # acc_parker, f1_parker = uNM.run_feature_svm_cv(subject_dicts, feature_key="parker_features", label_map=label_map, class_names=class_names)
# # # acc_mu, f1_mu = uNM.run_feature_svm_cv(subject_dicts, feature_key="mu", label_map=label_map, class_names=class_names)
# # # # acc_muFT, f1_muFT = uNM.run_feature_svm_cv(subject_dicts_FT, feature_key="mu", label_map=label_map, class_names=class_names)
# # # acc_muFT, f1_muFT = uNM.run_finetune_and_svm_on_mu(subject_dicts, label_map=label_map, class_names=class_names,
# # #                                                    dataset_paths=[NM_dataset], joint_names=all_angles, vae=model,
# # #                                                    classifier=classifier, device=device, numJoints=numJoints,
# # #                                                    num_epochs=64, scale_cache=scale_cache, save_base_path="NM_finetune",
# # #                                                    batch_size= batch_size, val_loader_OpenCap=val_loader_OpenCap,
# # #                                                    feature_key="mu", delta=1, time_steps=time_steps,
# # #                                                    use_class_loss=True) # use_class_loss=True to select the best model based on classification accuracy
# # # results = {
# # #     # 'Feature': ['10mwt_features', 'parker_features', 'mu'],#, 'mu_FT'],
# # #     # 'Accuracy': [acc_10mwt, acc_parker, acc_mu],#, acc_muFT],
# # #     # 'Weighted F1 Score': [f1_10mwt, f1_parker, f1_mu],#, f1_muFT]
# # #     'Feature': ['10mwt_features', 'parker_features', 'mu', 'mu_FT'],
# # #     'Accuracy': [acc_10mwt, acc_parker, acc_mu, acc_muFT],
# # #     'Weighted F1 Score': [f1_10mwt, f1_parker, f1_mu, f1_muFT]
# # # }
# # #
# # # # Convert to long-form DataFrame for seaborn
# # # df = pd.DataFrame(results)
# # # df_melted = df.melt(id_vars='Feature', var_name='Metric', value_name='Score')
# # #
# # # # Plot
# # # plt.figure(figsize=(8, 5))
# # # sns.barplot(data=df_melted, x='Metric', y='Score', hue='Feature')
# # # plt.ylim(0, 1.0)
# # # plt.title('SVM Classification Performance: 3 Way')
# # # plt.ylabel('Score')
# # # plt.xlabel('Feature Set')
# # # plt.legend(title='Metric')
# # # sns.despine(trim=True)
# # # plt.tight_layout()
# # # plt.show()
# #
# # # %% Train SVMs
# # subject_dicts = [
# #     ('FSHD', FSHD_mu),
# #     ('DM', DM_mu),
# # ]
# # class_mapping = {
# #         '[\'FSHD\']': 0,
# #         '[\'DM\']': 1
# #     }
# # label_map = {'FSHD': 1, 'DM': 2}
# # class_names = ['FSHD', 'DM']
# # classifier_FSHD_DM = uModels.LinearClassifier(z_dims, 2).to(device)
# #
# # acc_10mwt, f1_10mwt = uNM.run_feature_svm_cv(subject_dicts, feature_key="10mwt_features", label_map=label_map, class_names=class_names)
# # acc_parker, f1_parker = uNM.run_feature_svm_cv(subject_dicts, feature_key="parker_features", label_map=label_map, class_names=class_names)
# # acc_mu, f1_mu = uNM.run_feature_svm_cv(subject_dicts, feature_key="mu", label_map=label_map, class_names=class_names)
# # acc_muFT, f1_muFT = uNM.run_finetune_and_svm_on_mu(subject_dicts, label_map=label_map, class_names=class_names,
# #                                                    dataset_paths=[NM_dataset], joint_names=all_angles, vae=model,
# #                                                    classifier=classifier_FSHD_DM, device=device, numJoints=numJoints,
# #                                                    num_epochs=64, scale_cache=scale_cache, save_base_path="NM_finetune_FHSD_DM",
# #                                                    batch_size= batch_size, val_loader_OpenCap=val_loader_OpenCap,
# #                                                    feature_key="mu", delta=1, time_steps=time_steps,
# #                                                    use_class_loss=True, class_mapping=class_mapping) # use_class_loss=True to select best model based on classification loss
# # # %%
# # import matplotlib.pyplot as plt
# # import seaborn as sns
# # import pandas as pd
# # # set the default style for plt of fontsize to be 8 and arial
# # sns.reset_defaults()
# #
# # plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})
# # # reset the style of seaborn to plt default
# #
# #
# # # Include a dummy feature with accuracy = 0 to keep the spacing
# # df = pd.DataFrame({
# #     'Feature': ['10mwt', 'mu', 'mu_FT', 'SPACER', 'parker'],
# #     # 'Balanced Accuracy': [acc_10mwt, acc_mu, acc_muFT, 0, acc_parker]
# #     'Balanced Accuracy': [.55, acc_mu, acc_muFT, 0, .83],
# # })
# #
# # # Set color palette by feature
# # feature_palette = {
# #     '10mwt': '#1f77b4',
# #     'mu': '#ff7f0e',
# #     'mu_FT': '#d62728',
# #     'parker': '#2ca02c',
# #     'SPACER': 'white'  # make the bar invisible
# # }
# #
# # # Plot with x=Feature, color by Feature
# # plt.figure(figsize=(3.5, 3.5))
# # ax = sns.barplot(data=df, x='Feature', y='Balanced Accuracy', palette=feature_palette)
# #
# # # Remove the white bar’s edge
# # for patch, label in zip(ax.patches, df['Feature']):
# #     if label == 'SPACER':
# #         patch.set_linewidth(0)
# #
# # # Add value annotations (skip the spacer)
# # for patch, label in zip(ax.patches, df['Feature']):
# #     if label != 'SPACER':
# #         height = patch.get_height()
# #         ax.annotate(f"{height:.2f}", (patch.get_x() + patch.get_width()/2, height + 0.01),
# #                     ha='center', va='bottom', fontsize=8)
# #
# # # Adjust x-tick labels to hide the SPACER
# # ax.set_xticks([0, 1, 2, 4])
# # ax.set_xticklabels(['', '', '', ''])
# #
# # # Add group labels under the x-axis
# # plt.text(1, -0.04, 'Walking Features', ha='center', va='top', fontsize=10)
# # plt.text(4, -0.04, 'Multi-Activity\nFeatures', ha='center', va='top', fontsize=10)
# #
# # # Final plot formatting
# # plt.ylim(0, 1)
# # plt.ylabel('Balanced Accuracy', fontsize=10)
# # plt.xlabel('')
# # plt.title('FSHD vs DM Classification')
# # sns.despine(trim=True)
# # plt.tight_layout()
# #
# # # Custom legend (only show the relevant features, skip spacer)
# # handles = [
# #     plt.Rectangle((0,0),1,1, color=feature_palette[feat]) for feat in ['10mwt', 'mu', 'mu_FT', 'parker']
# # ]
# # labels = ['10m Walk', 'VAE', 'VAE (FT)', 'Multi-Activity']
# # plt.legend(
# #     handles,
# #     labels,
# #     title='Feature',
# #     loc='center left',
# #     bbox_to_anchor=(1.02, 0.5),  # Pushes it just outside the plot on the right
# #     borderaxespad=0
# # )
# # plt.savefig("FSHD_DM_SVM_Classification.svg", format="svg", bbox_inches="tight", dpi=300)
# # plt.show()
# # #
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
classifier_DM = uModels.LinearClassifier(z_dims, 2).to(device)

acc_10mwt, f1_10mwt = uNM.run_feature_svm_cv(subject_dicts, feature_key="10mwt_features", label_map=label_map, class_names=class_names)
acc_parker, f1_parker = uNM.run_feature_svm_cv(subject_dicts, feature_key="parker_features", label_map=label_map, class_names=class_names)
acc_mu, f1_mu = uNM.run_feature_svm_cv(subject_dicts, feature_key="mu", label_map=label_map, class_names=class_names)
acc_muFT, f1_muFT = uNM.run_finetune_and_svm_on_mu(subject_dicts, label_map=label_map, class_names=class_names,
                                                    dataset_paths=[DM_dataset, OpenCap_healthy_datasets[0]], joint_names=all_angles, vae=model,
                                                    classifier=classifier_DM, device=device, numJoints=numJoints,
                                                    num_epochs=64, scale_cache=scale_cache, save_base_path="NM_finetune_Healthy_DM",
                                                    batch_size= batch_size, val_loader_OpenCap=val_loader_OpenCap,
                                                    feature_key="mu", delta=8, time_steps=time_steps,
                                                    use_class_loss=False, class_mapping=class_mapping) # use_class_loss=True to select best model based on classification loss

# acc_muFT, f1_muFT, healthy_distance_ft, DM_distance_ft = uNM.run_finetune_and_svm_on_mu_withDMU(subject_dicts, label_map=label_map, class_names=class_names,
#                                                     dataset_paths=[DM_dataset, OpenCap_healthy_datasets[0]], joint_names=all_angles, vae=model,
#                                                     classifier=classifier_DM, device=device, numJoints=numJoints,
#                                                     num_epochs=64, scale_cache=scale_cache, save_base_path="NM_finetune_Healthy_DM_withDMU",
#                                                     batch_size= batch_size, val_loader_OpenCap=val_loader_OpenCap,
#                                                     feature_key="mu", delta=8, time_steps=time_steps,
#                                                     use_class_loss=False, class_mapping=class_mapping) # use_class_loss=True to select best model based on classification loss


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
final_save_path = "NM_finetune_Healthy_DM_FINAL.pth"

vae_final, (train_eval_loader_final, val_eval_loader_final) = uNM.finetune_final_model_all_data(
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
MAE_DM_finetuned, _ = uTraining.print_joint_reconstruction_mae_list(vae_final, loader_DM, loader_DM, device, all_angles, analysis_angles)


healthy_mus, FSHD_mus, DM_mus = uNM.get_NM_mu_strides(
    vae_final, loader_NM, val_loader_OpenCap, device, add_meta=NM_features_path
)

ALL_healthy_mu_ft = uTraining.healthy_mu_values(
    vae_final, train_loader_healthy_noWeighting, device
)
healthy_distance_avg = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_mu_ft, healthy_mus)
DM_distance_avg      = uNM.calculate_average_stride_distance_to_healthy(ALL_healthy_mu_ft, DM_mus)

# If you don’t care about FSHD, pass None or an empty array (see next section)
FSHD_distance_avg    = None

fig = uNM.plot_DM_vs_metric(
    healthy_distance_avg,
    DM_distance_avg,
    NM_file_path,
    metric="Deviation from Mean Unimpaired"
)
fig.savefig("DMU_VAE_fine_tuned.svg", format="svg", bbox_inches="tight")


# from sklearn.model_selection import StratifiedKFold
# from sklearn.svm import SVC
# from sklearn.metrics import balanced_accuracy_score
# import numpy as np
# import pandas as pd
#
# def flatten_subjects(subject_dicts, feature_key, label_map):
#     """Return arrays X, y, ids keeping a stable order."""
#     X, y, ids = [], [], []
#     for label_str, subj_dict in subject_dicts:
#         for pid, sample in subj_dict.items():
#             X.append(np.atleast_1d(sample[feature_key]).astype(float))
#             y.append(label_map[label_str])
#             ids.append(pid)
#     return np.vstack(X), np.array(y), np.array(ids)
#
# def run_svm_cv_collect_preds(subject_dicts, feature_key, label_map, n_splits=5, random_state=42):
#     X, y, ids = flatten_subjects(subject_dicts, feature_key, label_map)
#     skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
#
#     rows = []
#     for fold, (tr, te) in enumerate(skf.split(X, y), start=1):
#         clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')
#         clf.fit(X[tr], y[tr])
#         yhat = clf.predict(X[te])
#         for pid, yt, yp in zip(ids[te], y[te], yhat):
#             rows.append({"pid": pid, "fold": fold, "y_true": int(yt), "y_pred": int(yp)})
#     df = pd.DataFrame(rows).sort_values(["fold","pid"]).reset_index(drop=True)
#
#     bal_acc = balanced_accuracy_score(df["y_true"], df["y_pred"])
#     return bal_acc, df
#
# acc_10mwt, df_10mwt = run_svm_cv_collect_preds(subject_dicts, "10mwt_features", label_map)
# acc_parker, df_parker = run_svm_cv_collect_preds(subject_dicts, "parker_features", label_map)
# acc_mu,     df_mu     = run_svm_cv_collect_preds(subject_dicts, "mu",              label_map)
# acc_muFT, df_muFT = uNM.run_finetune_and_svm_on_mu(
#     subject_dicts, label_map, class_names,
#     dataset_paths=[DM_dataset, OpenCap_healthy_datasets[0]],
#     joint_names=all_angles, vae=model, classifier=classifier_DM, device=device,
#     numJoints=numJoints, time_steps=time_steps, num_epochs=64, scale_cache=scale_cache,
#     save_base_path="NM_finetune_Healthy_DM", batch_size=batch_size,
#     val_loader_OpenCap=val_loader_OpenCap, feature_key="mu", delta=8,
#     use_class_loss=False, class_mapping=class_mapping, return_balanced_acc=True
# )
#
#
# from scipy.stats import binomtest
# from math import isfinite
#
# def mcnemar_from_predictions(df_A, df_B, exact_threshold=25, use_continuity=True):
#     """
#     df_* must have columns: pid, fold, y_true, y_pred
#     Returns a DataFrame of per-fold results and an aggregate result.
#     """
#     def mcnemar_counts(a_correct, b_correct):
#         # a_correct/b_correct are boolean arrays for the SAME samples
#         b01 = np.sum((a_correct == 1) & (b_correct == 0))  # A correct, B wrong
#         b10 = np.sum((a_correct == 0) & (b_correct == 1))  # A wrong, B correct
#         return b01, b10
#
#     fold_results = []
#     for f in sorted(set(df_A["fold"]) & set(df_B["fold"])):
#         A = df_A[df_A["fold"] == f]
#         B = df_B[df_B["fold"] == f]
#         # align by pid
#         merged = A.merge(B, on="pid", suffixes=("_A","_B"))
#         # (optional) ensure same y_true in both; if not, keep rows where they match
#         merged = merged[merged["y_true_A"] == merged["y_true_B"]].copy()
#         if merged.empty:
#             continue
#
#         a_corr = (merged["y_pred_A"] == merged["y_true_A"]).to_numpy().astype(int)
#         b_corr = (merged["y_pred_B"] == merged["y_true_A"]).to_numpy().astype(int)
#         b01, b10 = mcnemar_counts(a_corr, b_corr)
#         n_discord = b01 + b10
#
#         if n_discord == 0:
#             pval = 1.0  # no discordant pairs -> no evidence of difference
#             stat = 0.0
#             method = "degenerate (no discordant pairs)"
#         elif n_discord < exact_threshold:
#             # exact binomial test on the smaller discordant cell
#             pval = 2 * binomtest(k=min(b01,b10), n=n_discord, p=0.5, alternative='two-sided').pvalue
#             stat = np.nan
#             method = "exact binomial (small discordant count)"
#         else:
#             # chi-square with or without continuity correction
#             diff = abs(b01 - b10)
#             if use_continuity:
#                 stat = (max(diff - 1, 0) ** 2) / n_discord
#             else:
#                 stat = (diff ** 2) / n_discord
#             # 1 df chi-square p-value:
#             # We can approximate via survival function of chi2 with 1 df:
#             # but to avoid extra imports, use a rough mapping via survival function if desired.
#             # Better: import from scipy.stats
#             from scipy.stats import chi2
#             pval = chi2.sf(stat, df=1)
#             method = "chi-square (large-sample)"
#
#         fold_results.append({"fold": f, "b01": b01, "b10": b10, "n_discord": n_discord, "stat": stat, "pval": pval, "method": method})
#
#     fold_df = pd.DataFrame(fold_results)
#
#     # Aggregate across folds by stacking all paired samples, then doing one McNemar:
#     Aall = df_A.copy()
#     Ball = df_B.copy()
#     merged_all = Aall.merge(Ball, on=["fold","pid"], suffixes=("_A","_B"))
#     merged_all = merged_all[merged_all["y_true_A"] == merged_all["y_true_B"]]
#     a_corr_all = (merged_all["y_pred_A"] == merged_all["y_true_A"]).to_numpy().astype(int)
#     b_corr_all = (merged_all["y_pred_B"] == merged_all["y_true_A"]).to_numpy().astype(int)
#     b01_all = int(np.sum((a_corr_all == 1) & (b_corr_all == 0)))
#     b10_all = int(np.sum((a_corr_all == 0) & (b_corr_all == 1)))
#     n_disc_all = b01_all + b10_all
#
#     if n_disc_all == 0:
#         agg = {"b01": b01_all, "b10": b10_all, "n_discord": n_disc_all, "stat": 0.0, "pval": 1.0, "method": "degenerate"}
#     elif n_disc_all < 25:
#         pval = 2 * binomtest(k=min(b01_all,b10_all), n=n_disc_all, p=0.5, alternative='two-sided').pvalue
#         agg = {"b01": b01_all, "b10": b10_all, "n_discord": n_disc_all, "stat": np.nan, "pval": pval, "method": "exact binomial"}
#     else:
#         from scipy.stats import chi2
#         diff = abs(b01_all - b10_all)
#         stat = (max(diff - 1, 0) ** 2) / n_disc_all  # continuity correction
#         pval = chi2.sf(stat, df=1)
#         agg = {"b01": b01_all, "b10": b10_all, "n_discord": n_disc_all, "stat": stat, "pval": pval, "method": "chi-square"}
#
#     return fold_df, agg
#
# # Ensure columns names match expectations for the function:
# df_10mwt.rename(columns={"y_true":"y_true","y_pred":"y_pred"}, inplace=True)
# df_parker.rename(columns={"y_true":"y_true","y_pred":"y_pred"}, inplace=True)
# df_mu.rename(columns={"y_true":"y_true","y_pred":"y_pred"}, inplace=True)
# df_muFT.rename(columns={"y_true":"y_true","y_pred":"y_pred"}, inplace=True)
#
# # Parker vs 10mwt
# fold_parker, agg_parker = mcnemar_from_predictions(df_parker.add_suffix("_B").rename(columns={"pid_B":"pid","fold_B":"fold","y_true_B":"y_true","y_pred_B":"y_pred"}),
#                                                    df_10mwt.add_suffix("_A").rename(columns={"pid_A":"pid","fold_A":"fold","y_true_A":"y_true","y_pred_A":"y_pred"}))
# print("Parker vs 10mwt (aggregate):", agg_parker)
#
# # μ vs 10mwt
# fold_mu, agg_mu = mcnemar_from_predictions(df_mu.add_suffix("_B").rename(columns={"pid_B":"pid","fold_B":"fold","y_true_B":"y_true","y_pred_B":"y_pred"}),
#                                            df_10mwt.add_suffix("_A").rename(columns={"pid_A":"pid","fold_A":"fold","y_true_A":"y_true","y_pred_A":"y_pred"}))
# print("mu vs 10mwt (aggregate):", agg_mu)
#
# # μ_FT vs 10mwt
# fold_muFT, agg_muFT = mcnemar_from_predictions(df_muFT.add_suffix("_B").rename(columns={"pid_B":"pid","fold_B":"fold","y_true_B":"y_true","y_pred_B":"y_pred"}),
#                                                df_10mwt.add_suffix("_A").rename(columns={"pid_A":"pid","fold_A":"fold","y_true_A":"y_true","y_pred_A":"y_pred"}))
# print("mu_FT vs 10mwt (aggregate):", agg_muFT)


# # # # %% Train SVMs for healthy vs FSHD
# # # subject_dicts = [
# # #     ('Healthy', healthy_mu),
# # #     ('FSHD', FSHD_mu),
# # # ]
# # # class_mapping = {
# # #         '[\'healthy\']': 0,
# # #         '[\'FSHD\']': 1
# # #     }
# # # label_map = {'Healthy': 0, 'FSHD': 1}
# # # class_names = ['Healthy', 'FSHD']
# # # classifier_FSHD = uModels.LinearClassifier(z_dims, 2).to(device)
# # #
# # # acc_10mwt, f1_10mwt = uNM.run_feature_svm_cv(subject_dicts, feature_key="10mwt_features", label_map=label_map, class_names=class_names)
# # # acc_parker, f1_parker = uNM.run_feature_svm_cv(subject_dicts, feature_key="parker_features", label_map=label_map, class_names=class_names)
# # # acc_mu, f1_mu = uNM.run_feature_svm_cv(subject_dicts, feature_key="mu", label_map=label_map, class_names=class_names)
# # # acc_muFT, f1_muFT = uNM.run_finetune_and_svm_on_mu(subject_dicts, label_map=label_map, class_names=class_names,
# # #                                                     dataset_paths=[NM_dataset, OpenCap_healthy_datasets[0]], joint_names=all_angles, vae=model,
# # #                                                     classifier=classifier_FSHD, device=device, numJoints=numJoints,
# # #                                                     num_epochs=64, scale_cache=scale_cache, save_base_path="NM_finetune_Healthy_FSHD",
# # #                                                     batch_size= batch_size, val_loader_OpenCap=val_loader_OpenCap,
# # #                                                     feature_key="mu", delta=1, time_steps=time_steps,
# # #                                                     use_class_loss=True, class_mapping=class_mapping) # use_class_loss=True to select best model based on classification loss
# # #
# # # sns.reset_defaults()
# # # plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})
# # # df = pd.DataFrame({
# # #     'Feature': ['10mwt', 'mu', 'mu_FT', 'SPACER', 'parker'],
# # #     'Balanced Accuracy': [acc_10mwt, acc_mu, acc_muFT, 0, acc_parker]
# # # })
# # # # Set color palette by feature
# # # feature_palette = {
# # #     '10mwt': '#1f77b4',
# # #     'mu': '#ff7f0e',
# # #     'mu_FT': '#d62728',
# # #     'parker': '#2ca02c',
# # #     'SPACER': 'white'  # make the bar invisible
# # # }
# # # plt.figure(figsize=(3.5, 3.5))
# # # ax = sns.barplot(data=df, x='Feature', y='Balanced Accuracy', palette=feature_palette)
# # # # Remove the white bar’s edge
# # # for patch, label in zip(ax.patches, df['Feature']):
# # #     if label == 'SPACER':
# # #         patch.set_linewidth(0)
# # # # Add value annotations (skip the spacer)
# # # for patch, label in zip(ax.patches, df['Feature']):
# # #     if label != 'SPACER':
# # #         height = patch.get_height()
# # #         ax.annotate(f"{height:.2f}", (patch.get_x() + patch.get_width()/2, height + 0.01),
# # #                     ha='center', va='bottom', fontsize=8)
# # # # Adjust x-tick labels to hide the SPACER
# # # ax.set_xticks([0, 1, 2, 4])
# # # ax.set_xticklabels(['', '', '', ''])
# # # # Add group labels under the x-axis
# # # plt.text(1, -0.04, 'Walking Features', ha='center', va='top', fontsize=10)
# # # plt.text(4, -0.04, 'Multi-Activity\nFeatures', ha='center', va='top', fontsize=10)
# # # # Final plot formatting
# # # plt.ylim(0, 1)
# # # plt.ylabel('Balanced Accuracy', fontsize=10)
# # # plt.xlabel('')
# # # plt.title('Healthy vs FSHD Classification')
# # # sns.despine(trim=True)
# # # plt.tight_layout()
# # # # Custom legend (only show the relevant features, skip spacer)
# # # handles = [
# # #     plt.Rectangle((0,0),1,1, color=feature_palette[feat]) for feat in ['10mwt', 'mu', 'mu_FT', 'parker']
# # # ]
# # # labels = ['10m Walk', 'VAE', 'VAE (FT)', 'Multi-Activity']
# # # plt.legend(
# # #     handles,
# # #     labels,
# # #     title='Feature',
# # #     loc='center left',
# # #     bbox_to_anchor=(1.02, 0.5),  # Pushes it just outside the plot on the right
# # #     borderaxespad=0
# # # )
# # # plt.savefig("Healthy_FSHD_SVM_Classification.svg", format="svg", bbox_inches="tight", dpi=300)
# # # plt.show()
# # #
# # #
# # # # %%
# # #
# # # sns.reset_defaults()
# # # plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})
# # # df = pd.DataFrame({
# # #     'Model': ['VAE 4', 'VAE 8', 'VAE 12', 'VAE 16', 'VAE 20', 'VAE 25', 'VAE 40', '', 'Transformer\nVAE 16'],
# # #     'All Disorders (MAE)': [5.293, 4.404, 3.724, 3.473, 3.424, 3.697, 3.381, 0, 3.714],
# # #     'Unimpaired (MAE)': [4.532, 3.742, 3.235, 2.967, 2.897, 3.081, 2.848, 0, 3.1995]
# # # })
# # # df['Additional Error'] = df['All Disorders (MAE)'] - df['Unimpaired (MAE)']
# # #
# # # # Set color palette by feature
# # # feature_palette = {
# # #     'Unimpaired (MAE)': '#a1c9f4',
# # #     'Additional Error': '#ffb482',
# # #     'SPACER': 'white'
# # # }
# # # plt.figure(figsize=(5, 3.5))
# # # bottoms = plt.bar(df['Model'], df['Unimpaired (MAE)'], label='Unimpaired (MAE)', color=feature_palette['Unimpaired (MAE)'])
# # # tops = plt.bar(df['Model'], df['Additional Error'], bottom=df['Unimpaired (MAE)'], label='Additional Error', color=feature_palette['Additional Error'])
# # # # Remove the white bar’s edge
# # # for patch, label in zip(plt.gca().patches, df['Model']):
# # #     if label == 'SPACER':
# # #         patch.set_linewidth(0)
# # # # Add value annotations (skip the spacer)
# # # for i, label in enumerate(df['Model']):
# # #     if label != 'SPACER':
# # #         height = df['All Disorders (MAE)'][i]
# # #         plt.annotate(f"{height:.2f}", (i, height + 0.05), ha='center', va='bottom', fontsize=8)
# # #         height_unimpaired = df['Unimpaired (MAE)'][i]
# # #         plt.annotate(f"{height_unimpaired:.2f}", (i, height_unimpaired + 0.05), ha='center', va='bottom', fontsize=8)
# # #
# # # # Adjust x-tick labels to hide the SPACER
# # #
# # # # Final plot formatting
# # # # plt.ylim(math.floor(df['Unimpaired (MAE)'])), max(df['All Disorders (MAE)']) + 0.7)
# # # plt.ylim(2.5, max(df['All Disorders (MAE)']) + 0.7)
# # # plt.ylabel("Mean Absolute Error", fontsize=10)
# # # plt.xlabel('')
# # # plt.title("Reconstruction Error by Model", fontsize=10)
# # # sns.despine(trim=True)
# # # # remove the x ticks lines but keep the x tick labels
# # # plt.tick_params(axis='x', which='both', bottom=False, top=False)
# # # plt.tight_layout()
# # # # Custom legend (only show the relevant features, skip spacer)
# # # handles = [
# # #     plt.Rectangle((0,0),1,1, color=feature_palette[k]) for k in ['Unimpaired (MAE)', 'Additional Error']
# # # ]
# # # labels = ['Unimpaired (MAE)', 'Additional Error']
# # # plt.legend(
# # #     handles,
# # #     labels,
# # #     title='Error Component',
# # #     loc='upper right',
# # #     borderaxespad=0
# # # )
# # # plt.savefig("VAE_Reconstruction_Error.svg", format="svg", bbox_inches="tight", dpi=300)
# # # plt.show()
# #
# # # # %% Save the model
# # # # torch.save(model_FT.state_dict(), "final_vae_model_path_FTwithNeuro.pth")
# # #
# # #
# # # # # %% Counting patients
# # # #
# # # # training_patient_count = len(train_loader.dataset.metadata['patientId'].unique())
# # # # print(f"Training patient count: {training_patient_count}")
# # # # validation_patient_count = len(val_loader_noOpenCap.dataset.metadata['patientId'].unique())
# # # # print(f"Validation patient count: {validation_patient_count}")
# # # # test_patient_count = len(loader_NM.dataset.metadata['patientId'].unique()) + len(loader_parkinson.dataset.metadata['patientId'].unique()) + len(val_loader_OpenCap.dataset.metadata['patientId'].unique())
# # # # print(f"Test patient count: {test_patient_count}")
# # # #
# # # # # # HOA and KOA
# # # # # training_HOA_count = len(train_loader_HOA.dataset.metadata['patientId'].unique())
# # # # # print(f"Training HOA patient count: {training_HOA_count}")
# # # # # validation_HOA_count = len(val_loader_HOA.dataset.metadata['patientId'].unique())
# # # # # print(f"Validation HOA patient count: {validation_HOA_count}")
# # # # # training_KOA_count = len(train_loader_KOA.dataset.metadata['patientId'].unique())
# # # # # print(f"Training KOA patient count: {training_KOA_count}")
# # # # # validation_KOA_count = len(val_loader_KOA.dataset.metadata['patientId'].unique())
# # # # # print(f"Validation KOA patient count: {validation_KOA_count}")
# # # #
# # # # # %%
# # # # def count_unique_patients_by_tag(loader):
# # # #     metadata = loader.dataset.metadata
# # # #
# # # #     # Drop duplicate patients
# # # #     unique_patients = metadata.drop_duplicates(subset='patientId')
# # # #
# # # #     # Explode the subjectTags column if it's a list per row
# # # #     exploded = unique_patients.explode('subjectTags')
# # # #
# # # #     # Count unique patients per tag
# # # #     tag_counts = exploded['subjectTags'].value_counts()
# # # #
# # # #     return tag_counts
# # # #
# # # # print(f"\nTraining tag counts: {training_patient_count} patients")
# # # # print(count_unique_patients_by_tag(train_loader))
# # # #
# # # # print(f"\nValidation tag counts: {validation_patient_count} patients")
# # # # print(count_unique_patients_by_tag(val_loader_noOpenCap))
# # # #
# # # # print(f"\nTest tag counts: {test_patient_count} patients")
# # # # test_metadata = pd.concat([
# # # #     loader_NM.dataset.metadata.drop_duplicates(subset='patientId'),
# # # #     loader_parkinson.dataset.metadata.drop_duplicates(subset='patientId'),
# # # #     val_loader_OpenCap.dataset.metadata.drop_duplicates(subset='patientId')
# # # # ])
# # # # test_metadata = test_metadata.explode('subjectTags')
# # # # print(test_metadata['subjectTags'].value_counts())
# # # #
# # # #
# # # # # # %% counting ages
# # # # # # Assuming the 'loader_healthy' DataLoader has a 'metadata' DataFrame with an 'age' column
# # # # # metadata_df = val_loader_healthy_noOpenCap.dataset.metadata
# # # # #
# # # # # unique_patients = metadata_df.drop_duplicates(subset='patientId')
# # # # #
# # # # # # Count the number of unique participants >= 65 years old
# # # # # count_65_or_older = (unique_patients['age'] >= 65).sum()
# # # # # count_65_or_older += (unique_patients['age'] == -1).sum()
# # # # #
# # # # # # Count the number of unique participants < 18 years old
# # # # # count_under_18 = (unique_patients['age'] < 18).sum()
# # # # # count_under_18 -= (unique_patients['age'] == -1).sum()
# # # # #
# # # # # # metadata_df = val_loader_healthy.dataset.metadata
# # # # # # unique_patients = metadata_df.drop_duplicates(subset='patientId')
# # # # # # # Count the number of unique participants >= 65 years old
# # # # # # count_65_or_older += (unique_patients['age'] >= 65).sum()
# # # # # # count_65_or_older += (unique_patients['age'] == -1).sum()
# # # # # # # Count the number of unique participants < 18 years old
# # # # # # count_under_18 += (unique_patients['age'] < 18).sum()
# # # # # # count_under_18 -= (unique_patients['age'] == -1).sum()
# # # # #
# # # # # # Print the results
# # # # # print(f"Participants >= 65 years old: {count_65_or_older}")
# # # # # print(f"Participants < 18 years old: {count_under_18}")
# # # # # print(f"Participants young adults: {len(unique_patients) - count_65_or_older - count_under_18}")
# # # #
# # # #
# # # # # %% Donut Chart
# # # # import matplotlib.pyplot as plt
# # # # from matplotlib.gridspec import GridSpec
# # # #
# # # # # Counts per tag
# # # # train_healthy_count = 182 + 32
# # # # train_counts = {
# # # #     'Pediatric': 2, 'Young Adults': 128, 'Geriatric': 84,
# # # #     'Cerebral Palsy': 4, 'Hip OA': 73, 'Knee OA': 58,
# # # #     'Stroke': 32,
# # # # }
# # # # val_healthy_count = 66 + 15
# # # # val_counts = {
# # # #     'Pediatric': 1, 'Young Adults': 44, 'Geriatric': 36,
# # # #     'Cerebral Palsy': 2, 'Hip OA': 32, 'Knee OA': 25,
# # # #     'Stroke': 15,
# # # # }
# # # # test_healthy_count = 13
# # # # test_counts = {
# # # #     'Young Adults': 12, 'Geriatric': 1,
# # # #     'Parkinson\'s': 26,
# # # #     'Neuromuscular (FSHD)': 26, 'Neuromuscular (DM)': 55
# # # # }
# # # #
# # # # # Consistent colors
# # # # tag_color_map = {
# # # #     'Pediatric': "#A8E6CF",
# # # #     'Young Adults': "#80D9BD",
# # # #     'Geriatric': "#64C1AB",
# # # #     'Parkinson\'s': "#D8B4E2",
# # # #     'Stroke': "#FFF275",
# # # #     'Cerebral Palsy': "#F28CAC",
# # # #     'Hip OA': "#87CEFA",
# # # #     'Knee OA': "#A6A1E0",
# # # #     'Neuromuscular (FSHD)': "#FFBCB3",
# # # #     'Neuromuscular (DM)': "#FFB570"
# # # # }
# # # #
# # # # # Totals
# # # # train_total = sum(train_counts.values())
# # # # val_total = sum(val_counts.values())
# # # # test_total = sum(test_counts.values())
# # # #
# # # # # Scaled radii (based on perceptual area ∝ sqrt(N))
# # # # base_radius = 1.2
# # # # train_radius = base_radius
# # # # val_radius = base_radius * (val_total / train_total) ** 0.5
# # # # test_radius = base_radius * (test_total / train_total) ** 0.5
# # # #
# # # # # Create figure with custom grid layout
# # # # fig = plt.figure(figsize=(16, 10))
# # # # gs = GridSpec(2, 3, figure=fig)
# # # #
# # # # # Assign subplots
# # # # ax_train = fig.add_subplot(gs[:, :2])  # 2x2 block
# # # # ax_val = fig.add_subplot(gs[0, 2])
# # # # ax_test = fig.add_subplot(gs[1, 2])
# # # #
# # # # def plot_donut(ax, data, radius, title):
# # # #     labels = list(data.keys())
# # # #     sizes = list(data.values())
# # # #     colors = [tag_color_map[label] for label in labels]
# # # #     labels_with_n = [f"{label}\n(n={n})" for label, n in zip(labels, sizes)]
# # # #
# # # #     # Plot donut by adjusting width based on outer radius
# # # #     wedges, _ = ax.pie(
# # # #         sizes,
# # # #         radius=radius,
# # # #         labels=labels_with_n,
# # # #         colors=colors,
# # # #         startangle=90,
# # # #         counterclock=False,
# # # #         wedgeprops=dict(width=radius*0.45, edgecolor='white'),
# # # #         textprops={'fontsize': 10}
# # # #     )
# # # #
# # # #     # ax.set_title(title, fontsize=14, weight='bold')
# # # #     ax.text(0, 0, f"{title}\n(n={sum(sizes)})", ha='center', va='center', fontsize=16, weight='bold')
# # # #     ax.axis('equal')
# # # #
# # # # # Plot each donut
# # # # plot_donut(ax_train, train_counts, train_radius, f"Training")
# # # # plot_donut(ax_val, val_counts, val_radius, f"Validation")
# # # # plot_donut(ax_test, test_counts, test_radius, f"Testing")
# # # #
# # # # plt.tight_layout()
# # # # plt.savefig("participant_distribution_donuts.svg", format='svg', bbox_inches='tight')
# # # # plt.show()
# #
# # %%
# fig = uNM.plot_DM_vs_metric(healthy_distance_svd_avg, DM_distance_svd_avg, NM_file_path, metric="Deviation from Mean Unimpaired")
# fig.savefig("DMU_VAE_DM_SVD_avg.svg", format="svg", bbox_inches="tight")
#
# # # %%
# # from utilsUniversalDatasets import makeLOSO_Loaders
# # updrs = "II"
# # # for each patient folder in PD_dataset, makeLOSO_Loaders with the that patient folder as the test set. call uPD.fine_tune_PD_LOSO to fine tune the vae which will return the pred_label and true_label
# # pred_labels, true_labels = [], []
# # for patient_folder in os.listdir(PD_dataset): # skip Metadata.xlsx
# #     if patient_folder.startswith("Metadata") or not patient_folder.startswith("PD_"):
# #         continue
# #     print(f"Processing patient folder: {patient_folder}")
# #     # remove the "PD_"
# #     patient_folder = patient_folder.replace("PD_", "")
# #     # Create LOSO loaders
# #     LOSO_train_loader, LOSO_val_loader = makeLOSO_Loaders([PD_dataset], analysis_angles, patient_folder, batch_size=batch_size)
# #     # make a deep copy so that the original model is not modified
# #     PD_model_ii_walking = copy.deepcopy(model)
# #     # initialize the model with the weights of the original model
# #     PD_model_ii_walking.load_state_dict(model.state_dict())
# #     classifier_PD_ii_walking = uModels.NonLinearClassifier(z_dims, 4).to(device)
# #
# #     # Fine-tune the model
# #     pred_label, true_label = uPD.fine_tune_PD_LOSO(PD_model_ii_walking, classifier_PD_ii_walking, LOSO_train_loader, LOSO_val_loader, device,
# #                                                      num_epochs=64, scale_cache=scale_cache, save_path=f"LOSO_models/{patient_folder}_{updrs}_walking.pth",
# #                                                     delta=8, UPDRS=updrs)
# #     if pred_label is None or true_label is None:
# #         print(f"Skipping patient folder {patient_folder} due to None labels.")
# #         continue
# #     pred_labels.append(pred_label)
# #     true_labels.append(true_label)
# # # Convert to numpy arrays
# # pred_labels = np.array(pred_labels)
# # true_labels = np.array(true_labels)
# # # confusion matrix
# # from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# # cm = confusion_matrix(true_labels, pred_labels)
# # disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['0', '1', '2', '3'])
# # disp.plot(cmap=plt.cm.Blues)
# # # print balanced accuracy score
# # from sklearn.metrics import balanced_accuracy_score
# # PD_ii_walking_balanced_accuracy = balanced_accuracy_score(true_labels, pred_labels)
# # print(f"Balanced Accuracy Score: {balanced_accuracy_score(true_labels, pred_labels):.4f}")
# #
# # # %%
# # updrs = "III"
# # # for each patient folder in PD_dataset, makeLOSO_Loaders with the that patient folder as the test set. call uPD.fine_tune_PD_LOSO to fine tune the vae which will return the pred_label and true_label
# # pred_labels, true_labels = [], []
# # for patient_folder in os.listdir(PD_dataset): # skip Metadata.xlsx
# #     if patient_folder.startswith("Metadata") or not patient_folder.startswith("PD_"):
# #         continue
# #     print(f"Processing patient folder: {patient_folder}")
# #     # remove the "PD_"
# #     patient_folder = patient_folder.replace("PD_", "")
# #     # Create LOSO loaders
# #     LOSO_train_loader, LOSO_val_loader = makeLOSO_Loaders([PD_dataset], analysis_angles, patient_folder, batch_size=batch_size)
# #     PD_model_iii_walking = copy.deepcopy(model)
# #     # initialize the model with the weights of the original model
# #     PD_model_iii_walking.load_state_dict(model.state_dict())
# #     # Fine-tune the model
# #     classifier_PD_iii_walking = uModels.NonLinearClassifier(z_dims, 3).to(device)
# #     pred_label, true_label = uPD.fine_tune_PD_LOSO(PD_model_iii_walking, classifier_PD_iii_walking, LOSO_train_loader, LOSO_val_loader, device,
# #                                                      num_epochs=64, scale_cache=scale_cache, save_path=f"LOSO_models/{patient_folder}_{updrs}_walking.pth",
# #                                                     delta=8, UPDRS=updrs)
# #     if pred_label is None or true_label is None:
# #         print(f"Skipping patient folder {patient_folder} due to None labels.")
# #         continue
# #     pred_labels.append(pred_label)
# #     true_labels.append(true_label)
# # # Convert to numpy arrays
# # pred_labels = np.array(pred_labels)
# # true_labels = np.array(true_labels)
# # # confusion matrix
# # from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# # cm = confusion_matrix(true_labels, pred_labels)
# # disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['0', '1', '2'])
# # disp.plot(cmap=plt.cm.Blues)
# # # print balanced accuracy score
# # from sklearn.metrics import balanced_accuracy_score
# # PD_iii_walking_balanced_accuracy = balanced_accuracy_score(true_labels, pred_labels)
# # print(f"Balanced Accuracy Score: {balanced_accuracy_score(true_labels, pred_labels):.4f}")
# #
# #
# #
# # # %% whole body UPDRS II and III LOSO
# #
# # from utilsUniversalDatasets import makeLOSO_Loaders
# #
# #
# # updrs = "II"
# # # for each patient folder in PD_dataset, makeLOSO_Loaders with the that patient folder as the test set. call uPD.fine_tune_PD_LOSO to fine tune the vae which will return the pred_label and true_label
# # pred_labels, true_labels = [], []
# # for patient_folder in os.listdir(PD_dataset):  # skip Metadata.xlsx
# #     if patient_folder.startswith("Metadata") or not patient_folder.startswith("PD_"):
# #         continue
# #     print(f"Processing patient folder: {patient_folder}")
# #     # remove the "PD_"
# #     patient_folder = patient_folder.replace("PD_", "")
# #     # Create LOSO loaders
# #     LOSO_train_loader, LOSO_val_loader = makeLOSO_Loaders([PD_dataset], analysis_angles, patient_folder,
# #                                                           batch_size=batch_size)
# #     # make a deep copy so that the original model is not modified
# #     PD_model_ii = copy.deepcopy(model)
# #     # initialize the model with the weights of the original model
# #     PD_model_ii.load_state_dict(model.state_dict())
# #     classifier_PD_ii = uModels.NonLinearClassifier(z_dims, 1).to(device)
# #     # Fine-tune the model
# #     pred_label, true_label = uPD.fine_tune_PD_LOSO_regression(PD_model_ii, classifier_PD_ii, LOSO_train_loader,
# #                                                    LOSO_val_loader, device,
# #                                                    num_epochs=64, scale_cache=scale_cache,
# #                                                    save_path=f"LOSO_models/{patient_folder}_{updrs}.pth",
# #                                                    delta=8, UPDRS=updrs)
# #     if pred_label is None or true_label is None:
# #         print(f"Skipping patient folder {patient_folder} due to None labels.")
# #         continue
# #     pred_labels.append(pred_label)
# #     true_labels.append(true_label)
# # # Convert to numpy arrays
# # pred_labels = np.array(pred_labels)
# # true_labels = np.array(true_labels)
# #
# # sns.reset_defaults()
# # plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})
# #
# # # Create DataFrame for seaborn plotting
# # import pandas as pd
# # df_plot = pd.DataFrame({
# #     'True UPDRS': true_labels,
# #     'Predicted UPDRS': pred_labels
# # })
# #
# # # Compute Pearson correlation
# # r_val, p_val = pearsonr(true_labels, pred_labels)
# #
# # # Plot with regression line and confidence interval
# # plt.figure(figsize=(4, 4))
# # ax = sns.regplot(
# #     x='True UPDRS', y='Predicted UPDRS',
# #     data=df_plot, ci=95, scatter_kws={'s': 35, 'alpha': 0.7}
# # )
# #
# # # Add r and p annotations
# # ax.text(
# #     0.05, 0.95,
# #     f"$r$ = {r_val:.2f}\n$p$ = {p_val:.4f}",
# #     transform=ax.transAxes,
# #     fontsize=10,
# #     verticalalignment='top'
# # )
# #
# # ax.set_title("Regression: Predicted vs. True UPDRS - II", fontsize=10)
# # ax.set_xlim(df_plot['True UPDRS'].min() - 1, df_plot['True UPDRS'].max() + 1)
# # ax.set_ylim(df_plot['Predicted UPDRS'].min() - 1, df_plot['Predicted UPDRS'].max() + 1)
# # ax.set_aspect('equal', adjustable='box')
# # sns.despine(trim=True)
# # plt.tight_layout()
# # plt.savefig("LOSO_PD_ii_regression.svg", format="svg", bbox_inches="tight")
# # plt.show()
# #
# # # %%
# # updrs = "III"
# # # for each patient folder in PD_dataset, makeLOSO_Loaders with the that patient folder as the test set. call uPD.fine_tune_PD_LOSO to fine tune the vae which will return the pred_label and true_label
# # pred_labels, true_labels = [], []
# # for patient_folder in os.listdir(PD_dataset):  # skip Metadata.xlsx
# #     if patient_folder.startswith("Metadata") or not patient_folder.startswith("PD_"):
# #         continue
# #     print(f"Processing patient folder: {patient_folder}")
# #     # remove the "PD_"
# #     patient_folder = patient_folder.replace("PD_", "")
# #     # Create LOSO loaders
# #     LOSO_train_loader, LOSO_val_loader = makeLOSO_Loaders([PD_dataset], analysis_angles, patient_folder,
# #                                                           batch_size=batch_size)
# #     PD_model_iii = copy.deepcopy(model)
# #     # initialize the model with the weights of the original model
# #     PD_model_iii.load_state_dict(model.state_dict())
# #     classifier_PD_iii = uModels.NonLinearClassifier(z_dims, 1).to(device)
# #     # Fine-tune the model
# #     pred_label, true_label = uPD.fine_tune_PD_LOSO_regression(PD_model_iii, classifier_PD_iii, LOSO_train_loader,
# #                                                    LOSO_val_loader, device,
# #                                                    num_epochs=64, scale_cache=scale_cache,
# #                                                    save_path=f"LOSO_models/{patient_folder}_{updrs}.pth",
# #                                                    delta=8, UPDRS=updrs)
# #     if pred_label is None or true_label is None:
# #         print(f"Skipping patient folder {patient_folder} due to None labels.")
# #         continue
# #     pred_labels.append(pred_label)
# #     true_labels.append(true_label)
# # # Convert to numpy arrays
# # pred_labels = np.array(pred_labels)
# # true_labels = np.array(true_labels)
# # # confusion matrix
# # sns.reset_defaults()
# # plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})
# #
# # # Create DataFrame for seaborn plotting
# # import pandas as pd
# # df_plot = pd.DataFrame({
# #     'True UPDRS': true_labels,
# #     'Predicted UPDRS': pred_labels
# # })
# #
# # # Compute Pearson correlation
# # r_val, p_val = pearsonr(true_labels, pred_labels)
# #
# # # Plot with regression line and confidence interval
# # plt.figure(figsize=(4, 4))
# # ax = sns.regplot(
# #     x='True UPDRS', y='Predicted UPDRS',
# #     data=df_plot, ci=95, scatter_kws={'s': 35, 'alpha': 0.7}
# # )
# #
# # # Add r and p annotations
# # ax.text(
# #     0.05, 0.95,
# #     f"$r$ = {r_val:.2f}\n$p$ = {p_val:.4f}",
# #     transform=ax.transAxes,
# #     fontsize=10,
# #     verticalalignment='top'
# # )
# #
# # ax.set_title("Regression: Predicted vs. True UPDRS - III")
# # ax.set_xlim(df_plot['True UPDRS'].min() - 1, df_plot['True UPDRS'].max() + 1)
# # ax.set_ylim(df_plot['Predicted UPDRS'].min() - 1, df_plot['Predicted UPDRS'].max() + 1)
# # ax.set_aspect('equal', adjustable='box')
# # sns.despine(trim=True)
# # plt.tight_layout()
# # plt.savefig("LOSO_PD_iii_regression.svg", format="svg", bbox_inches="tight")
# # plt.show()
# #
# # # Print the balanced accuracy score for UPDRS II and III walkings again
# # print(f"Balanced Accuracy Score for UPDRS II walking: {PD_ii_walking_balanced_accuracy:.4f}")
# # print(f"Balanced Accuracy Score for UPDRS III walking: {PD_iii_walking_balanced_accuracy:.4f}")
# #
#
#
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


uNM.plot_DM_vs_metric_and_accuracies(
    healthy_dict=healthy_distance_avg,
    # healthy_dict=healthy_distance_ft,
    DM_dict=DM_distance_avg,
    # DM_dict=DM_distance_ft,
    path_to_metadata_csv=NM_file_path,
    acc_10mwt=acc_10mwt,
    acc_mu=acc_mu,
    acc_muFT=acc_muFT,
    acc_parker=acc_parker,
)

uPD.plot_updrs_bar_and_loso_regression(PD_mu_dict)

# %% Surgical zTransistor Training + Evaluation redo
model.eval()
for p in model.parameters():
    p.requires_grad = False

train_loader_surgery, val_loader_surgery = makeDataset(HOA_datasets, lower_body_angles, batch_size=batch_size)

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

# print the mean MAE over patients +/- std
print()
print("Train decoded MAE (mean over patients):", np.mean(list(z_mae_train_x.values())), "+/-", np.std(list(z_mae_train_x.values())))
print("Val decoded MAE (mean over patients):",   np.mean(list(z_mae_val_x.values())),   "+/-", np.std(list(z_mae_val_x.values())))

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
print(f"Average Surgery Train MAE: {surgical_train_mean_mae:.4f} ± {surgical_train_se_mae:.4f}")
print(f"Average Surgery Validation MAE: {surgical_val_mean_mae:.4f} ± {surgical_val_se_mae:.4f}")
print()
print(f"zTransistor Predicted Train MAE: {z_train_mean_mae:.4f} ± {z_train_se_mae:.4f}")
print(f"zTransistor Predicted Validation MAE: {z_val_mean_mae:.4f} ± {z_val_se_mae:.4f}")

print()
print("Paired T-Test (MAE): Training")
df_melted_train, significance_train, stats_train = uSurgery.compute_paired_ttest_muLevel(
    surgical_train_mae, z_mae_train_x, "MAE",
    dataset_tag="Training",
    n_comparisons=2  # training + validation tests (if you want)
)

print("Paired T-Test (MAE): Validation")
df_melted_val, significance_val, stats_val = uSurgery.compute_paired_ttest_muLevel(
    surgical_val_mae, z_mae_val_x, "MAE",
    dataset_tag="Validation",
    n_comparisons=2,
    savepath="surgery_validation_ttest.svg"
)
print()
