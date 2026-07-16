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
from utilsIO import save_random_stride
import random
import os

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
                 'elbow_flex_contra', 'pro_sup_contra']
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
    r"C:\Users\MoBL2\DATA\CleanedStrides\Meyns_healthy",
]
# HOA_datasets = [
#     r"C:\Users\MoBL2\DATA\CleanedStrides\Bertaux_HOA"
# ]
OpenCap_healthy_datasets = [
    r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_healthy"
]
# # Datasets without training splits
# NM_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_NM"
# PD_dataset = r"C:\Users\MoBL2\DATA\CleanedStrides\Boari_PD"

# Load datasets
train_loader, val_loader = makeDataset(training_datasets, analysis_angles, batch_size=batch_size)
train_loader_noOpenCap, val_loader_noOpenCap = makeDataset(training_datasets_withoutOpenCap, analysis_angles, batch_size=batch_size)
train_loader_noWeighting, val_loader_noWeighting = makeDataset_noWeighting(training_datasets, analysis_angles, batch_size=batch_size)
train_loader_healthy_noWeighting, val_loader_healthy_noWeighting = makeDataset_noWeighting(healthy_datasets, analysis_angles, batch_size=batch_size)
train_loader_healthy_noOpenCap, val_loader_healthy_noOpenCap = makeDataset(healthy_datasets_withoutOpenCap, analysis_angles, batch_size=batch_size)
train_loader_OpenCap_noWeighting, val_loader_OpenCap_noWeighting = makeDataset_noWeighting(OpenCap_healthy_datasets, analysis_angles, batch_size=batch_size)

# # Load datasets without splits
# loader_NM = makeDataset_no_split(NM_dataset, analysis_angles)
# loader_parkinson = makeDataset_no_split(PD_dataset, analysis_angles)

input_dim = numJoints * time_steps
print()

# %% Calcualte the normalization params using the healthy dataset
mean, std = compute_normalization_with_subtalar_override(train_loader_healthy_noWeighting, train_loader_OpenCap_noWeighting, all_angles)
mean = mean.to(device)
# Ensure std is not zero
std = std.to(device)
std[std == 0] = 1e-6


# %% Set up WandB
import wandb
wandb.login()

# %% Define the sweep function
def sweep():

    # Initialize a new wandb run
    wandb.init()

    # --- Set reproducible seed using run id ---
    seed = 42  # Stable unique seed per run
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Set the hyperparameters
    hidden_layers = wandb.config.hidden_layers
    z_dims = wandb.config.z_dims
    dropout = wandb.config.dropout
    joint_masks = wandb.config.joint_masks
    timepoint_masks = wandb.config.timepoint_masks
    alpha = wandb.config.alpha
    beta = wandb.config.beta
    gamma = wandb.config.gamma
    loss_type = 'MAE'
    use_regression = wandb.config.use_regression
    num_epochs = wandb.config.num_epochs
    learning_rate = wandb.config.learning_rate
    weight_decay = wandb.config.weight_decay

    scale_cache = alpha, beta, gamma, loss_type

    savepath = f"saved_models_finegrain/vae_model_{wandb.run.id}.pth"
    os.makedirs("saved_models_wide", exist_ok=True)

    normalization_params = (mean, std)

    # Create the model
    model = uModels.VariationalAutoEncoder(input_dim, hidden_layers, z_dims, dropout=dropout,
                                           num_masked=joint_masks, timepoint_mask=timepoint_masks, use_gs_regressor=use_regression, normalize=normalization_params).to(device)
    # model = uModels.Transformer_VariationalAutoEncoder(input_dim, hidden_layers, z_dims, wandb.config.transformer_dims,
    #                                          wandb.config.transformer_heads, wandb.config.transformer_layers, dropout=dropout,
    #                                          num_masked=joint_masks, timepoint_mask=timepoint_masks, use_gs_regressor=use_regression, normalize=normalization_params,).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Train the model
    train_loss, val_loss, loss_dict = uTraining.train_vae_save_best(model, optimizer, train_loader, val_loader_noOpenCap, device, numJoints, time_steps, num_epochs, scale_cache, savepath)

    model.load_state_dict(torch.load(savepath, weights_only=True))

    # Analyse Reconstructions
    # uTraining.plot_reconstruction(model, train_loader, val_loader, device, analysis_angles, 16)
    print()
    print("All subjects Reconstruction MAE")
    train_MAE, val_MAE = uTraining.print_joint_reconstruction_mae_list(model, train_loader_noWeighting, val_loader_noOpenCap, device, all_angles, analysis_angles)
    print()
    print("Healthy subjects Reconstruction MAE")
    train_MAE_healthy, val_MAE_healthy = uTraining.print_joint_reconstruction_mae_list(model, train_loader_healthy_noWeighting, val_loader_healthy_noOpenCap, device, all_angles, analysis_angles)
    print()

    healthy_mus = uTraining.healthy_mu_values(model, train_loader_healthy_noWeighting, device)
    stroke_mus = uTraining.stroke_mu_values(model, val_loader_noOpenCap, device)
    # normalized mahalanobis distance
    for mu in stroke_mus:  # stoke_mus is an array
        mu['distance'] = uTraining.get_normalized_mahalanobis_distance(mu['mu'], healthy_mus)
    # print the average distance
    ave_stroke_distance = np.mean([mu['distance'] for mu in stroke_mus])
    std_stroke_distance = np.std([mu['distance'] for mu in stroke_mus])
    print(f"Average distance: {ave_stroke_distance:.2f} ± {std_stroke_distance:.2f}")

    # Log the results
    wandb.log({
        'train_MAE': train_MAE,
        'val_MAE': val_MAE,
        'train_MAE_healthy': train_MAE_healthy,
        'val_MAE_healthy': val_MAE_healthy,
        'stroke_distance': ave_stroke_distance,

    })

    # Clean up
    torch.cuda.empty_cache()
# %%
sweep_config = {
    'method': 'grid',
    'metric': {
        'name': 'val_MAE',
        'goal': 'minimize'
    },

    'parameters': {
        'hidden_layers': {
            'values': [[256, 128], [512, 256, 128]]
        },
        'z_dims': {'value': 4},

        'dropout': {'value': .1},
        'joint_masks': {'value': 0},
        'timepoint_masks': {'value': 0},

        'alpha': {'value': 4}, # Weight for reconstruction loss
        'beta': {'value': 1}, # Weight for KL divergence
        'gamma': {'values': [1, 2]}, # Weight for gait speed loss
        'use_regression': {'value': True},

        'num_epochs': {'value': 400},
        'learning_rate': {'values': [5e-4, 3e-4, 1e-4]},
        'weight_decay': {'value': 1e-6},

        # 'transformer_dims': {'values': [16, 32, 64]},
        # 'transformer_heads': {'values': [1, 2, 4]},
        # 'transformer_layers': {'values': [1, 2, 4]},
    }
}
sweep_id = wandb.sweep(sweep_config, project='VAE-mu-Sweeps')


# %% Run the sweep
wandb.agent(sweep_id, function=sweep)

# # %%
# sweep_config = {
#     'method': 'grid',
#     'metric': {
#         'name': 'val_MAE',
#         'goal': 'minimize'
#     },
#
#     'parameters': {
#         'hidden_layers': {
#             'values': [[256, 128], [256, 64]]
#         },
#         'z_dims': {'value': 8},
#
#         'dropout': {'values': [.1, .2]},
#         'joint_masks': {'value': 0},
#         'timepoint_masks': {'values': [.1, .2]},
#
#         'alpha': {'values': [4, 8]}, # Weight for reconstruction loss
#         'beta': {'value': 1}, # Weight for KL divergence
#         'gamma': {'value': 1}, # Weight for gait speed loss
#         'use_regression': {'value': True},
#
#         'num_epochs': {'value': 400},
#         'learning_rate': {'values': [3e-4, 1e-4, 7e-5]},
#         'weight_decay': {'value': 1e-6},
#
#         # 'transformer_dims': {'values': [16, 32, 64]},
#         # 'transformer_heads': {'values': [1, 2, 4]},
#         # 'transformer_layers': {'values': [1, 2, 4]},
#     }
# }
# sweep_id = wandb.sweep(sweep_config, project='VAE-mu-Sweeps')
#
# # %% Run the sweep
# wandb.agent(sweep_id, function=sweep)
#
# # %%
# sweep_config = {
#     'method': 'grid',
#     'metric': {
#         'name': 'val_MAE',
#         'goal': 'minimize'
#     },
#
#     'parameters': {
#         'hidden_layers': {
#             'values': [[256, 128], [256, 64]]
#         },
#         'z_dims': {'value': 12},
#
#         'dropout': {'value': .1},
#         'joint_masks': {'values': [0, 1]},
#         'timepoint_masks': {'value': 0},
#
#         'alpha': {'values': [4, 8]}, # Weight for reconstruction loss
#         'beta': {'value': 1}, # Weight for KL divergence
#         'gamma': {'values': [1, 2, 4]}, # Weight for gait speed loss
#         'use_regression': {'value': True},
#
#         'num_epochs': {'value': 400},
#         'learning_rate': {'values': [1e-4, 7e-5, 5e-5]},
#         'weight_decay': {'value': 1e-6},
#
#         # 'transformer_dims': {'values': [16, 32, 64]},
#         # 'transformer_heads': {'values': [1, 2, 4]},
#         # 'transformer_layers': {'values': [1, 2, 4]},
#     }
# }
# sweep_id = wandb.sweep(sweep_config, project='VAE-mu-Sweeps')
#
# # %% Run the sweep
# wandb.agent(sweep_id, function=sweep)
#
#
# # %%
# sweep_config = {
#     'method': 'grid',
#     'metric': {
#         'name': 'val_MAE',
#         'goal': 'minimize'
#     },
#
#     'parameters': {
#         'hidden_layers': {
#             'values': [[512, 256, 128], [256, 128]]
#         },
#         'z_dims': {'value': 16},
#
#         'dropout': {'values': [.1, .2]},
#         'joint_masks': {'value': 0},
#         'timepoint_masks': {'value': 0},
#
#         'alpha': {'values': [4, 8]}, # Weight for reconstruction loss
#         'beta': {'value': 1}, # Weight for KL divergence
#         'gamma': {'value': 1}, # Weight for gait speed loss
#         'use_regression': {'value': True},
#
#         'num_epochs': {'value': 400},
#         'learning_rate': {'values': [7e-4, 5e-4, 3e-4, 3e-5, 1e-5, 7e-6]},
#         'weight_decay': {'value': 1e-6},
#
#         # 'transformer_dims': {'values': [16, 32, 64]},
#         # 'transformer_heads': {'values': [1, 2, 4]},
#         # 'transformer_layers': {'values': [1, 2, 4]},
#     }
# }
# sweep_id = wandb.sweep(sweep_config, project='VAE-mu-Sweeps')
#
# # %% Run the sweep
# wandb.agent(sweep_id, function=sweep)

# %%
# sweep_config = {
#     'method': 'grid',
#     'metric': {
#         'name': 'val_MAE',
#         'goal': 'minimize'
#     },
#
#     'parameters': {
#         'hidden_layers': {
#             'values': [[512, 256, 128], [256, 128]]
#         },
#         'z_dims': {'value': 20},
#
#         'dropout': {'value': .1},
#         'joint_masks': {'values': [0, 1]},
#         'timepoint_masks': {'value': 0},
#
#         'alpha': {'value': 8}, # Weight for reconstruction loss
#         'beta': {'value': 1}, # Weight for KL divergence
#         'gamma': {'values': [1, 2, 4]}, # Weight for gait speed loss
#         'use_regression': {'value': True},
#
#         'num_epochs': {'value': 400},
#         'learning_rate': {'values': [7e-4, 5e-4, 3e-4, 3e-5, 1e-5, 7e-6]},
#         'weight_decay': {'value': 1e-6},
#
#         # 'transformer_dims': {'values': [16, 32, 64]},
#         # 'transformer_heads': {'values': [1, 2, 4]},
#         # 'transformer_layers': {'values': [1, 2, 4]},
#     }
# }
# sweep_id = wandb.sweep(sweep_config, project='VAE-mu-Sweeps')
#
# # %% Run the sweep
# wandb.agent(sweep_id, function=sweep)
#
#
# # %%
# sweep_config = {
#     'method': 'grid',
#     'metric': {
#         'name': 'val_MAE',
#         'goal': 'minimize'
#     },
#
#     'parameters': {
#         'hidden_layers': {
#             'value': [256, 128]
#         },
#         'z_dims': {'value': 25},
#
#         'dropout': {'value': .1},
#         'joint_masks': {'value': 1},
#         'timepoint_masks': {'value': .1},
#
#         'alpha': {'values': [2, 4]}, # Weight for reconstruction loss
#         'beta': {'value': 1}, # Weight for KL divergence
#         'gamma': {'value': 1}, # Weight for gait speed loss
#         'use_regression': {'value': True},
#
#         'num_epochs': {'value': 400},
#         'learning_rate': {'values': [1e-3, 7e-4, 3e-4, 1e-4, 7e-5]},
#         'weight_decay': {'value': 1e-6},
#
#         # 'transformer_dims': {'values': [16, 32, 64]},
#         # 'transformer_heads': {'values': [1, 2, 4]},
#         # 'transformer_layers': {'values': [1, 2, 4]},
#     }
# }
# sweep_id = wandb.sweep(sweep_config, project='VAE-mu-Sweeps')
#
# # %% Run the sweep
# wandb.agent(sweep_id, function=sweep)
#
# # %%
# sweep_config = {
#     'method': 'grid',
#     'metric': {
#         'name': 'val_MAE',
#         'goal': 'minimize'
#     },
#
#     'parameters': {
#         'hidden_layers': {
#             'value': [256, 128]
#         },
#         'z_dims': {'value': 40},
#
#         'dropout': {'values': [.1, .2]},
#         'joint_masks': {'value': 0},
#         'timepoint_masks': {'values': [0, .1, .2]},
#
#         'alpha': {'value': 4}, # Weight for reconstruction loss
#         'beta': {'value': 1}, # Weight for KL divergence
#         'gamma': {'values': [1, 2, 4]}, # Weight for gait speed loss
#         'use_regression': {'value': True},
#
#         'num_epochs': {'value': 400},
#         'learning_rate': {'values': [3e-4, 1e-4, 7e-5]},
#         'weight_decay': {'value': 1e-6},
#
#         # 'transformer_dims': {'values': [16, 32, 64]},
#         # 'transformer_heads': {'values': [1, 2, 4]},
#         # 'transformer_layers': {'values': [1, 2, 4]},
#     }
# }
# sweep_id = wandb.sweep(sweep_config, project='VAE-mu-Sweeps')
#
# # %% Run the sweep
# wandb.agent(sweep_id, function=sweep)
#
# # %%
# sweep_config = {
#     'method': 'grid',
#     'metric': {
#         'name': 'val_MAE',
#         'goal': 'minimize'
#     },
#
#     'parameters': {
#         'hidden_layers': {
#             'value': [256, 128]
#         },
#         'z_dims': {'value': 16},
#
#         'dropout': {'value': .2},
#         'joint_masks': {'value': 0},
#         'timepoint_masks': {'values': [.1, .2]},
#
#         'alpha': {'value': 8}, # Weight for reconstruction loss
#         'beta': {'value': 1}, # Weight for KL divergence
#         'gamma': {'values': [2, 4]}, # Weight for gait speed loss
#         'use_regression': {'value': True},
#
#         'num_epochs': {'value': 400},
#         'learning_rate': {'values': [1e-4, 7e-5, 5e-5]},
#         'weight_decay': {'value': 1e-6},
#
#         'transformer_dims': {'value': 32},
#         'transformer_heads': {'values': [1, 2]},
#         'transformer_layers': {'values': [1, 2]},
#     }
# }
# sweep_id = wandb.sweep(sweep_config, project='VAE-mu-Sweeps')
#
# # %% Run the sweep
# wandb.agent(sweep_id, function=sweep)