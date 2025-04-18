# %% Imports

from utilsUniversalDatasets import makeDataset
import utilsModels as uModels
import torch
import utilsTraining as uTraining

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


# %% Set up WandB
import wandb
wandb.login()

# %% Set up the sweep
sweep_config = {
    'method': 'random',
    'metric': {
        'name': 'val_MAE',
        'goal': 'minimize'
    },

    'parameters': {
        'hidden_layers': {
            'values': [[512, 128], [256, 128, 64], [512, 256, 128, 64], [256, 128, 64, 32], [256, 64]]
        },
        'z_dims': {'value': 20},
        'LSTM_dims': {'values': [20, 40, 64]},
        'LSTM_layers': {'values': [1, 2, 4, 8]},

        'dropout': {'values': [0.2, 0.3, 0.4]},
        'joint_masks': {'values': [2, 4]},
        'timepoint_masks': {'values': [0.1, 0.2, 0.3]},

        'alpha': {'values': [4, 8, 12, 16]}, # Weight for reconstruction loss
        'beta': {'values': [1, 2, 4]}, # Weight for KL divergence
        'gamma': {'values': [1, 3, 5, 7]}, # Weight for gait speed loss
        'use_regression': {'value': True},

        'num_epochs': {'value': 750},
        'learning_rate': {'values': [5e-3, 1e-3, 5e-4]},
        'weight_decay': {'value': 1e-6},
    }
}

sweep_id = wandb.sweep(sweep_config, project='gait-variational-autoencoder')

# %% Define the sweep function
def sweep():

    # Initialize a new wandb run
    wandb.init()

    # Set the hyperparameters
    hidden_layers = wandb.config.hidden_layers
    z_dims = wandb.config.z_dims
    lstm_dim = wandb.config.LSTM_dims
    lstm_layers = wandb.config.LSTM_layers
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

    # Create the model
    model = uModels.BiLSTM_VariationalAutoEncoder(input_dim, hidden_layers, z_dims, lstm_dim, lstm_layers, dropout=dropout,
                                           num_masked=joint_masks, timepoint_mask=timepoint_masks, use_gs_regressor=use_regression).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Train the model
    uTraining.train_vae(model, optimizer, train_loader, val_loader, device, numJoints, time_steps, num_epochs, scale_cache)

    # Analyse Reconstructions
    uTraining.plot_reconstruction(model, train_loader, val_loader, device, chosen_angles, 16)
    print()
    uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, chosen_angles, 'ankle_angle_ips')
    uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, chosen_angles, 'ankle_angle_contra')
    uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, chosen_angles, 'knee_angle_ips')
    uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, chosen_angles, 'knee_angle_contra')
    uTraining.print_joint_reconstruction_mae(model, train_loader, val_loader, device, chosen_angles, 'hip_flexion_ips')

    train_MAE, val_MAE = uTraining.print_joint_reconstruction_mae_list(model, train_loader, val_loader, device, chosen_angles, select_angles)

    # Log the results
    wandb.log({
        'train_MAE': train_MAE,
        'val_MAE': val_MAE
    })

# %% Run the sweep
wandb.agent(sweep_id, function=sweep, count=20)



