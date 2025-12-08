"""
Example script for fine-tuning the gVAE model with your own data.

This script demonstrates:
1. Loading a pre-trained VAE model and normalization parameters
2. Loading data from a folder
3. 5-fold CV over VAE fine-tuning hyperparameters (alpha, beta, gamma, lr)
4. Fine-tuning the model with the best hyperparameters on an 80-20 train/validation split by strides
5. Using LOSO (Leave-One-Subject-Out) cross-validation to train a regressor
6. Predicting 'KCF' labels and calculating aggregated R² score

Usage:
    python example_finetune.py --data_folder /path/to/your/data
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
from collections import defaultdict
from torch.utils.data import DataLoader, Dataset
import random
import copy
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

# NEW: for 5-fold CV
from sklearn.model_selection import KFold

# Import utilities from the project
import utilsModels as uModels
import utilsTraining as uTraining

import umap.umap_ as umap
from sklearn.preprocessing import LabelEncoder
from matplotlib.lines import Line2D


# Constants
TIME_STEPS_PER_STRIDE = 24
VARIANCE_THRESHOLD = 1e-6

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ============================================================================
# Data Loading Functions
# ============================================================================

class CustomDataset(Dataset):
    """
    Custom Dataset to hold features, labels, and metadata.
    """
    def __init__(self, features, metadata, mask):
        self.features = np.concatenate(features, axis=0)
        self.metadata = metadata.reset_index(drop=True)
        self.mask = []
        for i in range(len(mask)):
            num_strides = features[i].shape[0]
            # Ensure mask is 2D and extract first row
            if mask[i].ndim == 1:
                mask_row = mask[i]
            elif mask[i].ndim == 2:
                mask_row = mask[i][0, :]
            else:
                raise ValueError(f"Expected mask to be 1D or 2D, got {mask[i].ndim}D")

            # Validate mask size matches feature dimensions
            expected_features = features[i].shape[2]
            if len(mask_row) != expected_features:
                raise ValueError(f"Mask size {len(mask_row)} doesn't match feature size {expected_features}")

            repeated_mask = np.repeat(mask_row[None, :], num_strides, axis=0)
            self.mask.append(repeated_mask)
        self.mask = np.concatenate(self.mask, axis=0)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return {
            'features': torch.tensor(self.features[idx], dtype=torch.float32),
            'metadata': self.metadata.iloc[idx].to_dict(),
            'mask': torch.tensor(self.mask[idx], dtype=torch.float32)
        }


def custom_collate_fn(batch):
    features = torch.stack([b['features'] for b in batch])
    metadata = [b['metadata'] for b in batch]
    mask = torch.stack([b['mask'] for b in batch])
    return {'features': features, 'metadata': metadata, 'mask': mask}


def load_subject_data(subject_folder):
    """
    Load DataFrame.csv and MetaData.csv for a single subject.
    """
    dataframe_file = next(Path(subject_folder).glob("*_DataFrame*.csv"), None)
    metadata_file = next(Path(subject_folder).glob("*_MetaData*.csv"), None)

    if dataframe_file and metadata_file:
        dataframe = pd.read_csv(dataframe_file)
        metadata = pd.read_csv(metadata_file)
    else:
        raise FileNotFoundError(f"DataFrame or MetaData file not found in {subject_folder}")

    # Ensure metadata rows match dataframe rows (dataframe rows should be divisible by TIME_STEPS_PER_STRIDE)
    if len(dataframe) % TIME_STEPS_PER_STRIDE != 0:
        raise ValueError(f"Dataframe length is not a multiple of {TIME_STEPS_PER_STRIDE} in {subject_folder}")
    if len(metadata) != (len(dataframe) // TIME_STEPS_PER_STRIDE):
        raise ValueError(f"Segment count mismatch between metadata and dataframe in {subject_folder}")

    return dataframe, metadata


def load_dataset_from_folder(dataset_path, joint_names):
    """
    Load all subject data from a folder.

    Args:
        dataset_path: Path to folder containing subject subfolders
        joint_names: List of joint names to use

    Returns:
        patient_data: Dictionary with patient IDs as keys
    """
    patient_data = defaultdict(lambda: {"features": [], "metadata": [], "masks": []})

    # Define columns to exclude
    exclude_columns = {"knee_angle_r_beta", "knee_angle_l_beta"}

    for subject_folder in os.listdir(dataset_path):
        subject_path = os.path.join(dataset_path, subject_folder)
        if os.path.isdir(subject_path):
            try:
                # Load subject data
                features, metadata = load_subject_data(subject_path)
                patient_id = metadata['patientId'].iloc[0]

                # Remove unwanted columns from features
                keep_columns = [col for col in features.columns if col not in exclude_columns]
                masked_features = features[keep_columns].copy()
                for col in keep_columns:
                    if col not in joint_names:
                        masked_features[col] = 0

                n_strides = len(masked_features) // TIME_STEPS_PER_STRIDE
                reshaped_features = masked_features.values.reshape(n_strides, TIME_STEPS_PER_STRIDE, -1)

                # Compute mask - check for zero variance
                stride_variances = np.var(reshaped_features, axis=1)  # (n_strides, F)
                zero_var_anywhere = np.any(stride_variances < VARIANCE_THRESHOLD, axis=0)  # (F,)
                valid_mask = (~zero_var_anywhere).astype(np.float32)  # 1 = reconstructable, 0 = locked

                # Apply feature importance weights
                feature_importances = make_feature_importances(joint_names)  # shape (F,)
                if feature_importances.shape[0] != valid_mask.shape[0]:
                    raise ValueError("feature_importances size does not match feature dimension")

                # Final mask: 0 for truly locked joints, weighted for others
                mask = valid_mask * feature_importances  # shape (F,)

                patient_data[patient_id]["features"].append(reshaped_features)
                patient_data[patient_id]["metadata"].append(metadata)
                patient_data[patient_id]["masks"].append(mask)

            except Exception as e:
                print(f"Error loading data for {subject_folder}: {e}")

    # Combine features and metadata for each patient
    for patient_id, data in patient_data.items():
        data["features"] = np.vstack(data["features"])
        data["metadata"] = pd.concat(data["metadata"], ignore_index=True)
        data["mask"] = np.vstack(data["masks"])

    return patient_data


# NEW: helper to get combined arrays for CV / splitting
def combine_patient_data(patient_data):
    """
    Combine all patient data into single feature/metadata/mask arrays.
    Ensures that there is ONE mask row per stride, matching features.shape[0].
    """
    all_features = []
    all_metadata = []
    all_masks = []

    for _, data in patient_data.items():
        feats = data["features"]          # (n_strides, T, F)
        meta = data["metadata"]           # length n_strides
        mask_arr = data["mask"]           # (n_files, F) or (F,)

        n_strides = feats.shape[0]

        # Get a 1D mask row (per feature)
        if mask_arr.ndim == 1:
            mask_row = mask_arr
        elif mask_arr.ndim == 2:
            mask_row = mask_arr[0, :]
        else:
            raise ValueError(f"Unexpected mask shape {mask_arr.shape}; expected 1D or 2D.")

        if mask_row.shape[0] != feats.shape[2]:
            raise ValueError(
                f"Mask length {mask_row.shape[0]} does not match feature dim {feats.shape[2]}"
            )

        # Repeat this mask for each stride of this patient
        repeated_mask = np.repeat(mask_row[None, :], n_strides, axis=0)  # (n_strides, F)

        all_features.append(feats)
        all_metadata.append(meta)
        all_masks.append(repeated_mask)

    combined_features = np.vstack(all_features)            # (N_strides_total, T, F)
    combined_metadata = pd.concat(all_metadata, ignore_index=True)
    combined_masks = np.vstack(all_masks)                  # (N_strides_total, F)

    # Sanity check
    assert combined_features.shape[0] == combined_masks.shape[0] == len(combined_metadata), \
        "Mismatch: strides, masks, and metadata must have same length."

    return combined_features, combined_metadata, combined_masks



def split_by_strides(patient_data, train_ratio=0.80):
    """
    Split dataset 80-20 by strides (not by participants).
    All participant data is combined.

    Args:
        patient_data: Dictionary of patient data
        train_ratio: Ratio of training data (default 0.80)

    Returns:
        train_loader, val_loader
    """
    combined_features, combined_metadata, combined_masks = combine_patient_data(patient_data)

    # Split by strides
    n_strides = len(combined_features)
    indices = np.arange(n_strides)
    np.random.shuffle(indices)

    split_idx = int(n_strides * train_ratio)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]

    # Create datasets
    train_features = [combined_features[train_indices]]
    train_metadata = combined_metadata.iloc[train_indices]
    train_masks = [combined_masks[train_indices]]

    val_features = [combined_features[val_indices]]
    val_metadata = combined_metadata.iloc[val_indices]
    val_masks = [combined_masks[val_indices]]

    # Create dataloaders
    train_dataset = CustomDataset(train_features, train_metadata, train_masks)
    val_dataset = CustomDataset(val_features, val_metadata, val_masks)

    train_loader = DataLoader(
        train_dataset, batch_size=64, shuffle=True,
        collate_fn=custom_collate_fn, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=64, shuffle=False,
        collate_fn=custom_collate_fn, pin_memory=True
    )

    return train_loader, val_loader


# ============================================================================
# Model Fine-tuning Functions
# ============================================================================

def load_pretrained_model(model_path, mean_path, std_path, input_dim, hidden_layers, z_dims,
                          dropout=0.1, use_gs_regressor=True):
    """
    Load pre-trained VAE model and normalization parameters.

    Args:
        model_path: Path to saved model weights
        mean_path: Path to normalization mean
        std_path: Path to normalization std
        input_dim: Input dimension (num_joints * time_steps)
        hidden_layers: List of hidden layer sizes
        z_dims: Latent dimension size
        dropout: Dropout rate
        use_gs_regressor: Whether to use gait speed regressor

    Returns:
        model, mean, std
    """
    # Load normalization parameters
    mean = torch.tensor(np.load(mean_path), dtype=torch.float32).to(device)
    std = torch.tensor(np.load(std_path), dtype=torch.float32).to(device)
    std[std == 0] = 1e-6  # Prevent division by zero

    # Create model
    model = uModels.VariationalAutoEncoder(
        input_dim,
        hidden_layers,
        z_dims,
        dropout=dropout,
        num_masked=0,
        timepoint_mask=0,
        use_gs_regressor=use_gs_regressor,
        normalize=(mean, std)
    ).to(device)

    # Load pre-trained weights with backward compatibility
    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    except TypeError:
        # Fallback for older PyTorch versions that don't support weights_only
        model.load_state_dict(torch.load(model_path, map_location=device))

    return model, mean, std

def set_finetune_params(model, lr_main=1e-4, lr_decoder=1e-5, use_reg_head=True):
    """
    Unfreeze:
        - last encoder block
        - μ/logvar heads
        - entire decoder (but lower LR)
    Freeze:
        - encoder first block
    """

    # 1) Freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    # ---- ENCODER ----
    # encoder.layers = [Lin, LN, ReLU, Dropout,  Lin, LN, ReLU, Dropout]
    # last 4 entries belong to the 256→128 block
    enc_last_block = model.encoder.layers[-4:]

    for layer in enc_last_block:
        for p in layer.parameters():
            p.requires_grad = True

    for p in model.encoder.fc_mu.parameters():
        p.requires_grad = True
    for p in model.encoder.fc_log_var.parameters():
        p.requires_grad = True

    # ---- DECODER ----
    # unfreeze decoder but with smaller LR later on
    decoder_params = []
    for p in model.decoder.parameters():
        p.requires_grad = True
        decoder_params.append(p)

    # ---- PARAM GROUPS ----
    enc_head_params = list(model.encoder.fc_mu.parameters()) + \
                      list(model.encoder.fc_log_var.parameters()) + \
                      [p for layer in enc_last_block for p in layer.parameters()]

    param_groups = [
        {'params': enc_head_params, 'lr': lr_main},
        {'params': decoder_params, 'lr': lr_decoder},
    ]

    if use_reg_head:
        for p in model.gait_speed_regressor.parameters():
            p.requires_grad = True
        param_groups.append({'params': model.gait_speed_regressor.parameters(), 'lr': lr_main})

    optimizer = torch.optim.Adam(param_groups, weight_decay=1e-6)
    return optimizer

def finetune_model(model, train_loader, val_loader, num_epochs=100,
                   learning_rate=1e-4, alpha=4, beta=1, gamma=1,
                   save_path="finetuned_model.pth", plot_loss=False):
    """
    Fine-tune the VAE model on new data.

    Args:
        model: Pre-trained VAE model
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of epochs to train
        learning_rate: Learning rate
        alpha, beta, gamma: Loss weights
        save_path: Path to save fine-tuned model
        plot_loss (bool): If True, plot validation loss curve (final tuning only).
    """
    optimizer = set_finetune_params(model, lr_main=learning_rate, lr_decoder=learning_rate / 10)
    scale_cache = (alpha, beta, gamma, "MAE")

    print(f"\nFine-tuning model for {num_epochs} epochs...")
    train_losses, val_losses, loss_dict = uTraining.train_vae_save_best(
        model, optimizer, train_loader, val_loader, device,
        model.encoder.fc_mu.in_features // TIME_STEPS_PER_STRIDE,
        TIME_STEPS_PER_STRIDE, num_epochs, scale_cache, save_path,
        label_key='prepost' #peak_sound_knee_contact_force
    )

    # Only plot if explicitly requested (avoids clutter during CV)
    if plot_loss:
        try:
            epochs = np.arange(1, len(val_losses) + 1)
            plt.figure(figsize=(6, 4))
            plt.plot(epochs, val_losses, marker="o")
            plt.xlabel("Epoch")
            plt.ylabel("Validation loss")
            plt.title("Final fine-tuning: validation loss per epoch")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("finetune_val_loss.png", dpi=150, bbox_inches="tight")
            plt.close()
            print("Validation loss curve saved to finetune_val_loss.png")
        except Exception as e:
            print(f"Warning: could not plot validation loss: {e}")

    # Load best model weights
    try:
        model.load_state_dict(torch.load(save_path, weights_only=True))
    except TypeError:
        model.load_state_dict(torch.load(save_path))

    print(f"Fine-tuning complete. Model saved to {save_path}")
    return model



# NEW: 5-fold CV over hyperparameters
def cross_validate_vae_hyperparams(
    base_model,
    pretrained_state,
    combined_features,
    combined_metadata,
    combined_masks,
    num_epochs=50,
    batch_size=64
):
    """
    Perform 5-fold CV to select best (alpha, beta, gamma, learning_rate).

    Returns:
        best_config: dict with keys 'alpha', 'beta', 'gamma', 'lr'
    """
    print("\n[CV] Starting 5-fold cross-validation over VAE hyperparameters...")

    # Hyperparameter grid
    alpha_list = [6]
    beta_list = [1]
    gamma_list = [.1]
    lr_list = [5e-4]

    n_strides = combined_features.shape[0]
    indices = np.arange(n_strides)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    best_config = None
    best_cv_loss = float("inf")

    # Iterate over hyperparameter combinations
    for alpha in alpha_list:
        for beta in beta_list:
            for gamma in gamma_list:
                for lr in lr_list:
                    combo_name = f"alpha={alpha}, beta={beta}, gamma={gamma}, lr={lr}"
                    print(f"\n[CV] Evaluating hyperparameters: {combo_name}")
                    fold_losses = []

                    # 5-fold CV
                    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(indices)):
                        print(f"  Fold {fold_idx+1}/5")

                        set_seed(42)

                        # Fresh copy of the base (pretrained) model for each fold
                        model_copy = copy.deepcopy(base_model).to(device)
                        model_copy.load_state_dict(pretrained_state)

                        optimizer = set_finetune_params(model_copy, lr_main=lr, lr_decoder=lr / 10)

                        # Build train/val datasets for this fold
                        train_features = [combined_features[train_idx]]
                        train_metadata = combined_metadata.iloc[train_idx]
                        train_masks = [combined_masks[train_idx]]

                        val_features = [combined_features[val_idx]]
                        val_metadata = combined_metadata.iloc[val_idx]
                        val_masks = [combined_masks[val_idx]]

                        train_dataset = CustomDataset(train_features, train_metadata, train_masks)
                        val_dataset = CustomDataset(val_features, val_metadata, val_masks)

                        train_loader = DataLoader(
                            train_dataset, batch_size=batch_size, shuffle=True,
                            collate_fn=custom_collate_fn, pin_memory=True
                        )
                        val_loader = DataLoader(
                            val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=custom_collate_fn, pin_memory=True
                        )

                        scale_cache = (alpha, beta, gamma, "MAE")

                        # Temporary path for this fold (overwritten each time)
                        tmp_path = "tmp_cv_vae.pth"

                        _, val_losses, _ = uTraining.train_vae_save_best(
                            model_copy, optimizer, train_loader, val_loader, device,
                            model_copy.encoder.fc_mu.in_features // TIME_STEPS_PER_STRIDE,
                            TIME_STEPS_PER_STRIDE, num_epochs, scale_cache, tmp_path,
                            label_key='prepost' #peak_sound_knee_contact_force
                        )

                        best_val = float(np.min(val_losses))
                        fold_losses.append(best_val)
                        print(f"    Best val loss this fold: {best_val:.6f}")

                    mean_cv_loss = float(np.mean(fold_losses))
                    print(f"[CV] Hyperparameters {combo_name} → mean best val loss = {mean_cv_loss:.6f}")

                    if mean_cv_loss < best_cv_loss:
                        best_cv_loss = mean_cv_loss
                        best_config = {
                            "alpha": alpha,
                            "beta": beta,
                            "gamma": gamma,
                            "lr": lr
                        }

    print("\n[CV] Best hyperparameters found:")
    print(f"  alpha = {best_config['alpha']}")
    print(f"  beta  = {best_config['beta']}")
    print(f"  gamma = {best_config['gamma']}")
    print(f"  lr    = {best_config['lr']}")
    print(f"  mean best val loss = {best_cv_loss:.6f}")

    return best_config

def freeze_module(m):
    for p in m.parameters():
        p.requires_grad = False

def compute_reconstruction_mae(model, combined_features, joint_names, batch_size=64):
    """
    Compute reconstruction MAE (in degrees) across all strides, using only angle
    DOFs (excluding time and pelvis translations).

    Args:
        model: trained VAE
        combined_features: numpy array of shape (n_strides, T, F)
        joint_names: list of joint names matching the feature dimension
        batch_size: stride batch size for evaluation

    Returns:
        mae_per_stride: numpy array of shape (n_strides,) with per-stride MAE
    """
    model.eval()
    features = torch.tensor(combined_features, dtype=torch.float32, device=device)
    n_strides, T, F = features.shape

    # Indices of angle variables (exclude time and pelvis translations)
    exclude_names = {'time', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz'}
    angle_indices = [i for i, name in enumerate(joint_names) if name not in exclude_names]

    if len(angle_indices) == 0:
        print("Warning: no angle indices found for MAE computation.")
        return None

    mae_list = []

    with torch.no_grad():
        for start in range(0, n_strides, batch_size):
            end = start + batch_size
            batch = features[start:end].contiguous() # (B, T, F)

            # Forward pass: assume model returns (x_recon, ..., mu, ...)
            x_recon, _, _, _, _ = model(batch, use_reparam=False)

            # Restrict to angle channels
            batch_orig = batch[..., angle_indices]
            batch_recon = x_recon[..., angle_indices]

            # Absolute error over time × channels
            diff = torch.abs(batch_recon - batch_orig)  # (B, T, n_angles)
            mae_stride = diff.view(diff.shape[0], -1).mean(dim=1)  # (B,)

            mae_list.append(mae_stride.cpu().numpy())

    mae_per_stride = np.concatenate(mae_list)
    mean_mae = float(mae_per_stride.mean())
    std_mae = float(mae_per_stride.std())

    print(f"\nReconstruction MAE (angles only): {mean_mae:.3f} ± {std_mae:.3f} degrees")
    return mae_per_stride

def plot_umap(mu, labels, title, legend, filename, n_neighbors=15, min_dist=0.1):
    """
    Compute a 2D UMAP of latent features and color points by labels.

    Args:
        mu: numpy array of shape (n_samples, z_dim)
        labels: array-like of shape (n_samples,)
        title: plot title
        legend: legend title
        filename: where to save the figure (e.g. 'umap_subject.png')
    """
    # Encode labels to integers for coloring
    le = LabelEncoder()
    y = le.fit_transform(labels)
    classes = le.classes_

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=42,
    )
    embedding = reducer.fit_transform(mu)  # (n_samples, 2)

    plt.figure(figsize=(8, 5), constrained_layout=True)

    # Discrete colormap
    cmap = plt.get_cmap('tab10' if len(classes) <= 10 else 'tab20')

    # Scatter: let matplotlib handle normalization
    sc = plt.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=y,
        cmap=cmap,
        alpha=0.6,
        s=10,
    )

    # Get the *actual* colors used for each integer label from the scatter's colormap+norm
    label_colors = [sc.cmap(sc.norm(i)) for i in range(len(classes))]

    # Build legend with matching colors
    handles = []
    for cls, col in zip(classes, label_colors):
        handles.append(
            Line2D(
                [0], [0],
                marker='o',
                linestyle='',
                markerfacecolor=col,
                markeredgecolor='none',
                label=str(cls),
                markersize=8,
            )
        )

    plt.legend(
        handles=handles,
        title=legend,
        bbox_to_anchor=(1.05, 1),
        loc='upper left',
        borderaxespad=0.0,
    )
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.title(title)
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {title} to {filename}")

def compute_umap_diagnostics(model, combined_features, combined_metadata, model_flag="original"):
    """
    Extract stride-level latent μ and generate UMAPs colored by:
      - subject ID (patientId)
      - dampening
      - speed

    Assumes combined_metadata has columns: 'patientId', 'dampening', 'speed'.
    """
    model.eval()
    features = torch.tensor(combined_features, dtype=torch.float32, device=device)
    n_strides = features.shape[0]

    mu_list = []
    batch_size = 64

    with torch.no_grad():
        for start in range(0, n_strides, batch_size):
            end = start + batch_size
            batch = features[start:end].contiguous()
            _, _, mu, _, _ = model(batch, use_reparam=False)
            mu_list.append(mu.cpu().numpy())

    mu_all = np.vstack(mu_list)  # (n_strides, z_dim)

    # Subject ID
    if 'patientId' in combined_metadata.columns:
        subj_labels = combined_metadata['patientId'].values
        plot_umap(mu_all, subj_labels,
                  title= f"UMAP of μ colored by Subject ID: {model_flag}",
                    legend="Subject ID",
                  # filename is dynamic based on model_flag
                  filename= f"umap_subject_{model_flag}.png")
    else:
        print("Warning: 'patientId' column not found in metadata; skipping subject UMAP.")

    # Dampening
    if 'prepost' in combined_metadata.columns:
        damp_labels = combined_metadata['prepost'].values
        plot_umap(mu_all, damp_labels,
                  title= f"UMAP of μ colored by Dampening: {model_flag}",
                  legend="Dampening",
                  filename= f"umap_dampening_{model_flag}.png")
    else:
        print("Warning: 'dampening' column not found in metadata; skipping dampening UMAP.")

    # Speed
    if 'gait_speed' in combined_metadata.columns:
        speed_labels = combined_metadata['gait_speed'].values
        plot_umap(mu_all, speed_labels,
                  title= f"UMAP of μ colored by Speed: {model_flag}",
                    legend="Speed",
                  filename= f"umap_speed_{model_flag}.png")
    else:
        print("Warning: 'speed' column not found in metadata; skipping speed UMAP.")


def make_feature_importances(joint_names):
    F = len(joint_names)
    w = np.ones(F, dtype=np.float32)

    # 0: time – usually not necessary to reconstruct
    w[0] = 1.0

    # pelvis & lumbar – important for KCF
    pelvis_idx = [1, 2, 3, 4, 5, 6]
    lumbar_idx = [19, 20, 21]
    w[pelvis_idx] = 1.2
    w[lumbar_idx] = 1.0

    # legs (ips + contra) – most important for KCF
    leg_idx = [7, 8, 9, 10, 11, 12,
               13, 14, 15, 16, 17, 18]
    w[leg_idx] = 1.5   # heavier weight on lower limb

    # arms – down-weight
    arm_idx = [22, 23, 24, 25, 26,
               27, 28, 29, 30, 31]
    w[arm_idx] = 0.1

    return w


# ============================================================================
# LOSO Regression Functions
# ============================================================================

def extract_mu_values(model, patient_data):
    """
    Extract stride-level latent μ and targets/covariates for LOSO KCF regression.

    Returns
    -------
    mu_all : (N_strides, z_dim)
    kcf_all : (N_strides,)
        peak_sound_knee_contact_force (target)
    cov_all : (N_strides, 1)
        Additional covariate: weight (body weight in N)
    pid_all : (N_strides,)
        Patient IDs per stride
    """
    model.eval()
    mu_list = []
    kcf_list = []
    cov_list = []
    pid_list = []

    for patient_id, data in patient_data.items():
        features = torch.tensor(data["features"], dtype=torch.float32).to(device)
        meta = data["metadata"]

        if "peak_sound_knee_contact_force" not in meta.columns:
            raise KeyError(f"'peak_sound_knee_contact_force' not in metadata for {patient_id}")
        if "weight" not in meta.columns:
            raise KeyError(f"'weight' not in metadata for {patient_id}")

        # Target: KCF (already normalized to BW)
        kcf_vals = meta["peak_sound_knee_contact_force"].astype(float).values
        # Covariate: body weight (N)
        weight_vals = meta["weight"].astype(float).values

        n_strides = features.shape[0]
        if not (len(kcf_vals) == len(weight_vals) == n_strides):
            raise ValueError(
                f"Metadata length mismatch for patient {patient_id}: "
                f"kcf={len(kcf_vals)}, weight={len(weight_vals)}, n_strides={n_strides}"
            )

        # Latent μ
        with torch.no_grad():
            batch_size = 64
            mu_patient = []
            for i in range(0, n_strides, batch_size):
                batch = features[i:i + batch_size].contiguous()
                _, _, mu, _, _ = model(batch, use_reparam=False)
                mu_patient.append(mu.cpu().numpy())
            mu_patient = np.vstack(mu_patient)

        mu_list.append(mu_patient)
        kcf_list.append(kcf_vals)
        cov_list.append(weight_vals[:, None])  # shape (n_strides, 1)
        pid_list.extend([patient_id] * n_strides)

    mu_all = np.vstack(mu_list)         # (N, z_dim)
    kcf_all = np.concatenate(kcf_list)  # (N,)
    cov_all = np.vstack(cov_list)       # (N, 1)
    pid_all = np.array(pid_list)        # (N,)

    return mu_all, kcf_all, cov_all, pid_all


def loso_regression(mu, y, pids, covariates=None,
                    title="LOSO KCF prediction",
                    fig_name="loso_kcf_regression.png"):
    """
    LOSO regression using latent μ, optionally augmented with covariates.

    Parameters
    ----------
    mu : (N, z_dim)
        Latent features.
    y : (N,)
        Target values (KCF).
    pids : (N,)
        Patient IDs.
    covariates : (N, C) or None
        Additional stride-level covariates to concatenate to μ.
    """
    unique_pids = np.unique(pids)
    y_true, y_pred, pid_all = [], [], []

    for test_pid in unique_pids:
        train_mask = pids != test_pid
        test_mask  = pids == test_pid

        X_train_base = mu[train_mask]
        X_test_base  = mu[test_mask]

        if covariates is not None:
            cov_train = covariates[train_mask]
            cov_test  = covariates[test_mask]
            X_train = np.hstack([X_train_base, cov_train])
            X_test  = np.hstack([X_test_base,  cov_test])
        else:
            X_train = X_train_base
            X_test  = X_test_base

        y_train = y[train_mask]
        y_test  = y[test_mask]

        reg = LinearRegression()
        reg.fit(X_train, y_train)
        preds = reg.predict(X_test)

        y_true.extend(y_test)
        y_pred.extend(preds)
        pid_all.extend([test_pid] * len(preds))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    pid_all = np.array(pid_all)

    # --- Metrics ---
    r2 = r2_score(y_true, y_pred)
    r, p = pearsonr(y_true, y_pred)

    print(f"\n[{title}]")
    print("  R2:", r2)
    print("  Pearson r:", r)
    print("  p:", p)

    # --- Coloring by subject ---
    le = LabelEncoder()
    pid_encoded = le.fit_transform(pid_all)
    classes = le.classes_

    cmap = plt.get_cmap('tab10' if len(classes) <= 10 else 'tab20')

    plt.figure(figsize=(6, 5))

    # Regression line + CI
    sns.regplot(
        x=y_true,
        y=y_pred,
        scatter=False,
        ci=95,
        color="black",
        line_kws={"linewidth": 2},
    )

    # Subject-colored scatter
    sc = plt.scatter(
        y_true,
        y_pred,
        c=pid_encoded,
        cmap=cmap,
        alpha=0.6,
        s=20,
        edgecolor='none'
    )

    norm = sc.norm
    label_colors = [cmap(norm(i)) for i in range(len(classes))]

    handles = []
    for cls, col in zip(classes, label_colors):
        handles.append(
            Line2D(
                [0], [0],
                marker='o',
                linestyle='',
                markerfacecolor=col,
                markeredgecolor='none',
                label=str(cls),
                markersize=8,
            )
        )

    plt.legend(
        handles=handles,
        title="Subject ID",
        bbox_to_anchor=(1.05, 1),
        loc='upper left'
    )

    plt.xlabel("True KCF")
    plt.ylabel("Predicted KCF")
    plt.title(f"{title}\nR² = {r2:.3f}, r = {r:.3f}")

    plt.tight_layout()
    plt.savefig(fig_name, dpi=150)
    plt.close()

    return r2, r, p



def extract_kinematics_and_kcf(patient_data, target_col="peak_sound_knee_contact_force"):
    """
    Build stride-level feature matrix X (flattened kinematics), KCF targets y,
    and body weight covariate.

    Returns:
        X_all: (N_strides, T*F) numpy array of flattened kinematics
        y_all: (N_strides,) numpy array of KCF values
        pid_all: (N_strides,) numpy array of patient IDs
        weight_all: (N_strides,) numpy array of body weight (N)
    """
    X_list = []
    y_list = []
    pid_list = []
    w_list = []

    for patient_id, data in patient_data.items():
        feats = data["features"]  # (n_strides, T, F)
        meta = data["metadata"]

        n_strides, T, F = feats.shape
        X = feats.reshape(n_strides, -1)

        if target_col not in meta.columns:
            raise KeyError(f"Column '{target_col}' not found in metadata for patient {patient_id}")
        if "weight" not in meta.columns:
            raise KeyError(f"'weight' column not found in metadata for patient {patient_id}")

        y = meta[target_col].astype(float).values
        w = meta["weight"].astype(float).values

        if not (len(y) == len(w) == n_strides):
            raise ValueError(
                f"Metadata length mismatch for patient {patient_id}: "
                f"y={len(y)}, weight={len(w)}, n_strides={n_strides}"
            )

        X_list.append(X)
        y_list.append(y)
        w_list.append(w)
        pid_list.extend([patient_id] * n_strides)

    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    weight_all = np.concatenate(w_list)
    pid_all = np.array(pid_list)

    return X_all, y_all, pid_all, weight_all



def loso_regression_kinematics_baseline(
    X, y, pids,
    covariates=None,
    title="Baseline LOSO: kinematics → KCF",
    fig_name="loso_kcf_baseline.png",
    xlabel="True KCF",
    ylabel="Predicted KCF"
):
    """
    LOSO baseline regression from flattened kinematics (X) directly to KCF (y),
    optionally augmented with covariates (e.g., weight), with:
      • points colored by subject ID
      • alpha transparency
      • black regression line WITH gray CI band (via seaborn)
    """
    unique_pids = np.unique(pids)
    y_true, y_pred, pid_all = [], [], []

    for test_pid in unique_pids:
        train_mask = pids != test_pid
        test_mask  = pids == test_pid

        X_train_base = X[train_mask]
        X_test_base  = X[test_mask]

        if covariates is not None:
            cov_train = covariates[train_mask]
            cov_test  = covariates[test_mask]
            X_train = np.hstack([X_train_base, cov_train])
            X_test  = np.hstack([X_test_base,  cov_test])
        else:
            X_train = X_train_base
            X_test  = X_test_base

        y_train = y[train_mask]
        y_test  = y[test_mask]

        reg = LinearRegression()
        reg.fit(X_train, y_train)
        preds = reg.predict(X_test)

        y_true.extend(y_test)
        y_pred.extend(preds)
        pid_all.extend([test_pid] * len(preds))

    # Convert
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    pid_all = np.array(pid_all)

    # Metrics
    r2 = r2_score(y_true, y_pred)
    r, p = pearsonr(y_true, y_pred)

    print("\n[Baseline kinematics → KCF]")
    print("  R2:", r2)
    print("  Pearson r:", r)
    print("  p:", p)

    # ======== Color scheme setup (same as latent plot) ===========
    le = LabelEncoder()
    pid_encoded = le.fit_transform(pid_all)
    classes = le.classes_

    cmap = plt.get_cmap('tab10' if len(classes) <= 10 else 'tab20')

    plt.figure(figsize=(6, 5))

    # ======== Draw regression line + CI with seaborn ===========
    # We pass blank markers (transparent) so no seaborn dots appear.
    sns.regplot(
        x=y_true,
        y=y_pred,
        scatter=False,        # no points, only the line + CI
        ci=95,
        color="black",        # regression line color
        line_kws={"linewidth": 2},
    )

    # ======== Overlay our subject-colored scatter ===========
    sc = plt.scatter(
        y_true,
        y_pred,
        c=pid_encoded,
        cmap=cmap,
        alpha=0.6,
        s=20,
        edgecolor='none'
    )

    # ======== Build subject legend ===========
    norm = sc.norm
    label_colors = [cmap(norm(i)) for i in range(len(classes))]

    handles = [
        Line2D(
            [0], [0],
            marker='o',
            linestyle='',
            markerfacecolor=col,
            markeredgecolor='none',
            label=str(cls),
            markersize=8,
        )
        for cls, col in zip(classes, label_colors)
    ]

    plt.legend(
        handles=handles,
        title="Subject ID",
        bbox_to_anchor=(1.05, 1),
        loc='upper left'
    )

    # Labels & title
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"{title}\nR² = {r2:.3f}, r = {r:.3f}")

    plt.tight_layout()
    plt.savefig(fig_name, dpi=150)
    plt.close()

    return r2, r, p





# ============================================================================
# Main Function
# ============================================================================

def main(args):
    """
    Main function to run the fine-tuning example.
    """
    print("=" * 80)
    print("Fine-tuning gVAE Model - Example Script")
    print("=" * 80)

    # Define joint names (update this to match your data)
    joint_names = [
        'time',
        'pelvis_tilt', 'pelvis_list', 'pelvis_rotation',
        'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
        'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips',
        'knee_angle_ips', 'ankle_angle_ips', 'subtalar_angle_ips',
        'hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra',
        'knee_angle_contra', 'ankle_angle_contra', 'subtalar_angle_contra',
        'lumbar_extension', 'lumbar_bending', 'lumbar_rotation',
        'arm_add_ips', 'arm_flex_ips', 'arm_rot_ips', 'elbow_flex_ips', 'pro_sup_ips',
        'arm_add_contra', 'arm_flex_contra', 'arm_rot_contra', 'elbow_flex_contra', 'pro_sup_contra'
    ]

    # Model configuration
    input_dim = len(joint_names) * 24
    hidden_layers = [256, 128]
    z_dims = 16

    # Step 1: Load pre-trained model and normalization parameters
    print("\n[1/6] Loading pre-trained model...")
    model_path = os.path.join("Final_model_VAE", "vae_model_mu16.pth")
    mean_path = os.path.join("Final_model_VAE", "mean_v01.npy")
    std_path = os.path.join("Final_model_VAE", "std_v01.npy")

    model, mean, std = load_pretrained_model(
        model_path, mean_path, std_path, input_dim, hidden_layers, z_dims
    )
    pretrained_state = copy.deepcopy(model.state_dict())
    print(f"  Model loaded successfully from {model_path}")

    # Step 2: Load data from folder
    print(f"\n[2/6] Loading data from {args.data_folder}...")
    patient_data = load_dataset_from_folder(args.data_folder, joint_names)
    print(f"  Loaded {len(patient_data)} subjects")
    for pid, data in patient_data.items():
        print(f"    - {pid}: {data['features'].shape[0]} strides")

    # Combine all strides (for CV over hyperparameters AND final training)
    combined_features, combined_metadata, combined_masks = combine_patient_data(patient_data)
    print(f"\n  Total strides: {combined_features.shape[0]}")

    print("\n  Evaluating pre-trained model reconstruction error and UMAP diagnostics...")
    compute_reconstruction_mae(model, combined_features, joint_names)
    compute_umap_diagnostics(model, combined_features, combined_metadata, model_flag="pretrained")

    # Step 3: training or loading a fine-tuned model
    loaded_finetuned_from_disk = False
    if args.use_saved_finetuned:
        print(f"\n[3/6] Loading existing fine-tuned model from {args.save_path}...")
        try:
            state = torch.load(args.save_path, map_location=device, weights_only=True)
        except TypeError:
            state = torch.load(args.save_path, map_location=device)
        model.load_state_dict(state)
        loaded_finetuned_from_disk = True
        print("  Loaded fine-tuned weights. Skipping CV and fine-tuning.")

    # Step 3: Hyperparameter CV for VAE fine-tuning
    if not loaded_finetuned_from_disk:
        print("\n[3/6] Running 5-fold CV for VAE fine-tuning hyperparameters...")
        if args.skip_finetuning:
            print("  Skipping fine-tuning and CV (--skip_finetuning flag set)")
            # fallback defaults if skipping CV; mainly unused when skipping
            best_config = {
                "alpha": 8,
                "beta": 1,
                "gamma": 1,
                "lr": args.learning_rate,
            }
        else:
            best_config = cross_validate_vae_hyperparams(
                base_model=model,
                pretrained_state=pretrained_state,
                combined_features=combined_features,
                combined_metadata=combined_metadata,
                combined_masks=combined_masks,
                num_epochs=args.num_epochs,
                batch_size=64,
            )

        # Step 4: Fine-tune final model (only if not skipped)
        print("\n[4/6] Fine-tuning final model on ALL strides with best hyperparameters...")
        if args.skip_finetuning:
            print("  Skipping final fine-tuning (--skip_finetuning flag set)")
        else:
            # Build a dataset / dataloader over ALL strides
            all_features_list = [combined_features]
            all_metadata_df = combined_metadata
            all_masks_list = [combined_masks]

            full_dataset = CustomDataset(all_features_list, all_metadata_df, all_masks_list)

            # We use the same loader for train and val here; val is only used for
            # early stopping inside train_vae_save_best, not for downstream metrics.
            full_loader = DataLoader(
                full_dataset,
                batch_size=64,
                shuffle=True,
                collate_fn=custom_collate_fn,
                pin_memory=True,
            )

            # reset to pretrained before fine-tuning
            model.load_state_dict(pretrained_state)

            set_seed(42)
            model = finetune_model(
                model,
                train_loader=full_loader,
                val_loader=full_loader,  # same data; we're just selecting best epoch
                num_epochs=args.num_epochs,
                learning_rate=best_config["lr"],
                alpha=best_config["alpha"],
                beta=best_config["beta"],
                gamma=best_config["gamma"],
                save_path=args.save_path,
                plot_loss=True,
            )
    else:
        # when using a saved fine-tuned model we conceptually "skip" steps 3 & 4
        print("\n[4/6] Using loaded fine-tuned model; fine-tuning step skipped.")

    print("\n[5/6] Evaluating reconstruction error and UMAP diagnostics...")
    if (not args.skip_finetuning) or loaded_finetuned_from_disk:
        compute_reconstruction_mae(model, combined_features, joint_names)
        compute_umap_diagnostics(model, combined_features, combined_metadata, model_flag="finetuned")
    else:
        print("  No fine-tuned model in use (pretrained only); skipping 'finetuned' diagnostics.")

    if args.skip_loso:
        print("\n[6/6] Skipping LOSO regression (--skip_loso flag set). Exiting.")
        return

    # Step 5: LOSO regression for KCF prediction
    print("\n[6/6] Performing LOSO regression for KCF prediction from latent μ...")

    # μ + target + covariate (weight)
    mu_all, y_kcf_all, cov_all, pid_all = extract_mu_values(model, patient_data)

    ...

    # 1) μ-only model
    r2_latent, r_latent, p_latent = loso_regression(
        mu_all,
        y_kcf_all,
        pid_all,
        covariates=None,
        title="LOSO KCF prediction from latent μ",
        fig_name="loso_kcf_latent_only.png",
    )

    # 2) μ + covariate (weight)
    r2_latent_cov, r_latent_cov, p_latent_cov = loso_regression(
        mu_all,
        y_kcf_all,
        pid_all,
        covariates=cov_all,  # (N, 1) weight
        title="LOSO KCF prediction from latent μ + weight",
        fig_name="loso_kcf_latent_plus_weight.png",
    )

    # Baseline: raw kinematics (+ weight) → KCF
    X_kin, y_kcf_base, pid_kcf, w_all = extract_kinematics_and_kcf(
        patient_data,
        target_col="peak_sound_knee_contact_force"
    )
    r2_base, r_base, p_base = loso_regression_kinematics_baseline(
        X_kin,
        y_kcf_base,
        pid_kcf,
        covariates=None,
        title="Baseline LOSO: kinematics + weight → KCF",
        fig_name="loso_kcf_baseline_with_weight.png",
    )

    print("\n" + "=" * 80)
    print("Fine-tuning Complete!")
    print("=" * 80)
    print("Final Results (latent μ vs latent μ + weight vs baseline kinematics+weight):")
    print(f"  Latent μ             : R² = {r2_latent:.4f},      r = {r_latent:.4f},      p = {p_latent:.4g}")
    print(f"  Latent μ + weight    : R² = {r2_latent_cov:.4f},      r = {r_latent_cov:.4f},      p = {p_latent_cov:.4g}")
    print(f"  Kinematics           : R² = {r2_base:.4f},      r = {r_base:.4f},      p = {p_base:.4g}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune gVAE model and perform LOSO regression for KCF prediction"
    )
    parser.add_argument(
        "--data_folder",
        type=str,
        required=True,
        help="Path to folder containing subject data (with subfolders for each subject)"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=100,
        help="Number of epochs for fine-tuning / CV (default: 100)"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Base learning rate (only used if --skip_finetuning, otherwise overridden by CV)"
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="finetuned_model.pth",
        help="Path to save fine-tuned model (default: finetuned_model.pth)"
    )
    parser.add_argument(
        "--skip_finetuning",
        action="store_true",
        help="Skip fine-tuning and only perform LOSO regression with pre-trained model"
    )
    parser.add_argument(
        "--skip_loso",
        action="store_true",
        help="Skip LOSO regression and only run VAE fine-tuning + diagnostics"
    )
    parser.add_argument(
        "--use_saved_finetuned",
        action="store_true",
        help="Load an existing fine-tuned model from --save_path and skip CV/fine-tuning",
    )

    args = parser.parse_args()
    main(args)

