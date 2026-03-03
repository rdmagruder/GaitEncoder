# example_finetune_kcf.py
"""
Fine-tune gVAE model, evaluate reconstruction/UMAPs, and train/save LOSO KCF regressors.

Usage:
    python example_finetune_kcf.py \
        --data_folder /path/to/data \
        --num_epochs 100 \
        --save_path finetuned_model.pth \
        --kcf_reg_dir finetuning_KCF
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
import csv
from datetime import datetime

from sklearn.model_selection import KFold
import joblib

# Import utilities from the project
import utilsModels as uModels
import utilsTraining as uTraining

import umap.umap_ as umap
from sklearn.preprocessing import LabelEncoder
from matplotlib.lines import Line2D

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
TIME_STEPS_PER_STRIDE = 24
VARIANCE_THRESHOLD = 1e-6

# Joint names (module-level so other scripts can import)
JOINT_NAMES = [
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

# -----------------------------------------------------------------------------
# Reproducibility & device
# -----------------------------------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# -----------------------------------------------------------------------------
# Data Loading
# -----------------------------------------------------------------------------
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
            if mask[i].ndim == 1:
                mask_row = mask[i]
            elif mask[i].ndim == 2:
                mask_row = mask[i][0, :]
            else:
                raise ValueError(f"Expected mask to be 1D or 2D, got {mask[i].ndim}D")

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

    if len(dataframe) % TIME_STEPS_PER_STRIDE != 0:
        raise ValueError(f"Dataframe length is not a multiple of {TIME_STEPS_PER_STRIDE} in {subject_folder}")
    if len(metadata) != (len(dataframe) // TIME_STEPS_PER_STRIDE):
        raise ValueError(f"Segment count mismatch between metadata and dataframe in {subject_folder}")

    return dataframe, metadata


def make_feature_importances(joint_names):
    F = len(joint_names)
    w = np.ones(F, dtype=np.float32)

    # 0: time
    w[0] = 1.0

    # pelvis & lumbar – important for KCF
    pelvis_idx = [1, 2, 3, 4, 5, 6]
    lumbar_idx = [19, 20, 21]
    w[pelvis_idx] = 1.2
    w[lumbar_idx] = 1.0

    # legs (ips + contra) – most important for KCF
    leg_idx = [7, 8, 9, 10, 11, 12,
               13, 14, 15, 16, 17, 18]
    w[leg_idx] = 1.5

    # arms – down-weight
    arm_idx = [22, 23, 24, 25, 26,
               27, 28, 29, 30, 31]
    w[arm_idx] = 0.1

    return w


def load_dataset_from_folder(dataset_path, joint_names):
    """
    Load all subject data from a folder.

    Returns:
        patient_data: dict with patient IDs as keys.
    """
    patient_data = defaultdict(lambda: {"features": [], "metadata": [], "masks": []})
    exclude_columns = {"knee_angle_r_beta", "knee_angle_l_beta"}

    for subject_folder in os.listdir(dataset_path):
        subject_path = os.path.join(dataset_path, subject_folder)
        if os.path.isdir(subject_path):
            try:
                features, metadata = load_subject_data(subject_path)
                patient_id = metadata['patientId'].iloc[0]

                keep_columns = [col for col in features.columns if col not in exclude_columns]
                masked_features = features[keep_columns].copy()
                for col in keep_columns:
                    if col not in joint_names:
                        masked_features[col] = 0

                n_strides = len(masked_features) // TIME_STEPS_PER_STRIDE
                reshaped_features = masked_features.values.reshape(
                    n_strides, TIME_STEPS_PER_STRIDE, -1
                )

                # mask: zero-variance check
                stride_variances = np.var(reshaped_features, axis=1)
                zero_var_anywhere = np.any(stride_variances < VARIANCE_THRESHOLD, axis=0)
                valid_mask = (~zero_var_anywhere).astype(np.float32)

                feature_importances = make_feature_importances(joint_names)
                if feature_importances.shape[0] != valid_mask.shape[0]:
                    raise ValueError("feature_importances size does not match feature dimension")
                mask = valid_mask * feature_importances

                patient_data[patient_id]["features"].append(reshaped_features)
                patient_data[patient_id]["metadata"].append(metadata)
                patient_data[patient_id]["masks"].append(mask)

            except Exception as e:
                print(f"Error loading data for {subject_folder}: {e}")

    for patient_id, data in patient_data.items():
        data["features"] = np.vstack(data["features"])
        data["metadata"] = pd.concat(data["metadata"], ignore_index=True)
        data["mask"] = np.vstack(data["masks"])

    return patient_data


def combine_patient_data(patient_data):
    """
    Combine all patient data into single feature/metadata/mask arrays.
    """
    all_features = []
    all_metadata = []
    all_masks = []

    for _, data in patient_data.items():
        feats = data["features"]
        meta = data["metadata"]
        mask_arr = data["mask"]

        n_strides = feats.shape[0]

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

        repeated_mask = np.repeat(mask_row[None, :], n_strides, axis=0)

        all_features.append(feats)
        all_metadata.append(meta)
        all_masks.append(repeated_mask)

    combined_features = np.vstack(all_features)
    combined_metadata = pd.concat(all_metadata, ignore_index=True)
    combined_masks = np.vstack(all_masks)

    assert combined_features.shape[0] == combined_masks.shape[0] == len(combined_metadata)
    return combined_features, combined_metadata, combined_masks


# -----------------------------------------------------------------------------
# Model loading & fine-tuning
# -----------------------------------------------------------------------------
def load_pretrained_model(
        model_path, mean_path, std_path,
        input_dim, hidden_layers, z_dims,
        dropout=0.1, use_gs_regressor=True,
        random_init=False
):
    """
    Load pre-trained VAE model and normalization parameters.
    """
    mean = torch.tensor(np.load(mean_path), dtype=torch.float32).to(device)
    std = torch.tensor(np.load(std_path), dtype=torch.float32).to(device)
    std[std == 0] = 1e-6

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

    if not random_init:
        try:
            model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        except TypeError:
            model.load_state_dict(torch.load(model_path, map_location=device))
        print("Loaded pretrained weights.")
    else:
        print("Using RANDOMLY initialized weights (no pretrained loading).")

    return model, mean, std


def set_finetune_params(model, lr_main=1e-4, lr_decoder=1e-5, use_reg_head=True, random_init=False):
    """
    Unfreeze:
        - last encoder block
        - μ/logvar heads
        - entire decoder (lower LR)
    """
    if not random_init:
        for p in model.parameters():
            p.requires_grad = False

        enc_last_block = model.encoder.layers[-4:]
        for layer in enc_last_block:
            for p in layer.parameters():
                p.requires_grad = True

        for p in model.encoder.fc_mu.parameters():
            p.requires_grad = True
        for p in model.encoder.fc_log_var.parameters():
            p.requires_grad = True

        decoder_params = []
        for p in model.decoder.parameters():
            p.requires_grad = True
            decoder_params.append(p)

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
    else:
        for p in model.parameters():
            p.requires_grad = True
        param_groups = [{'params': model.parameters(), 'lr': lr_main}]

    optimizer = torch.optim.Adam(param_groups, weight_decay=1e-6)
    return optimizer


def finetune_model(
        model, train_loader, val_loader,
        num_epochs=100,
        learning_rate=1e-4,
        alpha=4, beta=1, gamma=1,
        save_path="finetuned_model.pth",
        plot_loss=False
):
    optimizer = set_finetune_params(model, lr_main=learning_rate, lr_decoder=learning_rate / 10, random_init=args.random_init)
    scale_cache = (alpha, beta, gamma, "MAE")

    print(f"\nFine-tuning model for {num_epochs} epochs...")
    train_losses, val_losses, loss_dict = uTraining.train_vae_save_best(
        model, optimizer, train_loader, val_loader, device,
        model.encoder.fc_mu.in_features // TIME_STEPS_PER_STRIDE,
        TIME_STEPS_PER_STRIDE, num_epochs, scale_cache, save_path,
        label_key='prepost'
    )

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
            plt.savefig("finetune_val_loss.svg", dpi=150, bbox_inches="tight")
            plt.close()
            print("Validation loss curve saved to finetune_val_loss.svg")
        except Exception as e:
            print(f"Warning: could not plot validation loss: {e}")

    try:
        model.load_state_dict(torch.load(save_path, weights_only=True))
    except TypeError:
        model.load_state_dict(torch.load(save_path))

    print(f"Fine-tuning complete. Model saved to {save_path}")
    return model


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
    5-fold CV to choose (alpha, beta, gamma, lr).
    Currently the grid is a single point but kept generic.
    """
    print("\n[CV] Starting 5-fold cross-validation over VAE hyperparameters...")

    alpha_list = [2, 4, 6, 8]
    beta_list = [1]
    gamma_list = [0.1, 1]
    lr_list = [1e-4, 5e-4, 1e-3]

    n_strides = combined_features.shape[0]
    indices = np.arange(n_strides)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    best_config = None
    best_cv_mae = float("inf")

    for alpha in alpha_list:
        for beta in beta_list:
            for gamma in gamma_list:
                for lr in lr_list:
                    combo_name = f"alpha={alpha}, beta={beta}, gamma={gamma}, lr={lr}"
                    print(f"\n[CV] Evaluating hyperparameters: {combo_name}")
                    fold_maes = []

                    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(indices)):
                        print(f"  Fold {fold_idx + 1}/5")

                        set_seed(42)
                        model_copy = copy.deepcopy(base_model).to(device)
                        model_copy.load_state_dict(pretrained_state)

                        optimizer = set_finetune_params(
                            model_copy, lr_main=lr, lr_decoder=lr / 10
                        )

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
                        tmp_path = f"soidontfuckitup/tmp_cv_vae{fold_idx}.pth"

                        _, val_losses, _ = uTraining.train_vae_save_best(
                            model_copy, optimizer, train_loader, val_loader, device,
                            model_copy.encoder.fc_mu.in_features // TIME_STEPS_PER_STRIDE,
                            TIME_STEPS_PER_STRIDE, num_epochs, scale_cache, tmp_path,
                            label_key='prepost'
                        )
                        try:
                            best_state = torch.load(tmp_path, map_location=device, weights_only=True)
                        except TypeError:
                            best_state = torch.load(tmp_path, map_location=device)
                        model_copy.load_state_dict(best_state)

                        mae_list = compute_reconstruction_mae(model_copy, val_features[0], JOINT_NAMES)
                        fold_mae = float(mae_list.mean())
                        fold_maes.append(fold_mae)

                        print(f"    Fold {fold_idx + 1} → best val MAE (angles) = {fold_mae:.6f} degrees")

                    mean_cv_mae = float(np.mean(fold_maes))
                    print(f"[CV] Hyperparameters {combo_name} → mean fold recon MAE = {mean_cv_mae:.6f}")

                    if mean_cv_mae < best_cv_mae:
                        best_cv_mae = mean_cv_mae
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
    print(f"  mean best val loss = {best_cv_mae:.6f}")

    return best_config


# -----------------------------------------------------------------------------
# Reconstruction & UMAP diagnostics
# -----------------------------------------------------------------------------
def compute_reconstruction_mae(model, combined_features, joint_names, batch_size=64):
    """
    Compute reconstruction MAE (in degrees) across all strides, using only angle DOFs.
    """
    model.eval()
    features = torch.tensor(combined_features, dtype=torch.float32, device=device)
    n_strides, T, F = features.shape

    exclude_names = {'time', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz'}
    angle_indices = [i for i, name in enumerate(joint_names) if name not in exclude_names]

    if len(angle_indices) == 0:
        print("Warning: no angle indices found for MAE computation.")
        return None

    mae_list = []

    with torch.no_grad():
        for start in range(0, n_strides, batch_size):
            end = start + batch_size
            batch = features[start:end].contiguous()
            x_recon, _, _, _, _ = model(batch, use_reparam=False)

            batch_orig = batch[..., angle_indices]
            batch_recon = x_recon[..., angle_indices]

            diff = torch.abs(batch_recon - batch_orig)
            mae_stride = diff.view(diff.shape[0], -1).mean(dim=1)
            mae_list.append(mae_stride.cpu().numpy())

    mae_per_stride = np.concatenate(mae_list)
    mean_mae = float(mae_per_stride.mean())
    std_mae = float(mae_per_stride.std())

    print(f"\nReconstruction MAE (angles only): {mean_mae:.3f} ± {std_mae:.3f} degrees")
    return mae_per_stride


def plot_umap(mu, labels, title, legend, filename, n_neighbors=15, min_dist=0.1):
    le = LabelEncoder()
    y = le.fit_transform(labels)
    classes = le.classes_

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=42,
    )
    embedding = reducer.fit_transform(mu)

    plt.figure(figsize=(8, 5), constrained_layout=True)
    cmap = plt.get_cmap('tab10' if len(classes) <= 10 else 'tab20')

    sc = plt.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=y,
        cmap=cmap,
        alpha=0.6,
        s=10,
    )

    label_colors = [sc.cmap(sc.norm(i)) for i in range(len(classes))]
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
    Extract μ and generate UMAPs colored by subject ID, dampening, and speed.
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

    mu_all = np.vstack(mu_list)

    if 'patientId' in combined_metadata.columns:
        subj_labels = combined_metadata['patientId'].values
        plot_umap(
            mu_all, subj_labels,
            title=f"UMAP of μ colored by Subject ID: {model_flag}",
            legend="Subject ID",
            filename=f"umap_subject_{model_flag}.svg"
        )

    if 'prepost' in combined_metadata.columns:
        damp_labels = combined_metadata['prepost'].values
        plot_umap(
            mu_all, damp_labels,
            title=f"UMAP of μ colored by Dampening: {model_flag}",
            legend="Dampening",
            filename=f"umap_dampening_{model_flag}.svg"
        )

    if 'gait_speed' in combined_metadata.columns:
        speed_labels = combined_metadata['gait_speed'].values
        plot_umap(
            mu_all, speed_labels,
            title=f"UMAP of μ colored by Speed: {model_flag}",
            legend="Speed",
            filename=f"umap_speed_{model_flag}.svg"
        )


# -----------------------------------------------------------------------------
# LOSO KCF Regression
# -----------------------------------------------------------------------------
def extract_mu_values(model, patient_data):
    """
    Extract stride-level μ and targets/covariates for LOSO KCF regression.

    Returns
    -------
    mu_all : (N, z_dim)
    kcf_all : (N,)
    cov_all : (N, 1)  # weight
    pid_all : (N,)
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

        kcf_vals = meta["peak_sound_knee_contact_force"].astype(float).values
        weight_vals = meta["weight"].astype(float).values

        n_strides = features.shape[0]
        if not (len(kcf_vals) == len(weight_vals) == n_strides):
            raise ValueError(
                f"Metadata length mismatch for patient {patient_id}: "
                f"kcf={len(kcf_vals)}, weight={len(weight_vals)}, n_strides={n_strides}"
            )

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
        cov_list.append(weight_vals[:, None])
        pid_list.extend([patient_id] * n_strides)

    mu_all = np.vstack(mu_list)
    kcf_all = np.concatenate(kcf_list)
    cov_all = np.vstack(cov_list)
    pid_all = np.array(pid_list)

    return mu_all, kcf_all, cov_all, pid_all


def loso_regression(
        mu, y, pids,
        covariates=None,
        title="LOSO KCF prediction",
        fig_name="loso_kcf_regression.svg",
        save_dir=None,
        model_tag="mu"
):
    """
    LOSO regression using μ (+ optional covariates).

    - Saves each subject's regressor if save_dir is provided.
    - Prints R², r, p, and MAE ± SD.
    """
    unique_pids = np.unique(pids)
    y_true, y_pred, pid_all = [], [], []
    abs_errors = []

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    for test_pid in unique_pids:
        train_mask = pids != test_pid
        test_mask = pids == test_pid

        X_train_base = mu[train_mask]
        X_test_base = mu[test_mask]

        if covariates is not None:
            cov_train = covariates[train_mask]
            cov_test = covariates[test_mask]
            X_train = np.hstack([X_train_base, cov_train])
            X_test = np.hstack([X_test_base, cov_test])
        else:
            X_train = X_train_base
            X_test = X_test_base

        y_train = y[train_mask]
        y_test = y[test_mask]

        reg = LinearRegression()
        reg.fit(X_train, y_train)
        preds = reg.predict(X_test)

        # Save subject-specific regressor if requested
        if save_dir is not None:
            fname = f"kcf_reg_{model_tag}_{test_pid}.pkl"
            fpath = os.path.join(save_dir, fname)
            joblib.dump(reg, fpath)

        y_true.extend(y_test)
        y_pred.extend(preds)
        pid_all.extend([test_pid] * len(preds))
        abs_errors.extend(np.abs(preds - y_test))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    pid_all = np.array(pid_all)
    abs_errors = np.array(abs_errors)

    r2 = r2_score(y_true, y_pred)
    r, p = pearsonr(y_true, y_pred)
    mae = float(abs_errors.mean())
    mae_std = float(abs_errors.std())

    print(f"\n[{title}]")
    print(f"  R2    : {r2:.4f}")
    print(f"  r, p  : {r:.4f}, {p:.4g}")
    print(f"  MAE   : {mae:.4f} ± {mae_std:.4f}")

    # --- Plot with subjects colored ---
    le = LabelEncoder()
    pid_encoded = le.fit_transform(pid_all)
    classes = le.classes_
    cmap = plt.get_cmap('tab10' if len(classes) <= 10 else 'tab20')

    plt.figure(figsize=(6, 5))
    sns.regplot(
        x=y_true,
        y=y_pred,
        scatter=False,
        ci=95,
        color="black",
        line_kws={"linewidth": 2},
    )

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

    plt.xlabel("True KCF")
    plt.ylabel("Predicted KCF")
    plt.title(f"{title}\nR² = {r2:.3f}, r = {r:.3f}")
    plt.tight_layout()
    plt.savefig(fig_name, dpi=150)
    plt.close()

    pid_colors = make_pid_color_map(pid_all)

    plot_loso_per_patient_subplots(
        y_true=y_true,
        y_pred=y_pred,
        pid_all=pid_all,
        pid_colors=pid_colors,
        fig_name=fig_name.replace(".png", "_per_patient.png"),
        title_prefix=title
    )
    plot_loso_overlay_regressions(
        y_true=y_true,
        y_pred=y_pred,
        pid_all=pid_all,
        pid_colors=pid_colors,
        fig_name=fig_name.replace(".png", "_overlay.png"),
        title=title
    )


    return r2, r, p, mae, mae_std

def make_pid_color_map(pid_all):
    unique_pids = np.unique(pid_all)
    cmap = plt.get_cmap('tab10' if len(unique_pids) <= 10 else 'tab20')
    return {pid: cmap(i) for i, pid in enumerate(unique_pids)}


def extract_kinematics_and_kcf(patient_data, target_col="peak_sound_knee_contact_force"):
    """
    Build flattened kinematics (X) and KCF target (y) and pids & weight.
    """
    X_list = []
    y_list = []
    pid_list = []
    w_list = []

    for patient_id, data in patient_data.items():
        feats = data["features"]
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
        fig_name="loso_kcf_baseline.svg",
        xlabel="True KCF",
        ylabel="Predicted KCF"
):
    """
    LOSO baseline regression from raw kinematics (+ optional covariates) to KCF.
    """
    unique_pids = np.unique(pids)
    y_true, y_pred, pid_all = [], [], []

    for test_pid in unique_pids:
        train_mask = pids != test_pid
        test_mask = pids == test_pid

        X_train_base = X[train_mask]
        X_test_base = X[test_mask]

        if covariates is not None:
            cov_train = covariates[train_mask]
            cov_test = covariates[test_mask]
            X_train = np.hstack([X_train_base, cov_train])
            X_test = np.hstack([X_test_base, cov_test])
        else:
            X_train = X_train_base
            X_test = X_test_base

        y_train = y[train_mask]
        y_test = y[test_mask]

        reg = LinearRegression()
        reg.fit(X_train, y_train)
        preds = reg.predict(X_test)

        y_true.extend(y_test)
        y_pred.extend(preds)
        pid_all.extend([test_pid] * len(preds))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    pid_all = np.array(pid_all)

    r2 = r2_score(y_true, y_pred)
    r, p = pearsonr(y_true, y_pred)

    print("\n[Baseline kinematics → KCF]")
    print("  R2:", r2)
    print("  Pearson r:", r)
    print("  p:", p)

    le = LabelEncoder()
    pid_encoded = le.fit_transform(pid_all)
    classes = le.classes_

    cmap = plt.get_cmap('tab10' if len(classes) <= 10 else 'tab20')

    plt.figure(figsize=(6, 5))
    sns.regplot(
        x=y_true,
        y=y_pred,
        scatter=False,
        ci=95,
        color="black",
        line_kws={"linewidth": 2},
    )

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

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(f"{title}\nR² = {r2:.3f}, r = {r:.3f}")
    plt.tight_layout()
    plt.savefig(fig_name, dpi=150)
    plt.close()

    return r2, r, p

def plot_loso_per_patient_subplots(
        y_true, y_pred, pid_all,
        pid_colors,
        fig_name="loso_kcf_per_patient.svg",
        title_prefix="LOSO KCF"
):
    """
    Plot per-patient predicted vs true KCF in a 2x4 grid.
    """

    unique_pids = np.unique(pid_all)
    n_patients = len(unique_pids)

    assert n_patients == 8, f"Expected 8 patients, got {n_patients}"

    # Global axis limits
    all_vals = np.concatenate([y_true, y_pred])
    pad = 0.05 * (all_vals.max() - all_vals.min())
    axis_min = all_vals.min() - pad
    axis_max = all_vals.max() + pad

    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, pid in zip(axes, unique_pids):
        mask = pid_all == pid
        yt = y_true[mask]
        yp = y_pred[mask]

        # Scatter
        color = pid_colors[pid]

        ax.scatter(yt, yp, color=color, alpha=0.7, s=25)

        # Linear regression for this patient
        m, b = np.polyfit(yt, yp, 1)
        x_line = np.linspace(axis_min, axis_max, 100)
        y_line = m * x_line + b
        ax.plot(
            x_line, y_line,
            color=color,
            linewidth=2
        )

        # Identity line
        ax.plot(
            [axis_min, axis_max],
            [axis_min, axis_max],
            linestyle="--",
            alpha=0.5,
            linewidth=1
        )

        # Stats
        r, _ = pearsonr(yt, yp)
        r2 = r ** 2

        ax.set_title(f"{pid}\n$r$={r:.2f}, $R^2$={r2:.2f}")
        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)
        ax.set_aspect("equal", adjustable="box")

    fig.supxlabel("True KCF")
    fig.supylabel("Predicted KCF")
    fig.suptitle(title_prefix, fontsize=14)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(fig_name, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved per-patient LOSO plot to {fig_name}")

def plot_loso_overlay_regressions(
        y_true, y_pred, pid_all,
        pid_colors,
        fig_name="loso_kcf_overlay.svg",
        title="LOSO KCF prediction (overlay)"
):
    """
    Overlay per-subject scatter + regression lines, with a global regression in black.
    """

    unique_pids = np.unique(pid_all)

    # Global axis limits
    all_vals = np.concatenate([y_true, y_pred])
    pad = 0.05 * (all_vals.max() - all_vals.min())
    axis_min = all_vals.min() - pad
    axis_max = all_vals.max() + pad

    plt.figure(figsize=(6.5, 6))

    # --- Per-subject scatter + regression ---
    for pid in unique_pids:
        mask = pid_all == pid
        yt = y_true[mask]
        yp = y_pred[mask]
        color = pid_colors[pid]

        plt.scatter(
            yt, yp,
            color=color,
            alpha=0.08,
            s=20,
            edgecolor='none'
        )

        if len(yt) > 1:
            m, b = np.polyfit(yt, yp, 1)
            x_line = np.linspace(axis_min, axis_max, 100)
            plt.plot(
                x_line, m * x_line + b,
                color=color,
                linewidth=2,
                alpha=0.8
            )

    # --- Global regression ---
    m_all, b_all = np.polyfit(y_true, y_pred, 1)
    x_line = np.linspace(axis_min, axis_max, 200)
    plt.plot(
        x_line, m_all * x_line + b_all,
        color="black",
        linewidth=3,
        label="Global LOSO fit"
    )

    # Identity line
    plt.plot(
        [axis_min, axis_max],
        [axis_min, axis_max],
        linestyle="--",
        color="black",
        alpha=0.4,
        linewidth=1
    )

    plt.xlim(axis_min, axis_max)
    plt.ylim(axis_min, axis_max)
    plt.gca().set_aspect("equal", adjustable="box")

    plt.xlabel("True KCF")
    plt.ylabel("Predicted KCF")
    plt.title(title)

    # Legend (lines only)
    legend_handles = [
        Line2D([0], [0], color=pid_colors[pid], lw=2, label=str(pid))
        for pid in unique_pids
    ]
    legend_handles.append(
        Line2D([0], [0], color="black", lw=3, label="Global fit")
    )

    plt.legend(
        handles=legend_handles,
        title="Subject ID",
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
        frameon=False
    )

    plt.tight_layout()
    plt.savefig(fig_name, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved LOSO overlay regression plot to {fig_name}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main(args):
    print("=" * 80)
    print("Fine-tuning gVAE Model - KCF LOSO Script")
    print("=" * 80)

    joint_names = JOINT_NAMES

    input_dim = len(joint_names) * TIME_STEPS_PER_STRIDE
    hidden_layers = [256, 128]
    z_dims = 16

    # 1) Load pretrained model
    print("\n[1/6] Loading pre-trained model...")
    model_path = os.path.join("Final_model_VAE", "vae_model_mu16.pth")
    mean_path = os.path.join("Final_model_VAE", "mean_v01.npy")
    std_path = os.path.join("Final_model_VAE", "std_v01.npy")

    model, mean, std = load_pretrained_model(
        model_path, mean_path, std_path, input_dim, hidden_layers, z_dims,
        random_init=args.random_init
    )
    pretrained_state = copy.deepcopy(model.state_dict())
    print(f"  Model loaded successfully from {model_path}")

    # 2) Load data
    print(f"\n[2/6] Loading data from {args.data_folder}...")
    patient_data = load_dataset_from_folder(args.data_folder, joint_names)
    print(f"  Loaded {len(patient_data)} subjects")
    for pid, data in patient_data.items():
        print(f"    - {pid}: {data['features'].shape[0]} strides")

    combined_features, combined_metadata, combined_masks = combine_patient_data(patient_data)
    print(f"\n  Total strides: {combined_features.shape[0]}")

    print("\n  Evaluating pre-trained model reconstruction error and UMAP diagnostics...")
    compute_reconstruction_mae(model, combined_features, joint_names)
    compute_umap_diagnostics(model, combined_features, combined_metadata, model_flag="pretrained")

    # 3) Either load saved finetuned model or run CV + finetuning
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

    if not loaded_finetuned_from_disk:
        print("\n[3/6] Running 5-fold CV for VAE fine-tuning hyperparameters...")
        if args.skip_crossval:
            print("  Skipping fine-tuning and CV (--skip_finetuning flag set)")
            best_config = {
                "alpha": 6,
                "beta": 1,
                "gamma": 0.0,
                "lr": 5e-4,
            }
            print("  Using default hyperparameters:", best_config)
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

        print("\n[4/6] Fine-tuning final model on ALL strides with best hyperparameters...")
        if args.skip_finetuning:
            print("  Skipping final fine-tuning (--skip_finetuning flag set)")
        else:
            all_features_list = [combined_features]
            all_metadata_df = combined_metadata
            all_masks_list = [combined_masks]

            full_dataset = CustomDataset(all_features_list, all_metadata_df, all_masks_list)
            full_loader = DataLoader(
                full_dataset,
                batch_size=64,
                shuffle=True,
                collate_fn=custom_collate_fn,
                pin_memory=True,
            )

            model.load_state_dict(pretrained_state)
            set_seed(42)
            model = finetune_model(
                model,
                train_loader=full_loader,
                val_loader=full_loader,
                num_epochs=args.num_epochs,
                learning_rate=best_config["lr"],
                alpha=best_config["alpha"],
                beta=best_config["beta"],
                gamma=best_config["gamma"],
                save_path=args.save_path,
                plot_loss=True,
            )
    else:
        print("\n[4/6] Using loaded fine-tuned model; fine-tuning step skipped.")

    # 5) Evaluate finetuned model diagnostics
    print("\n[5/6] Evaluating reconstruction error and UMAP diagnostics (finetuned model)...")
    if (not args.skip_finetuning) or loaded_finetuned_from_disk:
        compute_reconstruction_mae(model, combined_features, joint_names)
        compute_umap_diagnostics(model, combined_features, combined_metadata, model_flag="finetuned")
    else:
        print("  No fine-tuned model available; skipping 'finetuned' diagnostics.")

    if args.skip_loso:
        print("\n[6/6] Skipping LOSO regression (--skip_loso flag set). Exiting.")
        return

    # 6) LOSO KCF regressions + saving regressors
    print("\n[6/6] Performing LOSO regression for KCF prediction from latent μ...")
    os.makedirs(args.kcf_reg_dir, exist_ok=True)

    mu_all, y_kcf_all, cov_all, pid_all = extract_mu_values(model, patient_data)

    # μ only
    r2_latent, r_latent, p_latent, mae_latent, mae_latent_std = loso_regression(
        mu_all,
        y_kcf_all,
        pid_all,
        covariates=None,
        title="LOSO KCF prediction from latent μ",
        fig_name="loso_kcf_latent_only.svg",
        save_dir=args.kcf_reg_dir,
        model_tag="mu_only"
    )

    # μ + weight
    r2_latent_cov, r_latent_cov, p_latent_cov, mae_latent_cov, mae_latent_cov_std = loso_regression(
        mu_all,
        y_kcf_all,
        pid_all,
        covariates=cov_all,
        title="LOSO KCF prediction from latent μ + weight",
        fig_name="loso_kcf_latent_plus_weight.svg",
        save_dir=args.kcf_reg_dir,
        model_tag="mu_plus_weight"
    )

    # Baseline: kinematics → KCF (no weight here, but you can add if you want)
    X_kin, y_kcf_base, pid_kcf, w_all = extract_kinematics_and_kcf(
        patient_data,
        target_col="peak_sound_knee_contact_force"
    )
    r2_base, r_base, p_base = loso_regression_kinematics_baseline(
        X_kin,
        y_kcf_base,
        pid_kcf,
        covariates=None,
        title="Baseline LOSO: kinematics → KCF",
        fig_name="loso_kcf_baseline.svg",
    )


    print("\n" + "=" * 80)
    print("Fine-tuning & LOSO KCF Regression Complete!")
    print("=" * 80)
    print("Final Results (latent μ vs latent μ + weight vs baseline kinematics):")
    print(f"  Latent μ             : R² = {r2_latent:.4f}, r = {r_latent:.4f}, MAE = {mae_latent:.4f} ± {mae_latent_std:.4f}")
    print(f"  Latent μ + weight    : R² = {r2_latent_cov:.4f}, r = {r_latent_cov:.4f}, MAE = {mae_latent_cov:.4f} ± {mae_latent_cov_std:.4f}")
    print(f"  Kinematics (baseline): R² = {r2_base:.4f}, r = {r_base:.4f}")
    print(f"KCF regressors saved in: {args.kcf_reg_dir}")
    print("=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune gVAE model and perform LOSO regression for KCF prediction"
    )
    parser.add_argument(
        "--data_folder",
        type=str,
        required=True,
        help="Path to folder containing subject data (subfolders per subject)"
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
        help="Base learning rate if skipping finetuning (default: 1e-5)"
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="finetuned_model.pth",
        help="Path to save fine-tuned model"
    )
    parser.add_argument(
        "--skip_finetuning",
        action="store_true",
        help="Skip fine-tuning and only perform LOSO regression with pre-trained model"
    )
    parser.add_argument(
        "--skip_crossval",
        action="store_true",
        help="Skip hyperparameter cross-validation and use default/fixed hyperparameters for fine-tuning"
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
    parser.add_argument(
        "--kcf_reg_dir",
        type=str,
        default="finetuning_KCF",
        help="Directory to save LOSO KCF regressors (default: finetuning_KCF)"
    )
    parser.add_argument(
        "--random_init",
        action="store_true",
        help="If set, do NOT load pretrained weights (random initialization)."
    )

    args = parser.parse_args()
    main(args)
