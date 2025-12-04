"""
example_finetune_loso_kcf.py

LOSO *model-level* fine-tuning of gVAE with a fixed set of hyperparameters.
For each left-out subject:
  1) Start from pretrained gVAE.
  2) Fine-tune on all other subjects with a regression head to KCF
     (peak_sound_knee_contact_force).
  3) Save the fold-specific model in a subfolder, with the subject ID in the name.
  4) Evaluate the left-out subject using the trained KCF regressor head.

Usage:
    python example_finetune_loso_kcf.py \
        --data_folder /path/to/data \
        --alpha 6 --beta 1 --gamma 0.1 --lr 5e-4 \
        --num_epochs 100 \
        --models_dir LOSO_KCF_models
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
from collections import defaultdict
from torch.utils.data import DataLoader, Dataset
import random
import copy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from matplotlib.lines import Line2D

# Import project utilities
import utilsModels as uModels
import utilsTraining as uTraining

# Constants
TIME_STEPS_PER_STRIDE = 24
VARIANCE_THRESHOLD = 1e-6

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ============================================================================
# Reproducibility
# ============================================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)


# ============================================================================
# Dataset + Loading
# ============================================================================

class CustomDataset(Dataset):
    """
    Custom Dataset to hold features, metadata and a per-stride mask.
    """
    def __init__(self, features, metadata, mask):
        # features: list of arrays with shape (n_strides_i, T, F)
        self.features = np.concatenate(features, axis=0)
        self.metadata = metadata.reset_index(drop=True)

        self.mask = []
        for i in range(len(mask)):
            num_strides = features[i].shape[0]
            # mask[i] is either 1D (F,) or 2D (something, F)
            if mask[i].ndim == 1:
                mask_row = mask[i]
            elif mask[i].ndim == 2:
                mask_row = mask[i][0, :]
            else:
                raise ValueError(f"Mask must be 1D or 2D, got shape {mask[i].shape}")

            expected_features = features[i].shape[2]
            if len(mask_row) != expected_features:
                raise ValueError(
                    f"Mask size {len(mask_row)} doesn't match feature size {expected_features}"
                )

            repeated_mask = np.repeat(mask_row[None, :], num_strides, axis=0)
            self.mask.append(repeated_mask)

        self.mask = np.concatenate(self.mask, axis=0)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return {
            "features": torch.tensor(self.features[idx], dtype=torch.float32),
            "metadata": self.metadata.iloc[idx].to_dict(),
            "mask": torch.tensor(self.mask[idx], dtype=torch.float32),
        }


def custom_collate_fn(batch):
    features = torch.stack([b["features"] for b in batch])
    metadata = [b["metadata"] for b in batch]
    mask = torch.stack([b["mask"] for b in batch])
    return {"features": features, "metadata": metadata, "mask": mask}


def load_subject_data(subject_folder):
    """
    Load DataFrame.csv and MetaData.csv for a single subject.
    """
    dataframe_file = next(Path(subject_folder).glob("*_DataFrame*.csv"), None)
    metadata_file = next(Path(subject_folder).glob("*_MetaData*.csv"), None)

    if dataframe_file is None or metadata_file is None:
        raise FileNotFoundError(
            f"DataFrame or MetaData file not found in {subject_folder}"
        )

    dataframe = pd.read_csv(dataframe_file)
    metadata = pd.read_csv(metadata_file)

    if len(dataframe) % TIME_STEPS_PER_STRIDE != 0:
        raise ValueError(
            f"Dataframe length is not a multiple of {TIME_STEPS_PER_STRIDE} in {subject_folder}"
        )
    if len(metadata) != len(dataframe) // TIME_STEPS_PER_STRIDE:
        raise ValueError(
            f"Segment count mismatch between metadata and dataframe in {subject_folder}"
        )

    return dataframe, metadata


def load_dataset_from_folder(dataset_path, joint_names):
    """
    Load all subject data from a folder.

    Returns:
        patient_data: dict keyed by patientId with:
          - "features": (n_strides, T, F)
          - "metadata": stride-level DataFrame
          - "mask":    (something, F) or (F,)
    """
    patient_data = defaultdict(lambda: {"features": [], "metadata": [], "masks": []})

    # Columns you might want to drop outright
    exclude_columns = {"knee_angle_r_beta", "knee_angle_l_beta"}

    for subject_folder in os.listdir(dataset_path):
        subject_path = os.path.join(dataset_path, subject_folder)
        if not os.path.isdir(subject_path):
            continue

        try:
            features_df, metadata = load_subject_data(subject_path)
            patient_id = metadata["patientId"].iloc[0]

            # Remove unwanted columns
            keep_columns = [c for c in features_df.columns if c not in exclude_columns]
            masked_features = features_df[keep_columns].copy()

            # Zero out any columns that are not in joint_names
            for col in keep_columns:
                if col not in joint_names:
                    masked_features[col] = 0.0

            n_strides = len(masked_features) // TIME_STEPS_PER_STRIDE
            reshaped_features = masked_features.values.reshape(
                n_strides, TIME_STEPS_PER_STRIDE, -1
            )

            # Compute mask based on zero variance across strides
            stride_variances = np.var(reshaped_features, axis=1)  # (n_strides, F)
            zero_var_anywhere = np.any(stride_variances < VARIANCE_THRESHOLD, axis=0)
            mask = (~zero_var_anywhere).astype(np.float32)

            patient_data[patient_id]["features"].append(reshaped_features)
            patient_data[patient_id]["metadata"].append(metadata)
            patient_data[patient_id]["masks"].append(mask)

        except Exception as e:
            print(f"Error loading data for {subject_folder}: {e}")

    # Combine per patient
    for pid, data in patient_data.items():
        data["features"] = np.vstack(data["features"])
        data["metadata"] = pd.concat(data["metadata"], ignore_index=True)
        data["mask"] = np.vstack(data["masks"])

    return patient_data


def combine_patient_data(patient_data):
    """
    Combine a dict of patient_data into single arrays:
      combined_features: (N_strides, T, F)
      combined_metadata: DataFrame with N_strides rows
      combined_masks:    (N_strides, F)
    """
    all_features = []
    all_metadata = []
    all_masks = []

    for _, data in patient_data.items():
        feats = data["features"]   # (n_strides, T, F)
        meta = data["metadata"]
        mask_arr = data["mask"]    # (something, F) or (F,)

        n_strides = feats.shape[0]

        if mask_arr.ndim == 1:
            mask_row = mask_arr
        elif mask_arr.ndim == 2:
            mask_row = mask_arr[0, :]
        else:
            raise ValueError(f"Unexpected mask shape {mask_arr.shape}")

        if mask_row.shape[0] != feats.shape[2]:
            raise ValueError(
                f"Mask length {mask_row.shape[0]} does not match "
                f"feature dim {feats.shape[2]}"
            )

        repeated_mask = np.repeat(mask_row[None, :], n_strides, axis=0)

        all_features.append(feats)
        all_metadata.append(meta)
        all_masks.append(repeated_mask)

    combined_features = np.vstack(all_features)
    combined_metadata = pd.concat(all_metadata, ignore_index=True)
    combined_masks = np.vstack(all_masks)

    assert (
        combined_features.shape[0]
        == combined_masks.shape[0]
        == len(combined_metadata)
    ), "Strides, masks, and metadata mismatch."

    return combined_features, combined_metadata, combined_masks


# ============================================================================
# Model Loading / Fine-tuning
# ============================================================================

def load_pretrained_model(
    model_path,
    mean_path,
    std_path,
    input_dim,
    hidden_layers,
    z_dims,
    dropout=0.1,
    use_gs_regressor=True,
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
        normalize=(mean, std),
    ).to(device)

    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)

    return model, mean, std


def set_finetune_params(model, lr_main=1e-4, lr_decoder=1e-5, use_reg_head=True):
    """
    Unfreeze:
      - last encoder block
      - μ/logvar heads
      - full decoder (smaller LR)
      - (optionally) regression head

    Freeze:
      - early encoder layers
    """
    for p in model.parameters():
        p.requires_grad = False

    # encoder.layers = [..., last 4 entries are final block]
    enc_last_block = model.encoder.layers[-4:]
    for layer in enc_last_block:
        for p in layer.parameters():
            p.requires_grad = True

    for p in model.encoder.fc_mu.parameters():
        p.requires_grad = True
    for p in model.encoder.fc_log_var.parameters():
        p.requires_grad = True

    # decoder
    decoder_params = []
    for p in model.decoder.parameters():
        p.requires_grad = True
        decoder_params.append(p)

    enc_head_params = list(model.encoder.fc_mu.parameters()) + \
                      list(model.encoder.fc_log_var.parameters()) + \
                      [p for layer in enc_last_block for p in layer.parameters()]

    param_groups = [
        {"params": enc_head_params, "lr": lr_main},
        {"params": decoder_params, "lr": lr_decoder},
    ]

    if use_reg_head and hasattr(model, "gait_speed_regressor"):
        for p in model.gait_speed_regressor.parameters():
            p.requires_grad = True
        param_groups.append({"params": model.gait_speed_regressor.parameters(),
                             "lr": lr_main})

    optimizer = torch.optim.Adam(param_groups, weight_decay=1e-6)
    return optimizer


def finetune_model_for_fold(
    base_model,
    pretrained_state,
    train_features,
    train_metadata,
    train_masks,
    num_epochs,
    lr,
    alpha,
    beta,
    gamma,
    label_key,
    save_path,
):
    """
    Fine-tune a NEW copy of the pretrained model on the given training data.
    Regression head is trained to the given label_key (KCF).
    """
    # Fresh copy of model with pretrained weights
    model = copy.deepcopy(base_model).to(device)
    model.load_state_dict(pretrained_state)

    train_dataset = CustomDataset(
        features=[train_features],
        metadata=train_metadata,
        mask=[train_masks],
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        collate_fn=custom_collate_fn,
        pin_memory=True,
    )

    # We'll just reuse the same data for "val" so early stopping is still based
    # on training-like distribution.
    val_loader = train_loader

    optimizer = set_finetune_params(
        model,
        lr_main=lr,
        lr_decoder=lr / 10.0,
        use_reg_head=True,
    )

    scale_cache = (alpha, beta, gamma, "MAE")

    print(
        f"    Fine-tuning for {num_epochs} epochs with "
        f"alpha={alpha}, beta={beta}, gamma={gamma}, lr={lr}"
    )

    train_losses, val_losses, _ = uTraining.train_vae_save_best(
        model,
        optimizer,
        train_loader,
        val_loader,
        device,
        model.encoder.fc_mu.in_features // TIME_STEPS_PER_STRIDE,
        TIME_STEPS_PER_STRIDE,
        num_epochs,
        scale_cache,
        save_path,
        label_key=label_key,
    )

    # Load best weights
    try:
        best_state = torch.load(save_path, map_location=device, weights_only=True)
    except TypeError:
        best_state = torch.load(save_path, map_location=device)
    model.load_state_dict(best_state)

    print(f"    Best val loss in this fold: {np.min(val_losses):.6f}")
    print(f"    Saved fold model to: {save_path}")
    return model


# ============================================================================
# Evaluation helpers
# ============================================================================

def predict_kcf_with_reg_head(model, features_array, batch_size=64):
    """
    Use the VAE's regression head (originally 'gait_speed_regressor')
    to predict KCF at stride level.
    """
    model.eval()
    feats = torch.tensor(features_array, dtype=torch.float32, device=device)
    n_strides = feats.shape[0]

    preds = []

    with torch.no_grad():
        for start in range(0, n_strides, batch_size):
            end = start + batch_size
            batch = feats[start:end].contiguous()
            # VAE forward: (x_recon, x_masked, mu, log_var, reg_output)
            _, _, _, _, reg_out = model(batch, use_reparam=False)
            preds.append(reg_out.squeeze(-1).cpu().numpy())

    return np.concatenate(preds)


def plot_loso_results(y_true, y_pred, pid_all, fig_name="loso_kcf_loso_model.png"):
    """
    Scatter of true vs predicted KCF, colored by subject ID with
    regression line + CI via seaborn.
    """
    r2 = r2_score(y_true, y_pred)
    r, p = pearsonr(y_true, y_pred)

    le = LabelEncoder()
    pid_encoded = le.fit_transform(pid_all)
    classes = le.classes_

    cmap = plt.get_cmap("tab10" if len(classes) <= 10 else "tab20")

    plt.figure(figsize=(6, 5))

    # regression line + CI (no points)
    sns.regplot(
        x=y_true,
        y=y_pred,
        scatter=False,
        ci=95,
        color="black",
        line_kws={"linewidth": 2},
    )

    # colored points
    sc = plt.scatter(
        y_true,
        y_pred,
        c=pid_encoded,
        cmap=cmap,
        alpha=0.6,
        s=20,
        edgecolor="none",
    )

    # Subject legend
    norm = sc.norm
    label_colors = [cmap(norm(i)) for i in range(len(classes))]
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=col,
            markeredgecolor="none",
            label=str(cls),
            markersize=8,
        )
        for cls, col in zip(classes, label_colors)
    ]

    plt.legend(
        handles=handles,
        title="Subject ID",
        bbox_to_anchor=(1.05, 1.0),
        loc="upper left",
    )

    plt.xlabel("True KCF")
    plt.ylabel("Predicted KCF")
    plt.title(f"LOSO model-level KCF prediction\nR² = {r2:.3f}, r = {r:.3f}")

    plt.tight_layout()
    plt.savefig(fig_name, dpi=150)
    plt.close()

    print(f"Saved LOSO scatter to {fig_name}")
    return r2, r, p


# ============================================================================
# Main
# ============================================================================

def main(args):
    print("=" * 80)
    print("LOSO Fine-tuning of gVAE to KCF (model-level)")
    print("=" * 80)

    # ---- Joint list must match your data / pretrained model ----
    joint_names = [
        "time",
        "pelvis_tilt", "pelvis_list", "pelvis_rotation",
        "pelvis_tx", "pelvis_ty", "pelvis_tz",
        "hip_flexion_ips", "hip_adduction_ips", "hip_rotation_ips",
        "knee_angle_ips", "ankle_angle_ips", "subtalar_angle_ips",
        "hip_flexion_contra", "hip_adduction_contra", "hip_rotation_contra",
        "knee_angle_contra", "ankle_angle_contra", "subtalar_angle_contra",
        "lumbar_extension", "lumbar_bending", "lumbar_rotation",
        "arm_add_ips", "arm_flex_ips", "arm_rot_ips", "elbow_flex_ips", "pro_sup_ips",
        "arm_add_contra", "arm_flex_contra", "arm_rot_contra", "elbow_flex_contra",
        "pro_sup_contra",
    ]

    input_dim = len(joint_names) * TIME_STEPS_PER_STRIDE
    hidden_layers = [256, 128]
    z_dims = 16

    # ---- Pretrained model + normalization ----
    print("\n[1/4] Loading pre-trained model...")
    model_path = os.path.join("Final_model_VAE", "vae_model_mu16.pth")
    mean_path = os.path.join("Final_model_VAE", "mean_v01.npy")
    std_path = os.path.join("Final_model_VAE", "std_v01.npy")

    base_model, mean, std = load_pretrained_model(
        model_path, mean_path, std_path,
        input_dim=input_dim,
        hidden_layers=hidden_layers,
        z_dims=z_dims,
    )
    pretrained_state = copy.deepcopy(base_model.state_dict())
    print(f"  Loaded pretrained model from {model_path}")

    # ---- Data ----
    print(f"\n[2/4] Loading data from {args.data_folder} ...")
    patient_data = load_dataset_from_folder(args.data_folder, joint_names)
    print(f"  Loaded {len(patient_data)} subjects:")
    for pid, data in patient_data.items():
        print(f"    - {pid}: {data['features'].shape[0]} strides")

    # Ensure KCF column exists
    target_col = args.kcf_label
    for pid, data in patient_data.items():
        if target_col not in data["metadata"].columns:
            raise KeyError(
                f"Column '{target_col}' not found in metadata for patient {pid}"
            )

    # ---- Prepare output dir ----
    models_dir = args.models_dir
    os.makedirs(models_dir, exist_ok=True)
    print(f"\n[3/4] Models for each LOSO fold will be saved in: {models_dir}")

    # ---- LOSO over subjects (model-level) ----
    all_true = []
    all_pred = []
    all_pid = []

    subject_ids = list(patient_data.keys())
    print("\n[4/4] Starting LOSO training where each fold trains a full model to KCF...")

    for test_pid in subject_ids:
        print("\n" + "-" * 72)
        print(f"LOSO fold: leaving out subject {test_pid}")
        print("-" * 72)

        # Build training dict
        train_patient_data = {
            pid: data for pid, data in patient_data.items() if pid != test_pid
        }
        if len(train_patient_data) == 0:
            print("  Skipping: no training subjects if we leave out this subject.")
            continue

        train_features, train_metadata, train_masks = combine_patient_data(
            train_patient_data
        )

        # Train model for this fold
        fold_model_path = os.path.join(models_dir, f"vae_loso_{test_pid}.pth")

        model_fold = finetune_model_for_fold(
            base_model=base_model,
            pretrained_state=pretrained_state,
            train_features=train_features,
            train_metadata=train_metadata,
            train_masks=train_masks,
            num_epochs=args.num_epochs,
            lr=args.lr,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            label_key=target_col,
            save_path=fold_model_path,
        )

        # Evaluate on left-out subject using the trained KCF regressor
        test_data = patient_data[test_pid]
        feats_test = test_data["features"]   # (n_strides, T, F)
        meta_test = test_data["metadata"]
        y_true = meta_test[target_col].astype(float).values

        y_pred = predict_kcf_with_reg_head(model_fold, feats_test)

        if len(y_pred) != len(y_true):
            raise ValueError(
                f"Prediction length ({len(y_pred)}) does not match "
                f"true length ({len(y_true)}) for subject {test_pid}"
            )

        all_true.append(y_true)
        all_pred.append(y_pred)
        all_pid.append(np.array([test_pid] * len(y_true)))

        fold_r2 = r2_score(y_true, y_pred)
        fold_r, fold_p = pearsonr(y_true, y_pred)
        print(
            f"  Fold metrics for subject {test_pid}: "
            f"R² = {fold_r2:.3f}, r = {fold_r:.3f}, p = {fold_p:.3g}"
        )

    # Aggregate LOSO results
    if len(all_true) == 0:
        print("\nNo folds were run (check data). Exiting.")
        return

    y_true_all = np.concatenate(all_true)
    y_pred_all = np.concatenate(all_pred)
    pid_all = np.concatenate(all_pid)

    r2_global, r_global, p_global = plot_loso_results(
        y_true_all,
        y_pred_all,
        pid_all,
        fig_name="loso_kcf_loso_model.png",
    )

    print("\n" + "=" * 80)
    print("LOSO model-level fine-tuning complete!")
    print("=" * 80)
    print("Aggregated LOSO metrics (using KCF regressor head):")
    print(f"  R² = {r2_global:.4f}")
    print(f"  r  = {r_global:.4f}")
    print(f"  p  = {p_global:.4g}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LOSO fine-tuning of gVAE with KCF regression head (model-level)"
    )
    parser.add_argument(
        "--data_folder",
        type=str,
        required=True,
        help="Path to folder containing subject data (subfolders per subject).",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=100,
        help="Number of epochs per LOSO fold (default: 100).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=6.0,
        help="Weight on reconstruction MAE term.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="Weight on KL divergence term.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.1,
        help="Weight on KCF regressor MAE term.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        help="Main learning rate for fine-tuning.",
    )
    parser.add_argument(
        "--kcf_label",
        type=str,
        default="peak_sound_knee_contact_force",
        help="Column name in metadata to use as KCF label.",
    )
    parser.add_argument(
        "--models_dir",
        type=str,
        default="LOSO_KCF_models",
        help="Directory in which to save fold-specific models.",
    )

    args = parser.parse_args()
    main(args)
