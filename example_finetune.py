"""
Example script for fine-tuning the gVAE model with your own data.

This script demonstrates:
1. Loading a pre-trained VAE model and normalization parameters
2. Loading data from a folder
3. Creating 80-20 train/validation split by strides (not by participant)
4. Fine-tuning the model on all participant data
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
from torch.utils.data import DataLoader, Dataset, Subset
import random
import copy
import matplotlib.pyplot as plt
import seaborn as sns

# Import utilities from the project
import utilsModels as uModels
import utilsTraining as uTraining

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
                mask_row = mask[i][0,:]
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
    dataframe_file = next(Path(subject_folder).glob("*_DataFrame.csv"), None)
    metadata_file = next(Path(subject_folder).glob("*_MetaData.csv"), None)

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
                stride_variances = np.var(reshaped_features, axis=1)
                zero_var_anywhere = np.any(stride_variances < VARIANCE_THRESHOLD, axis=0)
                mask = (~zero_var_anywhere).astype(np.float32)
                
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
    all_features = []
    all_metadata = []
    all_masks = []
    
    # Combine all patient data
    for patient_id, data in patient_data.items():
        all_features.append(data["features"])
        all_metadata.append(data["metadata"])
        all_masks.append(data["mask"])
    
    # Concatenate all features and metadata
    combined_features = np.vstack(all_features)
    combined_metadata = pd.concat(all_metadata, ignore_index=True)
    combined_masks = np.vstack(all_masks)
    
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
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, 
                              collate_fn=custom_collate_fn, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, 
                            collate_fn=custom_collate_fn, pin_memory=True)
    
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


def finetune_model(model, train_loader, val_loader, num_epochs=100, learning_rate=1e-4, 
                   alpha=4, beta=1, gamma=1, save_path="finetuned_model.pth"):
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
        
    Returns:
        Fine-tuned model
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-6)
    scale_cache = (alpha, beta, gamma, "MAE")
    
    print(f"\nFine-tuning model for {num_epochs} epochs...")
    train_losses, val_losses, loss_dict = uTraining.train_vae_save_best(
        model, optimizer, train_loader, val_loader, device, 
        model.encoder.fc_mu.in_features // TIME_STEPS_PER_STRIDE, TIME_STEPS_PER_STRIDE, num_epochs, scale_cache, save_path
    )
    
    # Load best model with backward compatibility
    try:
        model.load_state_dict(torch.load(save_path, weights_only=True))
    except TypeError:
        # Fallback for older PyTorch versions that don't support weights_only
        model.load_state_dict(torch.load(save_path))
    print(f"Fine-tuning complete. Model saved to {save_path}")
    
    return model


# ============================================================================
# LOSO Regression Functions
# ============================================================================

def extract_mu_values(model, patient_data):
    """
    Extract latent space (mu) values for each patient.
    
    Args:
        model: Trained VAE model
        patient_data: Dictionary of patient data
        
    Returns:
        Dictionary mapping patient_id to (mu_values, kcf_values)
    """
    model.eval()
    mu_dict = {}
    
    for patient_id, data in patient_data.items():
        features = torch.tensor(data["features"], dtype=torch.float32).to(device)
        metadata = data["metadata"]
        
        # Check if 'KCF' column exists
        if 'KCF' not in metadata.columns:
            print(f"Warning: 'KCF' column not found in metadata for patient {patient_id}")
            continue
        
        with torch.no_grad():
            # Process in batches to avoid memory issues
            batch_size = 64
            mu_list = []
            for i in range(0, len(features), batch_size):
                batch = features[i:i+batch_size]
                _, _, mu, _, _ = model(batch, use_reparam=False)
                mu_list.append(mu.cpu().numpy())
            
            all_mu = np.vstack(mu_list)
            kcf_values = metadata['KCF'].values
            
            # Average mu and KCF per patient
            avg_mu = np.mean(all_mu, axis=0)
            avg_kcf = np.mean(kcf_values)
            
            mu_dict[patient_id] = (avg_mu, avg_kcf)
    
    return mu_dict


def loso_regression(mu_dict, title="LOSO: Regression μ → KCF"):
    """
    Perform Leave-One-Subject-Out (LOSO) cross-validation for KCF regression.
    
    Args:
        mu_dict: Dictionary mapping patient_id to (mu, kcf)
        title: Title for the plot
        
    Returns:
        r2_score, pearson_r, pearson_p
    """
    set_seed(42)
    
    # Extract data
    patient_ids = list(mu_dict.keys())
    mu_values = np.array([mu_dict[pid][0] for pid in patient_ids])
    kcf_values = np.array([mu_dict[pid][1] for pid in patient_ids])
    
    y_true_all = []
    y_pred_all = []
    
    print(f"\nPerforming LOSO regression with {len(patient_ids)} subjects...")
    
    # Leave-one-subject-out
    for i, test_id in enumerate(patient_ids):
        # Create train/test split
        train_mask = np.ones(len(patient_ids), dtype=bool)
        train_mask[i] = False
        
        X_train = mu_values[train_mask]
        y_train = kcf_values[train_mask]
        X_test = mu_values[~train_mask]
        y_test = kcf_values[~train_mask]
        
        # Train linear regressor
        regressor = LinearRegression()
        regressor.fit(X_train, y_train)
        
        # Predict
        y_pred = regressor.predict(X_test)
        
        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)
        
        print(f"  Subject {i+1}/{len(patient_ids)} ({test_id}): True KCF = {y_test[0]:.3f}, Pred KCF = {y_pred[0]:.3f}")
    
    # Calculate metrics
    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)
    
    r2 = r2_score(y_true_all, y_pred_all)
    r, p = pearsonr(y_true_all, y_pred_all)
    
    print(f"\n{title}")
    print(f"  R² Score: {r2:.4f}")
    print(f"  Pearson r: {r:.4f}, p-value: {p:.4f}")
    
    # Plot results
    plt.figure(figsize=(8, 6))
    sns.regplot(x=y_true_all, y=y_pred_all, scatter_kws={"s": 50}, 
                line_kws={"color": "green"})
    plt.xlabel("True KCF")
    plt.ylabel("Predicted KCF")
    plt.title(f"{title}\nR² = {r2:.4f}, r = {r:.4f}, p = {p:.4f}")
    plt.tight_layout()
    plt.savefig("loso_kcf_regression.png", dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to loso_kcf_regression.png")
    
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
    print("\n[1/5] Loading pre-trained model...")
    model_path = os.path.join("Final_model_VAE", "vae_model_mu16.pth")
    mean_path = os.path.join("Final_model_VAE", "mean_v01.npy")
    std_path = os.path.join("Final_model_VAE", "std_v01.npy")
    
    model, mean, std = load_pretrained_model(
        model_path, mean_path, std_path, input_dim, hidden_layers, z_dims
    )
    print(f"  Model loaded successfully from {model_path}")
    
    # Step 2: Load data from folder
    print(f"\n[2/5] Loading data from {args.data_folder}...")
    patient_data = load_dataset_from_folder(args.data_folder, joint_names)
    print(f"  Loaded {len(patient_data)} subjects")
    for pid, data in patient_data.items():
        print(f"    - {pid}: {data['features'].shape[0]} strides")
    
    # Step 3: Split data 80-20 by strides
    print("\n[3/5] Creating 80-20 train/validation split by strides...")
    train_loader, val_loader = split_by_strides(patient_data, train_ratio=0.80)
    print(f"  Training strides: {len(train_loader.dataset)}")
    print(f"  Validation strides: {len(val_loader.dataset)}")
    
    # Step 4: Fine-tune model
    print("\n[4/5] Fine-tuning model...")
    if args.skip_finetuning:
        print("  Skipping fine-tuning (--skip_finetuning flag set)")
    else:
        model = finetune_model(
            model, train_loader, val_loader, 
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            save_path=args.save_path
        )
    
    # Step 5: LOSO regression for KCF prediction
    print("\n[5/5] Performing LOSO regression for KCF prediction...")
    mu_dict = extract_mu_values(model, patient_data)
    
    if len(mu_dict) < 2:
        print("  ERROR: Need at least 2 subjects with KCF labels for LOSO regression")
        return
    
    r2, r, p = loso_regression(mu_dict, title="LOSO: Regression μ → KCF")
    
    print("\n" + "=" * 80)
    print("Fine-tuning Complete!")
    print("=" * 80)
    print(f"Final Results:")
    print(f"  R² Score: {r2:.4f}")
    print(f"  Pearson r: {r:.4f}, p-value: {p:.4f}")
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
        help="Number of epochs for fine-tuning (default: 100)"
    )
    parser.add_argument(
        "--learning_rate", 
        type=float, 
        default=1e-4,
        help="Learning rate for fine-tuning (default: 1e-4)"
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
    
    args = parser.parse_args()
    main(args)
