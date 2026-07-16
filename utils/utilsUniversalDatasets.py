import os
import numpy as np
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from collections import defaultdict
from scipy.stats import zscore
import matplotlib.pyplot as plt
import torch
from typing import List

class CustomDataset(Dataset):
    """
    Custom Dataset to hold features, labels, and metadata for post-analysis.
    """
    def __init__(self, features, metadata, mask):
        self.features = np.concatenate(features, axis=0)
        self.metadata = metadata.reset_index(drop=True)
        self.mask = []
        stride_start = 0
        for i in range(len(mask)):
            num_strides = features[i].shape[0]
            mask[i] = mask[i][0,:]
            repeated_mask = np.repeat(mask[i][None, :], num_strides, axis=0)
            self.mask.append(repeated_mask)
            stride_start += num_strides
        self.mask = np.concatenate(self.mask, axis=0)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return {
            'features': torch.tensor(self.features[idx], dtype=torch.float32),
            'metadata': self.metadata.iloc[idx].to_dict(),
            'mask': torch.tensor(self.mask[idx], dtype=torch.float32)
        }


def load_subject_data(subject_folder):
    """
    Load metadata.csv and dataframe.csv for a single subject.
    """
    dataframe_file = next(Path(subject_folder).glob("*DataFrame*.csv"), None)
    metadata_file = next(Path(subject_folder).glob("*MetaData*.csv"), None)

    # Ensure both files exist
    if dataframe_file and metadata_file:
        dataframe = pd.read_csv(dataframe_file)
        metadata = pd.read_csv(metadata_file)
    else:
        raise FileNotFoundError(f"DataFrame or MetaData file not found in {subject_folder}")

    # Ensure metadata rows match dataframe rows (dataframe rows should be divisible by 24)
    if len(dataframe) % 24 != 0:
        raise ValueError(f"Dataframe length is not a multiple of 24 in {subject_folder}")
    if len(metadata) != (len(dataframe) / 24):
        raise ValueError(f"Segment count mismatch between metadata and dataframe in {subject_folder}")

    return dataframe, metadata


def load_dataset(dataset_path, joint_names, split_on_off_states=False):
    # Initialize a defaultdict to group data by patientId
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

                if split_on_off_states:
                    prepost = metadata['prepost'].iloc[0]
                    patient_id = f"{patient_id}_{prepost}"

                # Remove unwanted columns from features
                keep_columns = [col for col in features.columns if col not in exclude_columns]
                masked_features = features[keep_columns].copy()
                for col in keep_columns:
                    if col not in joint_names:
                        masked_features[col] = 0

                n_strides = len(masked_features) // 24
                reshaped_features = masked_features.values.reshape(n_strides, 24, -1)

                # Compute mask once
                # variance_per_joint = np.var(reshaped_features, axis=(0, 1))
                # mask = (variance_per_joint >= 1e-6).astype(np.float32)  # Convert to float tensor

                # instead of computing variance per joint, compute variance per stride
                stride_variances = np.var(reshaped_features, axis=1)  # shape: (n_strides, n_joints)
                zero_var_anywhere = np.any(stride_variances < 1e-6, axis=0)  # shape: (n_joints,)
                mask = (~zero_var_anywhere).astype(np.float32)  # 1 = trustworthy joint, 0 = masked

                patient_data[patient_id]["features"].append(reshaped_features)
                patient_data[patient_id]["metadata"].append(metadata)
                patient_data[patient_id]["masks"].append(mask)

            except Exception as e:
                print(f"Error loading data for {subject_folder}: {e}")

    # Combine features, labels, and metadata for each patient
    for patient_id, data in patient_data.items():
        # Concatenate all features and metadata for the patient
        data["features"] = np.vstack(data["features"])
        data["metadata"] = pd.concat(data["metadata"], ignore_index=True)
        data["mask"] = np.vstack(data["masks"])

    return patient_data


def split_dataset(patient_data, split_ratio=0.70):
    if not (0 < split_ratio <= 0.70):
        raise ValueError(f"Split ratio must be in the range (0, 0.70]. Received {split_ratio}")

    patient_ids = list(patient_data.keys())

    if len(patient_ids) == 2:
        train_ids, val_ids = train_test_split(patient_ids, test_size=0.5, random_state=42)
    else:
        val_size = 0.30
        train_size = split_ratio
        temp_train_ids, val_ids = train_test_split(patient_ids, test_size=val_size, random_state=42)

        # Adjust train size if split_ratio is less than the default (0.70)
        selected_train_size = int(len(patient_ids) * train_size)
        train_ids = temp_train_ids[:selected_train_size]

    def collect_data(ids):
        features, metadata, masks = [], [], []
        for pid in ids:
            data = patient_data[pid]
            features.append(data["features"])
            metadata.append(data["metadata"])
            masks.append(data["mask"])
        return features, pd.concat(metadata, ignore_index=True), masks

    train_data = collect_data(train_ids)
    val_data = collect_data(val_ids)

    return train_data, val_data

def custom_collate_fn(batch):
    features = torch.stack([b['features'] for b in batch])
    metadata = [b['metadata'] for b in batch]
    mask = torch.stack([b['mask'] for b in batch])
    return {'features': features, 'metadata': metadata, 'mask': mask}

def create_dataloaders_noWeighting(train_data, val_data, batch_size=64):
    """
    Create DataLoaders for train, validation, and test splits.
    """
    train_loader = DataLoader(CustomDataset(*train_data), batch_size=batch_size, shuffle=True, collate_fn=custom_collate_fn, pin_memory=True)
    val_loader = DataLoader(CustomDataset(*val_data), batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn, pin_memory=True)

    return train_loader, val_loader

def create_dataloaders(train_data, val_data, batch_size=64):
    # Create datasets
    train_dataset = CustomDataset(*train_data)
    val_dataset = CustomDataset(*val_data)

    # Step 1: Get patientId list for each stride in training set
    train_patient_ids = train_dataset.metadata['patientId'].values
    unique_ids, counts = np.unique(train_patient_ids, return_counts=True)

    # Step 2: Inverse frequency per patient
    weights_by_patient = {pid: 1.0 / count for pid, count in zip(unique_ids, counts)}
    sample_weights = [weights_by_patient[pid] for pid in train_patient_ids]

    # Step 3: Create WeightedRandomSampler
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    # Step 4: Dataloaders
    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              sampler=sampler,  # replaces shuffle
                              collate_fn=custom_collate_fn,
                              pin_memory=True)

    val_loader = DataLoader(val_dataset,
                            batch_size=batch_size,
                            shuffle=False,
                            collate_fn=custom_collate_fn,
                            pin_memory=True)

    return train_loader, val_loader



def plot_all_joint_angles_with_outliers(data, joint_names, participant_id, pca_outliers, patient_outliers, title='Joint Angle Comparison', verbose=True):
    timesteps = np.linspace(0, 100, data.shape[1])
    features = data.shape[2]

    ncols = int(np.ceil(np.sqrt(features)))
    nrows = int(np.ceil(features / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = axes.flatten()

    for j in range(data.shape[0]):
        for i in range(features):
            ax1 = axes[i]
            color = 'black'
            alpha = 0.2

            # Set color based on outliers
            if j in pca_outliers:
                color = 'blue'
                alpha = 0.8
            elif j in patient_outliers:
                color = 'red'
                alpha = 0.8

            ax1.plot(timesteps, data[j, :, i], color=color, alpha=alpha)

            ax1.set_title(f'Joint: {joint_names[i]}')
            ax1.set_xlabel('Time Steps')

            if joint_names[i] in ['pelvis_tx', 'pelvis_ty', 'pelvis_tz']:
                ax1.set_ylabel('Translation (m)')
            else:
                ax1.set_ylabel('Range of Motion (Degrees)')

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(f'{title} - Participant: {participant_id}')
    plt.tight_layout()
    if verbose:
        plt.show()

    return fig

def makeDataset(dataset_paths, joint_names, batch_size=64, split_ratio=.70, multiple_split_ratios=None):
    all_train_features = []
    all_train_metadata = []
    all_train_masks = []

    all_val_features = []
    all_val_metadata = []
    all_val_masks = []

    if multiple_split_ratios is not None:
        assert len(multiple_split_ratios) == len(dataset_paths), "Length of split ratios must match the number of datasets."

    for i, dataset_path in enumerate(dataset_paths):
        # Load the dataset
        print(f"Loading dataset from {dataset_path}...")
        patient_data = load_dataset(dataset_path, joint_names)

        current_split_ratio = multiple_split_ratios[i] if multiple_split_ratios is not None else split_ratio

        # Split the dataset into train, validation, and test sets
        print("Splitting dataset into train, validation, and test sets...")
        train_data, val_data = split_dataset(patient_data, current_split_ratio)

        # Separate features and metadata
        train_features, train_metadata, train_masks = train_data
        val_features, val_metadata, val_masks = val_data

        all_train_features.extend(train_features)
        all_train_metadata.append(train_metadata)  # Keep DataFrame intact
        all_train_masks.extend(train_masks)

        all_val_features.extend(val_features)
        all_val_metadata.append(val_metadata)
        all_val_masks.extend(val_masks)

    # Concatenate metadata at the end
    final_train_metadata = pd.concat(all_train_metadata, ignore_index=True)
    final_val_metadata = pd.concat(all_val_metadata, ignore_index=True)

    # Combine features and metadata for loaders
    final_train_data = (all_train_features, final_train_metadata, all_train_masks)
    final_val_data = (all_val_features, final_val_metadata, all_val_masks)

    # Create dataloaders
    print("Creating DataLoaders...")
    train_loader, val_loader = create_dataloaders(final_train_data, final_val_data, batch_size)

    print("Data loading complete!")

    # Number of samples in each split
    print()
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Total samples: {len(train_loader.dataset) + len(val_loader.dataset)}")
    print()

    # Number of unique patients in each split
    unique_patients_train = len(train_loader.dataset.metadata['patientId'].unique())
    unique_patients_val = len(val_loader.dataset.metadata['patientId'].unique())

    print(f"Unique patients in train set: {unique_patients_train}")
    print(f"Unique patients in validation set: {unique_patients_val}")
    print(f"Total unique patients: {unique_patients_train + unique_patients_val}")
    return train_loader, val_loader


def makeDataset_noWeighting(dataset_paths, joint_names, batch_size=64, split_ratio=.70, multiple_split_ratios=None):
    all_train_features = []
    all_train_metadata = []
    all_train_masks = []

    all_val_features = []
    all_val_metadata = []
    all_val_masks = []

    if multiple_split_ratios is not None:
        assert len(multiple_split_ratios) == len(dataset_paths), "Length of split ratios must match the number of datasets."

    for i, dataset_path in enumerate(dataset_paths):
        # Load the dataset
        print(f"Loading dataset from {dataset_path}...")
        patient_data = load_dataset(dataset_path, joint_names)

        current_split_ratio = multiple_split_ratios[i] if multiple_split_ratios is not None else split_ratio

        # Split the dataset into train, validation, and test sets
        print("Splitting dataset into train, validation, and test sets...")
        train_data, val_data = split_dataset(patient_data, current_split_ratio)

        # Separate features and metadata
        train_features, train_metadata, train_masks = train_data
        val_features, val_metadata, val_masks = val_data

        all_train_features.extend(train_features)
        all_train_metadata.append(train_metadata)  # Keep DataFrame intact
        all_train_masks.extend(train_masks)

        all_val_features.extend(val_features)
        all_val_metadata.append(val_metadata)
        all_val_masks.extend(val_masks)

    # Concatenate metadata at the end
    final_train_metadata = pd.concat(all_train_metadata, ignore_index=True)
    final_val_metadata = pd.concat(all_val_metadata, ignore_index=True)

    # Combine features and metadata for loaders
    final_train_data = (all_train_features, final_train_metadata, all_train_masks)
    final_val_data = (all_val_features, final_val_metadata, all_val_masks)

    # Create dataloaders
    print("Creating DataLoaders...")
    train_loader, val_loader = create_dataloaders_noWeighting(final_train_data, final_val_data, batch_size)

    print("Data loading complete!")

    # Number of samples in each split
    print()
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Total samples: {len(train_loader.dataset) + len(val_loader.dataset)}")
    print()

    # Number of unique patients in each split
    unique_patients_train = len(train_loader.dataset.metadata['patientId'].unique())
    unique_patients_val = len(val_loader.dataset.metadata['patientId'].unique())

    print(f"Unique patients in train set: {unique_patients_train}")
    print(f"Unique patients in validation set: {unique_patients_val}")
    print(f"Total unique patients: {unique_patients_train + unique_patients_val}")
    return train_loader, val_loader



def makeDataset_no_split(dataset_path, joint_names, batch_size=64):
    """
    Load a specific dataset without splitting into train/val/test for post-analysis.
    Returns a DataLoader with all subjects included.
    """
    print(f"Loading dataset from {dataset_path}...")

    # Load all patient data
    patient_data = load_dataset(dataset_path, joint_names)

    # Collect all features, metadata, and masks
    all_features, all_metadata, all_masks = [], [], []
    for patient_id, data in patient_data.items():
        all_features.append(data["features"])  # Keep as list for `CustomDataset`
        all_metadata.append(data["metadata"])  # Metadata remains a DataFrame
        all_masks.append(data["mask"])  # Keep as list for `CustomDataset`

    # Concatenate metadata properly
    full_metadata = pd.concat(all_metadata, ignore_index=True)

    # Create a DataLoader
    full_dataset = CustomDataset(all_features, full_metadata, all_masks)
    full_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn)

    # Print summary
    num_samples = len(full_dataset)
    num_subjects = len(full_metadata['patientId'].unique())
    print(f"Post-analysis dataset loaded with {num_samples} samples from {num_subjects} subjects.")

    return full_loader

def compute_normalization_from_dataloader_OLD(dataloader): # this does not take into account the locked features
    all_data = []
    for batch in dataloader:
        all_data.append(batch['features'])
    all_data = torch.cat(all_data, dim=0)

    mean = all_data.mean(dim=0)
    std = all_data.std(dim=0)

    return mean, std

def compute_normalization_with_subtalar_override(main_loader, subtalar_loader, all_angles):

    # Step 1: Compute mean/std from main loader
    main_data = []
    for batch in main_loader:
        main_data.append(batch['features'])
    main_data = torch.cat(main_data, dim=0)  # (N, T, F)

    main_mean = main_data.mean(dim=0)
    main_std = main_data.std(dim=0)

    # Step 2: Compute subtalar joint mean/std from subtalar loader
    subtalar_data = []
    for batch in subtalar_loader:
        subtalar_data.append(batch['features'])
    subtalar_data = torch.cat(subtalar_data, dim=0)

    subtalar_mean = subtalar_data.mean(dim=0)
    subtalar_std = subtalar_data.std(dim=0)

    # Step 3: Replace only the subtalar joints in main stats
    subtalar_ips_idx = all_angles.index('subtalar_angle_ips')
    subtalar_contra_idx = all_angles.index('subtalar_angle_contra')

    main_mean[:, subtalar_ips_idx] = subtalar_mean[:, subtalar_ips_idx]
    main_std[:, subtalar_ips_idx] = subtalar_std[:, subtalar_ips_idx]
    main_mean[:, subtalar_contra_idx] = subtalar_mean[:, subtalar_contra_idx]
    main_std[:, subtalar_contra_idx] = subtalar_std[:, subtalar_contra_idx]

    return main_mean, main_std


def unnormalize_data(data, mean, std):
    return data * std + mean

def normalize_data(data, mean, std):
    data = data - mean
    data = data / std
    return data

def save_normalization_params(mean, std, filepath):
    torch.save({
        'mean': mean,
        'std': std
    }, filepath)

def load_normalization_params(filepath):
    params = torch.load(filepath)
    return params['mean'], params['std']

def makeSubsetLoaders(dataset_paths, joint_names, train_ids, val_ids, batch_size=64,
                      seed=42, num_workers=0):
    """
    Returns:
        train_loader   : uses WeightedRandomSampler (for training)
        val_loader     : sequential, no shuffle (for validation during training)
        train_eval_loader: sequential, no sampler (for deterministic μ extraction on training set)
        val_eval_loader  : sequential, no sampler (for deterministic μ extraction on val set)
    """
    def collect_subset(ids):
        features, metadata, masks = [], [], []
        for dataset_path in dataset_paths:
            patient_data = load_dataset(dataset_path, joint_names)
            for pid in ids:
                if pid in patient_data:
                    data = patient_data[pid]
                    features.append(data["features"])
                    metadata.append(data["metadata"])
                    masks.append(data["mask"])
        if not metadata:
            raise ValueError("No matching patient data found.")
        full_metadata = pd.concat(metadata, ignore_index=True)
        return CustomDataset(features, full_metadata, masks)

    # Build datasets
    train_dataset = collect_subset(train_ids)
    val_dataset   = collect_subset(val_ids)

    # ---- Reproducible worker seeding + generators ----
    def _seed_worker(worker_id):
        wseed = (seed + worker_id) % (2**32)
        np.random.seed(wseed)
        random.seed(wseed)

    g_sampler = torch.Generator()
    g_sampler.manual_seed(seed)   # controls WeightedRandomSampler draws

    g_loader = torch.Generator()
    g_loader.manual_seed(seed)    # controls DataLoader shuffles (if any)

    # ---- Training sampler (weighted) ----
    train_patient_ids = train_dataset.metadata['patientId'].values
    unique_ids, counts = np.unique(train_patient_ids, return_counts=True)
    weights_by_patient = {pid: 1.0 / count for pid, count in zip(unique_ids, counts)}
    sample_weights = [weights_by_patient[pid] for pid in train_patient_ids]

    train_sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
        generator=g_sampler,      # <-- critical for reproducibility
    )

    # ---- Loaders ----
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        collate_fn=custom_collate_fn,
        pin_memory=True,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        generator=g_loader,
        persistent_workers=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,                     # eval during training
        collate_fn=custom_collate_fn,
        pin_memory=True,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        generator=g_loader,
        persistent_workers=False,
    )

    # ---- Deterministic loaders for μ extraction (NO sampler, NO shuffle) ----
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=custom_collate_fn,
        pin_memory=True,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        generator=g_loader,
        persistent_workers=False,
    )

    val_eval_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=custom_collate_fn,
        pin_memory=True,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        generator=g_loader,
        persistent_workers=False,
    )

    return train_loader, val_loader, train_eval_loader, val_eval_loader


def makeLOSO_Loaders(dataset_paths, joint_names, LOSO_id, batch_size=64):
    """
    Create train and validation DataLoaders using patient ID subsets.

    Args:
        dataset_paths (list of str): Paths to patient folders.
        joint_names (list of str): Joint names to include.
        train_ids (list of str): Patient IDs for training set.
        val_ids (list of str): Patient IDs for validation set.
        batch_size (int): Batch size for DataLoaders.

    Returns:
        train_loader, val_loader
    """

    # collect all but LOSO_id for training
    train_ids = []
    val_ids = []
    for dataset_path in dataset_paths:
        patient_data = load_dataset(dataset_path, joint_names, split_on_off_states=True)

        for pid in patient_data.keys():
            if pid != LOSO_id:
                train_ids.append(pid)
            else:
                val_ids.append(pid)

    def collect_subset(ids):
        features, metadata, masks = [], [], []
        for dataset_path in dataset_paths:
            patient_data = load_dataset(dataset_path, joint_names, split_on_off_states=True)
            for pid in ids:
                if pid in patient_data:
                    data = patient_data[pid]
                    features.append(data["features"])
                    metadata.append(data["metadata"])
                    masks.append(data["mask"])
        # check if there is single unique patient in ids
        if len(features) == 0 or len(metadata) == 0 or len(masks) == 0:
            raise ValueError(f"No data found for patients: {ids}")
        if len(set(ids)) > 1:
            full_metadata = pd.concat(metadata, ignore_index=True)
        else:
            full_metadata = metadata[0].reset_index(drop=True)
        return CustomDataset(features, full_metadata, masks)

    # Build train and val datasets
    train_dataset = collect_subset(train_ids)
    val_dataset = collect_subset(val_ids)

    # Build samplers (weighted by patient stride counts)
    train_patient_ids = train_dataset.metadata['patientId'].values
    unique_ids, counts = np.unique(train_patient_ids, return_counts=True)
    weights_by_patient = {pid: 1.0 / count for pid, count in zip(unique_ids, counts)}
    sample_weights = [weights_by_patient[pid] for pid in train_patient_ids]

    train_sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    # Dataloaders
    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              sampler=train_sampler,
                              collate_fn=custom_collate_fn,
                              pin_memory=True)

    val_loader = DataLoader(val_dataset,
                            batch_size=batch_size,
                            shuffle=False,
                            collate_fn=custom_collate_fn,
                            pin_memory=True)

    return train_loader, val_loader

def makeDataset_no_split_multiple(dataset_paths, joint_names, batch_size=64):
    """
    Load multiple datasets without splitting into train/val/test for post-analysis.
    Returns a single DataLoader with all subjects included.
    """
    all_features = []
    all_metadata = []
    all_masks = []

    for dataset_path in dataset_paths:
        print(f"Loading dataset from {dataset_path}...")

        patient_data = load_dataset(dataset_path, joint_names)

        for patient_id, data in patient_data.items():
            all_features.append(data["features"])
            all_metadata.append(data["metadata"])
            all_masks.append(data["mask"])

    # Concatenate metadata
    full_metadata = pd.concat(all_metadata, ignore_index=True)

    # Create dataset and DataLoader
    full_dataset = CustomDataset(all_features, full_metadata, all_masks)
    full_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn)

    # Print summary
    num_samples = len(full_dataset)
    num_subjects = len(full_metadata['patientId'].unique())
    print(f"Combined dataset loaded with {num_samples} samples from {num_subjects} unique subjects.")

    return full_loader


def filter_baselineOG_trials_no_json(patient_data, trc_folder):
    """
    Filters each patient's data to keep only trials whose original .trc name contained 'baseline_OG'.
    This assumes trials were assigned in alphabetical order as in MATLAB's `dir()`.

    Args:
        patient_data (dict): patient data from load_dataset
        dataset_path (str): base path containing subject folders

    Returns:
        dict: filtered patient_data
    """
    filtered_data = {}

    for pid, data in patient_data.items():
        if pid.startswith('GaitRetraining_'):
            original_pid = pid.replace('GaitRetraining_', '', 1)
        else:
            original_pid = pid  # fallback if already correct
        subject_folder = Path(trc_folder) / original_pid

        # Get all rotated .trc files sorted alphabetically (mimics MATLAB's dir behavior)
        all_trc_files = sorted(subject_folder.glob('rotated*.trc'))

        # Identify indices where the original filename contained 'baseline_OG'
        keep_trial_indices = [
            i for i, path in enumerate(all_trc_files)
            if 'baseline_OG' in path.name
        ]

        if not keep_trial_indices:
            continue  # No baseline_OG trials found for this subject

        # Determine how many strides came from each trial based on the metadata
        trial_stride_counts = data["metadata"]['trial'].value_counts().to_dict()

        # Build a map from trial index to stride indices in the flattened arrays
        trial_to_indices = {}
        stride_counter = 0

        for trial_idx in range(len(all_trc_files)):
            trial_name = f"trial{trial_idx + 1}_segment_0_ik"
            n_strides = trial_stride_counts.get(trial_name, 0)
            trial_to_indices[trial_name] = (stride_counter, stride_counter + n_strides)
            stride_counter += n_strides

        # Collect all row indices corresponding to 'baseline_OG' trials
        selected_rows = []
        for trial_idx in keep_trial_indices:
            trial_name = f"trial{trial_idx + 1}_segment_0_ik"
            if trial_name in trial_to_indices:
                start, end = trial_to_indices[trial_name]
                selected_rows.extend(range(start, end))

        if not selected_rows:
            continue  # No matching strides for the patient

        # Apply filtering
        filtered_patient = {
            "features": data["features"][selected_rows],
            "metadata": data["metadata"].iloc[selected_rows].reset_index(drop=True),
            "mask": data["mask"]
        }

        filtered_data[pid] = filtered_patient

    return filtered_data


def makeDataset_filtered_KOA(dataset_paths, joint_names, trc_path, batch_size=64, split_ratio=.70, multiple_split_ratios=None):
    all_train_features = []
    all_train_metadata = []
    all_train_masks = []

    all_val_features = []
    all_val_metadata = []
    all_val_masks = []

    if multiple_split_ratios is not None:
        assert len(multiple_split_ratios) == len(dataset_paths), "Length of split ratios must match the number of datasets."

    for i, dataset_path in enumerate(dataset_paths):
        # Load the dataset
        print(f"Loading dataset from {dataset_path}...")
        patient_data = load_dataset(dataset_path, joint_names)
        patient_data = filter_baselineOG_trials_no_json(patient_data, trc_path)

        current_split_ratio = multiple_split_ratios[i] if multiple_split_ratios is not None else split_ratio

        # Split the dataset into train, validation, and test sets
        print("Splitting dataset into train, validation, and test sets...")
        train_data, val_data = split_dataset(patient_data, current_split_ratio)

        # Separate features and metadata
        train_features, train_metadata, train_masks = train_data
        val_features, val_metadata, val_masks = val_data

        all_train_features.extend(train_features)
        all_train_metadata.append(train_metadata)  # Keep DataFrame intact
        all_train_masks.extend(train_masks)

        all_val_features.extend(val_features)
        all_val_metadata.append(val_metadata)
        all_val_masks.extend(val_masks)

    # Concatenate metadata at the end
    final_train_metadata = pd.concat(all_train_metadata, ignore_index=True)
    final_val_metadata = pd.concat(all_val_metadata, ignore_index=True)

    # Combine features and metadata for loaders
    final_train_data = (all_train_features, final_train_metadata, all_train_masks)
    final_val_data = (all_val_features, final_val_metadata, all_val_masks)

    # Create dataloaders
    print("Creating DataLoaders...")
    train_loader, val_loader = create_dataloaders(final_train_data, final_val_data, batch_size)

    print("Data loading complete!")

    # Number of samples in each split
    print()
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Total samples: {len(train_loader.dataset) + len(val_loader.dataset)}")
    print()

    # Number of unique patients in each split
    unique_patients_train = len(train_loader.dataset.metadata['patientId'].unique())
    unique_patients_val = len(val_loader.dataset.metadata['patientId'].unique())

    print(f"Unique patients in train set: {unique_patients_train}")
    print(f"Unique patients in validation set: {unique_patients_val}")
    print(f"Total unique patients: {unique_patients_train + unique_patients_val}")
    return train_loader, val_loader