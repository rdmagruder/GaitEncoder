import os
import numpy as np
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from collections import defaultdict
from scipy.stats import zscore
import matplotlib.pyplot as plt
import torch


class CustomDataset(Dataset):
    """
    Custom Dataset to hold features, labels, and metadata for post-analysis.
    """
    def __init__(self, features, metadata):
        self.features = np.concatenate(features, axis=0)
        self.metadata = metadata.reset_index(drop=True)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return {
            'features': torch.tensor(self.features[idx], dtype=torch.float32),
            'metadata': self.metadata.iloc[idx].to_dict()
        }


def load_subject_data(subject_folder):
    """
    Load metadata.csv and dataframe.csv for a single subject.
    """
    dataframe_file = next(Path(subject_folder).glob("*_DataFrame.csv"), None)
    metadata_file = next(Path(subject_folder).glob("*_MetaData.csv"), None)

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


def load_dataset(dataset_path, joint_names):
    # Initialize a defaultdict to group data by patientId
    patient_data = defaultdict(lambda: {"features": [], "metadata": []})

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

                # Reshape features to 3D: (n_strides, 24, n_features)
                n_strides = len(masked_features) // 24
                reshaped_features = masked_features.values.reshape(n_strides, 24, -1)

                # Append data for the same patientId
                patient_data[patient_id]["features"].append(reshaped_features)
                patient_data[patient_id]["metadata"].append(metadata)

            except Exception as e:
                print(f"Error loading data for {subject_folder}: {e}")

    # Combine features, labels, and metadata for each patient
    for patient_id, data in patient_data.items():
        # Concatenate all features and metadata for the patient
        data["features"] = np.vstack(data["features"])
        data["metadata"] = pd.concat(data["metadata"], ignore_index=True)

    return patient_data


def split_dataset(patient_data, split_ratio=.7):
    if round(split_ratio, 2) > 0.7:
        raise ValueError(f"Split ratio must be <= 0.70 for a 0.15 val and 0.15 test split. Received {split_ratio}")


    # Get patient IDs
    patient_ids = list(patient_data.keys())

    train_val_ids, test_ids = train_test_split(patient_ids, test_size=0.15, random_state=42)
    val_size = 0.15 / 0.85
    full_train_ids, val_ids = train_test_split(train_val_ids, test_size=val_size, random_state=42)

    max_train_size = len(full_train_ids)
    selected_train_size = int(len(patient_ids) * split_ratio)
    train_ids = full_train_ids[:selected_train_size]

    # Collect data for splits
    def collect_data(patient_ids):
        features, metadata = [], []
        for patient_id in patient_ids:
            data = patient_data[patient_id]
            features.append(data["features"])
            metadata.append(data["metadata"])
        return features, pd.concat(metadata, ignore_index=True)

    train_data = collect_data(train_ids)
    val_data = collect_data(val_ids)
    test_data = collect_data(test_ids)

    return train_data, val_data, test_data

def custom_collate_fn(batch):
    features = torch.stack([b['features'] for b in batch])
    metadata = [b['metadata'] for b in batch]
    return {'features': features, 'metadata': metadata}

def create_dataloaders(train_data, val_data, test_data, batch_size=64):
    """
    Create DataLoaders for train, validation, and test splits.
    """
    train_loader = DataLoader(CustomDataset(*train_data), batch_size=batch_size, shuffle=True, collate_fn=custom_collate_fn)
    val_loader = DataLoader(CustomDataset(*val_data), batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn)
    test_loader = DataLoader(CustomDataset(*test_data), batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn)

    return train_loader, val_loader, test_loader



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

def makeDataset(dataset_paths, joint_names, batch_size=64, split_ratio=.7, multiple_split_ratios=None):
    all_train_features = []
    all_train_metadata = []

    all_val_features = []
    all_val_metadata = []

    all_test_features = []
    all_test_metadata = []

    if multiple_split_ratios is not None:
        assert len(multiple_split_ratios) == len(dataset_paths), "Length of split ratios must match the number of datasets."

    for i, dataset_path in enumerate(dataset_paths):
        # Load the dataset
        print(f"Loading dataset from {dataset_path}...")
        patient_data = load_dataset(dataset_path, joint_names)

        current_split_ratio = multiple_split_ratios[i] if multiple_split_ratios is not None else split_ratio

        # Split the dataset into train, validation, and test sets
        print("Splitting dataset into train, validation, and test sets...")
        train_data, val_data, test_data = split_dataset(patient_data, current_split_ratio)

        # Separate features and metadata
        train_features, train_metadata = train_data
        val_features, val_metadata = val_data
        test_features, test_metadata = test_data

        all_train_features.extend(train_features)
        all_train_metadata.append(train_metadata)  # Keep DataFrame intact

        all_val_features.extend(val_features)
        all_val_metadata.append(val_metadata)

        all_test_features.extend(test_features)
        all_test_metadata.append(test_metadata)

    # Concatenate metadata at the end
    final_train_metadata = pd.concat(all_train_metadata, ignore_index=True)
    final_val_metadata = pd.concat(all_val_metadata, ignore_index=True)
    final_test_metadata = pd.concat(all_test_metadata, ignore_index=True)

    # Combine features and metadata for loaders
    final_train_data = (all_train_features, final_train_metadata)
    final_val_data = (all_val_features, final_val_metadata)
    final_test_data = (all_test_features, final_test_metadata)

    # random.shuffle(all_train_data)



    # Create dataloaders
    print("Creating DataLoaders...")
    train_loader, val_loader, test_loader = create_dataloaders(final_train_data, final_val_data, final_test_data, batch_size)

    print("Data loading complete!")

    # Number of samples in each split
    print()
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Total samples: {len(train_loader.dataset) + len(val_loader.dataset) + len(test_loader.dataset)}")
    print()

    # Number of unique patients in each split
    unique_patients_train = len(train_loader.dataset.metadata['patientId'].unique())
    unique_patients_val = len(val_loader.dataset.metadata['patientId'].unique())
    unique_patients_test = len(test_loader.dataset.metadata['patientId'].unique())

    print(f"Unique patients in train set: {unique_patients_train}")
    print(f"Unique patients in validation set: {unique_patients_val}")
    print(f"Unique patients in test set: {unique_patients_test}")
    print(f"Total unique patients: {unique_patients_train + unique_patients_val + unique_patients_test}")
    return train_loader, val_loader, test_loader

def load_full_dataset_for_analysis(dataset_path, joint_names, batch_size=64):
    """
    Load a specific dataset without splitting into train/val/test for post-analysis.
    Returns a DataLoader with all subjects included.
    """
    # Load all patient data
    patient_data = load_dataset(dataset_path, joint_names)

    # Collect all features and metadata
    all_features, all_metadata = [], []
    for patient_id, data in patient_data.items():
        all_features.append(data["features"])
        all_metadata.append(data["metadata"])

    # Combine into a single dataset
    full_features = np.vstack(all_features)
    full_metadata = pd.concat(all_metadata, ignore_index=True)

    # Create a DataLoader
    full_dataset = CustomDataset(full_features, full_metadata)
    full_loader = DataLoader(full_dataset, batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn)

    print(f"Post-analysis dataset loaded with {len(full_loader)} samples from {len(full_metadata['patientId'].unique())} subjects.")

    return full_loader

