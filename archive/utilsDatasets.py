from torch.utils.data import random_split, Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from collections import Counter
from pathlib import Path
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder
import torch
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import zscore
from sklearn.decomposition import PCA
import numpy as np


verbose = False

class BertauxDataset(Dataset):
    def __init__(self, data, labels, secondary_label=None, transform=None, meta_data=None, joint_names=None):
        self.data = data
        self.labels = labels
        self.transform = transform
        self.secondary_label = secondary_label
        self.train_mask = None
        self.val_mask = None
        self.test_mask = None
        self.meta_data = meta_data
        self.joint_names = joint_names

    def __len__(self):
        return len(self.data)

    def __sizeof__(self):
        return self.data.size()

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]

        if self.transform:
            sample = self.transform(sample)

        if self.secondary_label is not None:
            secondary_label = self.secondary_label[idx]
            return sample, label, secondary_label

        return sample, label

    # build loaders is a method that will split the dataset into train, val, and test
    def build_loaders(self, metadata, split=[0.7, 0.2, 0.1], batch_size=32, seed=42,
                      group_by='patientId', verbose=False, last_stride = False,
                      HOAvsHEA=False, HOAvsTHA=False, HEAvsTHA=False):  # dataset needs splitting to train, val, and test (handles data and label concurrently)
        if HOAvsHEA:
            metadata = metadata[(((metadata['status'] == 'HOA') | (metadata['status'] == 'HEA')) & (metadata['gait_cycle'] == 0))]
        elif HOAvsTHA:
            metadata = metadata[(((metadata['status'] == 'HOA') | (metadata['status'] == 'THA')) & (metadata['gait_cycle'] == 0))]
        elif HEAvsTHA:
            metadata = metadata[(((metadata['status'] == 'HEA') | (metadata['status'] == 'THA')) & (metadata['gait_cycle'] == 0))]
        elif last_stride:
            metadata = metadata[metadata['gait_cycle'] == 0]
        unique_ids = metadata[group_by].unique()

        # Split the unique patientIDs or trials into train, val, and test
        train_ids, test_ids = train_test_split(unique_ids, test_size=split[2], random_state=seed)
        train_ids, val_ids = train_test_split(train_ids, test_size=split[1] / (split[0] + split[1]), random_state=seed)

        # Create masks to filter the dataset based on the patientID or trial
        self.train_mask = metadata.index[metadata[group_by].isin(train_ids)].tolist()
        self.val_mask = metadata.index[metadata[group_by].isin(val_ids)].tolist()
        self.test_mask = metadata.index[metadata[group_by].isin(test_ids)].tolist()

        if verbose:
            print(f"Train {group_by}s: {train_ids}")
            print(f"Val {group_by}s: {val_ids}")
            print(f"Test {group_by}s: {test_ids}")

        # Apply the masks to the dataset to get the corresponding splits
        train_dataset = Subset(self, self.train_mask)
        val_dataset = Subset(self, self.val_mask)
        test_dataset = Subset(self, self.test_mask)

        # Create DataLoader objects for each split
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader, test_loader

    def get_masks(self):
        return self.train_mask, self.val_mask, self.test_mask

    def plot_joint_angle_avg(self, joint_name, patient_dict):
        joint_idx = self.joint_names.index(joint_name)

        # Extract the time-series data for the specified joint across all patients
        pre_data = [patient['pre'][:, joint_idx] for patient in patient_dict]  # Shape: (24,) for each patient
        post_data = [patient['post'][:, joint_idx] for patient in patient_dict]  # Shape: (24,) for each patient

        # Create a figure with two subplots: one for pre, one for post
        fig, axs = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

        # Plot pre-intervention data
        for i, data in enumerate(pre_data):
            axs[0].plot(data, label=f'Patient {i + 1}', alpha=0.7)  # Each line is one patient
        axs[0].set_title(f'{joint_name} - Pre Intervention', fontsize=14)
        axs[0].set_xlabel('Time Steps', fontsize=12)
        axs[0].set_ylabel(f'{joint_name} Angle (degrees)', fontsize=12)

        # Plot post-intervention data
        for i, data in enumerate(post_data):
            axs[1].plot(data, label=f'Patient {i + 1}', alpha=0.7)  # Each line is one patient
        axs[1].set_title(f'{joint_name} - Post Intervention', fontsize=14)
        axs[1].set_xlabel('Time Steps', fontsize=12)

        # Optionally add legends (may get cluttered with many patients)
        handles, labels = axs[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='center right', bbox_to_anchor=(1.15, 0.5), fontsize=10, title='Patients')

        plt.subplots_adjust(right=0.80)  # Leave space for the legend on the right
        plt.tight_layout(rect=[0, 0, 0.85, 1])  # Leave space for the legend on the right
        plt.show()

    def get_avg_data(self, mask=None, joint_name=None):
        if mask is None:
            raise ValueError("Please provide a mask to filter the data")

        # Get unique ids when HEA or when HOA with M0 and M6
        filtered_meta = self.meta_data.loc[mask].reset_index(drop=True)
        filtered_data = self.data[mask]

        filtered_meta = filtered_meta.groupby('patientId').filter(lambda x: not all(x['pre/post'] == 'M0')).reset_index(drop=True)
        # unique_ids = metadata[['patientId', 'pre/post']].dropna().drop_duplicates()
        # Get the average input data for each patient
        patients = []
        for patient_id, group in filtered_meta.groupby(['patientId', 'pre/post']):
            m0_idx = group[group['pre/post'].isin(['M0', 'NA'])].index
            m6_idx = group[group['pre/post'].isin(['M6', 'NA'])].index

            if not m0_idx.empty:
                m0_data = filtered_data[m0_idx]
                m0_avg = m0_data.mean(dim=0)
                existing_patient = next((p for p in patients if p['patientId'] == patient_id[0]), None)
                if existing_patient:
                    existing_patient['pre'] = m0_avg
                else:
                    patients.append({'patientId': patient_id[0], 'pre': m0_avg})
            if not m6_idx.empty:
                m6_data = filtered_data[m6_idx]
                m6_avg = m6_data.mean(dim=0)
                existing_patient = next((p for p in patients if p['patientId'] == patient_id[0]), None)
                if existing_patient:
                    existing_patient['post'] = m6_avg
                else:
                    patients.append({'patientId': patient_id[0], 'post': m6_avg})

        patients = [patient for patient in patients if 'pre' in patient and 'post' in patient]

        for patient in patients:
            # print(patient['patientId'])
            avg_change = patient['post'] - patient['pre']
            patient['change'] = avg_change

        if joint_name is not None:
            print(f"Number of patients: {len(patients)}")
            # print(patients)
            # list all patients
            # for i, patient in enumerate(patients):
            #     print(f"Patient {i+1}: {patient['patientId']}")

            self.plot_joint_angle_avg(joint_name, patients)

        return patients

class PrePostDataset(Dataset):
    def __init__(self, data_dict):
        self.inputs = [patient['pre'] for patient in data_dict]
        self.outputs = [patient['post'] for patient in data_dict]


    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        input_tensor = torch.tensor(self.inputs[idx], dtype=torch.float32)
        output_tensor = torch.tensor(self.outputs[idx], dtype=torch.float32)
        return input_tensor, output_tensor

def build_optimizer(network, optimizer, lr,
                    weight_decay=0):  # this is to build the optimizer, because I don't want to do it by hand
    if optimizer == "sgd":  # this throws error *shrug*
        optimizer = optim.SGD(network.parameters(), lr=lr, momentum=0.95)

    elif optimizer == "adam":  # this works well
        optimizer = optim.Adam(network.parameters(), lr=lr, weight_decay=weight_decay)

    elif optimizer == "adamW":  # what is the difference? that's probably what the w is for anyway
        optimizer = optim.AdamW(network.parameters(), lr=lr, weight_decay=weight_decay)

    return optimizer


def plot_class_distribution(data_loader, LabelEncoder, title='Class Distribution', reduce_num_batches = 1):
    labels = []
    for i, (_, target, __) in enumerate(data_loader):
        if i % reduce_num_batches == 0:
            labels.extend(target.numpy())
    labels = LabelEncoder.inverse_transform(labels)
    label_counts = Counter(labels)
    labels = list(label_counts.keys())
    counts = list(label_counts.values())

    total_counts = sum(counts)
    percentages = [f'{count/total_counts*100:.2f}%' for count in counts]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(labels, counts)
    for bar, percentage in zip(bars, percentages):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 10, percentage, ha='center', va='bottom')
    plt.xlabel('Class')
    plt.ylabel('Frequency')
    plt.title(title)
    plt.tight_layout()
    plt.show()

def plot_timeseries_comparison(x, x_recon, x_val, x_val_recon, joint_names, xnum=None, title='Joint Angle Comparison', verbose=False):
    # If xnum is None, use all features; otherwise, take the first xnum features
    if xnum is not None:
        x = x[:, :, :xnum]
        x_recon = x_recon[:, :, :xnum]
        x_val = x_val[:, :, :xnum]
        x_val_recon = x_val_recon[:, :, :xnum]
        joint_names = joint_names[:xnum]  # Slice joint names for the selected features

    batch_size = x.shape[0]
    timesteps = np.linspace(0, 100, x.shape[1])
    features = x.shape[2]

    mean_x = x.mean(axis=0)
    mean_x_recon = x_recon.mean(axis=0)
    mean_x_val = x_val.mean(axis=0)
    mean_x_val_recon = x_val_recon.mean(axis=0)

    std_x = x.std(axis=0)
    std_x_recon = x_recon.std(axis=0)
    std_x_val = x_val.std(axis=0)
    std_x_val_recon = x_val_recon.std(axis=0)

    fig, axes = plt.subplots(features, 2, figsize=(12, 4 * features))
    for i in range(features):

        ax1 = axes[i, 0]
        ax1.plot(timesteps, mean_x[:, i],  color='black')
        ax1.fill_between(timesteps, mean_x[:, i] - std_x[:, i], mean_x[:, i] + std_x[:, i], alpha=0.2, color='black')
        ax1.plot(timesteps, mean_x_recon[:, i],  color='red')
        ax1.fill_between(timesteps, mean_x_recon[:, i] - std_x_recon[:, i], mean_x_recon[:, i] + std_x_recon[:, i], alpha=0.2, color='red')
        ax1.set_title('Training: ' + joint_names[i])
        ax1.set_xlabel('Time Steps')
        ax1.set_ylabel('RoM (Degrees)')

        ax2 = axes[i, 1]
        ax2.plot(timesteps, mean_x_val[:, i],  color='black')
        ax2.fill_between(timesteps, mean_x_val[:, i] - std_x_val[:, i], mean_x_val[:, i] + std_x_val[:, i], alpha=0.2, color='black')
        ax2.plot(timesteps, mean_x_val_recon[:, i],  color='blue')
        ax2.fill_between(timesteps, mean_x_val_recon[:, i] - std_x_val_recon[:, i], mean_x_val_recon[:, i] + std_x_val_recon[:, i], alpha=0.2, color='blue')
        ax2.set_title('Validation: ' + joint_names[i])
        ax2.set_xlabel('Time Steps')
        ax2.set_ylabel('RoM (Degrees)')

    lines = [plt.Line2D([0], [0], color='black', label='Original'),
             plt.Line2D([0], [0], color='red', label='Training Reconstruction'),
             plt.Line2D([0], [0], color='blue', label='Validation Reconstruction')]
    fig.legend(handles=lines, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.02))

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.suptitle(title)
    # plt.tight_layout()
    if verbose:
        plt.show()

    return fig


def plot_joint_angles(x, joint_names, participant_id, title='Joint Angle Comparison', verbose=True):
    timesteps = np.linspace(0, 100, x.shape[1])
    features = x.shape[2]

    ncols = int(np.ceil(np.sqrt(features)))
    nrows = int(np.ceil(features / ncols))

    mean_x = x.mean(axis=0)
    std_x = x.std(axis=0)

    # print(mean_x.shape)
    # print(features)


    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = axes.flatten()
    for i in range(features):

        ax1 = axes[i]
        ax1.plot(timesteps, mean_x[:, i], color='black')
        ax1.fill_between(timesteps, mean_x[:, i] - std_x[:, i], mean_x[:, i] + std_x[:, i], alpha=0.2, color='black')
        ax1.set_title('Joint: ' + joint_names[i])
        ax1.set_xlabel('Time Steps')
        if joint_names[i] == 'pelvis_tx' or joint_names[i] == 'pelvis_ty' or joint_names[i] == 'pelvis_tz':
            ax1.set_ylabel('Translation (m)')
        else:
            ax1.set_ylabel('Range of Motion (Degrees)')

    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(title + f' Participant: {participant_id}')
    plt.tight_layout()
    if verbose:
        plt.show()

    return fig

def plot_all_joint_angles(data, joint_names, participant_id, title='Joint Angle Comparison', verbose=True):
    timesteps = np.linspace(0, 100, data.shape[1])
    features = data.shape[2]

    ncols = int(np.ceil(np.sqrt(features)))
    nrows = int(np.ceil(features / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = axes.flatten()
    for j in range(data.shape[0]):
        for i in range(features):

            ax1 = axes[i]
            ax1.plot(timesteps, data[j, :, i], color='black', alpha=0.2)
            ax1.set_title('Joint: ' + joint_names[i])
            ax1.set_xlabel('Time Steps')
            if joint_names[i] == 'pelvis_tx' or joint_names[i] == 'pelvis_ty' or joint_names[i] == 'pelvis_tz':
                ax1.set_ylabel('Translation (m)')
            else:
                ax1.set_ylabel('Range of Motion (Degrees)')

    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(title + f' Participant: {participant_id}')
    plt.tight_layout()
    if verbose:
        plt.show()

    return fig

def quality_check(data, metadata, joint_names):
    labels = []
    unique_ids = metadata[['patientId', 'pre/post']].dropna().drop_duplicates()
    labels_leg = metadata['leg'].to_numpy()
    # data[labels_leg == 'L'] = data[labels_leg == 'L'].flip(dims=[1])  # flip the left leg data


    for __, row in unique_ids.iterrows():
        patient_id = row['patientId']
        assessment = row['pre/post']
        for leg in ['r', 'L']:
            participant_idx = metadata[(metadata['patientId'] == patient_id) &
                                       (metadata['leg'] == leg) &
                                       (metadata['pre/post'] == assessment)].index
            participant_data = data[participant_idx]

            if len(participant_data) == 0:
                continue

            fig = plot_all_joint_angles(participant_data, joint_names, patient_id)
            label = input(f'Participant: {patient_id} - Is the data quality acceptable? (y/n)').strip().lower()
            labels.append((patient_id, assessment, leg, 'good' if label == 'y' else 'bad'))
            plt.close(fig)


    return labels


def load_Bertaux():
    dataFile = Path(r'C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_DataFrame.csv')
    data_arr = pd.read_csv(dataFile)
    # data_arr = data_arr.drop(columns=['time'])
    data_arr = data_arr[lower_body_angles_reorder]

    num_sensors = data_arr.shape[1]
    num_rows = data_arr.shape[0]
    num_strides = num_rows // time_steps
    if not num_rows % time_steps == 0:
        raise ValueError("The number of rows is not a multiple of %d" % time_steps)

    data_tensor = torch.tensor(data_arr.to_numpy(), dtype=torch.float32)
    data = data_tensor.view(num_strides, time_steps, num_sensors)
    print(data.shape)

    # iterations = int(data.size/config.samples/config.atten_dim) #so I don't need to know how many data collections
    metaFile = Path(r'C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_Metadata.csv')
    metaData = pd.read_csv(metaFile)

    return data, metaData

def check_class_distribution():
    batch_size = 64
    time_steps = 24
    dataFile = Path(r'C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_DataFrame.csv')
    data_arr = pd.read_csv(dataFile)
    # data_arr = data_arr.drop(columns=['time'])

    # hip_flexion = ['hip_flexion_ips', 'hip_flexion_contra']
    sagittal_angles = ['hip_flexion_ips', 'hip_flexion_contra', 'knee_angle_ips', 'knee_angle_contra', 'ankle_angle_ips',
                       'ankle_angle_contra']
    lower_body_angles = ['pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                         'hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra',
                         'subtalar_angle_contra', 'mtp_angle_contra',
                         'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                         'subtalar_angle_ips', 'mtp_angle_ips']
    leg_angles = ['hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra',
                  'subtalar_angle_contra', 'mtp_angle_contra',
                  'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips',
                  'subtalar_angle_ips', 'mtp_angle_ips']
    lower_body_angles_reorder = ['mtp_angle_contra', 'subtalar_angle_contra', 'ankle_angle_contra', 'knee_angle_contra',
                                 'hip_rotation_contra', 'hip_adduction_contra', 'hip_flexion_contra',
                                 'pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                                 'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips',
                                 'ankle_angle_ips', 'subtalar_angle_ips', 'mtp_angle_ips', 'time',
                                 'xAnkle_ips', 'yAnkle_ips', 'zAnkle_ips', 'xAnkle_contra', 'yAnkle_contra',
                                 'zAnkle_contra']

    chosen_angles = lower_body_angles_reorder  # this is the list of angles that will be used for the model

    data_arr = data_arr[chosen_angles]

    num_sensors = data_arr.shape[1]
    num_rows = data_arr.shape[0]
    num_strides = num_rows // time_steps
    if not num_rows % time_steps == 0:
        raise ValueError("The number of rows is not a multiple of %d" % time_steps)

    data_tensor = torch.tensor(data_arr.to_numpy(), dtype=torch.float32)
    data = data_tensor.view(num_strides, time_steps, num_sensors)
    dataDim = [data.shape[1], data.shape[2]]  # [time_steps, num_sensors]
    # print("Data shape:" + str(data.shape))

    # iterations = int(data.size/config.samples/config.atten_dim) #so I don't need to know how many data collections
    metaFile = Path(r'C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_Metadata.csv')
    metaData = pd.read_csv(metaFile)

    labels = metaData['status'].to_numpy()
    label_encoder = LabelEncoder()
    label_encoder.fit(['HEA', 'HOA', 'THA'])
    encoded_labels = label_encoder.transform(labels)
    labels_tensor = torch.tensor(encoded_labels, dtype=torch.long)

    labels_secondary = metaData['laterality'].to_numpy()
    # data[labels_leg == 'L'] = data[labels_leg == 'L'].flip(dims=[1]) # flip the left leg data
    label_encoder_secondary = LabelEncoder()
    label_encoder_secondary.fit(['L', 'R', 'N'])
    encoded_labels_secondary = label_encoder_secondary.transform(labels_secondary)
    labels_tensor_secondary = torch.tensor(encoded_labels_secondary, dtype=torch.long)

    dataset = BertauxDataset(data, labels_tensor, secondary_label=labels_tensor_secondary)

    loader, loader_val, loader_test = dataset.build_loaders(metaData,
                                                            split=[0.7, 0.2, 0.1],
                                                            batch_size=batch_size,
                                                            seed=42, group_by='patientId',
                                                            last_stride=True,
                                                            HOAvsHEA=False)
    # HOAvsHEA is only used for determining if we can identify patient vs non-patient

    plot_class_distribution(loader, label_encoder, 'Training Data', reduce_num_batches=1)
    plot_class_distribution(loader_val, label_encoder, 'Validation Data', reduce_num_batches=1)
    plot_class_distribution(loader_test, label_encoder, 'Test Data', reduce_num_batches=1)
    print("Total number of training samples:", len(loader.dataset))

# check_class_distribution()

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


def detect_outliers(data, threshold=3.0):
    """
    Detects outliers based on Z-scores.
    Args:
        data (np.ndarray): Tensor of shape (n_strides, time_steps, n_features).
        threshold (float): Z-score threshold for outlier detection.
    Returns:
        List[int]: Indices of outlier strides.
    """
    flattened_data = data.reshape(data.shape[0], -1)
    z_scores = np.abs(zscore(flattened_data, axis=0))
    outlier_indices = np.unique(np.where(z_scores > threshold)[0])
    return outlier_indices


def automated_quality_check(data, metadata, joint_names, threshold=3.0):
    unique_ids = metadata[['patientId', 'pre/post']].dropna().drop_duplicates()
    labels = []

    for _, row in unique_ids.iterrows():
        patient_id = row['patientId']
        assessment = row['pre/post']
        for leg in ['r', 'L']:
            participant_idx = metadata[(metadata['patientId'] == patient_id) &
                                       (metadata['leg'] == leg) &
                                       (metadata['pre/post'] == assessment)].index
            participant_data = data[participant_idx]

            if len(participant_data) == 0:
                continue

            outliers = detect_outliers(participant_data, threshold=threshold)
            print(f'Participant: {patient_id}, Leg: {leg}, Assessment: {assessment}')
            print(f'Outliers detected: {len(outliers)}/{len(participant_data)} strides')

            # Plot with outliers highlighted
            plot_all_joint_angles_with_outliers(participant_data, joint_names, patient_id, outliers, [])

            labels.append((patient_id, assessment, leg, 'good' if len(outliers) == 0 else 'bad'))

    return labels


def automated_quality_check_and_clean(data, metadata, joint_names, pca, pca_threshold=5.0, stride_threshold=4.0, verbose=False):
    """
    Detects and removes outliers from the dataset and metadata.
    Outliers are detected based on PCA and patient distribution (Z-scores).

    Args:
        data (torch.Tensor): Tensor of shape (n_strides, time_steps, n_features).
        metadata (pd.DataFrame): Metadata for each stride.
        joint_names (list): List of joint names corresponding to features.
        pca (PCA): Trained PCA object for detecting PCA-based outliers.
        threshold (float): Z-score threshold for outlier detection.

    Returns:
        torch.Tensor: Cleaned data without outliers.
        pd.DataFrame: Cleaned metadata without outliers.
    """
    unique_ids = metadata[['patientId', 'pre/post']].drop_duplicates()
    cleaned_indices = []
    if verbose:
        print(f"Unique IDs: {unique_ids}")
    counter = 0

    for _, row in unique_ids.iterrows():
        counter+=1
        patient_id = row['patientId']
        assessment = row['pre/post']
        for leg in ['r', 'L']:
            if pd.isna(assessment):
                participant_idx = metadata[(metadata['patientId'] == patient_id) &
                                             (metadata['leg'] == leg)].index
            else:
                participant_idx = metadata[(metadata['patientId'] == patient_id) &
                                           (metadata['leg'] == leg) &
                                           (metadata['pre/post'] == assessment)].index
            participant_data = data[participant_idx]

            if len(participant_data) == 0:
                continue

            # Detect PCA-based outliers
            pca_outliers = detect_pca_outliers(pca, participant_data.numpy(), threshold=pca_threshold)

            # Detect patient distribution outliers (Z-scores)
            patient_outliers = detect_outliers(participant_data.numpy(), threshold=stride_threshold)

            # Combine PCA and patient outliers (PCA outliers have higher priority)
            combined_outliers = np.unique(np.concatenate([pca_outliers, patient_outliers]))

            print(f'Participant: {patient_id}, Leg: {leg}, Assessment: {assessment}')
            print(f'Outliers detected: {len(combined_outliers)}/{len(participant_data)} strides')

            # Plot with PCA outliers in blue and patient outliers in red
            if verbose:
                plot_all_joint_angles_with_outliers(participant_data, joint_names, patient_id, pca_outliers, patient_outliers)

            # Collect indices of non-outlier strides
            valid_indices = participant_idx.difference(participant_idx[combined_outliers])
            cleaned_indices.extend(valid_indices)

        if counter == 30 and verbose:
            break


    # Filter data and metadata based on cleaned indices
    cleaned_data = data[cleaned_indices]
    cleaned_metadata = metadata.iloc[cleaned_indices].reset_index(drop=True)



    print(f'Original dataset size: {len(data)}, Cleaned dataset size: {len(cleaned_data)}')
    print(f'Original metadata size: {len(metadata)}, Cleaned metadata size: {len(cleaned_metadata)}')

    return cleaned_data, cleaned_metadata



def compute_ideal_gait(data):
    """
    Computes the ideal gait representation using PCA.
    Args:
        data (np.ndarray): Shape (n_strides, time_steps, n_features).
    Returns:
        PCA object and mean stride.
    """
    flattened_data = data.reshape(data.shape[0], -1)
    pca = PCA(n_components=5)  # Adjust components based on variance explained
    pca.fit(flattened_data)
    mean_stride = torch.mean(flattened_data, dim=0)
    return pca, mean_stride

def detect_pca_outliers(pca, data, threshold=4.0):
    """
    Detects outliers based on PCA components and their explained variance.

    Args:
        pca (PCA): Trained PCA object.
        data (np.ndarray): Data tensor of shape (n_strides, time_steps, n_features).
        threshold (float): Z-score threshold for outlier detection in PCA space.

    Returns:
        List[int]: Indices of outlier strides.
    """
    # Reshape the data into a 2D array (strides × features)
    flattened_data = data.reshape(data.shape[0], -1)

    # Project data onto PCA components
    pca_scores = pca.transform(flattened_data)

    # Calculate the Z-scores of the PCA scores (distance from the mean of each component)
    pca_z_scores = np.abs(zscore(pca_scores, axis=0))

    # Detect outliers based on the Z-scores of the PCA scores
    pca_outliers = np.unique(np.where(pca_z_scores > threshold)[0])

    return pca_outliers

def clean_dataset(data, metadata, outlier_indices):
    """
    Removes outliers from the dataset and metadata.
    Args:
        data (np.ndarray): Dataset of strides.
        metadata (pd.DataFrame): Corresponding metadata.
        outlier_indices (List[int]): Indices of outliers to remove.
    Returns:
        Cleaned data and metadata.
    """
    cleaned_data = np.delete(data, outlier_indices, axis=0)
    cleaned_metadata = metadata.drop(outlier_indices).reset_index(drop=True)
    return cleaned_data, cleaned_metadata

def visualize_pca_components(pca, joint_names, time_steps, title='PCA Component Visualization', verbose=True):
    """
    Visualizes PCA components as joint angle patterns, using a similar layout as plot_all_joint_angles.
    Args:
        pca (PCA): Trained PCA object.
        joint_names (List[str]): Names of the joints.
        time_steps (int): Number of time steps in each stride.
        title (str): Title for the visualization.
        verbose (bool): Whether to display the plot.
    """
    n_components = min(5, pca.components_.shape[0])  # Adjust to visualize a few components
    timesteps = np.linspace(0, 100, time_steps)

    for component_idx in range(n_components):
        component = pca.components_[component_idx].reshape(time_steps, -1)  # Reshape into (time_steps, joints)
        ncols = int(np.ceil(np.sqrt(component.shape[1])))
        nrows = int(np.ceil(component.shape[1] / ncols))

        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
        axes = axes.flatten()

        for joint_idx in range(component.shape[1]):
            ax = axes[joint_idx]
            ax.plot(timesteps, component[:, joint_idx], color='blue', alpha=0.8)
            ax.set_title(f'Joint: {joint_names[joint_idx]}')
            ax.set_xlabel('Time Steps')

            # Label translation or angles based on joint type
            if joint_names[joint_idx] in ['pelvis_tx', 'pelvis_ty', 'pelvis_tz']:
                ax.set_ylabel('Translation (m)')
            else:
                ax.set_ylabel('Range of Motion (Degrees)')

        # Remove unused subplots
        for unused_idx in range(joint_idx + 1, len(axes)):
            fig.delaxes(axes[unused_idx])

        # Add title and layout adjustments
        plt.suptitle(f'{title} - Component {component_idx + 1}', fontsize=16)
        plt.tight_layout()
        if verbose:
            plt.show()


def plot_explained_variance(pca):
    """
    Plots the explained variance ratio of PCA components.
    Args:
        pca (PCA): Trained PCA object.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
    plt.title('Cumulative Explained Variance by PCA Components')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.grid()
    plt.show()



if verbose:
    # Testing Data Processing
    time_steps = 24
    zThreshold = 4

    # hip_flexion = ['hip_flexion_ips', 'hip_flexion_contra']
    # sagittal_angles = ['hip_flexion_ips', 'hip_flexion_contra', 'knee_angle_ips', 'knee_angle_contra', 'ankle_angle_ips', 'ankle_angle_contra']
    lower_body_angles_reorder = ['mtp_angle_contra', 'subtalar_angle_contra', 'ankle_angle_contra', 'knee_angle_contra',
                                 'hip_rotation_contra', 'hip_adduction_contra', 'hip_flexion_contra',
                                 'pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
                                 'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips',
                                 'ankle_angle_ips', 'subtalar_angle_ips', 'mtp_angle_ips', 'time',
                                 'xAnkle_ips', 'yAnkle_ips', 'zAnkle_ips', 'xAnkle_contra', 'yAnkle_contra',
                                 'zAnkle_contra']

    bertaux_data, meta_Data = load_Bertaux()
    # Compute PCA
    pca, mean_stride = compute_ideal_gait(bertaux_data)

    # Visualize PCA components
    visualize_pca_components(pca, joint_names=lower_body_angles_reorder, time_steps=24)

    # Plot explained variance
    plot_explained_variance(pca)

    # quality_of_data = automated_quality_check(bertaux_data, meta_Data, lower_body_angles_reorder, threshold=4)
    cleaned_data, cleaned_metadata = automated_quality_check_and_clean(bertaux_data, meta_Data, lower_body_angles_reorder, pca, pca_threshold=3, stride_threshold=4, verbose=True)

    # quality_of_data = quality_check(bertaux_data, meta_Data, lower_body_angles_reorder)

    # quality_of_data = automated_quality_check(cleaned_data, cleaned_metadata, lower_body_angles_reorder, threshold=zThreshold)

    # print(f"Original Data: {bertaux_data.shape}")
    # print(f"Cleaned Data: {cleaned_bertaux_data.shape}")
    # print(f"Original Metadata: {meta_Data.shape}")
    # print(f"Cleaned Metadata: {cleaned_meta_Data.shape}")
    # print(quality_of_data)
