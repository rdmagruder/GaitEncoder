import torch
import numpy as np
from collections import defaultdict
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr
import utilsTraining as uTraining
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

# Get mu values (latent space representations) and pre/post labels
def get_mu_values(vae, data_loader, device):
    vae.eval()
    mu_dict = defaultdict(list)
    prepost_dict = defaultdict(list)

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            patient_id = metadata[i]['patientId']
            prepost_label = metadata[i]['prepost']
            mu_dict[patient_id].append(mu[i])
            prepost_dict[patient_id].append(prepost_label)

    return mu_dict, prepost_dict


# K-means clustering for all patients
def kmeans_clustering(mu_dict, prepost_dict, num_clusters=2):
    all_mu_values = []
    all_labels = []

    # Collect all mu values and corresponding labels from all patients
    for patient_id in mu_dict.keys():
        mu_values = torch.stack(mu_dict[patient_id]).cpu().numpy()  # Convert to numpy for clustering
        prepost_labels = [1 if label == 'on' else 0 for label in prepost_dict[patient_id]]  # 'on' or 'off'

        all_mu_values.append(mu_values)
        all_labels.append(prepost_labels)

    # Flatten the data for K-Means
    all_mu_values = np.vstack(all_mu_values)
    all_labels = np.concatenate(all_labels)

    # Perform K-Means clustering
    kmeans = KMeans(n_clusters=num_clusters, n_init="auto", random_state=42)
    predicted_labels = kmeans.fit_predict(all_mu_values)

    # Calculate accuracy by comparing predicted labels with actual pre/post labels
    accuracy = accuracy_score(all_labels, predicted_labels)
    print(f"Overall Clustering Accuracy: {accuracy * 100:.2f}%")

    # If needed, return individual clustering results per patient
    kmeans_dict = defaultdict(list)
    start_idx = 0
    for patient_id in mu_dict.keys():
        num_samples = len(mu_dict[patient_id])
        kmeans_dict[patient_id] = predicted_labels[start_idx:start_idx + num_samples]
        start_idx += num_samples

    return kmeans_dict, all_mu_values, predicted_labels, all_labels


# PCA for visualization of clusters
def visualize_pca(all_mu_values, all_labels, title="PCA Visualization of K-Means Clusters (True Classes)"):
    # Reduce dimensions using PCA
    pca = PCA(n_components=2)
    reduced_data = pca.fit_transform(all_mu_values)

    # Create the plot
    plt.figure(figsize=(8, 6))

    colors = ListedColormap(['#FF6347', '#1E90FF'])

    # Color points based on true labels (on = 1, off = 0)
    scatter = plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=all_labels, cmap=colors, marker='o', alpha=0.6)

    # Add a color bar with labels
    cbar = plt.colorbar(scatter)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(['off', 'on'])

    plt.title(title)
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.show()

# Get average mu values for on and off medication states per patient
def get_prepost_mu_values(vae, data_loader, device):
    vae.eval()
    off_mu_values = defaultdict(list)
    on_mu_values = defaultdict(list)

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            patient_id = metadata[i]['patientId']
            if metadata[i]['prepost'] == 'off':
                off_mu_values[patient_id].append(mu[i].cpu().numpy())
            else:
                on_mu_values[patient_id].append(mu[i].cpu().numpy())

    off_mu_avg = {patient_id: np.mean(mu_values, axis=0) for patient_id, mu_values in off_mu_values.items()}
    on_mu_avg = {patient_id: np.mean(mu_values, axis=0) for patient_id, mu_values in on_mu_values.items()}

    # Only return patients with both on and off states
    common_patients = set(off_mu_avg.keys()).intersection(on_mu_avg.keys())
    return {patient_id: (off_mu_avg[patient_id], on_mu_avg[patient_id]) for patient_id in common_patients}

def get_prepost_mu_strides(vae, data_loader, device):
    vae.eval()
    off_mu_values = defaultdict(list)
    on_mu_values = defaultdict(list)

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            patient_id = metadata[i]['patientId']
            mu_i = mu[i].cpu().numpy()
            if metadata[i]['prepost'] == 'off':
                off_mu_values[patient_id].append(mu_i)
            else:
                on_mu_values[patient_id].append(mu_i)

    # Only include patients with both pre and post stride-level mus
    common_patients = set(off_mu_values.keys()).intersection(on_mu_values.keys())
    return {
        pid: (off_mu_values[pid], on_mu_values[pid])
        for pid in common_patients
    }

# Calculate the distance between on and off states to healthy control group
def calculate_distance_to_healthy(healthy_mu, prepost_mu_dict, normalized=True):
    distances = {}
    delta_distances = {}

    for patient_id, (off_mu, on_mu) in prepost_mu_dict.items():
        # off_distance = np.linalg.norm(healthy_mu - off_mu)
        # on_distance = np.linalg.norm(healthy_mu - on_mu)
        if normalized:
            off_distance = uTraining.get_normalized_mahalanobis_distance(off_mu, healthy_mu)
            on_distance = uTraining.get_normalized_mahalanobis_distance(on_mu, healthy_mu)
        else:
            off_distance = uTraining.get_mahalanobis_distance(off_mu, healthy_mu)
            on_distance = uTraining.get_mahalanobis_distance(on_mu, healthy_mu)
        distances[patient_id] = (off_distance, on_distance)

        delta_distances[patient_id] = off_distance - on_distance

    return distances, delta_distances

def calculate_average_stride_distance_to_healthy(healthy_mu, prepost_mu_dict, normalized=True):
    distances = {}
    delta_distances = {}

    for patient_id, (off_mus, on_mus) in prepost_mu_dict.items():
        if normalized:
            off_dists = [uTraining.get_normalized_mahalanobis_distance(mu, healthy_mu) for mu in off_mus]
            on_dists = [uTraining.get_normalized_mahalanobis_distance(mu, healthy_mu) for mu in on_mus]
        else:
            off_dists = [uTraining.get_mahalanobis_distance(mu, healthy_mu) for mu in off_mus]
            on_dists = [uTraining.get_mahalanobis_distance(mu, healthy_mu) for mu in on_mus]

        off_distance = np.mean(off_dists)
        on_distance = np.mean(on_dists)

        distances[patient_id] = (off_distance, on_distance)
        delta_distances[patient_id] = off_distance - on_distance

    return distances, delta_distances

# Get metadata not stored in the dataloader
def add_metadata(patient_dict, file_path):
    metadata_PD = pd.read_excel(file_path)

    # Convert IDs to strings for consistency
    metadata_PD['ID'] = metadata_PD['ID'].astype(str)
    excluded_ids = {'SUB04', 'SUB23', 'SUB25', 'SUB26'}

    # Patients to remove from analysis
    patients_to_remove = [pid for pid in patient_dict.keys() if str(pid) in excluded_ids]

    # Remove those patients from the dictionary
    for pid in patients_to_remove:
        del patient_dict[pid]

    for patient_id in list(patient_dict.keys()):  # Iterate over updated patient_dict

        # Convert patient ID to string
        patient_id_str = str(patient_id)

        # Find row where metadata 'ID' matches patient_id
        patient_meta = metadata_PD[metadata_PD['ID'] == patient_id_str]

        if patient_meta.empty:
            print(f"Warning: No metadata found for patient {patient_id_str}")
            continue  # Skip this patient if no metadata is found

        # Convert patient_dict entry to list
        patient_dict[patient_id] = [patient_dict[patient_id]]

        # Append UPDRS difference scores
        patient_dict[patient_id].append((patient_meta['ON - UPDRS-II - walking'].values[0] -
                                         patient_meta['OFF - UPDRS-II - walking'].values[0]) * -1)
        patient_dict[patient_id].append((patient_meta['ON - UPDRS-III - walking'].values[0] -
                                         patient_meta['OFF - UPDRS-III - walking'].values[0]) * -1)
        patient_dict[patient_id].append((patient_meta['ON - UPDRS-II'].values[0] -
                                         patient_meta['OFF - UPDRS-II'].values[0]) * -1)
        patient_dict[patient_id].append((patient_meta['ON - UPDRS-III'].values[0] -
                                         patient_meta['OFF - UPDRS-III'].values[0]) * -1)

    return patient_dict

def add_metadata_separate_updrs(patient_dict, file_path):
    """
    Adds both OFF and ON medication UPDRS scores to patient_dict without just taking the difference.
    """
    metadata_PD = pd.read_excel(file_path)

    # Convert IDs to strings for consistency
    metadata_PD['ID'] = metadata_PD['ID'].astype(str)
    excluded_ids = {'SUB04', 'SUB23', 'SUB25', 'SUB26'}  # Set for quick lookup

    # Remove excluded patients
    for pid in list(patient_dict.keys()):
        if str(pid) in excluded_ids:
            del patient_dict[pid]

    for patient_id in list(patient_dict.keys()):
        patient_id_str = str(patient_id)

        # Find row where metadata 'ID' matches patient_id
        patient_meta = metadata_PD[metadata_PD['ID'] == patient_id_str]
        if patient_meta.empty:
            print(f"Warning: No metadata found for patient {patient_id_str}")
            continue  # Skip if no metadata found

        # Convert patient_dict entry to list
        patient_dict[patient_id] = [patient_dict[patient_id]]

        # Append OFF and ON medication UPDRS scores separately
        patient_dict[patient_id] += [
            patient_meta['OFF - UPDRS-II - walking'].values[0],
            patient_meta['ON - UPDRS-II - walking'].values[0],
            patient_meta['OFF - UPDRS-III - walking'].values[0],
            patient_meta['ON - UPDRS-III - walking'].values[0],
            patient_meta['OFF - UPDRS-II'].values[0],
            patient_meta['ON - UPDRS-II'].values[0],
            patient_meta['OFF - UPDRS-III'].values[0],
            patient_meta['ON - UPDRS-III'].values[0]
        ]

    return patient_dict

# Plot the distance to healthy control group compared to the change in UPDRS scores (ON - OFF)
def plot_distance_vs_UPDRS(patient_dict, title="Change in Distance to Healthy vs. Change in UPDRS Scores"):
    # Calculate the changes in UPDRS scores (ON - OFF)
    data = {
        "Delta Distance to Healthy": [patient_dict[patient_id][0][0] for patient_id in patient_dict.keys()],
        "Change in UPDRS-II - walking": [patient_dict[patient_id][1] for patient_id in patient_dict.keys()],
        "Change in UPDRS-III - walking": [patient_dict[patient_id][2] for patient_id in patient_dict.keys()],
        "Change in UPDRS-II": [patient_dict[patient_id][3] for patient_id in patient_dict.keys()],
        "Change in UPDRS-III": [patient_dict[patient_id][4] for patient_id in patient_dict.keys()]
    }

    df = pd.DataFrame(data)

    # Define UPDRS categories for x-axis
    updrs_categories = [
        "Change in UPDRS-II",
        "Change in UPDRS-III",
        "Change in UPDRS-II - walking",
        "Change in UPDRS-III - walking",
    ]

    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()  # Flatten to easily iterate

    for i, category in enumerate(updrs_categories):
        sns.regplot(x=df[category], y=df["Delta Distance to Healthy"], ax=axes[i], scatter_kws={"s": 50},
                    line_kws={"color": "green"})
        axes[i].set_xlabel(category)
        axes[i].set_ylabel("Delta Distance to Healthy")
        axes[i].set_title(f"{category} vs. Distance")
        r, p_value = pearsonr(df[category], df["Delta Distance to Healthy"])

        # Annotate the plot with r-value and p-value
        axes[i].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                         fontsize=12, bbox=dict(facecolor="white", alpha=0.6))



    plt.suptitle(title, fontsize=16, weight="bold")
    plt.tight_layout()
    plt.show()

def plot_off_distance_vs_updrs(patient_dict, title="Off-Distance to Healthy vs. Off-Medication UPDRS"):
    """
    Plots the OFF-medication UPDRS scores against the patient's OFF-medication distance from the healthy group.
    """
    data = {
        "OFF Distance to Healthy": [patient_dict[patient_id][0][0][0] for patient_id in patient_dict.keys()],
        "UPDRS-II - walking (OFF)": [patient_dict[patient_id][1] for patient_id in patient_dict.keys()],
        "UPDRS-III - walking (OFF)": [patient_dict[patient_id][3] for patient_id in patient_dict.keys()],
        "UPDRS-II (OFF)": [patient_dict[patient_id][5] for patient_id in patient_dict.keys()],
        "UPDRS-III (OFF)": [patient_dict[patient_id][7] for patient_id in patient_dict.keys()]
    }

    df = pd.DataFrame(data)

    updrs_categories = [
        "UPDRS-II (OFF)",
        "UPDRS-III (OFF)",
        "UPDRS-II - walking (OFF)",
        "UPDRS-III - walking (OFF)"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, category in enumerate(updrs_categories):
        sns.regplot(x=df[category], y=df["OFF Distance to Healthy"], ax=axes[i], scatter_kws={"s": 50},
                    line_kws={"color": "green"})
        axes[i].set_xlabel(category)
        axes[i].set_ylabel("OFF Distance to Healthy")
        axes[i].set_title(f"{category} vs. Distance")
        r, p_value = pearsonr(df[category], df["OFF Distance to Healthy"])
        axes[i].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                         fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16, weight="bold")
    plt.tight_layout()
    plt.show()


def plot_on_distance_vs_updrs(patient_dict, title="On-Distance to Healthy vs. On-Medication UPDRS"):
    """
    Plots the ON-medication UPDRS scores against the patient's ON-medication distance from the healthy group.
    """
    data = {
        "ON Distance to Healthy": [patient_dict[patient_id][0][0][1] for patient_id in patient_dict.keys()],
        "UPDRS-II - walking (ON)": [patient_dict[patient_id][2] for patient_id in patient_dict.keys()],
        "UPDRS-III - walking (ON)": [patient_dict[patient_id][4] for patient_id in patient_dict.keys()],
        "UPDRS-II (ON)": [patient_dict[patient_id][6] for patient_id in patient_dict.keys()],
        "UPDRS-III (ON)": [patient_dict[patient_id][8] for patient_id in patient_dict.keys()]
    }

    df = pd.DataFrame(data)

    updrs_categories = [
        "UPDRS-II (ON)",
        "UPDRS-III (ON)",
        "UPDRS-II - walking (ON)",
        "UPDRS-III - walking (ON)"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, category in enumerate(updrs_categories):
        sns.regplot(x=df[category], y=df["ON Distance to Healthy"], ax=axes[i], scatter_kws={"s": 50},
                    line_kws={"color": "green"})
        axes[i].set_xlabel(category)
        axes[i].set_ylabel("ON Distance to Healthy")
        axes[i].set_title(f"{category} vs. Distance")
        r, p_value = pearsonr(df[category], df["ON Distance to Healthy"])
        axes[i].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                         fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16, weight="bold")
    plt.tight_layout()
    plt.show()


def get_prepost_gait_speeds(data_loader, device):
    """
    Extracts gait speed from metadata and saves it to a patient dictionary.

    Args:
        data_loader: The data loader containing batches of features and metadata.
        device: The device to run the model on (e.g., 'cpu' or 'cuda').

    Returns:
        patient_dict: A dictionary where keys are patient IDs and values are tuples of
                      (off_state_gait_speeds, on_state_gait_speeds).
    """
    patient_dict = defaultdict(lambda: {'off': [], 'on': []})  # Default dict to store off/on gait speeds

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        # Extract gait speeds from metadata
        for i in range(len(metadata)):
            patient_id = metadata[i]['patientId']
            gait_speed = metadata[i].get('gait_speed')  # Assuming 'gait_speed' exists in the metadata

            if gait_speed is not None:
                # Append gait speed to the appropriate list based on the prepost state
                if metadata[i]['prepost'] == 'off':
                    patient_dict[patient_id]['off'].append(gait_speed)
                else:
                    patient_dict[patient_id]['on'].append(gait_speed)

    # Compute average gait speed for each patient for both 'off' and 'on' states
    gait_speed_avg = {}
    for patient_id, states in patient_dict.items():
        off_gait_speeds = states['off']
        on_gait_speeds = states['on']

        if off_gait_speeds and on_gait_speeds:
            gait_speed_avg[patient_id] = (
                np.mean(off_gait_speeds),
                np.mean(on_gait_speeds)
            )

    # Only return patients with both 'off' and 'on' gait speeds
    common_patients = gait_speed_avg.keys()
    return {patient_id: gait_speed_avg[patient_id] for patient_id in common_patients}

def plot_gait_speed_vs_updrs(patient_dict, gait_speed_dict, title="Change in Gait Speed vs. Change in UPDRS Scores"):
    """
    Plots the change in gait speed compared to the change in UPDRS scores (ON - OFF).
    """
    data = {
        "Delta Gait Speed": [gait_speed_dict[patient_id][1] - gait_speed_dict[patient_id][0] for patient_id in patient_dict.keys()],
        "Change in UPDRS-II - walking": [patient_dict[patient_id][1] - patient_dict[patient_id][2] for patient_id in patient_dict.keys()],
        "Change in UPDRS-III - walking": [patient_dict[patient_id][3] - patient_dict[patient_id][4] for patient_id in patient_dict.keys()],
        "Change in UPDRS-II": [patient_dict[patient_id][5] - patient_dict[patient_id][6] for patient_id in patient_dict.keys()],
        "Change in UPDRS-III": [patient_dict[patient_id][7] - patient_dict[patient_id][8] for patient_id in patient_dict.keys()]
    }

    df = pd.DataFrame(data)

    updrs_categories = [
        "Change in UPDRS-II",
        "Change in UPDRS-III",
        "Change in UPDRS-II - walking",
        "Change in UPDRS-III - walking",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()  # Flatten to easily iterate

    for i, category in enumerate(updrs_categories):
        sns.regplot(x=df[category], y=df["Delta Gait Speed"], ax=axes[i], scatter_kws={"s": 50},
                    line_kws={"color": "red"})
        axes[i].set_xlabel(category)
        axes[i].set_ylabel("Delta Gait Speed")
        axes[i].set_title(f"{category} vs. Gait Speed")
        r, p_value = pearsonr(df[category], df["Delta Gait Speed"])

        # Annotate the plot with r-value and p-value
        axes[i].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                         fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16, weight="bold")
    plt.tight_layout()
    plt.show()

def plot_off_gait_speed_vs_updrs(patient_dict, gait_speed_dict, title="Off-Medication Gait Speed vs. UPDRS"):
    """
    Plots OFF-medication gait speed against the patient's OFF-medication UPDRS scores.
    """
    data = {
        "OFF Gait Speed": [gait_speed_dict[patient_id][0] for patient_id in patient_dict.keys()],
        "UPDRS-II - walking (OFF)": [patient_dict[patient_id][1] for patient_id in patient_dict.keys()],
        "UPDRS-III - walking (OFF)": [patient_dict[patient_id][3] for patient_id in patient_dict.keys()],
        "UPDRS-II (OFF)": [patient_dict[patient_id][5] for patient_id in patient_dict.keys()],
        "UPDRS-III (OFF)": [patient_dict[patient_id][7] for patient_id in patient_dict.keys()]
    }

    df = pd.DataFrame(data)

    updrs_categories = [
        "UPDRS-II (OFF)",
        "UPDRS-III (OFF)",
        "UPDRS-II - walking (OFF)",
        "UPDRS-III - walking (OFF)"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, category in enumerate(updrs_categories):
        sns.regplot(x=df[category], y=df["OFF Gait Speed"], ax=axes[i], scatter_kws={"s": 50},
                    line_kws={"color": "red"})
        axes[i].set_xlabel(category)
        axes[i].set_ylabel("OFF Gait Speed")
        axes[i].set_title(f"{category} vs. Gait Speed")
        r, p_value = pearsonr(df[category], df["OFF Gait Speed"])
        axes[i].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                         fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16, weight="bold")
    plt.tight_layout()
    plt.show()

def plot_on_gait_speed_vs_updrs(patient_dict, gait_speed_dict, title="On-Medication Gait Speed vs. UPDRS"):
    """
    Plots ON-medication gait speed against the patient's ON-medication UPDRS scores.
    """
    data = {
        "ON Gait Speed": [gait_speed_dict[patient_id][1] for patient_id in patient_dict.keys()],
        "UPDRS-II - walking (ON)": [patient_dict[patient_id][2] for patient_id in patient_dict.keys()],
        "UPDRS-III - walking (ON)": [patient_dict[patient_id][4] for patient_id in patient_dict.keys()],
        "UPDRS-II (ON)": [patient_dict[patient_id][6] for patient_id in patient_dict.keys()],
        "UPDRS-III (ON)": [patient_dict[patient_id][8] for patient_id in patient_dict.keys()]
    }

    df = pd.DataFrame(data)

    updrs_categories = [
        "UPDRS-II (ON)",
        "UPDRS-III (ON)",
        "UPDRS-II - walking (ON)",
        "UPDRS-III - walking (ON)"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, category in enumerate(updrs_categories):
        sns.regplot(x=df[category], y=df["ON Gait Speed"], ax=axes[i], scatter_kws={"s": 50},
                    line_kws={"color": "red"})
        axes[i].set_xlabel(category)
        axes[i].set_ylabel("ON Gait Speed")
        axes[i].set_title(f"{category} vs. Gait Speed")
        r, p_value = pearsonr(df[category], df["ON Gait Speed"])
        axes[i].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                         fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16, weight="bold")
    plt.tight_layout()
    plt.show()

def plot_both_on_off_gait_speed_vs_updrs(patient_dict, gait_speed_dict, title="On- and Off-Medication Gait Speed vs. UPDRS"):
    data = {
        "Gait Speed": [gait_speed_dict[patient_id][0] for patient_id in patient_dict.keys()] + [gait_speed_dict[patient_id][1] for patient_id in patient_dict.keys()],
        # include on and off medication UPDRS scores
        "UPDRS-II - walking": [patient_dict[patient_id][1] for patient_id in patient_dict.keys()] + [patient_dict[patient_id][2] for patient_id in patient_dict.keys()],
        "UPDRS-III - walking": [patient_dict[patient_id][3] for patient_id in patient_dict.keys()] + [patient_dict[patient_id][4] for patient_id in patient_dict.keys()],
        "UPDRS-II": [patient_dict[patient_id][5] for patient_id in patient_dict.keys()] + [patient_dict[patient_id][6] for patient_id in patient_dict.keys()],
        "UPDRS-III": [patient_dict[patient_id][7] for patient_id in patient_dict.keys()] + [patient_dict[patient_id][8] for patient_id in patient_dict.keys()]
    }

    df = pd.DataFrame(data)

    updrs_categories = [
        "UPDRS-II",
        "UPDRS-III",
        "UPDRS-II - walking",
        "UPDRS-III - walking"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, category in enumerate(updrs_categories):
        sns.regplot(x=df[category], y=df["Gait Speed"], ax=axes[i], scatter_kws={"s": 50},
                    line_kws={"color": "red"})
        axes[i].set_xlabel(category)
        axes[i].set_ylabel("Gait Speed")
        axes[i].set_title(f"{category} vs. Gait Speed")
        r, p_value = pearsonr(df[category], df["Gait Speed"])
        axes[i].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                         fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16, weight="bold")
    plt.tight_layout()
    plt.show()

def plot_all_gait_speed_vs_updrs(patient_dict, gait_speed_dict):
    """
    Plots all three graphs: change in gait speed vs UPDRS, off-medication gait speed vs UPDRS,
    and on-medication gait speed vs UPDRS.
    """
    plot_gait_speed_vs_updrs(patient_dict, gait_speed_dict, title="Change in Gait Speed vs. Change in UPDRS Scores")
    plot_off_gait_speed_vs_updrs(patient_dict, gait_speed_dict, title="Off-Medication Gait Speed vs. UPDRS")
    plot_on_gait_speed_vs_updrs(patient_dict, gait_speed_dict, title="On-Medication Gait Speed vs. UPDRS")
    plot_both_on_off_gait_speed_vs_updrs(patient_dict, gait_speed_dict, title="On- and Off-Medication Gait Speed vs. UPDRS")

def plot_both_on_off_distance_vs_updrs(patient_dict, title="On- and Off-Distance to Healthy vs. UPDRS"):
    data = {
        "Distance to Healthy": [patient_dict[patient_id][0][0][0] for patient_id in patient_dict.keys()] + [patient_dict[patient_id][0][0][1] for patient_id in patient_dict.keys()],
        # include on and off medication UPDRS scores
        "UPDRS-II - walking": [patient_dict[patient_id][1] for patient_id in patient_dict.keys()] + [patient_dict[patient_id][2] for patient_id in patient_dict.keys()],
        "UPDRS-III - walking": [patient_dict[patient_id][3] for patient_id in patient_dict.keys()] + [patient_dict[patient_id][4] for patient_id in patient_dict.keys()],
        "UPDRS-II": [patient_dict[patient_id][5] for patient_id in patient_dict.keys()] + [patient_dict[patient_id][6] for patient_id in patient_dict.keys()],
        "UPDRS-III": [patient_dict[patient_id][7] for patient_id in patient_dict.keys()] + [patient_dict[patient_id][8] for patient_id in patient_dict.keys()]
    }

    df = pd.DataFrame(data)

    updrs_categories = [
        "UPDRS-II",
        "UPDRS-III",
        "UPDRS-II - walking",
        "UPDRS-III - walking"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, category in enumerate(updrs_categories):
        sns.regplot(x=df[category], y=df["Distance to Healthy"], ax=axes[i], scatter_kws={"s": 50},
                    line_kws={"color": "green"})
        axes[i].set_xlabel(category)
        axes[i].set_ylabel("Distance to Healthy")
        axes[i].set_title(f"{category} vs. Distance")
        r, p_value = pearsonr(df[category], df["Distance to Healthy"])
        axes[i].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                         fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()

from statsmodels.miscmodels.ordinal_model import OrderedModel

def plot_both_on_off_distance_vs_updrs_olr(patient_dict, title="On- and Off-Distance to Healthy vs. UPDRS"):
    data = {
        "Distance to Healthy": [patient_dict[pid][0][0][0] for pid in patient_dict] + [patient_dict[pid][0][0][1] for pid in patient_dict],
        "UPDRS-II - walking": [patient_dict[pid][1] for pid in patient_dict] + [patient_dict[pid][2] for pid in patient_dict],
        "UPDRS-III - walking": [patient_dict[pid][3] for pid in patient_dict] + [patient_dict[pid][4] for pid in patient_dict],
        "UPDRS-II": [patient_dict[pid][5] for pid in patient_dict] + [patient_dict[pid][6] for pid in patient_dict],
        "UPDRS-III": [patient_dict[pid][7] for pid in patient_dict] + [patient_dict[pid][8] for pid in patient_dict]
    }
    df = pd.DataFrame(data)

    updrs_categories = [
        "UPDRS-II",
        "UPDRS-III",
        "UPDRS-II - walking",
        "UPDRS-III - walking"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, category in enumerate(updrs_categories):
        ax = axes[i]
        # Prepare data
        df_sub = df[[category, "Distance to Healthy"]].dropna()
        df_sub["score"] = df_sub[category].astype(int)
        df_sub["distance"] = df_sub["Distance to Healthy"]

        # X and Y limits based on data only
        x_min, x_max = df_sub["distance"].min(), df_sub["distance"].max()
        y_min, y_max = df_sub["score"].min(), df_sub["score"].max()

        # Fit ordinal logistic regression (proportional odds)
        model = OrderedModel(
            df_sub["score"],
            df_sub[["distance"]],
            distr="logit"
        )
        result = model.fit(method="bfgs", disp=False)

        # Predict probabilities for each possible score across the distance range
        distance_range = np.linspace(x_min, x_max, 200)
        pred_df = pd.DataFrame({"distance": distance_range})
        pred_probs = result.predict(pred_df)

        # Plot: probability curves for each score (faint)
        color_palette = sns.color_palette("crest", n_colors=pred_probs.shape[1])
        for j in range(pred_probs.shape[1]):
            ax.plot(
                distance_range, pred_probs.iloc[:, j]*y_max,  # scale to same y-range
                label=f"Score {j}" if i == 0 else None,
                lw=1.2, color=color_palette[j], alpha=0.5, zorder=1
            )

        # Plot: expected value (bold line)
        expected = (pred_probs * np.arange(pred_probs.shape[1])).sum(axis=1)
        ax.plot(distance_range, expected, color="black", lw=2.5, label="Expected UPDRS", zorder=2)

        # Overlay: jittered data
        sns.stripplot(
            x=df_sub["distance"], y=df_sub["score"],
            size=6, color='grey', alpha=0.35, jitter=0.15, ax=ax, zorder=3
        )

        # Set axis limits for both raw and model outputs
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min - 0.3, y_max + 0.3)

        ax.set_xlabel("Distance to Healthy")
        ax.set_ylabel("UPDRS Score / Probability")
        ax.set_title(f"{category} vs. Distance (Ordinal Logistic)")
        if i == 0:
            ax.legend(title="UPDRS Score", loc="upper left", frameon=True)
        else:
            ax.get_legend().remove()

    plt.suptitle(title, fontsize=18, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show()

def lasso_leave4out_cv(data_dict, alpha=0.1):
    """
    Perform Lasso regression with Leave-4-Patients-Out CV.

    Args:
        data_dict (dict): {patient_id: [(off_mu, on_mu), UPDRS_III_walking_off, ...]}
        alpha (float): Regularization strength for Lasso.

    Returns:
        float: Mean Pearson correlation across folds.
    """
    # Extract patient IDs, features (off_mu), and targets (UPDRS-III walking OFF)
    patient_ids = np.array(list(data_dict.keys()))
    X = np.array([data_dict[pid][0][0] for pid in patient_ids])  # off_mu
    y = np.array([data_dict[pid][3] for pid in patient_ids])  # UPDRS-III walking OFF

    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Create 5-fold Leave-4-Patients-Out split
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    correlations = []

    for train_idx, test_idx in kf.split(patient_ids):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Fit Lasso regression
        model = Lasso(alpha=alpha)
        model.fit(X_train, y_train)

        # Predict and evaluate
        y_pred = model.predict(X_test)
        corr, _ = pearsonr(y_test, y_pred)
        correlations.append(corr)

    return np.mean(correlations)


# def leave_one_out_linear_regression(mu_dict, data_dict):
#     patient_ids = np.array(list(data_dict.keys()))
#     mu = np.array([mu_dict[pid][0] for pid in patient_ids] + [mu_dict[pid][1] for pid in patient_ids])
#     updrs = np.array([data_dict[pid][3] for pid in patient_ids] + [data_dict[pid][4] for pid in patient_ids]) # UPDRS-III walking
#
#
#     n_samples = mu.shape[0]
#     y_true = []
#     y_pred = []
#
#     for i in range(n_samples):
#         # Split data
#         X_train = np.delete(mu, i, axis=0)
#         y_train = np.delete(updrs, i, axis=0)
#         X_test = mu[i].reshape(1, -1)
#         y_test = updrs[i]
#
#         # Fit linear regression
#         model = LinearRegression()
#         model.fit(X_train, y_train)
#
#         # Predict left-out sample
#         y_hat = model.predict(X_test)[0]
#
#         y_true.append(y_test)
#         y_pred.append(y_hat)
#
#     y_true = np.array(y_true)
#     y_pred = np.array(y_pred)
#
#     return y_true, y_pred

def leave_one_out_linear_regression_and_plot(mu_dict, data_dict, title="LOSO Linear Regression Mu → UPDRS", clip=False):
    patient_ids = np.array(list(data_dict.keys()))

    # Stack ON and OFF mus
    mu = np.array(
        [mu_dict[pid][0] for pid in patient_ids] + [mu_dict[pid][1] for pid in patient_ids])  # (N_samples, 20)

    # Prepare UPDRS categories and associated indices in your data_dict
    updrs_categories = {
        "UPDRS-II": [5, 6], # UPDRS-II OFF and ON
        "UPDRS-III": [7, 8], # UPDRS-III OFF and ON
        "UPDRS-II - walking": [1, 2], # UPDRS-II walking OFF and ON
        "UPDRS-III - walking": [3, 4] # UPDRS-III walking OFF and ON
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for idx, (category_name, updrs_indices) in enumerate(updrs_categories.items()):
        # Stack ON and OFF UPDRS scores for this category
        updrs = np.array([data_dict[pid][updrs_indices[0]] for pid in patient_ids] +
                         [data_dict[pid][updrs_indices[1]] for pid in patient_ids])

        n_samples = mu.shape[0]
        y_true = []
        y_pred = []

        # Leave-one-out cross-validation
        for i in range(n_samples):
            X_train = np.delete(mu, i, axis=0)
            y_train = np.delete(updrs, i, axis=0)
            X_test = mu[i].reshape(1, -1)
            y_test = updrs[i]

            model = LinearRegression()
            model.fit(X_train, y_train)

            y_hat = model.predict(X_test)[0]

            y_true.append(y_test)
            y_pred.append(y_hat)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # cap the predicted score at a min of 0
        if clip:
            y_pred = np.clip(y_pred, 0, None)

        # Now plot like your preferred style
        sns.regplot(x=y_true, y=y_pred, ax=axes[idx], scatter_kws={"s": 50},
                    line_kws={"color": "green"})
        axes[idx].set_xlabel(f"True {category_name}")
        axes[idx].set_ylabel(f"Predicted {category_name}")
        axes[idx].set_title(f"LOSO Regression: {category_name}")

        # Calculate r and p
        r, p_value = pearsonr(y_true, y_pred)
        axes[idx].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                           fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()

def leave_one_out_predict_change(mu_dict, data_dict, title="Predicting Change in UPDRS"):
    patient_ids = np.array(list(data_dict.keys()))

    # Exclude patients without both pre/post
    excluded_ids = {'SUB04', 'SUB23', 'SUB25', 'SUB26'}
    patient_ids = np.array([pid for pid in patient_ids if pid not in excluded_ids])

    # Prepare latent deltas
    mu_pre = np.array([mu_dict[pid][0] for pid in patient_ids])
    mu_post = np.array([mu_dict[pid][1] for pid in patient_ids])
    delta_mu = mu_pre - mu_post

    updrs_categories = {
        "UPDRS-II": [5, 6],  # OFF, ON
        "UPDRS-III": [7, 8],
        "UPDRS-II - walking": [1, 2],
        "UPDRS-III - walking": [3, 4]
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for idx, (category_name, [pre_idx, post_idx]) in enumerate(updrs_categories.items()):
        # Get change in UPDRS
        updrs_pre = np.array([data_dict[pid][pre_idx] for pid in patient_ids])
        updrs_post = np.array([data_dict[pid][post_idx] for pid in patient_ids])
        delta_updrs = updrs_pre - updrs_post

        y_true = []
        y_pred = []

        for i in range(len(patient_ids)):
            # LOSO split
            X_train = np.delete(delta_mu, i, axis=0)
            y_train = np.delete(delta_updrs, i, axis=0)
            X_test = delta_mu[i].reshape(1, -1)

            model = LinearRegression()
            model.fit(X_train, y_train)
            pred = model.predict(X_test)[0]

            y_true.append(delta_updrs[i])
            y_pred.append(pred)

        # Convert to arrays
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # Plotting
        sns.regplot(x=y_true, y=y_pred, ax=axes[idx], scatter_kws={"s": 50},
                    line_kws={"color": "green"})
        axes[idx].set_xlabel(f"True Δ {category_name} (Functional Improvement)")
        axes[idx].set_ylabel(f"Predicted Δ {category_name}")
        axes[idx].set_title(f"Direct Regression on Δ {category_name}")

        r, p_value = pearsonr(y_true, y_pred)
        axes[idx].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                           fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()

def leave_one_out_linear_regression_and_plot_OFF(mu_dict, data_dict, title="LOSO Linear Regression Mu → UPDRS (OFF)"):
    patient_ids = np.array(list(data_dict.keys()))

    # Stack ON and OFF mus
    mu = np.array(
        [mu_dict[pid][0] for pid in patient_ids])  # (N_samples, 20)

    # Prepare UPDRS categories and associated indices in your data_dict
    updrs_categories = {
        "UPDRS-II": [5], # UPDRS-II OFF
        "UPDRS-III": [7], # UPDRS-III OFF
        "UPDRS-II - walking": [1], # UPDRS-II walking OFF
        "UPDRS-III - walking": [3] # UPDRS-III walking OFF
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for idx, (category_name, updrs_indices) in enumerate(updrs_categories.items()):
        # Stack ON and OFF UPDRS scores for this category
        updrs = np.array([data_dict[pid][updrs_indices[0]] for pid in patient_ids])

        n_samples = mu.shape[0]
        y_true = []
        y_pred = []

        # Leave-one-out cross-validation
        for i in range(n_samples):
            X_train = np.delete(mu, i, axis=0)
            y_train = np.delete(updrs, i, axis=0)
            X_test = mu[i].reshape(1, -1)
            y_test = updrs[i]

            model = LinearRegression()
            model.fit(X_train, y_train)

            y_hat = model.predict(X_test)[0]

            y_true.append(y_test)
            y_pred.append(y_hat)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # Now plot like your preferred style
        sns.regplot(x=y_true, y=y_pred, ax=axes[idx], scatter_kws={"s": 50},
                    line_kws={"color": "green"})
        axes[idx].set_xlabel(f"True {category_name}")
        axes[idx].set_ylabel(f"Predicted {category_name}")
        axes[idx].set_title(f"LOSO Regression: {category_name}")

        # Calculate r and p
        r, p_value = pearsonr(y_true, y_pred)
        axes[idx].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                           fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()

def leave_one_out_linear_regression_and_plot_ON(mu_dict, data_dict, title="LOSO Linear Regression Mu → UPDRS (ON)"):
    patient_ids = np.array(list(data_dict.keys()))

    # Stack ON and OFF mus
    mu = np.array([mu_dict[pid][1] for pid in patient_ids])  # (N_samples, 20)

    # Prepare UPDRS categories and associated indices in your data_dict
    updrs_categories = {
        "UPDRS-II": [6], # UPDRS-II ON
        "UPDRS-III": [8], # UPDRS-III ON
        "UPDRS-II - walking": [2], # UPDRS-II walking ON
        "UPDRS-III - walking": [4] # UPDRS-III walking ON
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for idx, (category_name, updrs_indices) in enumerate(updrs_categories.items()):
        # Stack ON and OFF UPDRS scores for this category
        updrs = np.array([data_dict[pid][updrs_indices[0]] for pid in patient_ids])

        n_samples = mu.shape[0]
        y_true = []
        y_pred = []

        # Leave-one-out cross-validation
        for i in range(n_samples):
            X_train = np.delete(mu, i, axis=0)
            y_train = np.delete(updrs, i, axis=0)
            X_test = mu[i].reshape(1, -1)
            y_test = updrs[i]

            model = LinearRegression()
            model.fit(X_train, y_train)

            y_hat = model.predict(X_test)[0]

            y_true.append(y_test)
            y_pred.append(y_hat)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # Now plot like your preferred style
        sns.regplot(x=y_true, y=y_pred, ax=axes[idx], scatter_kws={"s": 50},
                    line_kws={"color": "green"})
        axes[idx].set_xlabel(f"True {category_name}")
        axes[idx].set_ylabel(f"Predicted {category_name}")
        axes[idx].set_title(f"LOSO Regression: {category_name}")

        # Calculate r and p
        r, p_value = pearsonr(y_true, y_pred)
        axes[idx].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                           fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()