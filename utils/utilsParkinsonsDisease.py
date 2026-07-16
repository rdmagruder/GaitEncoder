import torch
import numpy as np
from collections import defaultdict
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score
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
import utilsModels as uModels
#import the F function from torch as F
import torch.nn.functional as F
import time
import gc
import random
import os
import copy
from statsmodels.miscmodels.ordinal_model import OrderedModel
import re
from statsmodels.stats.multitest import multipletests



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
    """
    Returns a dict where each key is the base patient ID (no _on or _off),
    and each value is a tuple: (list of OFF mus or [], list of ON mus or []).
    """
    from collections import defaultdict
    import torch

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

            if metadata[i]['prepost'].lower() == 'off':
                off_mu_values[patient_id].append(mu_i)
            else:
                on_mu_values[patient_id].append(mu_i)

    # Union of all patients
    all_patients = set(off_mu_values.keys()).union(on_mu_values.keys())

    return {
        pid: (
            off_mu_values.get(pid, []),
            on_mu_values.get(pid, [])
        )
        for pid in all_patients
    }


def get_prepost_mu_strides_as_flat_dict(vae, data_loader, device):
    """
    Returns a dict with keys like '12345_OFF' and '12345_ON',
    each containing a list of stride-level μ vectors.
    This is compatible with patient_dict that separates ON/OFF by key.
    """
    vae.eval()
    mu_by_condition = defaultdict(list)

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            base_id = metadata[i]['patientId']
            condition = metadata[i]['prepost'].lower()  # should be 'on' or 'off'
            full_id = f"{base_id}_{condition.upper()}"  # e.g., '12345_ON'
            mu_by_condition[full_id].append(mu[i].cpu().numpy())

    return dict(mu_by_condition)

def get_avg_mu_by_condition(vae, data_loader, device):
    """
    Returns a dict with keys like '12345_OFF' and '12345_ON',
    where each value is the average μ vector across all strides
    for that patient-condition.
    """
    from collections import defaultdict
    import numpy as np

    vae.eval()
    mu_by_condition = defaultdict(list)

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            base_id = metadata[i]['patientId']
            condition = metadata[i]['prepost'].lower()  # 'on' or 'off'
            full_id = f"{base_id}_{condition.upper()}"  # e.g., '12345_ON'
            mu_by_condition[full_id].append(mu[i].cpu().numpy())

    # Compute average μ per condition
    avg_mu_dict = {
        pid_cond: np.mean(mu_list, axis=0)
        for pid_cond, mu_list in mu_by_condition.items()
        if len(mu_list) > 0
    }

    return avg_mu_dict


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

def add_metadata_separate_updrs_v2(patient_dict, file_path):
    """
    Returns a new dict with keys like 'SUB01_on' and 'SUB01_off'.
    Each contains [distance_to_healthy, UPDRS-II-walking, UPDRS-III-walking, UPDRS-II, UPDRS-III]
    Handles missing values (e.g. '-') by inserting None.
    """
    metadata_PD = pd.read_excel(file_path)
    metadata_PD['ID'] = metadata_PD['ID'].astype(str)

    new_patient_dict = {}

    for base_id, (off_distances, on_distances) in patient_dict.items():
        patient_meta = metadata_PD[metadata_PD['ID'] == str(base_id)]

        if patient_meta.empty:
            print(f"Warning: No metadata found for patient {base_id}")
            continue

        # Utility to safely extract and convert UPDRS values
        def get_val(key):
            try:
                val = patient_meta[key].values[0]
                if isinstance(val, str) and val.strip() == '-':
                    return None
                if pd.isna(val):
                    return None
                return int(val)
            except:
                return None

        # Assign ON condition
        if on_distances:
            new_patient_dict[f"{base_id}_on"] = [
                on_distances,  # distances to healthy (list of stride-level)
                get_val('ON - UPDRS-II - walking'),
                get_val('ON - UPDRS-III - walking'),
                get_val('ON - UPDRS-II'),
                get_val('ON - UPDRS-III')
            ]

        # Assign OFF condition
        if off_distances:
            new_patient_dict[f"{base_id}_off"] = [
                off_distances,
                get_val('OFF - UPDRS-II - walking'),
                get_val('OFF - UPDRS-III - walking'),
                get_val('OFF - UPDRS-II'),
                get_val('OFF - UPDRS-III')
            ]

    return new_patient_dict

def add_metadata_to_mu_dict(mu_dict, file_path):
    """
    Takes in a dict where keys are base patient IDs and values are (off_mu_list, on_mu_list).
    Returns a new dict with keys like 'SUB01_on' and 'SUB01_off'.
    Each contains [mu_list, UPDRS-II-walking, UPDRS-III-walking, UPDRS-II, UPDRS-III]
    Handles missing values (e.g. '-') by inserting None.
    """
    import pandas as pd

    metadata_PD = pd.read_excel(file_path)
    metadata_PD['ID'] = metadata_PD['ID'].astype(str)

    new_patient_dict = {}

    for base_id, (off_mu_list, on_mu_list) in mu_dict.items():
        patient_meta = metadata_PD[metadata_PD['ID'] == str(base_id)]

        if patient_meta.empty:
            print(f"Warning: No metadata found for patient {base_id}")
            continue

        # Utility to safely extract and convert UPDRS values
        def get_val(key):
            try:
                val = patient_meta[key].values[0]
                if isinstance(val, str) and val.strip() == '-':
                    return None
                if pd.isna(val):
                    return None
                return int(val)
            except:
                return None

        # Assign ON condition
        if on_mu_list:
            new_patient_dict[f"{base_id}_on"] = [
                on_mu_list,  # list of μ vectors
                get_val('ON - UPDRS-II - walking'),
                get_val('ON - UPDRS-III - walking'),
                get_val('ON - UPDRS-II'),
                get_val('ON - UPDRS-III')
            ]

        # Assign OFF condition
        if off_mu_list:
            new_patient_dict[f"{base_id}_off"] = [
                off_mu_list,
                get_val('OFF - UPDRS-II - walking'),
                get_val('OFF - UPDRS-III - walking'),
                get_val('OFF - UPDRS-II'),
                get_val('OFF - UPDRS-III')
            ]

    return new_patient_dict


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

def plot_off_distance_vs_updrs_v2(patient_dict, title="Off-Distance to Healthy vs. Off-Medication UPDRS"):
    """
    Plots the OFF-medication UPDRS scores against the OFF-medication distance to healthy.
    Expects patient_dict keys like 'SUB01_off' and values formatted as:
        [distances, UPDRS-II walking, UPDRS-III walking, UPDRS-II, UPDRS-III]
    """
    # Only include 'off' condition entries
    data = {
        "OFF Distance to Healthy": [],
        "UPDRS-II - walking (OFF)": [],
        "UPDRS-III - walking (OFF)": [],
        "UPDRS-II (OFF)": [],
        "UPDRS-III (OFF)": []
    }

    for patient_id, values in patient_dict.items():
        if not patient_id.endswith("_off"):
            continue

        distances = values[0]
        if distances is None:
            continue

        avg_distance = np.mean(distances)
        data["OFF Distance to Healthy"].append(avg_distance)
        data["UPDRS-II - walking (OFF)"].append(values[1])
        data["UPDRS-III - walking (OFF)"].append(values[2])
        data["UPDRS-II (OFF)"].append(values[3])
        data["UPDRS-III (OFF)"].append(values[4])

    df = pd.DataFrame(data).dropna()

    updrs_categories = [
        "UPDRS-II (OFF)",
        "UPDRS-III (OFF)",
        "UPDRS-II - walking (OFF)",
        "UPDRS-III - walking (OFF)"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, category in enumerate(updrs_categories):
        sns.regplot(
            x=df[category],
            y=df["OFF Distance to Healthy"],
            ax=axes[i],
            scatter_kws={"s": 50},
            line_kws={"color": "green"}
        )
        axes[i].set_xlabel(category)
        axes[i].set_ylabel("OFF Distance to Healthy")
        axes[i].set_title(f"{category} vs. Distance")

        r, p_value = pearsonr(df[category], df["OFF Distance to Healthy"])
        axes[i].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                         fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16, weight="bold")
    plt.tight_layout()
    plt.show()

# plot the on distance vs UPDRS scores v2
def plot_on_distance_vs_updrs_v2(patient_dict, title="On-Distance to Healthy vs. On-Medication UPDRS"):
    """
    Plots the ON-medication UPDRS scores against the ON-medication distance to healthy.
    Expects patient_dict keys like 'SUB01_on' and values formatted as:
        [distances, UPDRS-II walking, UPDRS-III walking, UPDRS-II, UPDRS-III]
    """
    # Only include 'on' condition entries
    data = {
        "ON Distance to Healthy": [],
        "UPDRS-II - walking (ON)": [],
        "UPDRS-III - walking (ON)": [],
        "UPDRS-II (ON)": [],
        "UPDRS-III (ON)": []
    }

    for patient_id, values in patient_dict.items():
        if not patient_id.endswith("_on"):
            continue

        distances = values[0]
        if distances is None:
            continue

        avg_distance = np.mean(distances)
        data["ON Distance to Healthy"].append(avg_distance)
        data["UPDRS-II - walking (ON)"].append(values[1])
        data["UPDRS-III - walking (ON)"].append(values[2])
        data["UPDRS-II (ON)"].append(values[3])
        data["UPDRS-III (ON)"].append(values[4])

    df = pd.DataFrame(data).dropna()

    updrs_categories = [
        "UPDRS-II (ON)",
        "UPDRS-III (ON)",
        "UPDRS-II - walking (ON)",
        "UPDRS-III - walking (ON)"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, category in enumerate(updrs_categories):
        sns.regplot(
            x=df[category],
            y=df["ON Distance to Healthy"],
            ax=axes[i],
            scatter_kws={"s": 50},
            line_kws={"color": "green"}
        )
        axes[i].set_xlabel(category)
        axes[i].set_ylabel("ON Distance to Healthy")
        axes[i].set_title(f"{category} vs. Distance")

        r, p_value = pearsonr(df[category], df["ON Distance to Healthy"])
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

# plot both on and off distance vs updrs v2
def plot_both_on_off_distance_vs_updrs_v2(patient_dict, title="Distance to Healthy vs. UPDRS (ON + OFF Combined)"):
    # Initialize combined lists
    data = {
        "Distance to Healthy": [],
        "UPDRS-II - walking": [],
        "UPDRS-III - walking": [],
        "UPDRS-II": [],
        "UPDRS-III": []
    }

    for patient_id, values in patient_dict.items():
        distances = values[0]
        if distances is None:
            continue
        avg_distance = np.mean(distances)

        # Add ON or OFF data — doesn't matter for this plot
        data["Distance to Healthy"].append(avg_distance)
        data["UPDRS-II - walking"].append(values[1])
        data["UPDRS-III - walking"].append(values[2])
        data["UPDRS-II"].append(values[3])
        data["UPDRS-III"].append(values[4])

    df = pd.DataFrame(data).dropna()

    updrs_categories = [
        "UPDRS-II",
        "UPDRS-III",
        "UPDRS-II - walking",
        "UPDRS-III - walking"
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    if len(updrs_categories) == 1:
        axes = [axes]  # if only 1 plot

    for i, category in enumerate(updrs_categories):
        sns.regplot(
            x=df[category],
            y=df["Distance to Healthy"],
            ax=axes.flat[i],
            scatter_kws={"s": 50},
            line_kws={"color": "green"}
        )
        axes.flat[i].set_xlabel(category)
        axes.flat[i].set_ylabel("Distance to Healthy")
        axes.flat[i].set_title(f"{category} vs. Distance")

        r, p_value = pearsonr(df[category], df["Distance to Healthy"])
        axes.flat[i].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                         fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=16, weight="bold")
    plt.tight_layout()
    plt.show()

def plot_updrs_iii_on_off_both(patient_dict, title="Distance to Healthy vs. UPDRS-III (ON, OFF, Both)"):
    def extract_data(suffix=None):
        distances, updrs_iii = [], []
        for pid, values in patient_dict.items():
            if suffix and not pid.endswith(suffix):
                continue
            if values[0] is None or values[4] is None:
                continue
            avg_distance = np.mean(values[0])
            distances.append(avg_distance)
            updrs_iii.append(values[4])  # UPDRS-III (suffix will label it later)
        return pd.DataFrame({
            "Distance to Healthy": distances,
            "UPDRS-III": updrs_iii
        }).dropna()

    # Extract ON, OFF, and BOTH (all)
    df_on = extract_data("_on")
    df_off = extract_data("_off")
    df_both = extract_data(None)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)

    for ax, df, label in zip(
        axes,
        [df_off, df_on, df_both],
        ["OFF Medication", "ON Medication", "Combined"]
    ):
        if len(df) < 2:
            ax.text(0.5, 0.5, "Not enough data", ha="center", va="center", transform=ax.transAxes, fontsize=14)
            ax.set_title(label, fontsize=14)
            ax.set_xlabel("UPDRS-III")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            if ax == axes[0]:
                ax.set_ylabel("Distance to Healthy")
            continue

        sns.regplot(
            x="UPDRS-III", y="Distance to Healthy", data=df,
            ax=ax, scatter_kws={"s": 50, "color": "blue", "alpha": 1},
            line_kws={"color": "black"}
        )
        r, p = pearsonr(df["UPDRS-III"], df["Distance to Healthy"])
        ax.annotate(f"r = {r:.2f}\np = {p:.3f}", xy=(0.05, 1), xycoords="axes fraction",
                    fontsize=12)
        # ax.set_title(label, fontsize=14)
        ax.set_xlabel("UPDRS-III")
        if ax == axes[0]:
            ax.set_ylabel("Distance to Healthy")
        else:
            ax.set_ylabel("")

    sns.despine(top=True, right=True)
    plt.suptitle(title, fontsize=16, weight="bold", y=1.05)
    plt.tight_layout()
    # save figure as svg
    plt.savefig("updrs_iii_on_off_both.svg", format="svg", bbox_inches="tight", dpi=300)
    plt.show()

def plot_LOSO_distance_vs_updrs(patient_dict, title="LOSO: Distance to Healthy vs. UPDRS"):
    # set random seeds for reproducibility
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Build dataframe
    records = []
    for patient_id, values in patient_dict.items():
        distances = values[0]
        if distances is None:
            continue
        avg_distance = np.mean(distances)
        records.append({
            "subject": patient_id,
            "Distance to Healthy": avg_distance,
            "UPDRS-II - walking": values[1],
            "UPDRS-III - walking": values[2],
            "UPDRS-II": values[3],
            "UPDRS-III": values[4]
        })

    df = pd.DataFrame(records).dropna()

    updrs_categories = [
        "UPDRS-II",
        "UPDRS-III",
        "UPDRS-II - walking",
        "UPDRS-III - walking"
    ]

    # ---- compute r,p per category first (so we can FDR across the 4 tests)
    results = {}  # category -> dict(r=..., p=..., n=...)
    for category in updrs_categories:
        y_true_all = []
        y_pred_all = []

        for pid in df["subject"].unique():
            df_train = df[df["subject"] != pid]
            df_test = df[df["subject"] == pid]
            if df_test.empty:
                continue

            X_train = df_train[["Distance to Healthy"]].values
            y_train = df_train[category].values
            X_test = df_test[["Distance to Healthy"]].values
            y_test = df_test[category].values

            model = LinearRegression()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            y_true_all.extend(y_test)
            y_pred_all.extend(y_pred)

        y_true_all = np.array(y_true_all, dtype=float)
        y_pred_all = np.array(y_pred_all, dtype=float)

        # guard (pearsonr needs at least 2 points and non-constant input)
        if len(y_true_all) < 2 or np.std(y_true_all) == 0 or np.std(y_pred_all) == 0:
            r, p = np.nan, np.nan
        else:
            r, p = pearsonr(y_true_all, y_pred_all)

        results[category] = {
            "r": r,
            "p": p,
            "n": len(y_true_all),
            "y_true": y_true_all,
            "y_pred": y_pred_all
        }

    # ---- FDR across the 4 categories within this function
    p_raw = np.array([results[c]["p"] for c in updrs_categories], dtype=float)
    valid = np.isfinite(p_raw)
    p_fdr = np.full_like(p_raw, np.nan, dtype=float)

    if valid.sum() > 0:
        _, p_adj, _, _ = multipletests(p_raw[valid], alpha=0.05, method="fdr_bh")
        p_fdr[valid] = p_adj

    # attach adjusted p-values back
    for c, p_adj in zip(updrs_categories, p_fdr):
        results[c]["p_fdr"] = p_adj

    # ---- print summary
    print("\nLOSO (Distance→UPDRS): Pearson r between true and predicted (aggregated over folds)")
    for c in updrs_categories:
        r = results[c]["r"]
        p = results[c]["p"]
        pf = results[c]["p_fdr"]
        n = results[c]["n"]
        print(f"  {c:18s}: r = {r: .3f}, p = {p: .4g}, p_FDR = {pf: .4g}, n = {n}")

    # ---- plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, category in enumerate(updrs_categories):
        y_true_all = results[category]["y_true"]
        y_pred_all = results[category]["y_pred"]
        r = results[category]["r"]
        p = results[category]["p"]
        p_adj = results[category]["p_fdr"]

        sns.regplot(
            x=y_true_all, y=y_pred_all, ax=axes[i],
            scatter_kws={"s": 50}, line_kws={"color": "green"}
        )
        axes[i].set_xlabel(f"True {category}")
        axes[i].set_ylabel("Predicted")
        axes[i].set_title(
            f"{category} LOSO Regression\n"
            f"r = {r:.2f}, p = {p:.3f}, p_FDR = {p_adj:.3f}"
        )

    plt.suptitle(title, fontsize=16, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show()


def regress_mu_to_updrs_multivariate_LOSO(patient_dict, title="LOSO: Multivariate Regression μ → UPDRS"):
    # set random seeds for reproducibility
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Extract data
    records = []
    for patient_id, values in patient_dict.items():
        mu_list = values[0]
        if mu_list is None:
            continue
        avg_mu = np.mean(mu_list, axis=0)
        records.append({
            "subject": patient_id,
            "mu": avg_mu,
            "UPDRS-II - walking": values[1],
            "UPDRS-III - walking": values[2],
            "UPDRS-II": values[3],
            "UPDRS-III": values[4]
        })

    df = pd.DataFrame(records).dropna()

    mu_dim = len(df["mu"][0])
    mu_cols = [f"mu_{i}" for i in range(mu_dim)]
    mu_df = pd.DataFrame(df["mu"].tolist(), columns=mu_cols)
    df = pd.concat([df.drop(columns=["mu"]), mu_df], axis=1)

    updrs_targets = ["UPDRS-II", "UPDRS-III", "UPDRS-II - walking", "UPDRS-III - walking"]

    # ---- compute r,p per target first (so we can FDR across the 4 tests)
    results = {}  # target -> dict(r=..., p=..., n=...)
    for target in updrs_targets:
        y_true_all = []
        y_pred_all = []

        for pid in df["subject"].unique():
            df_train = df[df["subject"] != pid]
            df_test = df[df["subject"] == pid]
            if df_test.empty:
                continue

            X_train = df_train[mu_cols].values
            y_train = df_train[target].values
            X_test = df_test[mu_cols].values
            y_test = df_test[target].values

            model = LinearRegression()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            y_true_all.extend(y_test)
            y_pred_all.extend(y_pred)

        y_true_all = np.array(y_true_all, dtype=float)
        y_pred_all = np.array(y_pred_all, dtype=float)

        if len(y_true_all) < 2 or np.std(y_true_all) == 0 or np.std(y_pred_all) == 0:
            r, p = np.nan, np.nan
        else:
            r, p = pearsonr(y_true_all, y_pred_all)

        results[target] = {
            "r": r,
            "p": p,
            "n": len(y_true_all),
            "y_true": y_true_all,
            "y_pred": y_pred_all
        }

    # ---- FDR across the 4 targets within this function
    p_raw = np.array([results[t]["p"] for t in updrs_targets], dtype=float)
    valid = np.isfinite(p_raw)
    p_fdr = np.full_like(p_raw, np.nan, dtype=float)

    if valid.sum() > 0:
        _, p_adj, _, _ = multipletests(p_raw[valid], alpha=0.05, method="fdr_bh")
        p_fdr[valid] = p_adj

    for t, p_adj in zip(updrs_targets, p_fdr):
        results[t]["p_fdr"] = p_adj

    # ---- print summary
    print("\nLOSO (μ→UPDRS): Pearson r between true and predicted (aggregated over folds)")
    for t in updrs_targets:
        r = results[t]["r"]
        p = results[t]["p"]
        pf = results[t]["p_fdr"]
        n = results[t]["n"]
        print(f"  {t:18s}: r = {r: .3f}, p = {p: .4g}, p_FDR = {pf: .4g}, n = {n}")

    # ---- plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for i, target in enumerate(updrs_targets):
        y_true_all = results[target]["y_true"]
        y_pred_all = results[target]["y_pred"]
        r = results[target]["r"]
        p = results[target]["p"]
        p_adj = results[target]["p_fdr"]

        sns.regplot(
            x=y_true_all, y=y_pred_all, ax=axes[i],
            scatter_kws={"s": 50}, line_kws={"color": "green"}
        )
        axes[i].set_xlabel(f"True {target}")
        axes[i].set_ylabel(f"Predicted {target}")
        axes[i].set_title(
            f"{target} LOSO Regression\n"
            f"r = {r:.2f}, p = {p:.3f}, p_FDR = {p_adj:.3f}"
        )

    plt.suptitle(title, fontsize=18, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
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
    return fig


def olr_classification_DMU(patient_dict, title="LOSO OLR: Distance to Healthy vs. UPDRS"):

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Build dataframe
    records = []
    for patient_id, values in patient_dict.items():
        distances = values[0]
        if distances is None:
            continue
        avg_distance = np.mean(distances)

        records.append({
            "subject": patient_id,
            "Distance to Healthy": avg_distance,
            "UPDRS-II - walking": values[1],
            "UPDRS-III - walking": values[2]
        })

    df = pd.DataFrame(records).dropna()

    updrs_categories = [
        "UPDRS-II - walking",
        "UPDRS-III - walking"
    ]

    fig, axes = plt.subplots(1, len(updrs_categories), figsize=(14, 6))
    axes = np.array(axes).flatten()

    for i, category in enumerate(updrs_categories):
        ax = axes[i]

        df_sub = df[["subject", "Distance to Healthy", category]].dropna()
        df_sub = df_sub.rename(columns={"Distance to Healthy": "distance", category: "score"})
        df_sub["score"] = df_sub["score"].astype(int)

        y_true_all = []
        y_pred_all = []

        for pid in df_sub["subject"].unique():
            df_train = df_sub[df_sub["subject"] != pid]
            df_test = df_sub[df_sub["subject"] == pid]

            if df_test.empty:
                continue

            model = OrderedModel(
                df_train["score"],
                df_train[["distance"]],
                distr="logit"
            )
            res = model.fit(method="bfgs", disp=False)

            probs = res.model.predict(res.params, exog=df_test[["distance"]])
            preds = np.argmax(probs, axis=1)

            y_true_all.extend(df_test["score"])
            y_pred_all.extend(preds)

        y_true_all = np.array(y_true_all)
        y_pred_all = np.array(y_pred_all)
        balanced_acc = balanced_accuracy_score(y_true_all, y_pred_all)

        # Plot
        sns.stripplot(x=y_true_all, y=y_pred_all, ax=ax, size=6, alpha=0.5, jitter=0.2, color="dodgerblue")
        ax.plot([min(y_true_all), max(y_true_all)], [min(y_true_all), max(y_true_all)], 'k--', lw=2)
        ax.set_xlabel(f"True {category}")
        ax.set_ylabel(f"Predicted {category}")
        ax.set_title(f"LOSO Ordinal Logistic: {category}")
        ax.annotate(f"Balanced Acc = {balanced_acc:.2f}",
                    xy=(0.05, 0.85), xycoords="axes fraction",
                    fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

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



from sklearn.linear_model import LogisticRegression

def olr_classification_mu(patient_dict, title="LOSO OLR: Avg μ vs. UPDRS"):

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Build dataframe
    records = []
    for patient_id, values in patient_dict.items():
        mu_list = values[0]
        if mu_list is None or len(mu_list) == 0:
            continue
        avg_mu = np.mean(mu_list, axis=0)

        records.append({
            "subject": patient_id,
            "mu": avg_mu,
            "UPDRS-II - walking": values[1],
            "UPDRS-III - walking": values[2]
        })

    # Expand μ vector into individual columns
    df = pd.DataFrame(records).dropna()
    mu_dim = len(df.iloc[0]["mu"])
    mu_cols = [f"mu_{i}" for i in range(mu_dim)]
    mu_df = pd.DataFrame(df["mu"].tolist(), columns=mu_cols)
    df = pd.concat([df.drop(columns=["mu"]), mu_df], axis=1)

    updrs_categories = [
        "UPDRS-II - walking",
        "UPDRS-III - walking"
    ]

    fig, axes = plt.subplots(1, len(updrs_categories), figsize=(14, 6))
    axes = np.array(axes).flatten()

    for i, category in enumerate(updrs_categories):
        ax = axes[i]

        df_sub = df[["subject", category] + mu_cols].dropna()
        df_sub = df_sub.rename(columns={category: "score"})
        df_sub["score"] = df_sub["score"].astype(int)

        y_true_all = []
        y_pred_all = []

        for pid in df_sub["subject"].unique():
            df_train = df_sub[df_sub["subject"] != pid]
            df_test = df_sub[df_sub["subject"] == pid]

            if df_test.empty:
                continue

            model = OrderedModel(
                df_train["score"],
                df_train[mu_cols],
                distr="logit"
            )
            res = model.fit(method="bfgs", disp=False)

            probs = res.model.predict(res.params, exog=df_test[mu_cols])
            preds = np.argmax(probs, axis=1)

            y_true_all.extend(df_test["score"])
            y_pred_all.extend(preds)

        y_true_all = np.array(y_true_all)
        y_pred_all = np.array(y_pred_all)
        balanced_acc = balanced_accuracy_score(y_true_all, y_pred_all)

        # Plot
        sns.stripplot(x=y_true_all, y=y_pred_all, ax=ax, size=6, alpha=0.5, jitter=0.2, color="dodgerblue")
        ax.plot([min(y_true_all), max(y_true_all)], [min(y_true_all), max(y_true_all)], 'k--', lw=2)
        ax.set_xlabel(f"True {category}")
        ax.set_ylabel(f"Predicted {category}")
        ax.set_title(f"LOSO Ordinal Logistic: {category}")
        ax.annotate(f"Balanced Acc = {balanced_acc:.2f}",
                    xy=(0.05, 0.85), xycoords="axes fraction",
                    fontsize=12, bbox=dict(facecolor="white", alpha=0.6))

    plt.suptitle(title, fontsize=18, weight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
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


def fine_tune_PD_LOSO(vae, classifier, train_loader, val_loader, device, num_epochs, scale_cache, save_path, delta=1, use_class_loss=False, class_mapping=None, UPDRS="II"):
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    PD_metadata_file = r"C:\Users\MoBL2\DATA\CleanedStrides\Boari_PD\Metadata.xlsx"
    pd_metadata = pd.read_excel(PD_metadata_file)
    with torch.no_grad():
        for batch in val_loader:
            data, metadata, mask = batch['features'].float().to(device), batch['metadata'], batch['mask'].to(device)
            actual_gs = torch.tensor([m['gait_speed'] for m in metadata], dtype=torch.float32).to(device)

            # get class labels from PD_metadata column of 'ON - UPDRS-II - walking' or 'OFF - UPDRS-II - walking' based on patient ID ending
            class_labels = []
            for m in metadata:
                patient_id = m['patientId'].replace('PD_', '')
                base_id = patient_id.split('_')[0]
                condition = 'ON' if m['prepost'] == 'on' else 'OFF'
                updrs_key = f"{condition} - UPDRS-{UPDRS} - walking"

                try:
                    updrs_score = pd_metadata.loc[pd_metadata['ID'] == base_id, updrs_key].values[0]
                    if updrs_score == '-' or pd.isna(updrs_score):
                        class_labels.append(None)  # mark invalid
                    else:
                        class_labels.append(int(updrs_score))  # safe cast
                except (IndexError, ValueError):
                    class_labels.append(None)

    # train only if there is not already a saved model
    if  os.path.exists(save_path) and os.path.exists(save_path.replace('.pth', '_classifier.pth')):
        vae.load_state_dict(torch.load(save_path, weights_only=True))
        classifier.load_state_dict(torch.load(save_path.replace('.pth', '_classifier.pth'), weights_only=True))
    else:

        for param in vae.parameters():
            param.requires_grad = False

        for name, param in vae.encoder.named_parameters():
            if "fc_mu" in name or "fc_log_var" in name:
                param.requires_grad = True

        for i, layer in enumerate(vae.decoder.layers[:4]):
            for param in layer.parameters():
                param.requires_grad = True

        # trainable_params = list(classifier.parameters()) + [p for p in vae.parameters() if p.requires_grad]
        # optimizer = torch.optim.Adam(trainable_params, lr=7e-5, weight_decay=1e-6)
        classifier_params = list(classifier.parameters())
        decoder_finetune_params = [p for i, layer in enumerate(vae.decoder.layers[:4]) for p in layer.parameters() if
                                   p.requires_grad]
        encoder_params = [p for name, p in vae.encoder.named_parameters() if
                          ("fc_mu" in name or "fc_log_var" in name) and p.requires_grad]

        # Optimizer with differential learning rates
        optimizer = torch.optim.Adam([
            {'params': classifier_params, 'lr': 1e-3},
            {'params': decoder_finetune_params, 'lr': 1e-5},
            {'params': encoder_params, 'lr': 1e-5}
        ], weight_decay=1e-6)


        best_val_loss = np.inf
        epoch_saved = 0
        train_losses, val_losses = [], []
        recon_losses, kl_losses, gs_losses, class_losses = [], [], [], []
        start_time = time.perf_counter()

        for epoch in range(num_epochs):
            vae.train()
            classifier.train()
            train_loss = 0

            for batch in train_loader:
                data, metadata, mask = batch['features'].float().to(device), batch['metadata'], batch['mask'].to(device)
                actual_gs = torch.tensor([m['gait_speed'] for m in metadata], dtype=torch.float32).to(device)

                # get class labels from PD_metadata column of 'ON - UPDRS-II - walking' or 'OFF - UPDRS-II - walking' based on patient ID ending
                class_labels = []
                valid_labels = {0, 1, 2, 3, 4}

                for m in metadata:
                    patient_id = m['patientId'].replace('PD_', '')
                    base_id = patient_id.split('_')[0]
                    condition = 'ON' if m['prepost'] == 'on' else 'OFF'
                    updrs_key = f"{condition} - UPDRS-{UPDRS} - walking"

                    try:
                        updrs_score = pd_metadata.loc[pd_metadata['ID'] == base_id, updrs_key].values[0]
                        if updrs_score == '-' or pd.isna(updrs_score):
                            class_labels.append(None)  # mark invalid
                        else:
                            class_labels.append(int(updrs_score))  # safe cast
                    except (IndexError, ValueError):
                        class_labels.append(None)  # missing patient or invalid format

                # Convert class_labels: keep valid entries (0–4), skip '-'
                valid_mask = [lbl in valid_labels for lbl in class_labels]
                valid_indices = torch.tensor(valid_mask, dtype=torch.bool)

                # Replace invalid with dummy value (won’t be used)
                cleaned_labels = [lbl if lbl in valid_labels else 0 for lbl in class_labels]
                class_labels_tensor = torch.tensor(cleaned_labels, dtype=torch.long).to(device)

                # Forward pass
                optimizer.zero_grad()
                x_recon, z, mu, log_var, pred_gait_speed = vae(data)
                class_logits = classifier(mu)

                # Classification loss on only valid labels
                if valid_indices.sum() > 0:
                    class_loss = F.cross_entropy(class_logits[valid_indices], class_labels_tensor[valid_indices]) * delta
                else:
                    class_loss = torch.tensor(0.0, device=device)

                # VAE loss
                vae_loss, _ = uModels.loss_function(x_recon, data, mu, log_var, pred_gait_speed, actual_gs, mask,
                                                    scale_cache)

                # Combine and update
                total_loss = vae_loss + class_loss
                total_loss.backward()
                optimizer.step()
                train_loss += total_loss.item()

            train_losses.append(train_loss / len(train_loader))


            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1}, Train Loss: {train_losses[-1]:.4f}")



            gc.collect()
            torch.cuda.empty_cache()
        best_model = vae.state_dict()
        torch.save(best_model, save_path)
        best_classifier = classifier.state_dict()
        torch.save(best_classifier, save_path.replace('.pth', '_classifier.pth'))

        loss_dict = {
            'recon_loss': recon_losses,
            'kl_loss': kl_losses,
            'gs_loss': gs_losses,
            'class_loss': class_losses
        }

        end_time = time.perf_counter()
        print(f"Fine-tuning completed in {(end_time - start_time) / 60:.2f} minutes.")

        # load the best model
        vae.load_state_dict(best_model)
    vae.eval()
    classifier.eval()
    # The val loader has one patient with mutliple samples, so use the classifier to vote for the class
    val_class_preds = []
    val_class_labels = []
    with torch.no_grad():
        for batch in val_loader:
            data, metadata, mask = batch['features'].float().to(device), batch['metadata'], batch['mask'].to(device)
            actual_gs = torch.tensor([m['gait_speed'] for m in metadata], dtype=torch.float32).to(device)

            # get class labels from PD_metadata column of 'ON - UPDRS-II - walking' or 'OFF - UPDRS-II - walking' based on patient ID ending
            class_labels = []
            for m in metadata:
                patient_id = m['patientId']
                # remove 'PD_' prefix
                base_id = patient_id.split('_')[0]  # Extract ID before _ON/_OFF
                condition = 'ON' if m['prepost'] == 'on' else 'OFF'
                updrs_key = f"{condition} - UPDRS-{UPDRS} - walking"
                updrs_score = pd_metadata.loc[pd_metadata['ID'] == base_id, updrs_key].values[0]
                class_labels.append(updrs_score)

            class_labels = torch.tensor(class_labels, dtype=torch.float32).to(device)

            x_recon, z, mu, log_var, pred_gait_speed = vae(data, use_reparam=False)
            class_logits = classifier(mu)
            class_preds = torch.argmax(class_logits, dim=1)

            val_class_preds.extend(class_preds.cpu().numpy())
            val_class_labels.extend(class_labels.cpu().numpy())
    val_class_preds = np.array(val_class_preds, dtype=int)
    val_class_labels = np.array(val_class_labels, dtype=int)

    if len(val_class_labels) > 0:
        final_pred = np.bincount(val_class_preds).argmax()
        final_label = np.bincount(val_class_labels).argmax()
        print(f"Validation Class Prediction: {final_pred}, True Label: {final_label}")
    else:
        final_pred = -1
        final_label = -1
        print("Validation skipped: no valid UPDRS labels found.")

    return final_pred, final_label

def fine_tune_PD_LOSO_regression(vae, regressor, train_loader, val_loader, device, num_epochs, scale_cache, save_path, delta=1, UPDRS="II"):
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if UPDRS == "II":
        updrs_min, updrs_max = 0, 13
    elif UPDRS == "III":
        updrs_min, updrs_max = 2, 61
    else:
        raise ValueError(f"Unsupported UPDRS type: {UPDRS}. Supported types are 'II' and 'III'.")

    PD_metadata_file = r"C:\Users\MoBL2\DATA\CleanedStrides\Boari_PD\Metadata.xlsx"
    pd_metadata = pd.read_excel(PD_metadata_file)
    with torch.no_grad():
        for batch in val_loader:
            data, metadata, mask = batch['features'].float().to(device), batch['metadata'], batch['mask'].to(device)
            actual_gs = torch.tensor([m['gait_speed'] for m in metadata], dtype=torch.float32).to(device)

            # get class labels from PD_metadata column of 'ON - UPDRS-II - walking' or 'OFF - UPDRS-II - walking' based on patient ID ending
            class_labels = []
            for m in metadata:
                patient_id = m['patientId'].replace('PD_', '')
                base_id = patient_id.split('_')[0]
                condition = 'ON' if m['prepost'] == 'on' else 'OFF'
                updrs_key = f"{condition} - UPDRS-{UPDRS}"

                try:
                    updrs_score = pd_metadata.loc[pd_metadata['ID'] == base_id, updrs_key].values[0]
                    if updrs_score == '-' or pd.isna(updrs_score):
                        class_labels.append(None)  # mark invalid
                    else:
                        class_labels.append(int(updrs_score))  # safe cast
                except (IndexError, ValueError):
                    class_labels.append(None)


    if os.path.exists(save_path) and os.path.exists(save_path.replace('.pth', '_regressor.pth')):
        vae.load_state_dict(torch.load(save_path, weights_only=True))
        regressor.load_state_dict(torch.load(save_path.replace('.pth', '_regressor.pth'), weights_only=True))
    else:
        for param in vae.parameters():
            param.requires_grad = False

        for name, param in vae.encoder.named_parameters():
            if "fc_mu" in name or "fc_log_var" in name:
                param.requires_grad = True

        for i, layer in enumerate(vae.decoder.layers[:4]):
            for param in layer.parameters():
                param.requires_grad = True

        # optimizer = torch.optim.Adam(
        #     list(regressor.parameters()) + [p for p in vae.parameters() if p.requires_grad],
        #     lr=3e-5, weight_decay=1e-6
        # )
        regressor_params = list(regressor.parameters())
        decoder_finetune_params = [p for i, layer in enumerate(vae.decoder.layers[:4]) for p in layer.parameters() if
                                   p.requires_grad]
        encoder_params = [p for name, p in vae.encoder.named_parameters() if
                          ("fc_mu" in name or "fc_log_var" in name) and p.requires_grad]

        optimizer = torch.optim.Adam([
            {'params': regressor_params, 'lr': 1e-3},  # higher LR for new head
            {'params': decoder_finetune_params, 'lr': 1e-5},  # lower LR for decoder
            {'params': encoder_params, 'lr': 1e-5},  # lower LR for encoder μ/logvar
        ], weight_decay=1e-6)

        best_val_loss = np.inf
        train_losses = []

        for epoch in range(num_epochs):
            vae.train()
            regressor.train()
            total_loss = 0

            for batch in train_loader:
                data, metadata, mask = batch['features'].float().to(device), batch['metadata'], batch['mask'].to(device)
                actual_gs = torch.tensor([m['gait_speed'] for m in metadata], dtype=torch.float32).to(device)

                updrs_scores = []

                for m in metadata:
                    patient_id = m['patientId'].replace('PD_', '')
                    base_id = patient_id.split('_')[0]
                    condition = 'ON' if m['prepost'] == 'on' else 'OFF'
                    updrs_key = f"{condition} - UPDRS-{UPDRS}"

                    try:
                        updrs_score = pd_metadata.loc[pd_metadata['ID'] == base_id, updrs_key].values[0]
                        if updrs_score == '-' or pd.isna(updrs_score):
                            updrs_scores.append(None)  # mark invalid
                        else:
                            updrs_scores.append(int(updrs_score))  # safe cast
                    except (IndexError, ValueError):
                        updrs_scores.append(None)  # missing patient or invalid format
                valid_mask = [s is not None for s in updrs_scores]

                if not any(valid_mask):
                    continue

                updrs_tensor = torch.tensor([s if s is not None else 0.0 for s in updrs_scores], dtype=torch.float32).to(device)
                updrs_tensor = (updrs_tensor - updrs_min) / (updrs_max - updrs_min)  # Normalize UPDRS scores

                optimizer.zero_grad()
                x_recon, z, mu, log_var, pred_gait_speed = vae(data)
                pred_updrs = regressor(mu).squeeze()

                # MSE loss for valid UPDRS
                loss_mse = F.mse_loss(pred_updrs[valid_mask], updrs_tensor[valid_mask]) * delta
                vae_loss, _ = uModels.loss_function(x_recon, data, mu, log_var, pred_gait_speed, actual_gs, mask, scale_cache)
                total = vae_loss + loss_mse

                total.backward()
                optimizer.step()
                total_loss += total.item()

            train_losses.append(total_loss / len(train_loader))

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}, Train Loss: {train_losses[-1]:.4f}")

        torch.save(vae.state_dict(), save_path)
        torch.save(regressor.state_dict(), save_path.replace('.pth', '_regressor.pth'))
        print("Fine-tuning complete.")

    # Evaluation
    vae.eval()
    regressor.eval()
    val_preds = []
    val_labels = []

    with torch.no_grad():
        for batch in val_loader:
            data, metadata, mask = batch['features'].float().to(device), batch['metadata'], batch['mask'].to(device)
            actual_gs = torch.tensor([m['gait_speed'] for m in metadata], dtype=torch.float32).to(device)
            updrs_scores = []
            for m in metadata:
                patient_id = m['patientId'].replace('PD_', '')
                base_id = patient_id.split('_')[0]
                condition = 'ON' if m['prepost'] == 'on' else 'OFF'
                updrs_key = f"{condition} - UPDRS-{UPDRS}"

                try:
                    updrs_score = pd_metadata.loc[pd_metadata['ID'] == base_id, updrs_key].values[0]
                    if updrs_score == '-' or pd.isna(updrs_score):
                        updrs_scores.append(None)  # mark invalid
                    else:
                        updrs_scores.append(int(updrs_score))  # safe cast
                except (IndexError, ValueError):
                    updrs_scores.append(None)
            valid_mask = [s is not None for s in updrs_scores]

            if not any(valid_mask):
                continue

            updrs_tensor = torch.tensor([s if s is not None else 0.0 for s in updrs_scores], dtype=torch.float32).to(device)

            _, _, mu, _, _ = vae(data, use_reparam=False)
            pred_updrs = regressor(mu).squeeze()
            # unnormalize UPDRS predictions
            pred_updrs = pred_updrs * (updrs_max - updrs_min) + updrs_min

            val_preds.extend(pred_updrs[valid_mask].cpu().numpy())
            val_labels.extend(updrs_tensor[valid_mask].cpu().numpy())

    if len(val_labels) > 0:
        avg_pred = np.mean(val_preds)
        avg_true = np.mean(val_labels)
        print(f"Validation UPDRS (Predicted): {avg_pred:.2f}, True: {avg_true:.2f}")
    else:
        avg_pred = avg_true = -1
        print("Validation skipped: no valid UPDRS labels found.")

    return avg_pred, avg_true

def plot_updrs_bar_and_loso_regression(patient_dict, save_path="UPDRS_Comparison_LOSO2.svg"):
    """
    Creates a 2-panel figure:
    - Left: Bar plot comparing DMU vs μ for UPDRS-II and UPDRS-III correlation.
    - Right: Leave-one-subject-out regression (only UPDRS-III) from μ → UPDRS.
    """
    # ========== Bar Plot Data ==========
    bar_data = {
        'Features': ['DMU', 'DMU', 'mu', 'mu'],
        'UPDRS': ['UPDRS-II', 'UPDRS-III', 'UPDRS-II', 'UPDRS-III'],
        'Correlation': [0.37, 0.43, 0.63, 0.65]
    }
    bar_df = pd.DataFrame(bar_data)

    # ========== Extract UPDRS and μ ==========
    records = []
    for patient_id, values in patient_dict.items():
        mu_list = values[0]
        if mu_list is None:
            continue
        avg_mu = np.mean(mu_list, axis=0)
        records.append({
            "subject": patient_id,
            "mu": avg_mu,
            "UPDRS-III": values[4]
        })

    df = pd.DataFrame(records).dropna()
    mu_dim = len(df["mu"][0])
    mu_cols = [f"mu_{i}" for i in range(mu_dim)]
    mu_df = pd.DataFrame(df["mu"].tolist(), columns=mu_cols)
    df = pd.concat([df.drop(columns=["mu"]), mu_df], axis=1)

    # ========== LOSO Regression (UPDRS-III only) ==========
    y_true_all = []
    y_pred_all = []

    for pid in df["subject"].unique():
        df_train = df[df["subject"] != pid]
        df_test = df[df["subject"] == pid]
        if df_test.empty:
            continue

        X_train = df_train[mu_cols].values
        y_train = df_train["UPDRS-III"].values
        X_test = df_test[mu_cols].values
        y_test = df_test["UPDRS-III"].values

        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)

    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)
    r, p = pearsonr(y_true_all, y_pred_all)

    # ========== Plot Figure ==========
    sns.reset_defaults()
    plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.5), dpi=300)

    # Bar Plot
    sns.barplot(data=bar_df, x='UPDRS', y='Correlation', hue='Features',
                palette=['#2892D7', '#034C3C'], ax=ax1)
    for container in ax1.containers:
        for bar in container:
            height = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.015,
                f"{height:.2f}",
                ha='center',
                va='bottom',
                fontsize=8
            )
    ax1.set_ylabel('UPDRS Correlation Coefficient', fontsize=8)
    ax1.set_xlabel('')
    ax1.set_ylim(0, 0.8)
    ax1.legend(title='Features', loc='upper left', fontsize=8, title_fontsize=8)
    sns.despine(ax=ax1, trim=True, top=True, right=True, bottom=True)

    # LOSO Regression Plot
    sns.regplot(x=y_true_all, y=y_pred_all, ax=ax2,
                scatter_kws={"s": 30, "color": "#034C3C"}, line_kws={"color": "black"})
    ax2.set_xlabel("True UPDRS-III", fontsize=8)
    ax2.set_ylabel("Predicted UPDRS-III", fontsize=8)
    ax2.tick_params(labelsize=8)
    ax2.text(0.05, 0.95, f"r = {r:.2f}\np = {p:.4f}", transform=ax2.transAxes,
             fontsize=8, bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))

    sns.despine(ax=ax2, trim=False, top=True, right=True)

    plt.tight_layout()
    fig.savefig(save_path, format='svg', bbox_inches='tight', dpi=300)
    plt.show()

