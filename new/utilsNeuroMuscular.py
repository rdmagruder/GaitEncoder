import torch
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import scipy.stats as stats


# Get the average mu values for each healthy patient
# Get average mu values for on and off medication states per patient
from collections import defaultdict
import torch
import numpy as np

def get_NM_mu_values(vae, data_loader, device):
    vae.eval()
    healthy_values = defaultdict(list)
    FSHD_values = defaultdict(list)
    DM_values = defaultdict(list)

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features)

        for i in range(len(metadata)):
            patient_id = metadata[i]['patientId']
            gait_speed = metadata[i]['gait_speed']

            if metadata[i]['subjectTags'] == '[\'healthy\']':
                healthy_values[patient_id].append((mu[i].cpu().numpy(), gait_speed))
            elif metadata[i]['subjectTags'] == '[\'FSHD\']':
                FSHD_values[patient_id].append((mu[i].cpu().numpy(), gait_speed))
            elif metadata[i]['subjectTags'] == '[\'DM\']':
                DM_values[patient_id].append((mu[i].cpu().numpy(), gait_speed))

    def compute_avg(values_dict):
        """Compute mean of mu and gait speed for each patient."""
        return {
            patient_id: {
                "mu": np.mean([x[0] for x in values], axis=0),
                "gait_speed": np.mean([x[1] for x in values])
            }
            for patient_id, values in values_dict.items()
        }

    healthy_avg = compute_avg(healthy_values)
    FSHD_avg = compute_avg(FSHD_values)
    DM_avg = compute_avg(DM_values)

    return healthy_avg, FSHD_avg, DM_avg


# Get average mu values for a healthy control group
def get_all_healthy_mu_values(vae, data_loader, device):
    vae.eval()
    healthy_mu_values = []

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features)

        for i in range(len(metadata)):
            if metadata[i]['subjectTags'] == '[\'healthy\']' and 65 > metadata[i]['age'] >= 18:
                healthy_mu_values.append(mu[i].cpu().numpy())

    return np.mean(healthy_mu_values, axis=0)


def calculate_distance_to_healthy(healthy_mu, mu_dict):
    distance_to_healthy = {}
    for patient_id, values in mu_dict.items():
        mu = values["mu"]  # Extract the mu values
        gait_speed = values["gait_speed"]  # Extract the gait speed
        distance_to_healthy[patient_id] = {
            "distance": np.linalg.norm(mu - healthy_mu),
            "avg_gait_speed": gait_speed
        }
    return distance_to_healthy


def plot_NM_vs_metric(healthy_dict, FSHD_dict, DM_dict, path_to_metadata_csv, metric="Deviation from Mean Unimpaired"):
    metadata = pd.read_csv(path_to_metadata_csv)
    metadata = metadata.drop_duplicates(subset="ID", keep="first").set_index("ID")

    # Convert dictionaries to DataFrame
    data = []
    for patient_id, values in healthy_dict.items():
        data.append(["Healthy", values["distance"], values["avg_gait_speed"], metadata.loc[patient_id, "tft_tug"]])
    for patient_id, values in FSHD_dict.items():
        data.append(["FSHD", values["distance"], values["avg_gait_speed"], metadata.loc[patient_id, "tft_tug"]])
    for patient_id, values in DM_dict.items():
        data.append(["DM", values["distance"], values["avg_gait_speed"], metadata.loc[patient_id, "tft_tug"]])

    df_melted = pd.DataFrame(data, columns=["Condition", "Deviation from Mean Unimpaired", "Gait Speed", "TFT TUG"])

    # Compute summary stats
    summary = df_melted.groupby("Condition")[metric].agg(["mean", "std", "count"]).reset_index()
    summary["SE"] = summary["std"] / np.sqrt(summary["count"])

    # Ensure correct ordering of conditions
    condition_order = ["Healthy", "FSHD", "DM"]
    summary = summary.set_index("Condition").loc[condition_order].reset_index()

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 8))
    for _, row in summary.iterrows():
        condition = row["Condition"]
        x = condition_order.index(condition)
        y = row["mean"]
        std = row["std"]
        ax.plot([x, x], [y - std, y + std], color='black', linewidth=3)
        ax.plot([x - .15, x + .15], [y, y], color='black', linewidth=3)

    # Strip plot
    sns.stripplot(x="Condition", y=metric, data=df_melted, jitter=0.1, alpha=0.6, hue="Condition",
                  palette=["blue", "red", "green"], ax=ax, dodge=False, order=condition_order)

    if metric == "Deviation from Mean Unimpaired":
        title = "Gait Impairment"
    else:
        title = metric
    # Labels and formatting
    ax.set_title(f"{title} from Muscular Dystrophies", fontsize=24)
    ax.set_ylabel(f"{metric}", fontsize=24)
    ax.set_xlabel(None)
    ax.set_xticks(range(3))
    ax.set_xticklabels(condition_order)
    ax.set_xlim(-0.3, 2.3)
    ax.grid(False, axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='y', which='major', labelsize=20)
    ax.tick_params(axis='x', which='major', labelsize=24)

    # Perform one-sided t-tests: Healthy vs FSHD and Healthy vs DM
    healthy_values = df_melted[df_melted["Condition"] == "Healthy"][metric]
    FSHD_values = df_melted[df_melted["Condition"] == "FSHD"][metric]
    DM_values = df_melted[df_melted["Condition"] == "DM"][metric]

    if metric == "Gait Speed":
        alternative = 'greater'
    else:
        alternative = 'less'

    # Healthy vs FSHD
    t_stat_healthy_FSHD, p_val_healthy_FSHD = stats.ttest_ind(healthy_values, FSHD_values, alternative=alternative)
    print()
    print(f"Statistics for {metric}:")
    print(f"Healthy: {summary.loc[0, 'mean']:.2f} +/- {summary.loc[0, 'SE']:.2f}")
    print(f"FSHD: {summary.loc[1, 'mean']:.2f} +/- {summary.loc[1, 'SE']:.2f}")
    print(f"DM: {summary.loc[2, 'mean']:.2f} +/- {summary.loc[2, 'SE']:.2f}")

    print("Healthy vs FSHD:")
    print(f"t-value: {t_stat_healthy_FSHD:.4f}, p-value: {p_val_healthy_FSHD:.4f}")
    print("Significant:", p_val_healthy_FSHD < 0.05)
    # Healthy vs DM
    t_stat_healthy_DM, p_val_healthy_DM = stats.ttest_ind(healthy_values, DM_values, alternative=alternative)
    print("Healthy vs DM:")
    print(f"t-value: {t_stat_healthy_DM:.4f}, p-value: {p_val_healthy_DM:.4f}")
    print("Significant:", p_val_healthy_DM < 0.05)

    # Add significance bars
    y_max = df_melted[metric].max()
    y_offset = y_max * 0.05  # Offset for bars

    if p_val_healthy_FSHD < 0.05:
        ax.text(0.5, y_max *1.03, "*", ha='center', va='bottom', fontweight='bold', fontsize=24)
        ax.plot([0, 1], [y_max *1.05, y_max *1.05], color='black', lw=3)

    if p_val_healthy_DM < 0.05:
        ax.text(1, y_max *1.07, "*", ha='center', va='bottom', fontweight='bold', fontsize=24)
        ax.plot([0, 2], [y_max * 1.09, y_max *1.09], color='black', lw=3)

    plt.show()


    return fig



def plot_TFT_vs_distances(healthy_dict, FSHD_dict, DM_dict, path_to_metadata_csv,
                          title="GIS Across Muscular Dystrophies"):
    metadata = pd.read_csv(path_to_metadata_csv)
    metadata = metadata.drop_duplicates(subset="ID", keep="first").set_index("ID")

    # Convert dictionaries to DataFrame
    data = []
    for patient_id, values in healthy_dict.items():
        data.append(["Healthy", values["distance"], metadata.loc[patient_id, "tft_tug"]])
    for patient_id, values in FSHD_dict.items():
        data.append(["FSHD", values["distance"], metadata.loc[patient_id, "tft_tug"]])
    for patient_id, values in DM_dict.items():
        data.append(["DM", values["distance"], metadata.loc[patient_id, "tft_tug"]])

    df_melted = pd.DataFrame(data, columns=["Condition", "Distance", "tft_tug"])

    # Scatterplot of tug vs distance
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.scatterplot(data=df_melted, x="tft_tug", y="Distance", hue="Condition", palette=["blue", "red", "green"], ax=ax)
    ax.set_title(title)
    ax.set_ylabel("Gait Impairment Score (GIS)")
    ax.set_xlabel("TFT TUG (s)")
    ax.grid(False, axis='y')
    ax.grid(False, axis='x')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.show()
