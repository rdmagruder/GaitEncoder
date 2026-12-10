import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import scipy.stats as stats
import utilsTraining as uTraining
from collections import defaultdict
import torch
import numpy as np
import torch.nn.functional as F
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, confusion_matrix, classification_report, balanced_accuracy_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from scipy.stats import pearsonr
import copy
from utilsUniversalDatasets import makeSubsetLoaders, load_dataset, makeDataset_no_split_multiple
import os
import random
import json
from matplotlib.ticker import MaxNLocator

def get_NM_mu_values(vae, NM_loader, healthy_loader, device, add_meta=None):
    vae.eval()
    healthy_values = defaultdict(list)
    FSHD_values = defaultdict(list)
    DM_values = defaultdict(list)

    if add_meta is not None:
        parker_features_df = pd.read_csv(r'C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_NM\video_features.csv')
        parker_features_df['ID'] = parker_features_df['ID'].astype(str)  # Ensure ID is string

    for batch in NM_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            patient_id = metadata[i]['patientId']
            gait_speed = metadata[i]['gait_speed']

            if metadata[i]['subjectTags'] == '[\'healthy\']':
                healthy_values[patient_id].append((mu[i].cpu().numpy(), gait_speed))
            elif metadata[i]['subjectTags'] == '[\'FSHD\']':
                FSHD_values[patient_id].append((mu[i].cpu().numpy(), gait_speed))
            elif metadata[i]['subjectTags'] == '[\'DM\']':
                DM_values[patient_id].append((mu[i].cpu().numpy(), gait_speed))

    if healthy_loader is not None:
        for batch in healthy_loader:
            features, metadata = batch['features'], batch['metadata']
            features = features.to(device)

            with torch.no_grad():
                _, _, mu, _, _ = vae(features, use_reparam=False)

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

    if add_meta is not None:
        def add_parker_features(avg_dict):
            for patient_id in avg_dict.keys():
                # Select all rows for this patient ID
                rows = parker_features_df[parker_features_df['ID'] == patient_id]
                if not rows.empty:
                    # Take the mean of all feature rows for this patient (if multiple days)
                    parker_feats = rows.drop(columns=['ID', 'day']).mean(axis=0).values
                    avg_dict[patient_id]['parker_features'] = parker_feats
                else:
                    # If no features found, set to None or a vector of NaNs (depends on your preference)
                    avg_dict[patient_id]['parker_features'] = np.full(parker_features_df.shape[1] - 2, np.nan)
            return avg_dict

        def add_10mwt_features(avg_dict):
            # Get only the 10mwt columns (exclude 10mwrt, etc.)
            feature_cols = [col for col in parker_features_df.columns if col.startswith('10mwt')]
            for patient_id in avg_dict.keys():
                rows = parker_features_df[parker_features_df['ID'] == patient_id]
                if not rows.empty:
                    feats = rows[feature_cols].mean(axis=0).values
                    avg_dict[patient_id]['10mwt_features'] = feats
                else:
                    avg_dict[patient_id]['10mwt_features'] = np.full(len(feature_cols), np.nan)
            return avg_dict

        healthy_avg = add_parker_features(healthy_avg)
        FSHD_avg = add_parker_features(FSHD_avg)
        DM_avg = add_parker_features(DM_avg)

        healthy_avg = add_10mwt_features(healthy_avg)
        FSHD_avg = add_10mwt_features(FSHD_avg)
        DM_avg = add_10mwt_features(DM_avg)

    return healthy_avg, FSHD_avg, DM_avg


def get_NM_svd_values(components, NM_loader, healthy_loader, all_joints, desired_joints):
    joint_indices = [all_joints.index(joint) for joint in desired_joints]

    healthy_values = defaultdict(list)
    FSHD_values = defaultdict(list)
    DM_values = defaultdict(list)

    def process_batch(loader, values_dicts):
        for batch in loader:
            features, metadata = batch['features'], batch['metadata']
            features = features[:, :, joint_indices]  # Select desired joints

            # Flatten: (B, T, J) -> (B, T*J)
            flat_features = features.reshape(features.shape[0], -1)

            # Project onto components: (B, T*J) x (T*J, 15) -> (B, 15)
            projected = torch.matmul(flat_features, components)

            for i in range(len(metadata)):
                patient_id = metadata[i]['patientId']
                gait_speed = metadata[i]['gait_speed']
                tag = metadata[i]['subjectTags']

                vector = projected[i].cpu().numpy()

                if tag == '[\'healthy\']':
                    values_dicts['healthy'][patient_id].append((vector, gait_speed))
                elif tag == '[\'FSHD\']':
                    values_dicts['FSHD'][patient_id].append((vector, gait_speed))
                elif tag == '[\'DM\']':
                    values_dicts['DM'][patient_id].append((vector, gait_speed))

    # Process both datasets
    process_batch(NM_loader, {'healthy': healthy_values, 'FSHD': FSHD_values, 'DM': DM_values})
    process_batch(healthy_loader, {'healthy': healthy_values, 'FSHD': FSHD_values, 'DM': DM_values})

    def compute_avg(values_dict):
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



def calculate_distance_to_healthy(healthy_mu, mu_dict, normalized=True):
    distance_to_healthy = {}
    for patient_id, values in mu_dict.items():
        mu = values["mu"]  # Extract the mu values
        gait_speed = values["gait_speed"]  # Extract the gait speed
        if normalized:
            # Calculate the normalized Mahalanobis distance
            distance = uTraining.get_normalized_mahalanobis_distance(mu, healthy_mu)
        else:
            # Calculate the Mahalanobis distance
            distance = uTraining.get_mahalanobis_distance(mu, healthy_mu)
        distance_to_healthy[patient_id] = {
            # "distance": np.linalg.norm(mu - healthy_mu),
            "distance": distance,
            "avg_gait_speed": gait_speed
        }
    return distance_to_healthy



def plot_NM_vs_metric(healthy_dict, FSHD_dict, DM_dict, path_to_metadata_csv, metric="Deviation from Mean Unimpaired", method="VAE"):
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
    sns.stripplot(x="Condition", y=metric, data=df_melted, jitter=0.1, alpha=1, hue="Condition",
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
    ax.set_yticks(ax.get_yticks())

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
    # Effect size (Cohen's d)
    print("Effect size (Cohen's d):" + f" {(healthy_values.mean() - FSHD_values.mean()) / np.sqrt(((healthy_values.std() ** 2) + (FSHD_values.std() ** 2)) / 2):.4f}")

    # Healthy vs DM
    t_stat_healthy_DM, p_val_healthy_DM = stats.ttest_ind(healthy_values, DM_values, alternative=alternative)
    print("Healthy vs DM:")
    print(f"t-value: {t_stat_healthy_DM:.4f}, p-value: {p_val_healthy_DM:.4f}")
    print("Significant:", p_val_healthy_DM < 0.05)
    print("Effect size (Cohen's d):" + f" {(healthy_values.mean() - DM_values.mean()) / np.sqrt(((healthy_values.std() ** 2) + (DM_values.std() ** 2)) / 2):.4f}")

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

def plot_oneNM_vs_metric(healthy_dict, NM_dict, path_to_metadata_csv, metric="Deviation from Mean Unimpaired", method="VAE", tag="DM"):
    metadata = pd.read_csv(path_to_metadata_csv)
    metadata = metadata.drop_duplicates(subset="ID", keep="first").set_index("ID")

    # Convert dictionaries to DataFrame
    data = []
    for patient_id, values in healthy_dict.items():
        data.append(["Control", values["distance"], values["avg_gait_speed"], metadata.loc[patient_id, "tft_tug"]])
    for patient_id, values in NM_dict.items():
        data.append([tag, values["distance"], values["avg_gait_speed"], metadata.loc[patient_id, "tft_tug"]])

    df_melted = pd.DataFrame(data, columns=["Condition", "Deviation from Mean Unimpaired", "Gait Speed", "TFT TUG"])

    # Compute summary stats
    summary = df_melted.groupby("Condition")[metric].agg(["mean", "std", "count"]).reset_index()
    summary["SE"] = summary["std"] / np.sqrt(summary["count"])

    # Ensure correct ordering of conditions
    condition_order = ["Control", tag]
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
    sns.stripplot(x="Condition", y=metric, data=df_melted, jitter=0.1, alpha=1, hue="Condition",
                  palette=["#43d1ad", "#b4656f"], ax=ax, dodge=False, order=condition_order)

    if metric == "Deviation from Mean Unimpaired":
        title = "Gait Impairment"
    else:
        title = metric

    if tag == "DM":
        title = title + " of Myotonic Dystrophy"
    elif tag == "FSHD":
        title = title + " of FSHD"
    # Labels and formatting

    ax.set_title(f"Fine-tuned {title}", fontsize=24)
    ax.set_ylabel(f"{metric}", fontsize=24)
    ax.set_xlabel(None)
    ax.set_xticks(range(2))
    ax.set_xticklabels(condition_order)
    ax.set_xlim(-0.3, 1.3)
    ax.grid(False, axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='y', which='major', labelsize=20)
    ax.tick_params(axis='x', which='major', labelsize=24)

    y_max = np.ceil(df_melted[metric].max())
    ax.set_ylim(0, y_max)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    # Perform one-sided t-tests: Healthy vs FSHD and Healthy vs DM
    healthy_values = df_melted[df_melted["Condition"] == "Control"][metric]
    NM_values = df_melted[df_melted["Condition"] == tag][metric]

    if metric == "Gait Speed":
        alternative = 'greater'
    else:
        alternative = 'less'


    # Healthy vs DM
    t_stat_healthy_NM, p_val_healthy_NM = stats.ttest_ind(healthy_values, NM_values, alternative=alternative)
    print(f"Healthy vs {tag}:")
    print(f"Statistics for {metric}:")
    print(f"Healthy: {summary.loc[0, 'mean']:.2f} +/- {summary.loc[0, 'SE']:.2f}")
    print(f"{tag}: {summary.loc[1, 'mean']:.2f} +/- {summary.loc[1, 'SE']:.2f}")
    print(f"t-value: {t_stat_healthy_NM:.4f}, p-value: {p_val_healthy_NM:.4f}")
    print("Significant:", p_val_healthy_NM < 0.05)
    print("Effect size (Cohen's d):" + f" {(healthy_values.mean() - NM_values.mean()) / np.sqrt(((healthy_values.std() ** 2) + (NM_values.std() ** 2)) / 2):.4f}")

    # Add significance bars
    y_max = df_melted[metric].max()
    y_offset = y_max * 0.05  # Offset for bars

    if p_val_healthy_NM < 0.05:
        ax.text(0.5, y_max *1.03, "*", ha='center', va='bottom', fontweight='bold', fontsize=24)
        ax.plot([0, 1], [y_max *1.05, y_max *1.05], color='black', lw=3)

    plt.show()



    # Binary labels: 0 for Control, 1 for DM
    df_melted["Label"] = df_melted["Condition"].map({"Control": 0, tag: 1})
    X = df_melted["Deviation from Mean Unimpaired"].values
    y = df_melted["Label"].values

    # 1. Midpoint threshold between means
    mean_control = X[y == 0].mean()
    mean_nm = X[y == 1].mean()
    # threshold_mid = (mean_control + mean_nm) / 2
    threshold_mid = 1.57  # Set to 1.57 as per your request

    # Predict labels using threshold
    y_pred_mid = (X > threshold_mid).astype(int)
    balanced_acc_mid = balanced_accuracy_score(y, y_pred_mid)
    print(f"\n--- Midpoint Threshold Classification ---")
    print(f"Threshold: {threshold_mid:.4f}")
    print(f"Balanced Accuracy: {balanced_acc_mid:.4f}")

    # 2. Find optimal threshold that maximizes balanced accuracy
    thresholds = np.linspace(X.min(), X.max(), 1000)
    best_acc = 0
    best_thresh = None
    for t in thresholds:
        y_pred = (X > t).astype(int)
        acc = balanced_accuracy_score(y, y_pred)
        if acc > best_acc:
            best_acc = acc
            best_thresh = t

    print(f"\n--- Optimal Threshold Classification ---")
    print(f"Best Threshold: {best_thresh:.4f}")
    print(f"Best Balanced Accuracy: {best_acc:.4f}")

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

    df = pd.DataFrame(data, columns=["Condition", "Distance", "tft_tug"])

    # Fit linear regression

    fig, ax = plt.subplots(figsize=(8, 8))
    sns.scatterplot(data=df, x="tft_tug", y="Distance", hue="Condition",
                    palette=["blue", "red", "green"], ax=ax)

    X = df["tft_tug"].values
    y = df["Distance"].values
    r, p = pearsonr(X, y)

    # Plot regression line + 95% CI
    sns.regplot(x="tft_tug", y="Distance", data=df, scatter=False,
                ax=ax, line_kws={"color": "black"})

    # Annotate
    ax.annotate(f"r = {r:.2f}\np = {p:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                fontsize=12, bbox=dict(facecolor="white", alpha=1))

    # Labels and formatting
    ax.set_title(title)
    ax.set_xlabel("TFT TUG (s)")
    ax.set_ylabel("Gait Impairment Score (GIS)")
    sns.despine(trim=True)
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_TFT_vs_distances_nonLinear(healthy_dict, FSHD_dict, DM_dict, path_to_metadata_csv,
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

    # Polynomial regression (2nd order)
    X = df_melted["tft_tug"].values.reshape(-1, 1)
    y = df_melted["Distance"].values

    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(X)

    model = LinearRegression()
    model.fit(X_poly, y)
    y_pred = model.predict(X_poly)
    r2 = r2_score(y, y_pred)

    # Scatterplot with polynomial regression curve
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.scatterplot(data=df_melted, x="tft_tug", y="Distance", hue="Condition",
                    palette=["blue", "red", "green"], ax=ax)

    # Plot polynomial curve
    x_vals = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)
    x_vals_poly = poly.transform(x_vals)
    y_vals = model.predict(x_vals_poly)
    ax.plot(x_vals, y_vals, color='black', linestyle='--', label=f"Quadratic Fit: $R^2$ = {r2:.2f}")

    # Formatting
    ax.set_title(title)
    ax.set_ylabel("Gait Impairment Score (GIS)")
    ax.set_xlabel("TFT TUG (s)")
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend()

    plt.show()

def run_feature_svm_cv(subject_dicts, feature_key, label_map, class_names,
                       plot_title=None, return_balanced_acc=True):

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    X, y, pids = [], [], []

    # --- BUILD DATA WITH PID TRACKING ---
    for label_str, subj_dict in subject_dicts:
        for pid, sample in subj_dict.items():
            X.append(sample[feature_key])
            y.append(label_map[label_str])
            pids.append(pid)

    X = np.array(X)
    y = np.array(y)
    pids = np.array(pids)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    all_y_true, all_y_pred = [], []
    all_rows = []

    # --- CV LOOP ---
    for fold_idx, (train_index, test_index) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        pid_test = pids[test_index]

        clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

        # --- STORE PER-PID RESULTS ---
        for pid, yt, yp in zip(pid_test, y_test, y_pred):
            all_rows.append({
                "pid": pid,
                "fold": fold_idx,
                "y_true": int(yt),
                "y_pred": int(yp)
            })

    # --- CONFUSION MATRIX ---
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names
    )
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(plot_title or f'5-Fold CV Confusion Matrix: {feature_key}')
    sns.despine(trim=True)
    plt.tight_layout()
    plt.show()

    df_preds = pd.DataFrame(all_rows).sort_values(["fold", "pid"]).reset_index(drop=True)

    # --- RETURN ---
    if return_balanced_acc:
        score = balanced_accuracy_score(all_y_true, all_y_pred)
        return score, df_preds
    else:
        report = classification_report(all_y_true, all_y_pred, target_names=class_names, output_dict=True)
        acc = report['accuracy']
        f1_weighted = report['weighted avg']['f1-score']
        return acc, f1_weighted

def run_finetune_and_svm_on_mu(subject_dicts, label_map, class_names,
                               dataset_paths, joint_names,
                               vae, classifier, device,
                               numJoints, time_steps, num_epochs,
                               scale_cache, save_base_path, batch_size,
                               val_loader_OpenCap,
                               feature_key='mu', delta=1,
                               use_class_loss=False,
                               return_balanced_acc=True,
                               class_mapping=None,
                               reference_loader=None,
                               return_leftout_strides=False):
    """
    Fine-tunes a VAE+classifier per fold and evaluates a new SVM in the updated latent space (mu).

    When return_leftout_strides is set, also return one record per fold with the
    left-out subjects' stride embeddings and that fold model's reference cloud.
    The reference loader is the healthy cohort that is never in the test split.
    """

    def get_all_patient_ids(dataset_paths, joint_names):
        all_ids = set()
        for dataset_path in dataset_paths:
            patient_data = load_dataset(dataset_path, joint_names)  # {pid: {...}}
            all_ids.update(patient_data.keys())
        return list(all_ids)

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    X_all, y_all, ids_all = [], [], []
    for label_str, subj_dict in subject_dicts:
        for pid, sample in subj_dict.items():
            X_all.append(sample[feature_key])
            y_all.append(label_map[label_str])
            ids_all.append(pid)
    X_all, y_all, ids_all = np.array(X_all), np.array(y_all), np.array(ids_all)

    # Get ALL patient IDs available in the training corpora (analysis + extras)
    all_available_ids = set(get_all_patient_ids(dataset_paths, joint_names))

    if return_leftout_strides and reference_loader is None:
        raise ValueError("reference_loader is required when returning left-out stride embeddings.")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_y_true, all_y_pred = [], []

    muFT_rows = []  # Store rows for each fold
    fold_records = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
        print(f"\n=== Fold {fold_idx + 1} ===")

        # Validation set is the fold's analysis IDs
        val_ids = ids_all[val_idx].tolist()

        # Training set is EVERYONE except the fold's val IDs
        val_id_set = set(val_ids)
        train_ids = sorted([pid for pid in all_available_ids if pid not in val_id_set])
        train_id_set = set(train_ids)

        # Sanity checks (optional)
        if not train_ids:
            raise ValueError("No training IDs after exclusion of val_ids.")
        missing_val = [pid for pid in val_ids if pid not in all_available_ids]
        if missing_val:
            print(f"Warning: {len(missing_val)} val_ids not found in dataset_paths (e.g., {missing_val[:3]})")

        # Fine-tune VAE on this fold
        vae_copy = copy.deepcopy(vae)
        classifier_copy = copy.deepcopy(classifier)

        train_loader, val_loader, train_eval_loader, val_eval_loader = makeSubsetLoaders(
            dataset_paths, joint_names, train_ids, val_ids, batch_size
        )

        save_path = f"{save_base_path}_fold{fold_idx + 1}.pth"

        # train a new model if no saved model exists for this fold, and then load the saved model, regardless
        if not os.path.exists(save_path):
            print(f"Training new model for fold {fold_idx + 1}")
            uTraining.fine_tune_vae_save_best(
                vae_copy, classifier_copy, train_loader, val_loader,
                device, numJoints, time_steps, num_epochs,
                scale_cache, save_path, delta, use_class_loss=use_class_loss,
                class_mapping=class_mapping
            )
        vae_copy.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        vae_copy.eval()

        if return_leftout_strides:
            healthy_strides, fshd_strides, dm_strides = get_NM_mu_strides(
                vae_copy, val_eval_loader, None, device, add_meta=None
            )
            if "DM" in class_names and "FSHD" not in class_names:
                disease_strides = dm_strides
            elif "FSHD" in class_names and "DM" not in class_names:
                disease_strides = fshd_strides
            else:
                raise ValueError("Left-out DMU expects Healthy vs DM or Healthy vs FSHD.")
            fold_records.append({
                "fold": fold_idx + 1,
                "healthy_strides": {pid: list(entries) for pid, entries in healthy_strides.items()},
                "disease_strides": {pid: list(entries) for pid, entries in disease_strides.items()},
                "reference": uTraining.get_mu_values(vae_copy, reference_loader, device),
            })

        # Extract mu from fine-tuned model
        healthy_mu_FT_tr, FSHD_mu_FT_tr, DM_mu_FT_tr = get_NM_mu_values(
            vae_copy, train_eval_loader, None, device, add_meta=None
        )
        healthy_mu_FT_val, FSHD_mu_FT_val, DM_mu_FT_val = get_NM_mu_values(
            vae_copy, val_eval_loader, None, device, add_meta=None
        )

        # Build subject dicts for TRAIN and VAL, matching your class set
        if 'Healthy' in class_names and 'FSHD' in class_names and 'DM' in class_names:
            subject_dicts_FT_train = [
                ('Healthy', healthy_mu_FT_tr),
                ('FSHD', FSHD_mu_FT_tr),
                ('DM', DM_mu_FT_tr),
            ]
            subject_dicts_FT_val = [
                ('Healthy', healthy_mu_FT_val),
                ('FSHD', FSHD_mu_FT_val),
                ('DM', DM_mu_FT_val),
            ]
        elif 'Healthy' in class_names and 'DM' in class_names:
            subject_dicts_FT_train = [
                ('Healthy', healthy_mu_FT_tr),
                ('DM', DM_mu_FT_tr),
            ]
            subject_dicts_FT_val = [
                ('Healthy', healthy_mu_FT_val),
                ('DM', DM_mu_FT_val),
            ]
        elif 'Healthy' in class_names and 'FSHD' in class_names:
            subject_dicts_FT_train = [
                ('Healthy', healthy_mu_FT_tr),
                ('FSHD', FSHD_mu_FT_tr),
            ]
            subject_dicts_FT_val = [
                ('Healthy', healthy_mu_FT_val),
                ('FSHD', FSHD_mu_FT_val),
            ]
        else:
            subject_dicts_FT_train = [
                ('FSHD', FSHD_mu_FT_tr),
                ('DM', DM_mu_FT_tr),
            ]
            subject_dicts_FT_val = [
                ('FSHD', FSHD_mu_FT_val),
                ('DM', DM_mu_FT_val),
            ]

        def pid_set(subject_dicts):
            return set(
                pid
                for _, subj_dict in subject_dicts
                for pid in subj_dict.keys()
            )

        train_pid_set = pid_set(subject_dicts_FT_train)
        val_pid_set = pid_set(subject_dicts_FT_val)

        # (A) SVM val must be exactly val_ids (or a subset if some classes missing)
        bad_val = val_pid_set - val_id_set
        if bad_val:
            print("SVM VAL contains PIDs not in VAE val:", list(bad_val)[:10])
            raise RuntimeError("SVM val PID leakage")

        # (B) SVM train must be subset of VAE fine-tune train
        bad_train = train_pid_set - train_id_set
        if bad_train:
            print("SVM TRAIN contains PIDs not in VAE train:", list(bad_train)[:10])
            raise RuntimeError("SVM train PID mismatch")

        # (C) No overlap between SVM train and val
        overlap = train_pid_set & val_pid_set
        if overlap:
            print("Train/Val overlap:", list(overlap)[:10])
            raise RuntimeError("Train/val PID overlap")

        if overlap:
            print("LEAKAGE PIDs:", list(overlap)[:10])
            raise RuntimeError("PID leakage detected between SVM train and val")

        # Build TRAIN arrays from training μ
        X_train, y_train = [], []
        for label_str, subj_dict in subject_dicts_FT_train:
            for sample in subj_dict.values():
                X_train.append(sample[feature_key])
                y_train.append(label_map[label_str])
        X_train = np.array(X_train)
        y_train = np.array(y_train)

        # Build VAL arrays from validation μ
        X_val, y_val = [], []
        for label_str, subj_dict in subject_dicts_FT_val:
            for sample in subj_dict.values():
                X_val.append(sample[feature_key])
                y_val.append(label_map[label_str])
        X_val = np.array(X_val)
        y_val = np.array(y_val)

        from collections import Counter

        print("Train class balance:", Counter(y_train))
        print("Val class balance:  ", Counter(y_val))

        # (Optional) bail out if a class is missing in training for this fold
        if len(np.unique(y_train)) < len(class_names):
            print(f"Warning: missing class in training for fold {fold_idx + 1}; skipping SVM.")
        else:
            # Fit on TRAIN only, predict VAL once
            clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_val)

            # accumulate across outer folds (define these OUTSIDE the fold loop)
            all_y_true.extend(y_val.tolist())
            all_y_pred.extend(y_pred.tolist())

            # inside run_finetune_and_svm_on_mu, after computing y_pred on X_val / y_val
            # ensure you also have the corresponding val PIDs in order:
            val_pid_list = []
            for label_str, subj_dict in subject_dicts_FT_val:
                for pid, sample in subj_dict.items():
                    val_pid_list.append(pid)

            # store rows for later
            fold_rows = []
            for pid, yt, yp in zip(val_pid_list, y_val.tolist(), y_pred.tolist()):
                fold_rows.append({"pid": pid, "fold": fold_idx + 1, "y_true": int(yt), "y_pred": int(yp)})

            # accumulate across folds outside the loop
            # (define muFT_rows = [] before the fold loop)
            muFT_rows.extend(fold_rows)

    df_muFT = pd.DataFrame(muFT_rows).sort_values(["fold", "pid"]).reset_index(drop=True)
    if return_balanced_acc:
        score = balanced_accuracy_score(all_y_true, all_y_pred)
        result = (score, df_muFT)
    else:
        report = classification_report(all_y_true, all_y_pred, target_names=class_names, output_dict=True)
        acc = report['accuracy']
        f1_weighted = report['weighted avg']['f1-score']
        result = (acc, f1_weighted)
    if return_leftout_strides:
        return (*result, fold_records)
    return result


def get_NM_mu_strides(vae, NM_loader, healthy_loader, device, add_meta=None):
    vae.eval()
    healthy_values = defaultdict(list)
    FSHD_values = defaultdict(list)
    DM_values = defaultdict(list)

    if add_meta is not None:
        parker_features_df = pd.read_csv(r'C:\Users\MoBL2\DATA\CleanedStrides\OpenCap_DM\video_features.csv')
        parker_features_df['ID'] = parker_features_df['ID'].astype(str)

    def process_batch(loader):
        for batch in loader:
            features, metadata = batch['features'], batch['metadata']
            features = features.to(device)

            with torch.no_grad():
                _, _, mu, _, _ = vae(features, use_reparam=False)

            for i in range(len(metadata)):
                patient_id = metadata[i]['patientId']
                gait_speed = metadata[i]['gait_speed']
                tag = metadata[i]['subjectTags']
                mu_val = mu[i].cpu().numpy()

                entry = (mu_val, gait_speed)

                if tag == '[\'healthy\']':
                    healthy_values[patient_id].append(entry)
                elif tag == '[\'FSHD\']':
                    FSHD_values[patient_id].append(entry)
                elif tag == '[\'DM\']':
                    DM_values[patient_id].append(entry)

    process_batch(NM_loader)
    if healthy_loader is not None:
        process_batch(healthy_loader)

    if add_meta is not None:
        def add_features(values_dict):
            for patient_id in values_dict.keys():
                rows = parker_features_df[parker_features_df['ID'] == patient_id]
                if not rows.empty:
                    parker_feats = rows.drop(columns=['ID', 'day']).mean(axis=0).values
                    ten_mwt_feats = rows[[col for col in rows.columns if col.startswith('10mwt')]].mean(axis=0).values
                else:
                    parker_feats = np.full(parker_features_df.shape[1] - 2, np.nan)
                    ten_mwt_feats = np.full(len([col for col in parker_features_df.columns if col.startswith('10mwt')]), np.nan)

                for i in range(len(values_dict[patient_id])):
                    values_dict[patient_id][i] += (parker_feats, ten_mwt_feats)

        add_features(healthy_values)
        add_features(FSHD_values)
        add_features(DM_values)

    return healthy_values, FSHD_values, DM_values


def calculate_average_stride_distance_to_healthy(healthy_mu, stride_mu_dict, normalized=True):
    distance_to_healthy = {}

    for patient_id, values in stride_mu_dict.items():
        mu_stride_vals = [entry[0] for entry in values]
        gait_speeds = [entry[1] for entry in values]

        if normalized:
            distances = [uTraining.get_normalized_mahalanobis_distance(mu, healthy_mu) for mu in mu_stride_vals]
        else:
            distances = [uTraining.get_mahalanobis_distance(mu, healthy_mu) for mu in mu_stride_vals]

        avg_distance = np.mean(distances)
        avg_gait_speed = np.mean(gait_speeds)

        distance_to_healthy[patient_id] = {
            "distance": avg_distance,
            "avg_gait_speed": avg_gait_speed
        }

    return distance_to_healthy

def get_NM_svd_strides(components, NM_loader, healthy_loader, all_joints, desired_joints):
    joint_indices = [all_joints.index(joint) for joint in desired_joints]

    healthy_values = defaultdict(list)
    FSHD_values = defaultdict(list)
    DM_values = defaultdict(list)

    def process_batch(loader, values_dicts):
        for batch in loader:
            features, metadata = batch['features'], batch['metadata']
            features = features[:, :, joint_indices]

            flat_features = features.reshape(features.shape[0], -1)
            projected = torch.matmul(flat_features, components)

            for i in range(len(metadata)):
                patient_id = metadata[i]['patientId']
                gait_speed = metadata[i]['gait_speed']
                tag = metadata[i]['subjectTags']

                vector = projected[i].cpu().numpy()
                entry = (vector, gait_speed)

                if tag == '[\'healthy\']':
                    values_dicts['healthy'][patient_id].append(entry)
                elif tag == '[\'FSHD\']':
                    values_dicts['FSHD'][patient_id].append(entry)
                elif tag == '[\'DM\']':
                    values_dicts['DM'][patient_id].append(entry)

    process_batch(NM_loader, {'healthy': healthy_values, 'FSHD': FSHD_values, 'DM': DM_values})
    process_batch(healthy_loader, {'healthy': healthy_values, 'FSHD': FSHD_values, 'DM': DM_values})

    return healthy_values, FSHD_values, DM_values


def plot_DM_vs_metric_and_accuracies(healthy_dict, DM_dict, path_to_metadata_csv,
                                     acc_10mwt, acc_mu, acc_muFT, acc_parker,
                                     metric="Deviation from Mean Unimpaired",
                                     save_path="Figure_DM_Comparison_TNSRE.svg"):
    """
    Creates a side-by-side figure showing:
    - Left: Deviation from mean unimpaired for Control vs DM with significance.
    - Right: Barplot of classification balanced accuracies for different features.

    Saves the figure as an SVG.
    """
    # ========== Prepare metadata ==========
    metadata = pd.read_csv(path_to_metadata_csv)
    metadata = metadata.drop_duplicates(subset="ID", keep="first").set_index("ID")

    # ========== Construct data ==========
    data = []
    for patient_id, values in healthy_dict.items():
        data.append(["Control", values["distance"], values["avg_gait_speed"], metadata.loc[patient_id, "tft_tug"]])
    for patient_id, values in DM_dict.items():
        data.append(["DM", values["distance"], values["avg_gait_speed"], metadata.loc[patient_id, "tft_tug"]])
    df_melted = pd.DataFrame(data, columns=["Condition", "Deviation from Mean Unimpaired", "Gait Speed", "TFT TUG"])
    condition_order = ["Control", "DM"]

    # ========== Create Figure ==========
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.5), dpi=300)

    # ========== Plot 1: DM vs Metric ==========
    summary = df_melted.groupby("Condition")[metric].agg(["mean", "std", "count"]).reset_index()
    summary["SE"] = summary["std"] / np.sqrt(summary["count"])
    summary = summary.set_index("Condition").loc[condition_order].reset_index()

    for _, row in summary.iterrows():
        x = condition_order.index(row["Condition"])
        ax1.plot([x, x], [row["mean"] - row["std"], row["mean"] + row["std"]], color='black', linewidth=2)
        ax1.plot([x - 0.1, x + 0.1], [row["mean"], row["mean"]], color='black', linewidth=2)

    sns.stripplot(x="Condition", y=metric, data=df_melted, jitter=0.1, alpha=1,
                  hue="Condition", palette=["#2892D7", "#2892D7"], ax=ax1, dodge=False, order=condition_order)

    ax1.set_ylabel(metric, fontsize=8)
    ax1.set_xlabel("")
    ax1.set_xticks([0, 1])
    ax1.set_xlim(-0.3, 1.3)
    ax1.set_xticklabels(condition_order, fontsize=8)
    ax1.tick_params(axis='y', labelsize=8)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Significance bar
    healthy_values = df_melted[df_melted["Condition"] == "Control"][metric]
    DM_values = df_melted[df_melted["Condition"] == "DM"][metric]
    alternative = 'less' if metric != "Gait Speed" else 'greater'

    t_stat, p_val = stats.ttest_ind(healthy_values, DM_values, alternative=alternative)
    y_max = df_melted[metric].max()
    if p_val < 0.05:
        ax1.plot([0, 1], [y_max * 1.05, y_max * 1.05], color='black', lw=2)
        ax1.text(0.5, y_max * 1.07, "*", ha='center', va='bottom', fontweight='bold', fontsize=14)

    # ========== Plot 2: Barplot of Balanced Accuracies ==========
    df_acc = pd.DataFrame({
        'Feature': ['10mwt', 'mu', 'mu_FT', 'SPACER', 'parker'],
        'Balanced Accuracy': [acc_10mwt, acc_mu, acc_muFT, 0, acc_parker]
    })
    feature_palette = {
        '10mwt': '#B4656F',
        'mu': '#43D1AD',
        'mu_FT': '#034C3C',
        'parker': '#2E0014',
        'SPACER': 'white'
    }
    sns.barplot(data=df_acc, x='Feature', y='Balanced Accuracy', palette=feature_palette, ax=ax2)
    for patch, label in zip(ax2.patches, df_acc['Feature']):
        if label == 'SPACER':
            patch.set_linewidth(0)
        else:
            height = patch.get_height()
            ax2.annotate(f"{height:.2f}", (patch.get_x() + patch.get_width() / 2, height + 0.015),
                         ha='center', va='bottom', fontsize=7)

    ax2.set_xticks([0, 1, 2, 4])
    ax2.set_xticklabels(['', '', '', ''])
    ax2.text(1, -0.05, 'Walking Features', ha='center', va='top', fontsize=8)
    ax2.text(4, -0.05, 'Multi-Activity\nFeatures', ha='center', va='top', fontsize=8)

    ax2.set_ylim(0, 1)
    ax2.set_ylabel('Balanced Accuracy', fontsize=8)
    ax2.set_xlabel('')
    sns.despine(ax=ax2, trim=True)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=feature_palette[feat]) for feat in ['10mwt', 'mu', 'mu_FT', 'parker']
    ]
    labels = ['10m Walk', 'VAE', 'VAE (FT)', 'Multi-Activity']
    ax2.legend(handles, labels, title='Feature', loc='center left',
               bbox_to_anchor=(1.02, 0.5), borderaxespad=0, fontsize=8)

    # ========== Save ==========
    plt.tight_layout()
    fig.savefig(save_path, format='svg', bbox_inches='tight', dpi=300)
    plt.show()

def run_finetune_and_svm_on_mu_withDMU(subject_dicts, label_map, class_names,
                               dataset_paths, joint_names,
                               vae, classifier, device,
                               numJoints, time_steps, num_epochs,
                               scale_cache, save_base_path, batch_size,
                               val_loader_OpenCap,
                               feature_key='mu', delta=1,
                               use_class_loss=False,
                               return_balanced_acc=True,
                               class_mapping=None):
    """
    Fine-tunes a VAE+classifier per fold and evaluates a new SVM in the updated latent space (mu).
    NEW: also returns DMU dicts for held-out eval subjects per fold, using the fold's TRAIN healthy μ as reference.
    Returns:
        if return_balanced_acc:
            (balanced_acc, df_muFT, healthy_distance_avg, DM_distance_avg)
        else:
            (acc, f1_weighted, healthy_distance_avg, DM_distance_avg)
    The DMU dicts have shape:
        healthy_distance_avg[pid] = {"distance": float, "avg_gait_speed": <optional or None>}
        DM_distance_avg[pid]      = {"distance": float, "avg_gait_speed": <optional or None>}
    """

    def get_all_patient_ids(dataset_paths, joint_names):
        all_ids = set()
        for dataset_path in dataset_paths:
            patient_data = load_dataset(dataset_path, joint_names)  # {pid: {...}}
            all_ids.update(patient_data.keys())
        return list(all_ids)

    seed = 42
    random.seed(seed); np.random.seed(seed)
    import torch
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    X_all, y_all, ids_all = [], [], []
    for label_str, subj_dict in subject_dicts:
        for pid, sample in subj_dict.items():
            X_all.append(sample[feature_key])
            y_all.append(label_map[label_str])
            ids_all.append(pid)
    X_all, y_all, ids_all = np.array(X_all), np.array(y_all), np.array(ids_all)

    # IDs available in the fine-tuning corpora
    all_available_ids = set(get_all_patient_ids(dataset_paths, joint_names))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_y_true, all_y_pred = [], []

    muFT_rows = []  # rows for each fold for your df_muFT

    # NEW: accumulate per-patient DMU distances (held-out set only)
    healthy_distance_avg = {}  # pid -> {"distance": d, "avg_gait_speed": maybe}
    DM_distance_avg = {}

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
        print(f"\n=== Fold {fold_idx + 1} ===")
        val_ids = ids_all[val_idx].tolist()
        val_id_set = set(val_ids)
        train_ids = sorted([pid for pid in all_available_ids if pid not in val_id_set])

        if not train_ids:
            raise ValueError("No training IDs after exclusion of val_ids.")
        missing_val = [pid for pid in val_ids if pid not in all_available_ids]
        if missing_val:
            print(f"Warning: {len(missing_val)} val_ids not found in dataset_paths (e.g., {missing_val[:3]})")

        # Fine-tune
        vae_copy = copy.deepcopy(vae)
        classifier_copy = copy.deepcopy(classifier)

        train_loader, val_loader, train_eval_loader, val_eval_loader = makeSubsetLoaders(
            dataset_paths, joint_names, train_ids, val_ids, batch_size
        )

        save_path = f"{save_base_path}_fold{fold_idx + 1}.pth"

        seed = 42
        random.seed(seed); np.random.seed(seed)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

        if not os.path.exists(save_path):
            print(f"Training new model for fold {fold_idx + 1}")
            uTraining.fine_tune_vae_save_best(
                vae_copy, classifier_copy, train_loader, val_loader,
                device, numJoints, time_steps, num_epochs,
                scale_cache, save_path, delta, use_class_loss=use_class_loss,
                class_mapping=class_mapping
            )
        vae_copy.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        vae_copy.eval()

        # μ for TRAIN and VAL using the fine-tuned model
        healthy_mu_FT_tr, FSHD_mu_FT_tr, DM_mu_FT_tr = get_NM_mu_values(
            vae_copy, train_eval_loader, None, device, add_meta=None
        )
        healthy_mu_FT_val, FSHD_mu_FT_val, DM_mu_FT_val = get_NM_mu_values(
            vae_copy, val_eval_loader, None, device, add_meta=None
        )

        # Build class-specific dicts for training/validation within this fold
        if 'Healthy' in class_names:
            subject_dicts_FT_train = [('Healthy', healthy_mu_FT_tr), ('DM', DM_mu_FT_tr)]
            subject_dicts_FT_val   = [('Healthy', healthy_mu_FT_val), ('DM', DM_mu_FT_val)]
        else:
            subject_dicts_FT_train = [('FSHD', FSHD_mu_FT_tr), ('DM', DM_mu_FT_tr)]
            subject_dicts_FT_val   = [('FSHD', FSHD_mu_FT_val), ('DM', DM_mu_FT_val)]

        # ---------- (A) SVM in the fine-tuned μ space (your original pipeline) ----------
        X_train, y_train = [], []
        for label_str, subj_dict in subject_dicts_FT_train:
            for sample in subj_dict.values():
                X_train.append(sample[feature_key])
                y_train.append(label_map[label_str])
        X_train = np.array(X_train); y_train = np.array(y_train)

        X_val, y_val = [], []
        for label_str, subj_dict in subject_dicts_FT_val:
            for sample in subj_dict.values():
                X_val.append(sample[feature_key])
                y_val.append(label_map[label_str])
        X_val = np.array(X_val); y_val = np.array(y_val)

        if len(np.unique(y_train)) < len(class_names):
            print(f"Warning: missing class in training for fold {fold_idx + 1}; skipping SVM.")
        else:
            clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_val)
            all_y_true.extend(y_val.tolist()); all_y_pred.extend(y_pred.tolist())

            # Keep the rows (pid / fold / y_true / y_pred)
            val_pid_list = []
            for _, subj_dict in subject_dicts_FT_val:
                for pid in subj_dict.keys():
                    val_pid_list.append(pid)

            fold_rows = []
            for pid, yt, yp in zip(val_pid_list, y_val.tolist(), y_pred.tolist()):
                fold_rows.append({"pid": pid, "fold": fold_idx + 1, "y_true": int(yt), "y_pred": int(yp)})
            muFT_rows.extend(fold_rows)

        # ---------- (B) DMU: compute distances for the held-out subjects in this fold ----------
        # Build the Healthy TRAIN reference distribution for DMU (array of μ)
        # NOTE: we only use the healthy cohort from the TRAIN fold.
        if 'Healthy' in class_names:
            train_healthy_dict = healthy_mu_FT_tr
        else:
            # If "Healthy" isn't part of this experiment, feel free to adapt (or skip).
            train_healthy_dict = healthy_mu_FT_tr  # fallback if present; otherwise raise
        if len(train_healthy_dict) == 0:
            print(f"Warning: no healthy subjects in TRAIN for fold {fold_idx+1}; DMU unavailable this fold.")
            continue

        healthy_mus_train = []
        for pid, sample in train_healthy_dict.items():
            healthy_mus_train.append(sample[feature_key])
        healthy_mus_train = np.array(healthy_mus_train)

        # Compute DMU for held-out Healthies
        if 'Healthy' in class_names:
            for pid, sample in healthy_mu_FT_val.items():
                mu_vec = sample[feature_key]
                dist = uTraining.get_normalized_mahalanobis_distance(mu_vec, healthy_mus_train)
                # Optional: pull a gait-speed estimate if you store it; else None
                gs = sample.get("avg_gait_speed", None)
                healthy_distance_avg[pid] = {"distance": float(dist), "avg_gait_speed": gs}

        # Compute DMU for held-out DMs
        for pid, sample in DM_mu_FT_val.items():
            mu_vec = sample[feature_key]
            dist = uTraining.get_normalized_mahalanobis_distance(mu_vec, healthy_mus_train)
            gs = sample.get("avg_gait_speed", None)
            DM_distance_avg[pid] = {"distance": float(dist), "avg_gait_speed": gs}

    # Package your original outputs + new DMU dicts
    df_muFT = pd.DataFrame(muFT_rows).sort_values(["fold", "pid"]).reset_index(drop=True)
    if return_balanced_acc:
        score = balanced_accuracy_score(all_y_true, all_y_pred) if len(all_y_true) else np.nan
        return score, df_muFT, healthy_distance_avg, DM_distance_avg
    else:
        report = classification_report(all_y_true, all_y_pred, target_names=class_names, output_dict=True) if len(all_y_true) else None
        acc = report['accuracy'] if report else np.nan
        f1_weighted = report['weighted avg']['f1-score'] if report else np.nan
        return acc, f1_weighted, healthy_distance_avg, DM_distance_avg


def run_loso_finetune_and_svm_on_mu_withDMU(subject_dicts, label_map, class_names,
                                            dataset_paths, joint_names,
                                            vae, classifier, device,
                                            numJoints, time_steps, num_epochs,
                                            scale_cache, save_base_path, batch_size,
                                            val_loader_OpenCap, loso_root_dir,
                                            feature_key='mu', delta=1,
                                            use_class_loss=False,
                                            return_balanced_acc=True,
                                            class_mapping=None,
                                            seed=42):
    """
    LOSO version of fine-tune + SVM + DMU for binary analyses.
    For each held-out subject in subject_dicts, train on all available IDs except held-out,
    fine-tune the model, evaluate SVM on held-out, and compute DMU against TRAIN healthy OpenCap.
    """

    def get_all_patient_ids(dataset_paths_local, joint_names_local):
        all_ids = set()
        for dataset_path in dataset_paths_local:
            patient_data = load_dataset(dataset_path, joint_names_local)
            all_ids.update(patient_data.keys())
        return sorted(list(all_ids))

    def build_subject_dicts_for_classes(healthy_dict, fshd_dict, dm_dict):
        if 'Healthy' in class_names and 'FSHD' in class_names and 'DM' in class_names:
            return [('Healthy', healthy_dict), ('FSHD', fshd_dict), ('DM', dm_dict)]
        if 'Healthy' in class_names and 'DM' in class_names:
            return [('Healthy', healthy_dict), ('DM', dm_dict)]
        if 'Healthy' in class_names and 'FSHD' in class_names:
            return [('Healthy', healthy_dict), ('FSHD', fshd_dict)]
        return [('FSHD', fshd_dict), ('DM', dm_dict)]

    def pid_set(subject_dicts_local):
        return set(
            pid
            for _, subj_dict in subject_dicts_local
            for pid in subj_dict.keys()
        )

    os.makedirs(loso_root_dir, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    X_all, y_all, ids_all = [], [], []
    for label_str, subj_dict in subject_dicts:
        for pid, sample in subj_dict.items():
            X_all.append(sample[feature_key])
            y_all.append(label_map[label_str])
            ids_all.append(pid)
    X_all = np.array(X_all)
    y_all = np.array(y_all)
    ids_all = np.array(ids_all)

    held_out_ids = sorted(np.unique(ids_all).tolist())
    all_available_ids = set(get_all_patient_ids(dataset_paths, joint_names))
    all_y_true, all_y_pred = [], []
    muFT_rows = []

    healthy_distance_avg = {}
    NM_distance_avg = {}

    for fold_idx, held_out_id in enumerate(held_out_ids, start=1):
        print(f"\n=== LOSO {fold_idx}/{len(held_out_ids)} | held-out: {held_out_id} ===")

        val_ids = [held_out_id]
        if held_out_id not in all_available_ids:
            raise RuntimeError(f"Held-out ID {held_out_id} not found in dataset_paths.")

        train_ids = sorted([pid for pid in all_available_ids if pid != held_out_id])
        train_id_set = set(train_ids)
        val_id_set = {held_out_id}
        if not train_ids:
            raise ValueError(f"No training IDs available for held-out {held_out_id}.")

        vae_copy = copy.deepcopy(vae)
        classifier_copy = copy.deepcopy(classifier)

        train_loader, val_loader, train_eval_loader, val_eval_loader = makeSubsetLoaders(
            dataset_paths, joint_names, train_ids, val_ids, batch_size
        )

        held_out_dir = os.path.join(loso_root_dir, str(held_out_id))
        os.makedirs(held_out_dir, exist_ok=True)
        save_path = os.path.join(held_out_dir, "vae_loso.pth")

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        if not os.path.exists(save_path):
            print(f"Training LOSO model for held-out {held_out_id}")
            uTraining.fine_tune_vae_save_best(
                vae_copy, classifier_copy, train_loader, val_loader,
                device, numJoints, time_steps, num_epochs,
                scale_cache, save_path, delta,
                use_class_loss=use_class_loss,
                class_mapping=class_mapping
            )
        vae_copy.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        vae_copy.eval()

        healthy_mu_FT_tr, FSHD_mu_FT_tr, DM_mu_FT_tr = get_NM_mu_values(
            vae_copy, train_eval_loader, None, device, add_meta=None
        )
        healthy_mu_FT_val, FSHD_mu_FT_val, DM_mu_FT_val = get_NM_mu_values(
            vae_copy, val_eval_loader, None, device, add_meta=None
        )

        subject_dicts_FT_train = build_subject_dicts_for_classes(healthy_mu_FT_tr, FSHD_mu_FT_tr, DM_mu_FT_tr)
        subject_dicts_FT_val = build_subject_dicts_for_classes(healthy_mu_FT_val, FSHD_mu_FT_val, DM_mu_FT_val)

        train_pid_set = pid_set(subject_dicts_FT_train)
        val_pid_set = pid_set(subject_dicts_FT_val)
        bad_val = val_pid_set - val_id_set
        if bad_val:
            raise RuntimeError(f"SVM val PID leakage for {held_out_id}: {list(bad_val)[:5]}")
        bad_train = train_pid_set - train_id_set
        if bad_train:
            raise RuntimeError(f"SVM train PID mismatch for {held_out_id}: {list(bad_train)[:5]}")
        overlap = train_pid_set & val_pid_set
        if overlap:
            raise RuntimeError(f"Train/val PID overlap for {held_out_id}: {list(overlap)[:5]}")

        X_train, y_train = [], []
        for label_str, subj_dict in subject_dicts_FT_train:
            for sample in subj_dict.values():
                X_train.append(sample[feature_key])
                y_train.append(label_map[label_str])
        X_train = np.array(X_train)
        y_train = np.array(y_train)

        X_val, y_val, val_pid_list = [], [], []
        for label_str, subj_dict in subject_dicts_FT_val:
            for pid, sample in subj_dict.items():
                X_val.append(sample[feature_key])
                y_val.append(label_map[label_str])
                val_pid_list.append(pid)
        X_val = np.array(X_val)
        y_val = np.array(y_val)

        fold_rows = []
        if len(np.unique(y_train)) >= 2 and len(y_val) > 0:
            clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_val)
            all_y_true.extend(y_val.tolist())
            all_y_pred.extend(y_pred.tolist())
            for pid, yt, yp in zip(val_pid_list, y_val.tolist(), y_pred.tolist()):
                row = {"pid": pid, "fold": fold_idx, "y_true": int(yt), "y_pred": int(yp)}
                fold_rows.append(row)
                muFT_rows.append(row)
        else:
            print(f"Warning: class imbalance for held-out {held_out_id}; skipping SVM row.")

        train_healthy_dict = healthy_mu_FT_tr
        if len(train_healthy_dict) == 0:
            raise RuntimeError(f"No healthy TRAIN subjects for held-out {held_out_id}; cannot compute DMU.")

        healthy_mus_train = np.array([sample[feature_key] for sample in train_healthy_dict.values()])

        held_out_metrics = {"held_out_id": held_out_id, "dmu_records": [], "svm_rows": fold_rows}

        for pid, sample in healthy_mu_FT_val.items():
            mu_vec = sample[feature_key]
            dist = uTraining.get_normalized_mahalanobis_distance(mu_vec, healthy_mus_train)
            gs = sample.get("avg_gait_speed", None)
            healthy_distance_avg[pid] = {"distance": float(dist), "avg_gait_speed": gs}
            held_out_metrics["dmu_records"].append({
                "pid": pid, "group": "Healthy", "distance": float(dist), "avg_gait_speed": gs
            })

        target_tag = "DM" if "DM" in class_names else "FSHD"
        target_val_dict = DM_mu_FT_val if "DM" in class_names else FSHD_mu_FT_val
        for pid, sample in target_val_dict.items():
            mu_vec = sample[feature_key]
            dist = uTraining.get_normalized_mahalanobis_distance(mu_vec, healthy_mus_train)
            gs = sample.get("avg_gait_speed", None)
            NM_distance_avg[pid] = {"distance": float(dist), "avg_gait_speed": gs}
            held_out_metrics["dmu_records"].append({
                "pid": pid, "group": target_tag, "distance": float(dist), "avg_gait_speed": gs
            })

        if fold_rows:
            pd.DataFrame(fold_rows).to_csv(os.path.join(held_out_dir, "svm_predictions.csv"), index=False)
        pd.DataFrame(held_out_metrics["dmu_records"]).to_csv(
            os.path.join(held_out_dir, "dmu_records.csv"), index=False
        )
        with open(os.path.join(held_out_dir, "held_out_summary.json"), "w", encoding="utf-8") as f:
            json.dump(held_out_metrics, f, indent=2)

    df_muFT = pd.DataFrame(muFT_rows).sort_values(["fold", "pid"]).reset_index(drop=True) if muFT_rows else pd.DataFrame()
    if return_balanced_acc:
        score = balanced_accuracy_score(all_y_true, all_y_pred) if len(all_y_true) else np.nan
        return score, df_muFT, healthy_distance_avg, NM_distance_avg

    report = classification_report(all_y_true, all_y_pred, target_names=class_names, output_dict=True) if len(all_y_true) else None
    acc = report['accuracy'] if report else np.nan
    f1_weighted = report['weighted avg']['f1-score'] if report else np.nan
    return acc, f1_weighted, healthy_distance_avg, NM_distance_avg

def finetune_final_model_all_data(
    dataset_paths, joint_names,
    vae, classifier, device,
    numJoints, time_steps, num_epochs,
    scale_cache, save_path, batch_size,
    delta=1,
    use_class_loss=False,
    class_mapping=None,
    seed=42,
):
    """
    Fine-tune a single final VAE(+optional classifier head) using ALL available IDs
    from dataset_paths. Saves to save_path and returns the loaded+eval model.

    Note: uses your existing makeSubsetLoaders + uTraining.fine_tune_vae_save_best.
    """

    def get_all_patient_ids(dataset_paths, joint_names):
        all_ids = set()
        for dataset_path in dataset_paths:
            patient_data = load_dataset(dataset_path, joint_names)  # {pid: {...}}
            all_ids.update(patient_data.keys())
        return sorted(list(all_ids))

    # Determinism
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    all_ids = get_all_patient_ids(dataset_paths, joint_names)
    if len(all_ids) == 0:
        raise ValueError("No IDs found in dataset_paths.")

    # # Make loaders: train on all IDs, val on (a small stable subset) OR reuse train as val
    # # If your fine_tune_vae_save_best requires a val_loader, do a small split.
    # # Here: take ~10% (at least 1) as val for early stopping, but still "final" training is on ~90%.
    # n_val = max(1, int(0.1 * len(all_ids)))
    # val_ids = all_ids[:n_val]
    # train_ids = all_ids[n_val:]

    # train_loader, val_loader, train_eval_loader, val_eval_loader = makeSubsetLoaders(
    #     dataset_paths, joint_names, train_ids, val_ids, batch_size
    # )
    train_loader = makeDataset_no_split_multiple(dataset_paths, joint_names)


    vae_copy = copy.deepcopy(vae)
    classifier_copy = copy.deepcopy(classifier)

    if not os.path.exists(save_path):
        print(f"Training FINAL model on all data (train={len(all_ids)}, val=None)")
        uTraining.fine_tune_vae_save_best(
            vae_copy, classifier_copy,
            train_loader, train_loader,
            device, numJoints, time_steps, num_epochs,
            scale_cache, save_path, delta,
            use_class_loss=use_class_loss,
            class_mapping=class_mapping
        )
    else:
        print(f"Using existing FINAL checkpoint: {save_path}")

    # Load the best weights into the model you return
    vae_copy.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    vae_copy.eval()
    return vae_copy