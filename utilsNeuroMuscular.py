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
from sklearn.metrics import r2_score, confusion_matrix, classification_report
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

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

    for batch in healthy_loader:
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

    # Fit linear regression
    X = df_melted["tft_tug"].values.reshape(-1, 1)
    y = df_melted["Distance"].values
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)

    # Scatterplot with regression line
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.scatterplot(data=df_melted, x="tft_tug", y="Distance", hue="Condition",
                    palette=["blue", "red", "green"], ax=ax)

    # Plot line of best fit
    x_vals = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    y_vals = model.predict(x_vals)
    ax.plot(x_vals, y_vals, color='black', linestyle='--', label=f"Fit: $R^2$ = {r2:.2f}")

    # Formatting
    ax.set_title(title)
    ax.set_ylabel("Gait Impairment Score (GIS)")
    ax.set_xlabel("TFT TUG (s)")
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend()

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

def run_feature_svm_cv(healthy_dict, FSHD_dict, DM_dict, feature_key, label_map, class_names, plot_title=None):
    """
    Perform 5-fold cross-validation using SVM on the given feature key (e.g., 'mu', 'parker_features', '10mwt_features').

    Args:
        healthy_dict (dict): Dictionary of healthy subjects with feature_key inside each.
        FSHD_dict (dict): Dictionary of FSHD subjects.
        DM_dict (dict): Dictionary of DM subjects.
        feature_key (str): Key inside each subject dict to extract features from.
        label_map (dict): Mapping from label names to integers.
        class_names (list): List of class names in correct order.
        plot_title (str): Optional plot title for confusion matrix.

    Returns:
        tuple: (accuracy, weighted_f1_score)
    """
    X, y = [], []

    # Collect features and labels
    for subj_dict, label_str in zip([healthy_dict, FSHD_dict, DM_dict], ['Healthy', 'FSHD', 'DM']):
        for sample in subj_dict.values():
            X.append(sample[feature_key])
            y.append(label_map[label_str])

    X = np.array(X)
    y = np.array(y)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_y_true, all_y_pred = [], []

    for train_index, test_index in skf.split(X, y):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        clf = SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)

    # Plot confusion matrix
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(plot_title or f'5-Fold CV Confusion Matrix: {feature_key}')
    sns.despine(trim=True)
    plt.tight_layout()
    plt.show()

    # Classification report
    report = classification_report(all_y_true, all_y_pred, target_names=class_names, output_dict=True)
    acc = report['accuracy']
    f1_weighted = report['weighted avg']['f1-score']

    print(f"\n{plot_title or feature_key} Classification Report:")
    print(classification_report(all_y_true, all_y_pred, target_names=class_names))

    return acc, f1_weighted
