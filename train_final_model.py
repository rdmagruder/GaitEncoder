"""
Train the final production VAE on all_datasets, save model + normalization + DMU reference,
plot OpenCap stroke longitudinal DMU, and run 5-fold 3-way condition classification.
"""
import argparse
import os
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from torch.utils.data import DataLoader, WeightedRandomSampler

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils"))

import utilsModels as uModels
import utilsTraining as uTraining
from utilsUniversalDatasets import (
    CustomDataset,
    compute_normalization_with_subtalar_override,
    custom_collate_fn,
    load_dataset,
    makeDataset_filtered_KOA,
    makeDataset_noWeighting,
    makeDataset_no_split,
)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

# ---------------------------------------------------------------------------
# Paths and hyperparameters (aligned with test.py)
# ---------------------------------------------------------------------------
DATA_ROOT = r"C:\Users\MoBL2\DATA\CleanedStrides"
OUT_DIR = Path("saved_models_final")

batch_size = 64
time_steps = 24
all_angles = [
    "time",
    "pelvis_tilt", "pelvis_list", "pelvis_rotation",
    "pelvis_tx", "pelvis_ty", "pelvis_tz",
    "hip_flexion_ips", "hip_adduction_ips", "hip_rotation_ips",
    "knee_angle_ips", "ankle_angle_ips", "subtalar_angle_ips",
    "hip_flexion_contra", "hip_adduction_contra", "hip_rotation_contra",
    "knee_angle_contra", "ankle_angle_contra", "subtalar_angle_contra",
    "lumbar_extension", "lumbar_bending", "lumbar_rotation",
    "arm_add_ips", "arm_flex_ips", "arm_rot_ips", "elbow_flex_ips", "pro_sup_ips",
    "arm_add_contra", "arm_flex_contra", "arm_rot_contra", "elbow_flex_contra", "pro_sup_contra",
]
analysis_angles = all_angles
numJoints = len(all_angles)
input_dim = numJoints * time_steps

healthy_datasets = [
    os.path.join(DATA_ROOT, "Bertaux_healthy"),
    os.path.join(DATA_ROOT, "Criekinge_healthy"),
    os.path.join(DATA_ROOT, "Meyns_healthy"),
    os.path.join(DATA_ROOT, "OpenCap_healthy"),
]
OpenCap_healthy_datasets = [os.path.join(DATA_ROOT, "OpenCap_healthy")]

control_classifier_datasets = [
    os.path.join(DATA_ROOT, "Bertaux_healthy"),
    os.path.join(DATA_ROOT, "Criekinge_healthy"),
]
stroke_classifier_dataset = os.path.join(DATA_ROOT, "Criekinge_stroke")
pd_classifier_dataset = os.path.join(DATA_ROOT, "Boari_PD")
OpenCap_stroke_dataset = os.path.join(DATA_ROOT, "OpenCap_Stroke")
HOA_dataset = os.path.join(DATA_ROOT, "Bertaux_HOA")
KOA_datasets = [os.path.join(DATA_ROOT, "GaitRetraining_KOA")]
KOA_trc_path = r"C:\Users\MoBL2\DATA\OA_GaitRetraining"
DM_dataset = os.path.join(DATA_ROOT, "OpenCap_DM")
FSHD_dataset = os.path.join(DATA_ROOT, "OpenCap_FSHD")
pd_dataset = os.path.join(DATA_ROOT, "Boari_PD")

# KDE pathology colors (reference cohort = black, all unimpaired = green; CP omitted)
DMU_KDE_COLORS = {
    "DMU reference cohort": "#000000",
    "Unimpaired": "#1fa760",
    "HOA": "#a08c37",
    "KOA": "#464bbd",
    "Stroke": "#e3427e",
    "DM": "#f6921e",
    "FSHD": "#9b59b6",
    "PD": "#2297d3",
}

all_datasets = [
    os.path.join(DATA_ROOT, "Bertaux_healthy"),
    os.path.join(DATA_ROOT, "Criekinge_healthy"),
    os.path.join(DATA_ROOT, "Meyns_healthy"),
    os.path.join(DATA_ROOT, "OpenCap_healthy"),
    os.path.join(DATA_ROOT, "Bertaux_HOA"),
    os.path.join(DATA_ROOT, "Criekinge_stroke"),
    os.path.join(DATA_ROOT, "Meyns_CP"),
    os.path.join(DATA_ROOT, "Niu_elderly"),
    os.path.join(DATA_ROOT, "GaitRetraining_KOA"),
    os.path.join(DATA_ROOT, "OpenCap_DM"),
    os.path.join(DATA_ROOT, "Boari_PD"),
    os.path.join(DATA_ROOT, "OpenCap_FSHD"),
    os.path.join(DATA_ROOT, "OpenCap_Stroke"),
]

hidden_layers = [256, 128]
z_dims = 16
dropout = 0.1
joint_masks = 0
timepoint_masks = 0
alpha = 8
beta = 1
gamma = 1
loss_type = "MAE"
scale_cache = (alpha, beta, gamma, loss_type)
use_regression = True
num_epochs = 400
learning_rate = 3e-5
weight_decay = 1e-6

VAE_SAVE_PATH = OUT_DIR / "vae_final.pth"

# OpenCap stroke longitudinal week mapping.
# Note: Each week is considered a different subject for training epochs due to large kinematics variance during acute recovery.
ORDERING = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, 1, 2, 3, 4]
ACTUAL_WEEKS = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def save_healthy_dmu_reference(healthy_mu_values, out_dir):
    """Persist mean and covariance of the healthy mu reference cloud."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mean_mu = np.mean(healthy_mu_values, axis=0)
    cov = np.cov(healthy_mu_values, rowvar=False)
    np.save(out_dir / "healthy_mean_mu.npy", mean_mu)
    np.save(out_dir / "healthy_cov_matrix.npy", cov)
    np.save(out_dir / "healthy_mu_values.npy", healthy_mu_values)


def make_full_train_loader(dataset_paths, joint_names, batch_size=64):
    """Load all datasets without split; use patient-level inverse-frequency sampling."""
    all_features = []
    all_metadata = []
    all_masks = []

    for dataset_path in dataset_paths:
        print(f"Loading dataset from {dataset_path}...")
        patient_data = load_dataset(dataset_path, joint_names)
        for _pid, data in patient_data.items():
            all_features.append(data["features"])
            all_metadata.append(data["metadata"])
            all_masks.append(data["mask"])

    full_metadata = pd.concat(all_metadata, ignore_index=True)
    full_dataset = CustomDataset(all_features, full_metadata, all_masks)

    train_patient_ids = full_dataset.metadata["patientId"].values
    unique_ids, counts = np.unique(train_patient_ids, return_counts=True)
    weights_by_patient = {pid: 1.0 / count for pid, count in zip(unique_ids, counts)}
    sample_weights = [weights_by_patient[pid] for pid in train_patient_ids]
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True
    )

    train_loader = DataLoader(
        full_dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=custom_collate_fn,
        pin_memory=True,
    )

    num_samples = len(full_dataset)
    num_subjects = len(full_metadata["patientId"].unique())
    print(
        f"Full train loader: {num_samples} strides from {num_subjects} unique subjects "
        f"across {len(dataset_paths)} datasets."
    )
    return train_loader


def build_patient_avg_mu_dict(vae, loader, device, tag_substring=None, prepost=None):
    """
    Encode strides and average mu per patientId.
    tag_substring: if set, metadata['subjectTags'] must contain this substring (case-sensitive).
    prepost: if set, metadata['prepost'] must equal this value.
    """
    vae.eval()
    mu_by_pid = defaultdict(list)

    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            metadata = batch["metadata"]
            _, _, mu, _, _ = vae(features, use_reparam=False)

            for i in range(len(metadata)):
                tags = metadata[i]["subjectTags"]
                tags_prepost = metadata[i]["prepost"]
                if tag_substring is not None and tag_substring not in tags:
                    continue
                if prepost is not None and prepost != tags_prepost:
                    continue
                pid = metadata[i]["patientId"]
                mu_by_pid[pid].append(mu[i].cpu().numpy())

    return {
        pid: {"mu": np.mean(values, axis=0)}
        for pid, values in mu_by_pid.items()
        if len(values) > 0
    }


def causal_moving_average(data, window_size):
    data = np.asarray(data, dtype=float)
    out = np.zeros_like(data)
    for t in range(len(data)):
        start = max(0, t - window_size + 1)
        out[t] = data[start : t + 1].mean()
    return out


def compute_stride_dmu_dataframe(mu_array, healthy_mus, condition_name):
    distances = [
        uTraining.get_normalized_mahalanobis_distance(mu, healthy_mus)
        for mu in mu_array
    ]
    return pd.DataFrame({"distance": distances, "Condition": condition_name})


def healthy_loo_thresholds(healthy_mus):
    """P75/P95 from leave-one-out DMU on the reference cloud (test.py)."""
    distances = []
    for i in range(len(healthy_mus)):
        others = np.delete(healthy_mus, i, axis=0)
        distances.append(
            uTraining.get_normalized_mahalanobis_distance(healthy_mus[i], others)
        )
    distances = np.asarray(distances, dtype=float)
    return float(np.percentile(distances, 75)), float(np.percentile(distances, 95))


def plot_dmu_distribution_kde(
    model,
    train_loader_healthy_noWeighting,
    healthy_mus,
    device,
    out_dir,
    batch_size=64,
):
    """
    DMU KDE: black = strides in DMU reference (18-65y, gs>=1.2), green = all unimpaired
    healthy strides (same age band, no gait-speed filter), plus pathologies incl. FSHD.
    """
    out_dir = Path(out_dir)
    print("\n=== DMU distribution figure ===")

    # Black: reference cohort strides scored against the reference cloud
    ref_distances = [
        uTraining.get_normalized_mahalanobis_distance(mu, healthy_mus)
        for mu in healthy_mus
    ]
    dfs = [
        pd.DataFrame(
            {"distance": ref_distances, "Condition": "DMU reference cohort"}
        ),
    ]
    print(f"  DMU reference cohort (black): {len(ref_distances)} strides")

    # Green: all unimpaired (healthy tag, 18-65y, no gait-speed filter)
    unimpaired_mus = uTraining.healthy_mu_values(
        model,
        train_loader_healthy_noWeighting,
        device,
        filter_by_gait_speed=False,
    )
    dfs.append(
        compute_stride_dmu_dataframe(unimpaired_mus, healthy_mus, "Unimpaired")
    )
    print(f"  Unimpaired (green): {len(unimpaired_mus)} strides")

    threshold_p75, threshold_p95 = healthy_loo_thresholds(healthy_mus)
    print(f"  Healthy LOO DMU P75: {threshold_p75:.2f}, P95: {threshold_p95:.2f}")

    pathology_specs = [
        ("PD", pd_dataset, None),
        ("HOA", HOA_dataset, None),
        ("Stroke", stroke_classifier_dataset, "Stroke"),
        ("DM", DM_dataset, r"['DM']"),
        ("FSHD", FSHD_dataset, r"['FSHD']"),
    ]

    for label, dataset_path, tag_filter in pathology_specs:
        loader = makeDataset_no_split(dataset_path, analysis_angles, batch_size=batch_size)
        if tag_filter is None:
            mus = uTraining.get_mu_values(model, loader, device)
        else:
            mus = uTraining.get_mu_values(model, loader, device, tag_filter)
        if len(mus) == 0:
            print(f"  Warning: no strides for {label}; skipping.")
            continue
        dfs.append(compute_stride_dmu_dataframe(mus, healthy_mus, label))
        print(f"  {label}: {len(mus)} strides")

    loader_koa, _ = makeDataset_filtered_KOA(
        KOA_datasets, analysis_angles, KOA_trc_path, batch_size=batch_size
    )
    koa_mus = uTraining.get_mu_values(model, loader_koa, device)
    if len(koa_mus) > 0:
        dfs.append(compute_stride_dmu_dataframe(koa_mus, healthy_mus, "KOA"))
        print(f"  KOA: {len(koa_mus)} strides")

    all_distances_df = pd.concat(dfs, ignore_index=True)
    palette = {
        cond: DMU_KDE_COLORS.get(cond, "#333333")
        for cond in all_distances_df["Condition"].unique()
    }

    fig, ax = plt.subplots(figsize=(7.2, 4))
    sns.kdeplot(
        data=all_distances_df,
        x="distance",
        hue="Condition",
        common_norm=False,
        linewidth=2,
        palette=palette,
        alpha=1,
        ax=ax,
    )
    ax.axvspan(
        threshold_p75,
        threshold_p95,
        color="gray",
        alpha=0.4,
        label="Potentially Impaired",
    )
    ax.set_xlabel("Distance from Mean Unimpaired (DMU)")
    ax.set_ylabel("Probability Density")
    ax.set_title("DMU distributions by condition (final model)")
    sns.despine(trim=True)
    fig.tight_layout()
    fig.savefig(out_dir / "DMU_KDE_plot.svg", format="svg", dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / 'DMU_KDE_plot.svg'}")


def compute_dmu_by_prepost_week(model, loader, healthy_mus, device):
    """Stride-level DMU aggregated by numeric prepost (week)."""
    model.eval()
    dmu_by_week = defaultdict(list)

    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            metadata = batch["metadata"]
            _, _, mu, _, _ = model(features, use_reparam=False)

            for i in range(len(metadata)):
                try:
                    week = float(metadata[i]["prepost"])
                except (TypeError, ValueError):
                    continue
                mu_i = mu[i].cpu().numpy()
                d = uTraining.get_normalized_mahalanobis_distance(mu_i, healthy_mus)
                dmu_by_week[week].append(float(d))

    weeks = sorted(dmu_by_week.keys())
    return weeks, [float(np.mean(dmu_by_week[w])) for w in weeks]


def plot_opencap_stroke_trajectory(
    model,
    loader_OpenCap_stroke,
    healthy_mus,
    device,
    out_dir,
):
    """DMU trajectory for OpenCap stroke participant (in-sample exploratory)."""
    out_dir = Path(out_dir)

    # Method 1: test.py patient-level ordering (when 15 patient buckets exist)
    stroke_subject_distances = uTraining.get_patient_mean_distances(
        model,
        loader_OpenCap_stroke,
        device,
        healthy_mus,
        condition=None,
        prepost=None,
        agg="mean",
    )

    distances_by_week = None
    plot_weeks = None

    if len(stroke_subject_distances) == len(ORDERING):
        inv_order = {week: i for i, week in enumerate(ORDERING)}
        distances_by_week = [
            stroke_subject_distances[inv_order[w]] for w in sorted(inv_order)
        ]
        plot_weeks = ACTUAL_WEEKS
        print("Using test.py patient-index ordering for OpenCap stroke DMU trajectory.")
    else:
        print(
            f"Patient-level distances length {len(stroke_subject_distances)} != "
            f"{len(ORDERING)}; using prepost week grouping."
        )

    # Method 2: robust prepost grouping
    weeks_pp, dmu_pp = compute_dmu_by_prepost_week(
        model, loader_OpenCap_stroke, healthy_mus, device
    )

    if distances_by_week is None and len(weeks_pp) > 0:
        plot_weeks = weeks_pp
        distances_by_week = dmu_pp

    if distances_by_week is None or len(distances_by_week) == 0:
        print("Warning: could not build OpenCap stroke DMU trajectory.")
        return

    for w, d in zip(plot_weeks, distances_by_week):
        print(f"  Week {w}: DMU = {d:.4f}")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(plot_weeks, distances_by_week, marker="o", label="DMU (mean unimpaired ref)")
    ax.set_xlabel("Week (prepost)")
    ax.set_ylabel("DMU")
    ax.set_title(
        "OpenCap Stroke DMU Trajectory (final model, in-sample exploratory)"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "opencap_stroke_dmu_trajectory.svg", format="svg", dpi=300)
    plt.close(fig)

    window_size = 3
    if len(distances_by_week) >= 2:
        smoothed = causal_moving_average(distances_by_week, window_size)
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.plot(
            plot_weeks,
            smoothed,
            marker="o",
            label=f"Smoothed DMU (window={window_size})",
        )
        ax2.set_xlabel("Week (prepost)")
        ax2.set_ylabel("DMU")
        ax2.set_title(
            "OpenCap Stroke Smoothed DMU Trajectory (final model, in-sample)"
        )
        ax2.legend()
        fig2.tight_layout()
        fig2.savefig(
            out_dir / "opencap_stroke_dmu_trajectory_smoothed.svg", format="svg", dpi=300
        )
        plt.close(fig2)


def run_three_way_classifier_cv(
    subject_dicts,
    label_map,
    class_names,
    out_dir,
    preds_filename="condition_classifier_predictions.csv",
    figure_filename="condition_classifier_cv.svg",
    plot_title="5-Fold CV (3-class)",
):
    """5-fold stratified SVM on patient-averaged mu (no VAE finetuning)."""
    out_dir = Path(out_dir)
    X, y, pids = [], [], []
    for label_str, subj_dict in subject_dicts:
        for pid, sample in subj_dict.items():
            X.append(sample["mu"])
            y.append(label_map[label_str])
            pids.append(pid)

    X = np.array(X)
    y = np.array(y)
    pids = np.array(pids)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    all_y_true, all_y_pred = [], []
    all_rows = []
    fold_sv_totals = []

    inv_label_map = {v: k for k, v in label_map.items()}
    # sklearn n_support_ is ordered by sorted unique class labels
    sorted_class_ids = sorted(set(y))
    sorted_class_names = [inv_label_map[i] for i in sorted_class_ids]

    for fold_idx, (train_index, test_index) in enumerate(skf.split(X, y), start=1):
        clf = SVC(kernel="rbf", C=1, gamma="scale", class_weight="balanced")
        clf.fit(X[train_index], y[train_index])
        y_pred = clf.predict(X[test_index])
        all_y_true.extend(y[test_index].tolist())
        all_y_pred.extend(y_pred.tolist())
        for pid, yt, yp in zip(pids[test_index], y[test_index], y_pred):
            all_rows.append(
                {"pid": pid, "fold": fold_idx, "y_true": int(yt), "y_pred": int(yp)}
            )

        n_train = len(train_index)
        n_sv_total = int(clf.support_vectors_.shape[0])
        fold_sv_totals.append(n_sv_total)
        n_sv_per_class = {
            name: int(n)
            for name, n in zip(sorted_class_names, clf.n_support_)
        }
        per_class_str = ", ".join(
            f"{name}={n_sv_per_class[name]}" for name in sorted_class_names
        )
        print(
            f"  Fold {fold_idx}: {n_sv_total}/{n_train} support vectors retained "
            f"({n_sv_total / n_train * 100:.1f}% of train); per class: {per_class_str}"
        )

    bal_acc = balanced_accuracy_score(all_y_true, all_y_pred)
    print(f"\n{plot_title}")
    print(f"Balanced accuracy: {bal_acc:.4f}")
    print(
        f"SVM support vectors (mean ± std over folds): "
        f"{np.mean(fold_sv_totals):.1f} ± {np.std(fold_sv_totals):.1f} "
        f"(range {min(fold_sv_totals)}–{max(fold_sv_totals)})"
    )
    print(classification_report(all_y_true, all_y_pred, target_names=class_names))

    df_preds = pd.DataFrame(all_rows).sort_values(["fold", "pid"]).reset_index(drop=True)
    df_preds.to_csv(out_dir / preds_filename, index=False)

    cm = confusion_matrix(all_y_true, all_y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{plot_title}\nBal. acc = {bal_acc:.3f}")
    fig.tight_layout()
    fig.savefig(out_dir / figure_filename, format="svg", dpi=300)
    plt.close(fig)

    return bal_acc, df_preds


def main():
    parser = argparse.ArgumentParser(description="Train final VAE and run evaluations.")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Load existing vae_final.pth instead of training.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Normalization (healthy + OpenCap subtalar override) ---
    print("\n=== Computing normalization parameters ===")
    train_loader_healthy_noWeighting, _ = makeDataset_noWeighting(
        healthy_datasets, analysis_angles, batch_size=batch_size
    )
    train_loader_OpenCap_noWeighting, _ = makeDataset_noWeighting(
        OpenCap_healthy_datasets, analysis_angles, batch_size=batch_size
    )
    mean, std = compute_normalization_with_subtalar_override(
        train_loader_healthy_noWeighting,
        train_loader_OpenCap_noWeighting,
        all_angles,
    )
    mean = mean.to(device)
    std = std.to(device)
    std[std == 0] = 1e-6

    np.save(OUT_DIR / "mean_final.npy", mean.cpu().numpy())
    np.save(OUT_DIR / "std_final.npy", std.cpu().numpy())
    normalization_params = (mean, std)

    model = uModels.VariationalAutoEncoder(
        input_dim,
        hidden_layers,
        z_dims,
        dropout=dropout,
        num_masked=joint_masks,
        timepoint_mask=timepoint_masks,
        use_gs_regressor=use_regression,
        normalize=normalization_params,
    ).to(device)

    # --- Train on all_datasets (fixed epochs, no early stopping) ---
    if args.skip_train and VAE_SAVE_PATH.exists():
        print(f"\n=== Loading existing model from {VAE_SAVE_PATH} ===")
        model.load_state_dict(torch.load(VAE_SAVE_PATH, map_location=device, weights_only=True))
    else:
        print("\n=== Training final VAE on all_datasets ===")
        train_loader_full = make_full_train_loader(
            all_datasets, analysis_angles, batch_size=batch_size
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        train_losses, val_losses = uTraining.train_vae(
            model,
            optimizer,
            train_loader_full,
            train_loader_full,
            device,
            numJoints,
            time_steps,
            num_epochs,
            scale_cache,
        )
        torch.save(model.state_dict(), VAE_SAVE_PATH)
        print(f"Saved model to {VAE_SAVE_PATH}")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(train_losses, label="train")
        ax.plot(val_losses, label="val (same data, monitoring)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Final VAE training losses")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / "training_losses.svg", format="svg", dpi=300)
        plt.close(fig)

    model.eval()

    # --- DMU reference ---
    print("\n=== Building and saving DMU reference ===")
    healthy_mus = uTraining.healthy_mu_values(
        model, train_loader_healthy_noWeighting, device, filter_by_gait_speed=True
    )
    print(f"Healthy reference strides (18-65y, gs>=1.2): {healthy_mus.shape[0]}")
    save_healthy_dmu_reference(healthy_mus, OUT_DIR)

    plot_dmu_distribution_kde(
        model,
        train_loader_healthy_noWeighting,
        healthy_mus,
        device,
        OUT_DIR,
        batch_size=batch_size,
    )

    # --- OpenCap stroke longitudinal DMU ---
    print("\n=== OpenCap stroke DMU trajectory ===")
    loader_OpenCap_stroke = makeDataset_no_split(
        OpenCap_stroke_dataset, analysis_angles, batch_size=batch_size
    )
    plot_opencap_stroke_trajectory(
        model,
        loader_OpenCap_stroke,
        healthy_mus,
        device,
        OUT_DIR,
    )

    # --- 5-fold 3-way classifier: Control / Stroke / Parkinsons (OFF) ---
    print("\n=== 3-way classifier: Control / Stroke / Parkinsons OFF ===")
    control_dict = {}
    for path in control_classifier_datasets:
        loader_ctrl = makeDataset_no_split(path, analysis_angles, batch_size=batch_size)
        control_dict.update(
            build_patient_avg_mu_dict(
                model, loader_ctrl, device, tag_substring="healthy"
            )
        )

    loader_stroke = makeDataset_no_split(
        stroke_classifier_dataset, analysis_angles, batch_size=batch_size
    )
    stroke_dict = build_patient_avg_mu_dict(
        model, loader_stroke, device, tag_substring="Stroke"
    )

    loader_pd = makeDataset_no_split(
        pd_classifier_dataset, analysis_angles, batch_size=batch_size
    )
    pd_off_dict = build_patient_avg_mu_dict(
        model, loader_pd, device, prepost="off"
    )

    print(
        f"Classifier cohort sizes: control={len(control_dict)}, "
        f"stroke={len(stroke_dict)}, parkinsons_off={len(pd_off_dict)}"
    )

    subject_dicts = [
        ("Control", control_dict),
        ("Stroke", stroke_dict),
        ("Parkinsons", pd_off_dict),
    ]
    label_map = {"Control": 0, "Stroke": 1, "Parkinsons": 2}
    class_names = ["Control", "Stroke", "Parkinsons"]

    run_three_way_classifier_cv(
        subject_dicts,
        label_map,
        class_names,
        OUT_DIR,
        preds_filename="condition_classifier_predictions.csv",
        figure_filename="condition_classifier_cv.svg",
        plot_title="5-Fold CV: Control / Stroke / Parkinsons (OFF)",
    )

    # --- 5-fold 3-way classifier: OpenCap Healthy / DM / FSHD ---
    print("\n=== 3-way classifier: OpenCap Healthy / Myotonic Dystrophy / FSHD ===")
    loader_opencap_healthy = makeDataset_no_split(
        OpenCap_healthy_datasets[0], analysis_angles, batch_size=batch_size
    )
    opencap_healthy_dict = build_patient_avg_mu_dict(
        model, loader_opencap_healthy, device, tag_substring="healthy"
    )

    loader_dm = makeDataset_no_split(DM_dataset, analysis_angles, batch_size=batch_size)
    dm_dict = build_patient_avg_mu_dict(
        model, loader_dm, device, tag_substring="DM"
    )

    loader_fshd = makeDataset_no_split(FSHD_dataset, analysis_angles, batch_size=batch_size)
    fshd_dict = build_patient_avg_mu_dict(
        model, loader_fshd, device, tag_substring="FSHD"
    )

    print(
        f"Classifier cohort sizes: opencap_healthy={len(opencap_healthy_dict)}, "
        f"dm={len(dm_dict)}, fshd={len(fshd_dict)}"
    )

    nm_subject_dicts = [
        ("OpenCap Healthy", opencap_healthy_dict),
        ("Myotonic Dystrophy", dm_dict),
        ("FSHD", fshd_dict),
    ]
    nm_label_map = {"OpenCap Healthy": 0, "Myotonic Dystrophy": 1, "FSHD": 2}
    nm_class_names = ["OpenCap Healthy", "Myotonic Dystrophy", "FSHD"]

    run_three_way_classifier_cv(
        nm_subject_dicts,
        nm_label_map,
        nm_class_names,
        OUT_DIR,
        preds_filename="nm_classifier_predictions.csv",
        figure_filename="nm_classifier_cv.svg",
        plot_title="5-Fold CV: OpenCap Healthy / Myotonic Dystrophy / FSHD",
    )

    print(f"\nDone. Artifacts saved under {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
