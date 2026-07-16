"""
Load the trained final VAE (saved_models_final), build per-patient averaged latents
for Control, Stroke, Parkinson's (off medication), and HOA (pre-total-hip-replacement),
then produce a 3D UMAP with true labels and a 5-fold SVM (balanced accuracy) classifier.
"""
import sys

import numpy as np
import torch
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)
import umap.umap_ as umap

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils"))

import utilsModels as uModels
from utilsUniversalDatasets import makeDataset_no_split
from train_final_model import (
    OUT_DIR,
    SEED,
    analysis_angles,
    batch_size,
    build_patient_avg_mu_dict,
    control_classifier_datasets,
    dropout,
    hidden_layers,
    HOA_dataset,
    input_dim,
    pd_classifier_dataset,
    run_three_way_classifier_cv,
    stroke_classifier_dataset,
    use_regression,
    z_dims,
)

VAE_SAVE_PATH = OUT_DIR / "vae_final.pth"
MEAN_PATH = OUT_DIR / "mean_final.npy"
STD_PATH = OUT_DIR / "std_final.npy"

CLASS_ORDER = ["Control", "Stroke", "PD", "HOA"]
CLASS_COLORS = {
    "Control": "#1fa760",
    "Stroke": "#e3427e",
    "PD": "#2297d3",
    "HOA": "#a08c37",
}


def load_final_model(device):
    """Reconstruct the VAE and load trained weights + normalization (no retraining)."""
    missing = [p for p in (VAE_SAVE_PATH, MEAN_PATH, STD_PATH) if not p.exists()]
    if missing:
        missing_str = "\n  ".join(str(p) for p in missing)
        sys.exit(
            "Missing required model artifacts:\n  "
            f"{missing_str}\n"
            "Run `python train_final_model.py` first to train and save the final VAE."
        )

    mean = torch.from_numpy(np.load(MEAN_PATH)).to(device)
    std = torch.from_numpy(np.load(STD_PATH)).to(device)
    std[std == 0] = 1e-6
    normalization_params = (mean, std)

    model = uModels.VariationalAutoEncoder(
        input_dim,
        hidden_layers,
        z_dims,
        dropout=dropout,
        use_gs_regressor=use_regression,
        normalize=normalization_params,
    ).to(device)
    model.load_state_dict(
        torch.load(VAE_SAVE_PATH, map_location=device, weights_only=True)
    )
    model.eval()
    print(f"Loaded final VAE from {VAE_SAVE_PATH}")
    return model


def build_cohorts(model, device):
    """Per-patient averaged mu for each of the four cohorts."""
    control_dict = {}
    for path in control_classifier_datasets:
        loader_ctrl = makeDataset_no_split(path, analysis_angles, batch_size=batch_size)
        control_dict.update(
            build_patient_avg_mu_dict(model, loader_ctrl, device, tag_substring="healthy")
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
    pd_off_dict = build_patient_avg_mu_dict(model, loader_pd, device, prepost="off")

    loader_hoa = makeDataset_no_split(
        HOA_dataset, analysis_angles, batch_size=batch_size
    )
    hoa_pre_dict = build_patient_avg_mu_dict(model, loader_hoa, device, prepost="pre")

    print(
        f"Cohort sizes: control={len(control_dict)}, stroke={len(stroke_dict)}, "
        f"pd_off={len(pd_off_dict)}, hoa_pre={len(hoa_pre_dict)}"
    )
    return {
        "Control": control_dict,
        "Stroke": stroke_dict,
        "PD": pd_off_dict,
        "HOA": hoa_pre_dict,
    }


def stack_latents(cohorts):
    """Stack averaged mu vectors and string labels across cohorts."""
    X, labels = [], []
    for label in CLASS_ORDER:
        for sample in cohorts[label].values():
            X.append(sample["mu"])
            labels.append(label)
    return np.array(X), np.array(labels)


def plot_umap_3d(X, labels, out_dir):
    """3D UMAP of averaged latents colored by true label."""
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=3,
        metric="euclidean",
        random_state=SEED,
    )
    emb = reducer.fit_transform(X)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    for label in CLASS_ORDER:
        m = labels == label
        if not np.any(m):
            continue
        ax.scatter(
            emb[m, 0],
            emb[m, 1],
            emb[m, 2],
            c=CLASS_COLORS[label],
            label=label,
            s=28,
            alpha=0.8,
            edgecolors="none",
        )

    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_zlabel("UMAP-3")
    ax.set_title("3D UMAP of patient-averaged latents (true labels)")

    handles = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="",
            markerfacecolor=CLASS_COLORS[label],
            markeredgecolor="none",
            markersize=8,
            label=label,
        )
        for label in CLASS_ORDER
    ]
    ax.legend(handles=handles, loc="upper right")

    fig.tight_layout()
    svg_path = out_dir / "umap3d_4class.svg"
    png_path = out_dir / "umap3d_4class.png"
    fig.savefig(svg_path, format="svg", dpi=300)
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {svg_path}")
    print(f"Saved {png_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = load_final_model(device)
    cohorts = build_cohorts(model, device)

    X, labels = stack_latents(cohorts)
    print(f"Total patients for UMAP/SVM: {len(labels)} (latent dim {X.shape[1]})")

    plot_umap_3d(X, labels, OUT_DIR)

    subject_dicts = [(label, cohorts[label]) for label in CLASS_ORDER]
    label_map = {label: i for i, label in enumerate(CLASS_ORDER)}
    run_three_way_classifier_cv(
        subject_dicts,
        label_map,
        CLASS_ORDER,
        OUT_DIR,
        preds_filename="umap_svm_4class_predictions.csv",
        figure_filename="umap_svm_4class_cv.svg",
        plot_title="5-Fold CV: Control / Stroke / PD (OFF) / HOA (pre)",
    )

    print(f"\nDone. Artifacts saved under {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
