"""
Evaluate the trained final VAE: per-participant reconstruction MAE.

Translations are reported in cm, joint angles in degrees. For each participant the
error is averaged across strides, timepoints, and laterality (ips+contra) first;
then mean +/- std and median [Q1, Q3] are computed across participants for the
All / Unimpaired / Impaired cohorts. Added OpenCap myotonic dystrophy and FSHD
visits are included with the original cohorts; they fall in All and Impaired.
Results are printed and saved to Excel.
"""
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils"))

from train_final_model import (
    DATA_ROOT,
    OUT_DIR,
    all_angles,
    all_datasets,
    analysis_angles,
    batch_size,
)
from umap_svm_4class_final_model import load_final_model
from utilsUniversalDatasets import makeDataset_no_split

# ---------------------------------------------------------------------------
# Cohort assignment
# ---------------------------------------------------------------------------
UNIMPAIRED_TAGS = ("healthy", "elderly")


def _tag_is_unimpaired(subject_tags):
    """subjectTags is a stringified list, e.g. \"['healthy']\"."""
    tags = str(subject_tags).lower()
    return any(t in tags for t in UNIMPAIRED_TAGS)


def _subject_key(dataset_name, patient_id):
    """
    Collapse the longitudinally-collected OpenCap stroke participant into a single
    subject. She is stored as one 'participant' per week (patientId LongStroke_weekN)
    for other evaluations / training, but here all her weeks are averaged together.
    """
    if str(patient_id).startswith("LongStroke_week"):
        return f"{dataset_name}|LongStroke"
    return f"{dataset_name}|{patient_id}"


# ---------------------------------------------------------------------------
# Channel groups (indices into all_angles / feature dim)
# ---------------------------------------------------------------------------
def _idx(*names):
    return [all_angles.index(n) for n in names]


TRANSLATION_CHANNELS = set(_idx("pelvis_tx", "pelvis_ty", "pelvis_tz"))
TIME_CHANNEL = all_angles.index("time")

# Metric definition: name -> (list of channel indices, unit)
METRICS = {
    # Translations (cm)
    "Pelvis translation (tx+ty+tz)": (_idx("pelvis_tx", "pelvis_ty", "pelvis_tz"), "cm"),
    "Pelvis Tx": (_idx("pelvis_tx"), "cm"),
    "Pelvis Ty": (_idx("pelvis_ty"), "cm"),
    "Pelvis Tz": (_idx("pelvis_tz"), "cm"),
    # Angle summaries (deg)
    "All channels (incl. subtalar+arms)": (
        [i for i in range(len(all_angles)) if i != TIME_CHANNEL and i not in TRANSLATION_CHANNELS],
        "deg",
    ),
    "All listed joints": (
        _idx(
            "pelvis_tilt", "pelvis_list", "pelvis_rotation",
            "lumbar_extension", "lumbar_bending", "lumbar_rotation",
            "hip_flexion_ips", "hip_flexion_contra",
            "hip_adduction_ips", "hip_adduction_contra",
            "hip_rotation_ips", "hip_rotation_contra",
            "knee_angle_ips", "knee_angle_contra",
            "ankle_angle_ips", "ankle_angle_contra",
        ),
        "deg",
    ),
    # Pelvis rotations (deg)
    "Pelvis (3 DOF)": (_idx("pelvis_tilt", "pelvis_list", "pelvis_rotation"), "deg"),
    "Pelvis tilt": (_idx("pelvis_tilt"), "deg"),
    "Pelvis list": (_idx("pelvis_list"), "deg"),
    "Pelvis rotation": (_idx("pelvis_rotation"), "deg"),
    # Lumbar (deg)
    "Lumbar (3 DOF)": (_idx("lumbar_extension", "lumbar_bending", "lumbar_rotation"), "deg"),
    "Lumbar extension": (_idx("lumbar_extension"), "deg"),
    "Lumbar bending": (_idx("lumbar_bending"), "deg"),
    "Lumbar rotation": (_idx("lumbar_rotation"), "deg"),
    # Hip (deg), laterality-averaged
    "Hip (3 DOF)": (
        _idx(
            "hip_flexion_ips", "hip_flexion_contra",
            "hip_adduction_ips", "hip_adduction_contra",
            "hip_rotation_ips", "hip_rotation_contra",
        ),
        "deg",
    ),
    "Hip flexion": (_idx("hip_flexion_ips", "hip_flexion_contra"), "deg"),
    "Hip adduction": (_idx("hip_adduction_ips", "hip_adduction_contra"), "deg"),
    "Hip rotation": (_idx("hip_rotation_ips", "hip_rotation_contra"), "deg"),
    # Knee / Ankle (deg), laterality-averaged
    "Knee": (_idx("knee_angle_ips", "knee_angle_contra"), "deg"),
    "Ankle": (_idx("ankle_angle_ips", "ankle_angle_contra"), "deg"),
}


# ---------------------------------------------------------------------------
# Error accumulation
# ---------------------------------------------------------------------------
def accumulate_errors(model, device):
    """
    Returns:
      err_sum[subject]  -> np.array (n_channels,) summed abs error (cm for translations, deg for angles)
      err_count[subject]-> np.array (n_channels,) element counts (masked channels excluded)
      cohort[subject]   -> "Unimpaired" | "Impaired"
    """
    n_channels = len(all_angles)
    err_sum = defaultdict(lambda: np.zeros(n_channels, dtype=np.float64))
    err_count = defaultdict(lambda: np.zeros(n_channels, dtype=np.float64))
    cohort = {}

    trans_idx = np.array(sorted(TRANSLATION_CHANNELS))

    model.eval()
    # Added disease visits join the original cohorts. They are impaired, so they
    # enter All and Impaired and stay out of Unimpaired.
    reconstruction_datasets = list(all_datasets) + [
        os.path.join(DATA_ROOT, "OpenCap_NMD_DM"),
        os.path.join(DATA_ROOT, "OpenCap_NMD_FSHD"),
    ]
    for dataset_path in reconstruction_datasets:
        dataset_name = dataset_path.replace("\\", "/").rstrip("/").split("/")[-1]
        loader = makeDataset_no_split(dataset_path, analysis_angles, batch_size=batch_size)

        with torch.no_grad():
            for batch in loader:
                features = batch["features"].to(device)
                metadata = batch["metadata"]
                mask = batch["mask"].cpu().numpy()  # (B, n_channels), 1=trustworthy

                x_recon, _, _, _, _ = model(features, use_reparam=False)

                abs_err = (x_recon - features).abs().cpu().numpy()  # (B, 24, C)
                # meters -> cm for translation channels
                abs_err[:, :, trans_idx] *= 100.0

                # sum over timepoints -> (B, C); count of timepoints per channel
                stride_err_sum = abs_err.sum(axis=1)  # (B, C)
                n_timepoints = abs_err.shape[1]

                for i in range(len(metadata)):
                    pid = metadata[i]["patientId"]
                    subject = _subject_key(dataset_name, pid)
                    if subject not in cohort:
                        cohort[subject] = (
                            "Unimpaired"
                            if _tag_is_unimpaired(metadata[i]["subjectTags"])
                            else "Impaired"
                        )
                    m = mask[i]  # (C,) 1=keep
                    err_sum[subject] += stride_err_sum[i] * m
                    err_count[subject] += n_timepoints * m

    return err_sum, err_count, cohort


# ---------------------------------------------------------------------------
# Per-participant metrics
# ---------------------------------------------------------------------------
def per_participant_metrics(err_sum, err_count, cohort):
    """Build a DataFrame: rows = subjects, columns = metric names + 'cohort'."""
    rows = {}
    for subject in err_sum:
        s = err_sum[subject]
        c = err_count[subject]
        metric_vals = {}
        for name, (channels, _unit) in METRICS.items():
            ch = np.array(channels)
            total_sum = s[ch].sum()
            total_cnt = c[ch].sum()
            metric_vals[name] = (total_sum / total_cnt) if total_cnt > 0 else np.nan
        metric_vals["cohort"] = cohort[subject]
        rows[subject] = metric_vals
    return pd.DataFrame.from_dict(rows, orient="index")


# ---------------------------------------------------------------------------
# Cohort statistics
# ---------------------------------------------------------------------------
def cohort_stats(per_subject_df):
    cohorts = {
        "All": per_subject_df,
        "Unimpaired": per_subject_df[per_subject_df["cohort"] == "Unimpaired"],
        "Impaired": per_subject_df[per_subject_df["cohort"] == "Impaired"],
    }
    stat_names = ["mean", "std", "median", "Q1", "Q3", "n"]

    numeric_cols = {}
    formatted_cols = {}
    for cohort_name, df in cohorts.items():
        for stat in stat_names:
            numeric_cols[(cohort_name, stat)] = []
        formatted_cols[(cohort_name, "mean +/- std")] = []
        formatted_cols[(cohort_name, "median [Q1, Q3]")] = []

    units = []
    for name, (_channels, unit) in METRICS.items():
        units.append(unit)
        for cohort_name, df in cohorts.items():
            vals = df[name].to_numpy(dtype=float)
            vals = vals[~np.isnan(vals)]
            n = int(vals.size)
            if n > 0:
                mean = float(np.mean(vals))
                std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
                median = float(np.median(vals))
                q1 = float(np.percentile(vals, 25))
                q3 = float(np.percentile(vals, 75))
            else:
                mean = std = median = q1 = q3 = np.nan

            numeric_cols[(cohort_name, "mean")].append(mean)
            numeric_cols[(cohort_name, "std")].append(std)
            numeric_cols[(cohort_name, "median")].append(median)
            numeric_cols[(cohort_name, "Q1")].append(q1)
            numeric_cols[(cohort_name, "Q3")].append(q3)
            numeric_cols[(cohort_name, "n")].append(n)

            formatted_cols[(cohort_name, "mean +/- std")].append(
                f"{mean:.3f} +/- {std:.3f}" if n > 0 else "n/a"
            )
            formatted_cols[(cohort_name, "median [Q1, Q3]")].append(
                f"{median:.3f} [{q1:.3f}, {q3:.3f}]" if n > 0 else "n/a"
            )

    index = pd.Index(list(METRICS.keys()), name="Metric")

    numeric_df = pd.DataFrame(numeric_cols, index=index)
    numeric_df.insert(0, ("", "Unit"), units)
    numeric_df.columns = pd.MultiIndex.from_tuples(numeric_df.columns)

    formatted_df = pd.DataFrame(formatted_cols, index=index)
    formatted_df.insert(0, ("", "Unit"), units)
    formatted_df.columns = pd.MultiIndex.from_tuples(formatted_df.columns)

    return numeric_df, formatted_df, {k: len(v) for k, v in cohorts.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = load_final_model(device)

    print("\n=== Accumulating reconstruction errors ===")
    err_sum, err_count, cohort = accumulate_errors(model, device)

    per_subject_df = per_participant_metrics(err_sum, err_count, cohort)
    n_unimp = int((per_subject_df["cohort"] == "Unimpaired").sum())
    n_imp = int((per_subject_df["cohort"] == "Impaired").sum())
    print(
        f"\nParticipants: total={len(per_subject_df)}, "
        f"unimpaired={n_unimp}, impaired={n_imp}"
    )

    numeric_df, formatted_df, cohort_sizes = cohort_stats(per_subject_df)

    print("\n=== Reconstruction MAE (mean +/- std and median [Q1, Q3]) ===")
    print(f"Cohort sizes: {cohort_sizes}")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(formatted_df.to_string())

    xlsx_path = OUT_DIR / "reconstruction_error_summary.xlsx"
    try:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            formatted_df.to_excel(writer, sheet_name="formatted")
            numeric_df.to_excel(writer, sheet_name="summary")
            per_subject_df.to_excel(writer, sheet_name="per_participant")
        print(f"\nSaved {xlsx_path}")
    except ImportError:
        csv_path = OUT_DIR / "reconstruction_error_summary.csv"
        formatted_df.to_csv(csv_path)
        print(
            f"\nopenpyxl not available; saved CSV instead: {csv_path}\n"
            "Install openpyxl (`pip install openpyxl`) to export Excel."
        )

    print(f"\nDone. Artifacts saved under {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
