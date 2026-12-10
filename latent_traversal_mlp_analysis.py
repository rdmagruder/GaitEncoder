# latent_traversal_mlp_analysis.py
"""
Latent traversal analyses for dampening levels:

1) Arithmetic (global-mean) traversal LOSO analysis.
2) Baseline regret for fixed clinical dampening level.
3) Shallow MLP learned traversal in latent space:
   - CV over subjects (GroupKFold).
   - Final MLP trained on all subjects.
   - Uses saved LOSO KCF regressors (μ+weight) from example_finetune_kcf.py
     to choose dampening with lowest predicted KCF and compute regret.

Usage:
    python latent_traversal_mlp_analysis.py \
        --data_folder /path/to/data \
        --finetuned_model finetuned_model.pth \
        --kcf_reg_dir finetuning_KCF \
        --src_level 3
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import GroupKFold
import joblib
import csv
from datetime import datetime
from collections import defaultdict

# Import joint names & loaders & model builder from script 1
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils"))

from example_finetune import (
    JOINT_NAMES,
    TIME_STEPS_PER_STRIDE,
    load_pretrained_model,
    load_dataset_from_folder,
    set_seed,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[latent_traversal_mlp_analysis] Using device: {device}")


# -----------------------------------------------------------------------------
# Latent extraction & dampening
# -----------------------------------------------------------------------------
# Subject-specific "clinic-like" choices around ~0.8 dampening.
# A single level = clinic would normally pick that level.
# Two levels = 0.8 is between them; we use the average KCF across those levels.
CLINIC_BASELINE_LEVELS = {
    "TF01": [3, 4],
    "TF19": [4],
    "TF24": [2, 3],
    "TF27": [3],
    "TF32": [3, 4],
    "TF38": [3],
    "TF39": [4, 5],
    "TF41": [3],
}

def compute_mu_and_dampening(model, patient_data):
    """
    Extract stride-level μ and dampening (prepost) per subject.
    Returns:
        mu_dict[pid] = { "mu": (n_strides,z), "prepost": (n_strides,) }
    """
    model.eval()
    mu_dict = {}
    for patient_id, data in patient_data.items():
        features = data["features"]
        metadata = data["metadata"]

        n_strides, T, F = features.shape
        if "prepost" not in metadata.columns:
            raise KeyError(f"Column 'prepost' not found in metadata for patient {patient_id}")

        damp_vals = metadata["prepost"].to_numpy()
        if len(damp_vals) != n_strides:
            raise ValueError(
                f"'prepost' length {len(damp_vals)} != n_strides={n_strides} for patient {patient_id}"
            )

        feats_t = torch.tensor(features, dtype=torch.float32, device=device)

        with torch.no_grad():
            batch_size = 64
            mu_patient = []
            for i in range(0, n_strides, batch_size):
                batch = feats_t[i:i + batch_size].contiguous()
                _, _, mu, _, _ = model(batch, use_reparam=False)
                mu_patient.append(mu.cpu().numpy())
            mu_patient = np.vstack(mu_patient)

        mu_dict[patient_id] = {
            "mu": mu_patient,
            "prepost": damp_vals.astype(int),
        }

    return mu_dict


# -----------------------------------------------------------------------------
# Global-mean arithmetic traversal (existing analysis)
# -----------------------------------------------------------------------------
def subject_loso_global_traversal_analysis(
        model,
        patient_data,
        levels=(1, 2, 3, 4, 5),
        src_level=3,
):
    """
    Subject-LOSO global-mean latent traversal from a given starting dampening level.

    For each left-out subject:
      1) Compute global mean μ per level using all OTHER subjects.
      2) Take that subject's mean μ at src_level.
      3) Predict that subject's mean μ at each other level using
             μ_pred_d = μ_subject_src + (μ_global_d - μ_global_src).
      4) Compare to their actual mean μ at that level, normalized by stride noise.
    """
    print(f"\n[Global mean dampening traversal: subject-LOSO from level {src_level}]")
    mu_dict = compute_mu_and_dampening(model, patient_data)
    patient_ids = sorted(mu_dict.keys())

    transition_errors = {lvl: [] for lvl in levels if lvl != src_level}
    transition_errors_global = {lvl: [] for lvl in levels if lvl != src_level}
    transition_stride_noise = {lvl: [] for lvl in levels if lvl != src_level}
    transition_hits = {lvl: [] for lvl in levels if lvl != src_level}

    for test_pid in patient_ids:
        # Build training pool (all other subjects)
        train_mu_list = []
        train_damp_list = []
        for pid in patient_ids:
            if pid == test_pid:
                continue
            train_mu_list.append(mu_dict[pid]["mu"])
            train_damp_list.append(mu_dict[pid]["prepost"])

        if not train_mu_list:
            continue

        train_mu = np.vstack(train_mu_list)
        train_damp = np.concatenate(train_damp_list)

        global_means = {}
        for lvl in levels:
            mask = train_damp == lvl
            if np.any(mask):
                global_means[lvl] = train_mu[mask].mean(axis=0)

        if src_level not in global_means:
            continue

        test_mu = mu_dict[test_pid]["mu"]
        test_damp = mu_dict[test_pid]["prepost"]

        src_mask = test_damp == src_level
        if not np.any(src_mask):
            continue

        mu_src_mean = test_mu[src_mask].mean(axis=0)

        for target_lvl in levels:
            if target_lvl == src_level:
                continue
            if target_lvl not in global_means:
                continue

            tgt_mask = test_damp == target_lvl
            if not np.any(tgt_mask):
                continue

            mu_tgt_true = test_mu[tgt_mask]
            mu_tgt_true_mean = mu_tgt_true.mean(axis=0)

            diffs = mu_tgt_true - mu_tgt_true_mean[None, :]
            stride_dists = np.linalg.norm(diffs, axis=1)
            stride_noise = float(np.mean(stride_dists))
            if stride_noise <= 1e-8:
                continue

            delta = global_means[target_lvl] - global_means[src_level]
            mu_tgt_pred = mu_src_mean + delta
            l2_err_traversal = float(np.linalg.norm(mu_tgt_pred - mu_tgt_true_mean))

            mu_tgt_pred_global = global_means[target_lvl]
            l2_err_global = float(np.linalg.norm(mu_tgt_pred_global - mu_tgt_true_mean))

            transition_errors[target_lvl].append(l2_err_traversal)
            transition_errors_global[target_lvl].append(l2_err_global)
            transition_stride_noise[target_lvl].append(stride_noise)

            lvl_present = sorted(global_means.keys())
            dists = [np.linalg.norm(mu_tgt_pred - global_means[l]) for l in lvl_present]
            pred_lvl = lvl_present[int(np.argmin(dists))]
            transition_hits[target_lvl].append(1 if pred_lvl == target_lvl else 0)

    for lvl in levels:
        if lvl == src_level:
            continue

        errs = transition_errors.get(lvl, [])
        errs_global = transition_errors_global.get(lvl, [])
        noises = transition_stride_noise.get(lvl, [])
        hits = transition_hits.get(lvl, [])

        if len(errs) == 0 or len(noises) == 0:
            print(
                f"  {src_level} → {lvl}: no eligible subjects "
                f"(missing level {src_level} or {lvl}, or zero stride noise)."
            )
            continue

        errs = np.array(errs)
        errs_global = np.array(errs_global)
        noises = np.array(noises)

        mean_err = float(np.mean(errs))
        std_err = float(np.std(errs))
        mean_err_global = float(np.mean(errs_global))
        std_err_global = float(np.std(errs_global))

        norm_errs = errs / noises
        norm_errs_global = errs_global / noises

        mean_norm = float(np.mean(norm_errs))
        std_norm = float(np.std(norm_errs))
        mean_norm_global = float(np.mean(norm_errs_global))
        std_norm_global = float(np.std(norm_errs_global))

        acc = float(np.mean(hits)) * 100.0 if hits else float("nan")

        print(
            f"  {src_level} → {lvl}: "
            f"normalized traversal L2 = {mean_norm:.2f}× ± {std_norm:.2f}× stride noise "
            f"(baseline global μ_d: {mean_norm_global:.2f}× ± {std_norm_global:.2f}×), "
            f"nearest-level match = {acc:.1f}% (N={len(errs)} subjects)"
        )


# -----------------------------------------------------------------------------
# Baseline regret for simple clinical strategies
# -----------------------------------------------------------------------------
def baseline_regret_simple(damp_all, y_kcf_all, pid_all,
                           strategy="fixed", fixed_level=3):
    """
    Baseline regret for trivial predictors:
      - strategy="fixed": always choose fixed_level (or nearest available).
      - strategy="global_best": choose globally best level (by mean KCF).

    Returns:
        list of dict per subject, and prints summary.
    """
    damp_all = np.asarray(damp_all).astype(int)
    y_kcf_all = np.asarray(y_kcf_all)
    pid_all = np.asarray(pid_all)

    unique_pids = np.unique(pid_all)

    global_mean_kcf_by_level = {}
    for lvl in np.unique(damp_all):
        lvl_mask = (damp_all == lvl)
        if np.any(lvl_mask):
            global_mean_kcf_by_level[lvl] = float(y_kcf_all[lvl_mask].mean())

    if strategy == "global_best":
        if not global_mean_kcf_by_level:
            raise ValueError("No levels found to compute global_best baseline.")
        global_best_level = min(global_mean_kcf_by_level, key=global_mean_kcf_by_level.get)
        print(f"\n[Baseline '{strategy}'] Global best level (by mean KCF) = {global_best_level}")
    else:
        global_best_level = None

    recs = []
    print(f"\n[Baseline regret: strategy='{strategy}', fixed_level={fixed_level}]")

    for pid in unique_pids:
        subj_mask = (pid_all == pid)
        y_subj = y_kcf_all[subj_mask]
        damp_subj = damp_all[subj_mask]
        levels_subj = np.unique(damp_subj)

        true_kcf_by_level = {}
        for lvl in levels_subj:
            m = (damp_subj == lvl)
            true_kcf_by_level[lvl] = float(y_subj[m].mean())
        if not true_kcf_by_level:
            continue

        true_best_level = min(true_kcf_by_level, key=true_kcf_by_level.get)
        true_best_kcf = true_kcf_by_level[true_best_level]

        if strategy == "fixed":
            if fixed_level in levels_subj:
                rec_level = fixed_level
            else:
                rec_level = min(levels_subj, key=lambda l: abs(l - fixed_level))
        elif strategy == "global_best":
            if global_best_level in levels_subj:
                rec_level = global_best_level
            else:
                rec_level = min(levels_subj, key=lambda l: abs(l - global_best_level))
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        true_rec_kcf = true_kcf_by_level[rec_level]
        regret = true_rec_kcf - true_best_kcf

        recs.append({
            "pid": pid,
            "rec_level": rec_level,
            "true_best_level": true_best_level,
            "regret": regret,
            "true_rec_kcf": true_rec_kcf,
            "true_best_kcf": true_best_kcf,
        })

    if not recs:
        print("  No valid subjects for baseline regret analysis.")
        return []

    print("\n  Per-subject baseline recommendations:")
    for r in recs:
        print(
            f"    Subject {r['pid']}: "
            f"recommended = {r['rec_level']}, "
            f"true_best = {r['true_best_level']}, "
            f"regret = {r['regret']:.3f} "
            f"(true KCF at rec = {r['true_rec_kcf']:.3f}, "
            f"true KCF at true_best = {r['true_best_kcf']:.3f})"
        )

    regrets = np.array([r["regret"] for r in recs])
    print("\n  Baseline summary across subjects:")
    print(f"    mean regret   = {regrets.mean():.3f}")
    print(f"    median regret = {np.median(regrets):.3f}")
    print(f"    max regret    = {regrets.max():.3f}")
    return recs

def baseline_regret_clinic_like(damp_all, y_kcf_all, pid_all, clinic_levels_dict):
    """
    Baseline regret using subject-specific, clinic-like choices around ~0.8.

    For each subject pid:
      - Look up allowed "0.8-ish" level(s) in clinic_levels_dict[pid].
        * If only one level -> clinic picks that level.
        * If two (or more) levels -> treat "0.8" as between them and use
          the average of the true mean KCF across those levels as the
          effective KCF for the baseline.
      - Compute regret relative to the subject's true best discrete level.

    Returns:
        list of dict per subject, and prints summary.
    """
    damp_all = np.asarray(damp_all).astype(int)
    y_kcf_all = np.asarray(y_kcf_all)
    pid_all = np.asarray(pid_all)

    unique_pids = np.unique(pid_all)
    recs = []

    print("\n[Baseline regret: subject-specific clinic-like '0.8' choices]")

    for pid in unique_pids:
        if pid not in clinic_levels_dict:
            # No clinic mapping provided; skip or handle separately if you want.
            print(f"  Subject {pid}: no clinic baseline mapping defined, skipping.")
            continue

        subj_mask = (pid_all == pid)
        y_subj = y_kcf_all[subj_mask]
        damp_subj = damp_all[subj_mask]
        levels_subj = np.unique(damp_subj)

        # True mean KCF per level for this subject
        true_kcf_by_level = {}
        for lvl in levels_subj:
            m = (damp_subj == lvl)
            true_kcf_by_level[lvl] = float(y_subj[m].mean())
        if not true_kcf_by_level:
            continue

        # True best level and KCF
        true_best_level = min(true_kcf_by_level, key=true_kcf_by_level.get)
        true_best_kcf = true_kcf_by_level[true_best_level]

        # Clinic-allowed levels for this subject (e.g., [3,4] around 0.8)
        allowed = clinic_levels_dict[pid]
        # Keep only those levels that this subject actually has data for
        allowed_present = [lvl for lvl in allowed if lvl in levels_subj]
        if len(allowed_present) == 0:
            print(f"  Subject {pid}: clinic levels {allowed} not present in data, skipping.")
            continue

        if len(allowed_present) == 1:
            # Clinic effectively picks that single level
            rec_levels = allowed_present
            rec_kcf = true_kcf_by_level[allowed_present[0]]
        else:
            # "0.8" lies between multiple discrete levels → use average KCF
            rec_levels = allowed_present
            rec_kcf = float(np.mean([true_kcf_by_level[lvl] for lvl in allowed_present]))

        regret = rec_kcf - true_best_kcf

        recs.append({
            "pid": pid,
            "rec_levels": rec_levels,       # list, e.g., [3, 4]
            "true_best_level": true_best_level,
            "regret": regret,
            "effective_rec_kcf": rec_kcf,
            "true_best_kcf": true_best_kcf,
        })

    if not recs:
        print("  No valid subjects for clinic-like baseline regret analysis.")
        return []

    print("\n  Per-subject clinic-like baseline recommendations:")
    for r in recs:
        levels_str = "/".join(str(l) for l in r["rec_levels"])
        print(
            f"    Subject {r['pid']}: "
            f"clinic levels = {levels_str}, "
            f"true_best = {r['true_best_level']}, "
            f"regret = {r['regret']:.3f} "
            f"(effective KCF at clinic choice = {r['effective_rec_kcf']:.3f}, "
            f"true best KCF = {r['true_best_kcf']:.3f})"
        )

    regrets = np.array([r["regret"] for r in recs])
    print("\n  Clinic-like baseline summary across subjects:")
    print(f"    mean regret   = {regrets.mean():.3f}")
    print(f"    median regret = {np.median(regrets):.3f}")
    print(f"    max regret    = {regrets.max():.3f}")
    return recs

# -----------------------------------------------------------------------------
# MLP for latent traversal
# -----------------------------------------------------------------------------
class TraversalPairDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


class LatentTraversalMLP(nn.Module):
    """
    Shallow MLP: [μ_src, onehot(src), onehot(tgt)] -> μ_tgt
    """
    def __init__(self, input_dim, z_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, z_dim),
        )

    def forward(self, x):
        return self.net(x)


def build_traversal_pairs(mu_dict, num_levels=5):
    """
    Build mean-level latent pairs for all subjects and level pairs:
      input:  [μ_src_mean, onehot(src), onehot(tgt)]
      target: μ_tgt_mean
    Returns:
        X_pairs, Y_pairs, pid_pairs, z_dim
    """
    X_pairs = []
    Y_pairs = []
    pid_pairs = []
    levels = np.arange(1, num_levels + 1)

    z_dim = None

    for pid, rec in mu_dict.items():
        mu = rec["mu"]
        damp = rec["prepost"]
        levels_subj = np.unique(damp)

        # mean μ per level for this subject
        mu_means = {}
        for lvl in levels_subj:
            mask = (damp == lvl)
            if np.any(mask):
                mu_means[lvl] = mu[mask].mean(axis=0)

        if not mu_means:
            continue

        if z_dim is None:
            z_dim = mu_means[levels_subj[0]].shape[0]

        for src in levels_subj:
            for tgt in levels_subj:
                if src == tgt:
                    continue
                mu_src = mu_means[src]
                mu_tgt = mu_means[tgt]

                src_oh = np.zeros(num_levels, dtype=np.float32)
                tgt_oh = np.zeros(num_levels, dtype=np.float32)
                src_oh[src - 1] = 1.0
                tgt_oh[tgt - 1] = 1.0

                x = np.concatenate([mu_src, src_oh, tgt_oh])
                y = mu_tgt
                X_pairs.append(x)
                Y_pairs.append(y)
                pid_pairs.append(pid)

    if z_dim is None:
        raise RuntimeError("No valid traversal pairs could be constructed.")

    X_pairs = np.vstack(X_pairs)
    Y_pairs = np.vstack(Y_pairs)
    pid_pairs = np.array(pid_pairs)
    input_dim = X_pairs.shape[1]

    print(f"\nBuilt {X_pairs.shape[0]} traversal pairs across {len(np.unique(pid_pairs))} subjects.")
    print(f"  z_dim = {z_dim}, input_dim = {input_dim}")
    return X_pairs, Y_pairs, pid_pairs, z_dim, input_dim


def groupkfold_mlp_cv(
        X, Y, pid_pairs,
        z_dim, input_dim,
        hidden_dim=64,
        num_epochs=300,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-6,
        n_splits=5
):
    """
    GroupKFold CV over subjects for the traversal MLP.
    Reports mean validation RMSE in latent space.
    """
    gkf = GroupKFold(n_splits=n_splits)
    groups = pid_pairs
    fold_rmses = []

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, Y, groups)):
        print(f"\n[Traversal MLP CV] Fold {fold_idx + 1}/{n_splits}")
        set_seed(42)

        X_train, Y_train = X[train_idx], Y[train_idx]
        X_val, Y_val = X[val_idx], Y[val_idx]

        train_ds = TraversalPairDataset(X_train, Y_train)
        val_ds = TraversalPairDataset(X_val, Y_val)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = LatentTraversalMLP(input_dim=input_dim, z_dim=z_dim, hidden_dim=hidden_dim).to(device)
        optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.MSELoss()

        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0.0
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                optim.zero_grad()
                preds = model(xb)
                loss = loss_fn(preds, yb)
                loss.backward()
                optim.step()
                epoch_loss += loss.item() * xb.shape[0]

            epoch_loss /= len(train_ds)
            if (epoch + 1) % 50 == 0 or epoch == 0:
                print(f"  Epoch {epoch + 1}/{num_epochs}, train MSE = {epoch_loss:.6f}")

        # Validation RMSE
        model.eval()
        val_sq_err = 0.0
        n_val = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                preds = model(xb)
                sq = (preds - yb) ** 2
                val_sq_err += sq.sum().item()
                n_val += yb.numel()

        mse = val_sq_err / n_val
        rmse = np.sqrt(mse)
        fold_rmses.append(rmse)
        print(f"  Fold {fold_idx + 1} latent RMSE = {rmse:.6f}")

    fold_rmses = np.array(fold_rmses)
    print("\n[Traversal MLP CV] Summary over folds:")
    print(f"  mean RMSE   = {fold_rmses.mean():.6f}")
    print(f"  std RMSE    = {fold_rmses.std():.6f}")
    print(f"  min / max   = {fold_rmses.min():.6f} / {fold_rmses.max():.6f}")

    return fold_rmses

def select_best_mlp_hyperparams_groupkfold(
        X_train, Y_train, pid_train,
        z_dim, input_dim,
        param_grid,
        n_splits=5,
        seed=42
):
    """
    Inner CV (GroupKFold by subject) to select traversal MLP hyperparameters.
    Returns: best_config (dict), cv_table (list of dict rows)
    """
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=n_splits)
    groups = pid_train

    cv_rows = []
    best_cfg = None
    best_score = float("inf")

    for cfg in param_grid:
        fold_scores = []

        for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_train, Y_train, groups)):
            set_seed(seed)

            X_tr, Y_tr = X_train[tr_idx], Y_train[tr_idx]
            X_va, Y_va = X_train[va_idx], Y_train[va_idx]

            tr_ds = TraversalPairDataset(X_tr, Y_tr)
            va_ds = TraversalPairDataset(X_va, Y_va)
            tr_loader = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True)
            va_loader = DataLoader(va_ds, batch_size=cfg["batch_size"], shuffle=False)

            model = LatentTraversalMLP(
                input_dim=input_dim, z_dim=z_dim, hidden_dim=cfg["hidden_dim"]
            ).to(device)

            optim = torch.optim.Adam(
                model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
            )
            loss_fn = nn.MSELoss()

            # ---- train with best-on-val selection (like your train/val loop idea) ----
            best_val_mse = float("inf")
            best_state = None
            patience = cfg.get("patience", 30)
            bad = 0

            for epoch in range(cfg["num_epochs"]):
                model.train()
                for xb, yb in tr_loader:
                    xb = xb.to(device); yb = yb.to(device)
                    optim.zero_grad()
                    preds = model(xb)
                    loss = loss_fn(preds, yb)
                    loss.backward()
                    optim.step()

                # val MSE
                model.eval()
                val_sq_err = 0.0
                n_val = 0
                with torch.no_grad():
                    for xb, yb in va_loader:
                        xb = xb.to(device); yb = yb.to(device)
                        preds = model(xb)
                        val_sq_err += ((preds - yb) ** 2).sum().item()
                        n_val += yb.numel()

                val_mse = val_sq_err / max(n_val, 1)
                if val_mse < best_val_mse:
                    best_val_mse = val_mse
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        break

            # restore best
            if best_state is not None:
                model.load_state_dict(best_state)

            fold_scores.append(float(np.sqrt(best_val_mse)))  # RMSE

        mean_rmse = float(np.mean(fold_scores))
        std_rmse = float(np.std(fold_scores))

        row = dict(cfg)
        row.update({"cv_mean_rmse": mean_rmse, "cv_std_rmse": std_rmse})
        cv_rows.append(row)

        print(f"[Inner-CV] cfg={cfg} -> mean RMSE={mean_rmse:.6f} ± {std_rmse:.6f}")

        if mean_rmse < best_score:
            best_score = mean_rmse
            best_cfg = cfg

    print(f"\n[Inner-CV] Best cfg: {best_cfg} (mean RMSE={best_score:.6f})")
    return best_cfg, cv_rows

def train_mlp_full(
        X, Y,
        z_dim, input_dim,
        hidden_dim=64,
        num_epochs=300,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-6
):
    """
    Train traversal MLP on all pairs.
    """
    set_seed(42)
    model = LatentTraversalMLP(input_dim=input_dim, z_dim=z_dim, hidden_dim=hidden_dim).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    ds = TraversalPairDataset(X, Y)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optim.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optim.step()
            epoch_loss += loss.item() * xb.shape[0]

        epoch_loss /= len(ds)
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"[Full MLP] Epoch {epoch + 1}/{num_epochs}, train MSE = {epoch_loss:.6f}")

    return model


# -----------------------------------------------------------------------------
# MLP-based KCF recommendation using saved regressors
# -----------------------------------------------------------------------------
def mlp_kcf_recommendations(
        mlp_model,
        mu_dict,
        patient_data,
        kcf_reg_dir,
        num_levels=5,
        src_level=3,
        use_weight=True
):
    """
    For each subject:
      - Assume we only clinically observe them at src_level.
      - Use MLP to generate μ for each dampening level.
      - Use their saved LOSO KCF regressor (μ+weight) to estimate mean KCF per level.
      - Choose recommended level = argmin predicted KCF.
      - Compute regret relative to true best KCF level.

    Uses regressors named kcf_reg_mu_plus_weight_<pid>.pkl in kcf_reg_dir.
    """
    mlp_model.eval()
    recs = []

    for pid, rec in mu_dict.items():
        data = patient_data[pid]
        meta = data["metadata"]
        mu = rec["mu"]
        damp = rec["prepost"]

        if "peak_sound_knee_contact_force" not in meta.columns:
            raise KeyError(f"'peak_sound_knee_contact_force' not in metadata for {pid}")
        if "weight" not in meta.columns:
            raise KeyError(f"'weight' not in metadata for {pid}")

        kcf_vals = meta["peak_sound_knee_contact_force"].astype(float).values
        weight_vals = meta["weight"].astype(float).values
        n_strides = mu.shape[0]
        assert len(kcf_vals) == len(damp) == len(weight_vals) == n_strides

        levels_subj = np.unique(damp)
        if src_level not in levels_subj:
            print(f"  [MLP KCF] Subject {pid}: no data at src_level={src_level}, skipping.")
            continue

        # True mean KCF per level
        true_kcf_by_level = {}
        for lvl in levels_subj:
            m = (damp == lvl)
            true_kcf_by_level[lvl] = float(kcf_vals[m].mean())

        true_best_level = min(true_kcf_by_level, key=true_kcf_by_level.get)
        true_best_kcf = true_kcf_by_level[true_best_level]

        # μ_src_mean from subject
        src_mask = (damp == src_level)
        mu_src_mean = mu[src_mask].mean(axis=0)
        weight_val = float(weight_vals[0]) if use_weight else 0.0

        # Load subject-specific μ+weight → KCF regressor
        if use_weight:
            reg_path = os.path.join(kcf_reg_dir, f"kcf_reg_mu_plus_weight_{pid}.pkl")
        else:
            reg_path = os.path.join(kcf_reg_dir, f"kcf_reg_mu_only_{pid}.pkl")
        if not os.path.isfile(reg_path):
            print(f"  [MLP KCF] Subject {pid}: regressor file not found at {reg_path}, skipping.")
            continue
        reg = joblib.load(reg_path)

        # Predict KCF per level
        pred_kcf_by_level = {}
        for lvl in levels_subj:
            if lvl == src_level:
                # For src_level, we can use the actual μ_src_mean
                mu_lvl = mu_src_mean
            else:
                src_oh = np.zeros(num_levels, dtype=np.float32)
                tgt_oh = np.zeros(num_levels, dtype=np.float32)
                src_oh[src_level - 1] = 1.0
                tgt_oh[lvl - 1] = 1.0
                x = np.concatenate([mu_src_mean, src_oh, tgt_oh], axis=0)
                x_t = torch.tensor(x[None, :], dtype=torch.float32, device=device)
                with torch.no_grad():
                    mu_pred = mlp_model(x_t).cpu().numpy()[0]
                mu_lvl = mu_pred

            if use_weight:
                X_reg = np.concatenate([mu_lvl, [weight_val]])
            else:
                X_reg = mu_lvl

            pred_kcf = float(reg.predict(X_reg[None, :])[0])
            pred_kcf_by_level[lvl] = pred_kcf

        rec_level = min(pred_kcf_by_level, key=pred_kcf_by_level.get)
        true_rec_kcf = true_kcf_by_level[rec_level]
        pred_rec_kcf = pred_kcf_by_level[rec_level]
        regret = true_rec_kcf - true_best_kcf

        recs.append({
            "pid": pid,
            "rec_level": rec_level,
            "true_best_level": true_best_level,
            "regret": regret,
            "true_rec_kcf": true_rec_kcf,
            "true_best_kcf": true_best_kcf,
            "pred_rec_kcf": pred_rec_kcf,
        })

    if not recs:
        print("\n[MLP KCF] No valid subjects for MLP-based recommendation analysis.")
        return []

    print("\n[MLP KCF] Per-subject recommendations (using MLP traversal + saved KCF regressors):")
    for r in recs:
        print(
            f"  Subject {r['pid']}: "
            f"recommended = {r['rec_level']}, "
            f"true_best = {r['true_best_level']}, "
            f"regret = {r['regret']:.3f} "
            f"(true KCF at rec = {r['true_rec_kcf']:.3f}, "
            f"true best KCF = {r['true_best_kcf']:.3f}, "
            f"pred KCF at rec = {r['pred_rec_kcf']:.3f})"
        )

    regrets = np.array([r["regret"] for r in recs])
    print("\n[MLP KCF] Summary across subjects:")
    print(f"  mean regret   = {regrets.mean():.3f}")
    print(f"  median regret = {np.median(regrets):.3f}")
    print(f"  max regret    = {regrets.max():.3f}")
    return recs

def mlp_kcf_recommendations_loso_traversal(
        X_pairs,
        Y_pairs,
        pid_pairs,
        patient_data,
        mu_dict,
        kcf_reg_dir,
        num_levels=5,
        src_level=3,
        use_weight=False,
        # --- hyperparam search space (defaults are fine; override as needed) ---
        param_grid=None,
        cv_splits=5,
        cv_seed=42,
):
    recs = []

    # -----------------------------
    # 0) Defaults: small, sensible grid
    # -----------------------------
    if param_grid is None:
        param_grid = [
            {"hidden_dim": 16, "lr": 1e-3, "weight_decay": 1e-6, "num_epochs": 300, "batch_size": 64, "patience": 30},
            {"hidden_dim": 16, "lr": 1e-4, "weight_decay": 1e-6, "num_epochs": 300, "batch_size": 64, "patience": 30},
            {"hidden_dim": 32, "lr": 1e-3, "weight_decay": 1e-6, "num_epochs": 300, "batch_size": 64, "patience": 30},
            {"hidden_dim": 32, "lr": 1e-4, "weight_decay": 1e-6, "num_epochs": 300, "batch_size": 64, "patience": 30},
            {"hidden_dim": 64, "lr": 1e-3, "weight_decay": 1e-6, "num_epochs": 300, "batch_size": 64, "patience": 30},
            {"hidden_dim": 64, "lr": 1e-4, "weight_decay": 1e-6, "num_epochs": 300, "batch_size": 64, "patience": 30},
        ]

    # Basic dims
    z_dim = int(Y_pairs.shape[1])
    input_dim_trav = int(X_pairs.shape[1])

    # Subject list determined by mu_dict / patient_data
    all_pids = sorted(mu_dict.keys())
    print("\n[MLP KCF LOSO] Starting: GLOBAL traversal CV/train + LOSO KCF recommendations...")

    # -----------------------------
    # 1) CV traversal hyperparams on ALL subjects (GroupKFold by pid_pairs)
    # -----------------------------
    print("\n[MLP KCF LOSO] (1/3) Selecting traversal MLP hyperparams via GroupKFold CV on ALL subjects...")
    best_cfg, cv_rows = select_best_mlp_hyperparams_groupkfold(
        X_train=X_pairs,
        Y_train=Y_pairs,
        pid_train=pid_pairs,  # groups for CV
        z_dim=z_dim,
        input_dim=input_dim_trav,
        param_grid=param_grid,
        n_splits=cv_splits,
        seed=cv_seed,
    )

    # -----------------------------
    # 2) Train ONE final traversal MLP on ALL pairs with best hyperparams
    # -----------------------------
    print(f"\n[MLP KCF LOSO] (2/3) Training ONE global traversal MLP on ALL pairs with best cfg: {best_cfg}")
    mlp_model = train_mlp_full(
        X_pairs,
        Y_pairs,
        z_dim=z_dim,
        input_dim=input_dim_trav,
        hidden_dim=best_cfg["hidden_dim"],
        num_epochs=best_cfg["num_epochs"],
        batch_size=best_cfg["batch_size"],
        lr=best_cfg["lr"],
        weight_decay=best_cfg["weight_decay"],
    )
    mlp_model.eval()

    # -----------------------------
    # 3) LOSO KCF recommendation per subject using subject-specific LOSO regressor
    # -----------------------------
    print("\n[MLP KCF LOSO] (3/3) Per-subject LOSO KCF recommendation using GLOBAL traversal MLP...")

    for pid in all_pids:
        # Gather subject-specific μ, dampening, KCF, weight
        if pid not in patient_data:
            print(f"  [MLP KCF LOSO] Subject {pid}: not in patient_data, skipping.")
            continue

        data = patient_data[pid]
        meta = data["metadata"]

        mu = mu_dict[pid]["mu"]
        damp = mu_dict[pid]["prepost"]

        if "peak_sound_knee_contact_force" not in meta.columns:
            raise KeyError(f"'peak_sound_knee_contact_force' not in metadata for {pid}")
        if "weight" not in meta.columns:
            raise KeyError(f"'weight' not in metadata for {pid}")

        kcf_vals = meta["peak_sound_knee_contact_force"].astype(float).values
        weight_vals = meta["weight"].astype(float).values

        n_strides = mu.shape[0]
        assert len(kcf_vals) == len(damp) == len(weight_vals) == n_strides, \
            f"Length mismatch for {pid}: mu={n_strides}, kcf={len(kcf_vals)}, damp={len(damp)}, weight={len(weight_vals)}"

        levels_subj = np.unique(damp)
        if src_level not in levels_subj:
            print(f"  [MLP KCF LOSO] Subject {pid}: no data at src_level={src_level}, skipping.")
            continue

        # True mean KCF per available level for this subject
        true_kcf_by_level = {}
        for lvl in levels_subj:
            m = (damp == lvl)
            if np.any(m):
                true_kcf_by_level[int(lvl)] = float(kcf_vals[m].mean())

        if not true_kcf_by_level:
            print(f"  [MLP KCF LOSO] Subject {pid}: no valid KCF levels, skipping.")
            continue

        true_best_level = min(true_kcf_by_level, key=true_kcf_by_level.get)
        true_best_kcf = true_kcf_by_level[true_best_level]

        # Anchor μ_src_mean from this subject at src_level
        src_mask = (damp == src_level)
        mu_src_mean = mu[src_mask].mean(axis=0).astype(np.float32)

        # Weight (if used). Use subject-level constant (first stride).
        weight_val = float(weight_vals[0]) if use_weight else 0.0

        # Load subject-specific LOSO μ(+weight) -> KCF regressor
        if use_weight:
            reg_path = os.path.join(kcf_reg_dir, f"kcf_reg_mu_plus_weight_{pid}.pkl")
        else:
            reg_path = os.path.join(kcf_reg_dir, f"kcf_reg_mu_only_{pid}.pkl")

        if not os.path.isfile(reg_path):
            print(f"  [MLP KCF LOSO] Subject {pid}: regressor file not found at {reg_path}, skipping.")
            continue

        reg = joblib.load(reg_path)

        # Predict KCF per level using GLOBAL traversal MLP + subject's LOSO KCF regressor
        pred_kcf_by_level = {}

        for lvl in sorted(true_kcf_by_level.keys()):
            lvl = int(lvl)

            if lvl == src_level:
                mu_lvl = mu_src_mean
            else:
                # one-hot encode src/tgt
                src_oh = np.zeros(num_levels, dtype=np.float32)
                tgt_oh = np.zeros(num_levels, dtype=np.float32)
                src_oh[src_level - 1] = 1.0
                tgt_oh[lvl - 1] = 1.0

                x = np.concatenate([mu_src_mean, src_oh, tgt_oh], axis=0).astype(np.float32)
                x_t = torch.tensor(x[None, :], dtype=torch.float32, device=device)

                with torch.no_grad():
                    mu_pred = mlp_model(x_t).cpu().numpy()[0].astype(np.float32)

                mu_lvl = mu_pred

            if use_weight:
                X_reg = np.concatenate([mu_lvl, np.array([weight_val], dtype=np.float32)], axis=0)
            else:
                X_reg = mu_lvl

            pred_kcf = float(reg.predict(X_reg[None, :])[0])
            pred_kcf_by_level[lvl] = pred_kcf

        # Choose recommended level = argmin predicted KCF (among available levels)
        rec_level = min(pred_kcf_by_level, key=pred_kcf_by_level.get)

        true_rec_kcf = true_kcf_by_level[rec_level]
        pred_rec_kcf = pred_kcf_by_level[rec_level]
        regret = true_rec_kcf - true_best_kcf

        recs.append({
            "pid": pid,
            "rec_level": int(rec_level),
            "true_best_level": int(true_best_level),
            "regret": float(regret),
            "true_rec_kcf": float(true_rec_kcf),
            "true_best_kcf": float(true_best_kcf),
            "pred_rec_kcf": float(pred_rec_kcf),
            # optional: keep predicted KCFs (useful for debugging / plots)
            "pred_kcf_by_level": pred_kcf_by_level,
            "true_kcf_by_level": true_kcf_by_level,
            # optional: record traversal config used globally
            "trav_hidden_dim": int(best_cfg["hidden_dim"]),
            "trav_lr": float(best_cfg["lr"]),
            "trav_weight_decay": float(best_cfg["weight_decay"]),
            "trav_num_epochs": int(best_cfg["num_epochs"]),
            "trav_batch_size": int(best_cfg["batch_size"]),
        })

    if not recs:
        print("\n[MLP KCF LOSO] No valid subjects for recommendation analysis.")
        return []

    print("\n[MLP KCF LOSO] Per-subject recommendations (GLOBAL traversal + LOSO KCF):")
    for r in recs:
        print(
            f"  Subject {r['pid']}: "
            f"recommended = {r['rec_level']}, "
            f"true_best = {r['true_best_level']}, "
            f"regret = {r['regret']:.3f} "
            f"(true KCF at rec = {r['true_rec_kcf']:.3f}, "
            f"true best KCF = {r['true_best_kcf']:.3f}, "
            f"pred KCF at rec = {r['pred_rec_kcf']:.3f})"
        )

    regrets = np.array([r["regret"] for r in recs], dtype=float)
    print("\n[MLP KCF LOSO] Summary across subjects:")
    print(f"  mean regret   = {regrets.mean():.3f}")
    print(f"  median regret = {np.median(regrets):.3f}")
    print(f"  max regret    = {regrets.max():.3f}")

    return recs

# helpers
def append_row(csv_path, row_dict, fieldnames=None):
    """
    Append a single dict row to csv_path.
    If file doesn't exist, create it and write header.
    """
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    file_exists = os.path.isfile(csv_path)

    # Decide header
    if fieldnames is None:
        fieldnames = list(row_dict.keys())

    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            w.writeheader()
        w.writerow(row_dict)

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main(args):
    print("=" * 80)
    print("Latent Traversal & MLP KCF Recommendation Analysis")
    print("=" * 80)

    joint_names = JOINT_NAMES
    input_dim = len(joint_names) * TIME_STEPS_PER_STRIDE
    hidden_layers = [256, 128]
    z_dims = 16

    # 1) Load base (pretrained) model + normalization, then load finetuned weights
    print("\n[1/5] Loading fine-tuned model...")
    model_path = os.path.join("Final_model_VAE", "vae_model_mu16.pth")
    mean_path = os.path.join("Final_model_VAE", "mean_v01.npy")
    std_path = os.path.join("Final_model_VAE", "std_v01.npy")

    vae_model, mean, std = load_pretrained_model(
        model_path, mean_path, std_path, input_dim, hidden_layers, z_dims
    )
    # Override with fine-tuned weights
    try:
        state = torch.load(args.finetuned_model, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(args.finetuned_model, map_location=device)
    vae_model.load_state_dict(state)
    vae_model.to(device)

    # Freeze entire model
    for p in vae_model.parameters():
        p.requires_grad = False
    vae_model.eval()
    print("  Loaded and froze fine-tuned VAE.")

    # 2) Load dataset & latent/dampening
    print(f"\n[2/5] Loading data from {args.data_folder}...")
    patient_data = load_dataset_from_folder(args.data_folder, joint_names)
    print(f"  Loaded {len(patient_data)} subjects")

    mu_dict = compute_mu_and_dampening(vae_model, patient_data)

    # Build arrays for KCF + damp for baselines
    damp_list = []
    kcf_list = []
    pid_list = []
    for pid, data in patient_data.items():
        meta = data["metadata"]
        if "prepost" not in meta.columns:
            raise KeyError(f"'prepost' not found in metadata for {pid}")
        if "peak_sound_knee_contact_force" not in meta.columns:
            raise KeyError(f"'peak_sound_knee_contact_force' not found in metadata for {pid}")
        d = meta["prepost"].astype(int).values
        k = meta["peak_sound_knee_contact_force"].astype(float).values
        damp_list.append(d)
        kcf_list.append(k)
        pid_list.extend([pid] * len(d))

    damp_all = np.concatenate(damp_list)
    y_kcf_all = np.concatenate(kcf_list)
    pid_all = np.array(pid_list)


    results_rows = []

    # build once
    X_pairs, Y_pairs, pid_pairs, z_dim, input_dim_trav = build_traversal_pairs(
        mu_dict, num_levels=args.num_levels
    )

    for src_level in range(1, args.num_levels + 1):
        print("\n" + "=" * 80)
        print(f"[Traversal regret loop] src_level = {src_level}")
        print("=" * 80)

        # ---- Clinical regret: fixed baseline ----
        clinical_recs = baseline_regret_simple(
            damp_all=damp_all,
            y_kcf_all=y_kcf_all,
            pid_all=pid_all,
            strategy="fixed",
            fixed_level=src_level,
        )

        if clinical_recs:
            regs = np.array([r["regret"] for r in clinical_recs], dtype=float)

            # per-subject rows (optional)
            for r in clinical_recs:
                results_rows.append({
                    "run_tag": args.run_tag,
                    "stage": "regret",
                    "method": "clinical_fixed_level",
                    "src_level": int(src_level),
                    "pid": str(r["pid"]),
                    "rec_level": int(r["rec_level"]),
                    "true_best_level": int(r["true_best_level"]),
                    "regret": float(r["regret"]),
                    "true_rec_kcf": float(r["true_rec_kcf"]),
                    "true_best_kcf": float(r["true_best_kcf"]),
                })

            # global summary (either append to results_rows OR write to csv, but avoid double-writing)
            append_row(args.results_csv, {
                "run_tag": args.run_tag,
                "stage": "regret",
                "method": "clinical_fixed_level",
                "src_level": int(src_level),
                "pid": "GLOBAL",
                "regret_mean": float(regs.mean()),
                "regret_median": float(np.median(regs)),
                "regret_max": float(regs.max()),
                "n_subjects": int(len(regs)),
            })

        # ---- Latent traversal regret ----
        latent_recs = mlp_kcf_recommendations_loso_traversal(
            X_pairs=X_pairs,
            Y_pairs=Y_pairs,
            pid_pairs=pid_pairs,
            patient_data=patient_data,
            mu_dict=mu_dict,
            kcf_reg_dir=args.kcf_reg_dir,
            num_levels=args.num_levels,
            src_level=src_level,
            use_weight=False,
        )

        if latent_recs:
            regs = np.array([r["regret"] for r in latent_recs], dtype=float)
            append_row(args.results_csv, {
                "run_tag": args.run_tag,
                "stage": "regret",
                "method": "latent_traversal_loso_mlp",
                "src_level": int(src_level),
                "pid": "GLOBAL",
                "regret_mean": float(regs.mean()),
                "regret_median": float(np.median(regs)),
                "regret_max": float(regs.max()),
                "n_subjects": int(len(regs)),
            })

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Latent traversal analysis (arithmetic + MLP) using saved LOSO KCF regressors"
    )
    parser.add_argument(
        "--data_folder",
        type=str,
        required=True,
        help="Path to folder containing subject data (subfolders per subject)"
    )
    parser.add_argument(
        "--finetuned_model",
        type=str,
        required=True,
        help="Path to fine-tuned VAE weights (e.g., finetuned_model.pth)"
    )
    parser.add_argument(
        "--kcf_reg_dir",
        type=str,
        default="finetuning_KCF",
        help="Directory where LOSO KCF regressors (μ+weight) are saved"
    )
    parser.add_argument(
        "--src_level",
        type=int,
        default=3,
        help="Clinical dampening level assumed to be measured (source level)"
    )
    parser.add_argument(
        "--num_levels",
        type=int,
        default=5,
        help="Number of discrete dampening levels (default: 5)"
    )
    parser.add_argument(
        "--mlp_hidden_dim",
        type=int,
        default=32,
        help="Hidden dimension for traversal MLP"
    )
    parser.add_argument(
        "--mlp_epochs",
        type=int,
        default=300,
        help="Number of epochs for MLP training"
    )
    parser.add_argument(
        "--mlp_batch_size",
        type=int,
        default=64,
        help="Batch size for MLP training"
    )
    parser.add_argument(
        "--mlp_lr",
        type=float,
        default=1e-3,
        help="Learning rate for MLP training"
    )
    parser.add_argument(
        "--mlp_weight_decay",
        type=float,
        default=1e-6,
        help="Weight decay for MLP training"
    )
    parser.add_argument(
        "--cv_splits",
        type=int,
        default=5,
        help="Number of GroupKFold splits for traversal MLP CV"
    )
    parser.add_argument(
        "--results_csv",
        type=str,
        default="latent_traversal_results_summary.csv",
        help="CSV path to append regret results"
    )
    parser.add_argument(
        "--run_tag",
        type=str,
        default="run0",
        help="String tag to identify this run in the results CSV"
    )

    args = parser.parse_args()
    main(args)
