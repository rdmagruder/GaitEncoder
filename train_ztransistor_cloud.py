"""
Train a zTransistor so decoded f(μ_pre) matches each HOA patient's post stride cloud.

Loss: for every pre stride, hip/knee/ankle MAE to the nearest actual post stride.
This matches the exploratory cloud evaluation in evaluate_paper.py.

Run from the repository root:
    python train_ztransistor_cloud.py
    python train_ztransistor_cloud.py --epochs 64 --save Final_zTransistor_cloud.pth
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils"))

import numpy as np
import torch

import utilsModels as uModels
import utilsSurgery as uSurgery
from utilsUniversalDatasets import (
    compute_normalization_with_subtalar_override,
    makeDataset_noWeighting,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED = 42
Z_DIMS = 16


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def paper_vae_path():
    path = os.path.join(ROOT, "saved_models_finegrain", "vae_model_ve113tap.pth")
    if os.path.isfile(path):
        return path
    path = os.path.join(ROOT, "Final_model_VAE", "vae_model_mu16.pth")
    if os.path.isfile(path):
        return path
    raise FileNotFoundError("Paper VAE checkpoint was not found.")


def main():
    parser = argparse.ArgumentParser(description="Train a cloud-matching zTransistor on HOA pre/post strides.")
    parser.add_argument("--epochs", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--save", default=os.path.join(ROOT, "Final_zTransistor_cloud.pth"))
    parser.add_argument(
        "--data-root",
        default=r"C:\Users\MoBL2\DATA\CleanedStrides",
        help="Folder that contains Bertaux_HOA, Bertaux_healthy, OpenCap_healthy.",
    )
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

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
    surgery_joint_list = [
        "pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty", "pelvis_tz",
        "hip_flexion_ips", "hip_adduction_ips", "hip_rotation_ips", "knee_angle_ips", "ankle_angle_ips",
        "hip_flexion_contra", "hip_adduction_contra", "hip_rotation_contra", "knee_angle_contra", "ankle_angle_contra",
    ]
    lower_limb_angles = [
        "hip_flexion_ips", "hip_adduction_ips", "hip_rotation_ips",
        "knee_angle_ips", "ankle_angle_ips",
        "hip_flexion_contra", "hip_adduction_contra", "hip_rotation_contra",
        "knee_angle_contra", "ankle_angle_contra",
    ]
    lower_idx = [all_angles.index(name) for name in lower_limb_angles]
    time_steps = 24
    input_dim = len(all_angles) * time_steps

    hoa = os.path.join(args.data_root, "Bertaux_HOA")
    healthy = [
        os.path.join(args.data_root, "Bertaux_healthy"),
        os.path.join(args.data_root, "Criekinge_healthy"),
        os.path.join(args.data_root, "Meyns_healthy"),
        os.path.join(args.data_root, "OpenCap_healthy"),
    ]
    opencap = os.path.join(args.data_root, "OpenCap_healthy")
    missing = [p for p in [hoa, opencap] + healthy if not os.path.isdir(p)]
    if missing:
        raise FileNotFoundError("Missing dataset folders:\n" + "\n".join(missing))

    train_healthy, _ = makeDataset_noWeighting(healthy, all_angles, batch_size=args.batch_size)
    train_opencap, _ = makeDataset_noWeighting([opencap], all_angles, batch_size=args.batch_size)
    train_surgery, val_surgery = makeDataset_noWeighting(
        [hoa], surgery_joint_list, batch_size=args.batch_size
    )

    mean, std = compute_normalization_with_subtalar_override(train_healthy, train_opencap, all_angles)
    mean = mean.float().to(device)
    std = std.float().to(device)
    std = torch.where(std == 0, torch.full_like(std, 1e-6), std)

    vae = uModels.VariationalAutoEncoder(
        input_dim, [256, 128], Z_DIMS, dropout=0.1,
        num_masked=0, timepoint_mask=0, use_gs_regressor=True,
        normalize=(mean, std),
    ).to(device)
    ckpt = paper_vae_path()
    vae.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    print("Loaded VAE:", ckpt)

    mu_pre_tr, _, _, x_post_tr = uSurgery.collect_hoa_stride_clouds(train_surgery, vae, device)
    mu_pre_va, _, _, x_post_va = uSurgery.collect_hoa_stride_clouds(val_surgery, vae, device)
    train_ids = sorted(set(mu_pre_tr) & set(x_post_tr))
    val_ids = sorted(set(mu_pre_va) & set(x_post_va))
    print(f"Cloud training patients: {len(train_ids)}; validation patients: {len(val_ids)}")

    ztrans = uModels.Z_to_Zprime(Z_DIMS, hidden_layers=[64], dropout=0.1).to(device)
    optimizer = torch.optim.Adam(ztrans.parameters(), lr=args.lr)
    uSurgery.train_ztransistor_on_stride_clouds(
        ztrans, optimizer, vae,
        {pid: mu_pre_tr[pid] for pid in train_ids},
        {pid: x_post_tr[pid] for pid in train_ids},
        device,
        epochs=args.epochs,
        joint_indices=lower_idx,
        unnormalize=True,
        verbose=True,
    )
    ztrans.eval()
    torch.save(ztrans.state_dict(), args.save)
    print("Saved", args.save)

    def split_mae(mu_pre, x_post, ids):
        scores = []
        with torch.no_grad():
            for pid in ids:
                mu = mu_pre[pid].to(device)
                pred = ztrans(mu)
                x_hat = vae.decoder(pred)
                t_steps, n_joints = x_post[pid].shape[1], x_post[pid].shape[2]
                if x_hat.dim() == 2:
                    x_hat = x_hat.view(mu.shape[0], t_steps, n_joints)
                x_hat = x_hat * vae.normalize_std + vae.normalize_mean
                loss = uSurgery.nearest_post_recon_loss(
                    x_hat, x_post[pid].to(device), joint_indices=lower_idx
                )
                scores.append(float(loss.item()))
        return float(np.mean(scores)) if scores else float("nan")

    print(f"Train nearest-post MAE (stored units): {split_mae(mu_pre_tr, x_post_tr, train_ids):.4f}")
    print(f"Val nearest-post MAE (stored units): {split_mae(mu_pre_va, x_post_va, val_ids):.4f}")


if __name__ == "__main__":
    main()
