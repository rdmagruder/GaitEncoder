import torch
import torch.nn.functional as F
from collections import defaultdict
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import gaussian_kde
from torch.backends.mkl import verbose

from utilsIO import numpy_to_storage, lowpass_filter




def compute_surgical_effect(data_loader):
    """ Computes the average surgical effect based on pre and post kinematics. """
    pre_data, post_data = defaultdict(list), defaultdict(list)

    # Collect pre and post kinematics for each patient
    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']

        for i in range(len(metadata)):
            patient_id = metadata[i]['patientId']
            prepost_label = metadata[i]['prepost']  # 'none', 'pre', 'post'

            if patient_id.startswith('HOA'):
                if prepost_label == 'pre':
                    pre_data[patient_id].append(features[i])
                elif prepost_label == 'post':
                    post_data[patient_id].append(features[i])

    # Compute the surgical effect
    surgical_effect = []
    valid_patients = 0
    pre_avg_data = {}
    post_avg_data = {}

    for patient_id in pre_data.keys():
        if patient_id in post_data:  # Ensure the patient has both pre and post data
            pre_avg = torch.stack(pre_data[patient_id]).mean(dim=0)  # 24 × numJoints
            post_avg = torch.stack(post_data[patient_id]).mean(dim=0)  # 24 × numJoints
            surgical_effect.append(post_avg - pre_avg)
            valid_patients += 1

            pre_avg_data[patient_id] = pre_avg
            post_avg_data[patient_id] = post_avg

    if valid_patients > 0:
        surgical_effect = torch.stack(surgical_effect).mean(dim=0)  # Final averaged effect
    else:
        surgical_effect = torch.zeros_like(features[0])  # Default to zeros if no valid patients

    return surgical_effect, pre_avg_data, post_avg_data

# Define function to get a random post surgical stride and the surgical prediction from the saved data, save it to a mot file and print the metadata
def save_random_post_stride(surgical_effect, pre_avg_data, post_avg_data, savepath, savepath_genSurg, savepath_predicted, vae, zTransistor, joints, device):
    # Get a random patient ID from the pre_avg_data
    patient_id = np.random.choice(list(pre_avg_data.keys()))
    pre_avg = pre_avg_data[patient_id]
    post_avg = post_avg_data[patient_id]

    # Generate the surgical post data
    surgical_post = pre_avg + surgical_effect

    # Reconstruct the post data using the VAE
    with torch.no_grad():
        _, _, mu_pre, log_var_pre, _ = vae(pre_avg.unsqueeze(0).to(device))
        mu_prime = zTransistor(mu_pre)  # Predict post-latent space from pre-latent space
        # z_prime = vae.reparameterization(mu_prime, log_var_pre)  # Reparameterize to get z_prime

        xPrime_recon = vae.decoder(mu_prime)
        xPrime_recon = xPrime_recon.view(pre_avg.shape[0], pre_avg.shape[1])  # Ensure correct shape
        # Apply the unnormalization
        xPrime_recon = xPrime_recon * vae.normalize_std + vae.normalize_mean
        xPrime_recon = xPrime_recon.cpu().numpy().squeeze()
        post_avg = post_avg.cpu().numpy().squeeze()
        surgical_post = surgical_post.cpu().numpy().squeeze()
        pre_avg = pre_avg.cpu().numpy().squeeze()
        # Keep the number of joints columns
        pre_avg = pre_avg[:, :len(joints)]
        post_avg = post_avg[:, :len(joints)]
        surgical_post = surgical_post[:, :len(joints)]
        xPrime_recon = xPrime_recon[:, :len(joints)]

    # Get the sampleing frequency
    stride_time = pre_avg[:, 1]
    time_diff = np.diff(stride_time)
    sample_time = np.mean(time_diff)
    fs = 1 / sample_time
    print(f"Sampling Frequency: {fs} Hz")
    print(f"Patient ID: {patient_id}")

    # Apply low-pass filter
    surgical_post = lowpass_filter(surgical_post, cutoff_cycles=2, num_samples=24)
    xPrime_recon = lowpass_filter(xPrime_recon, cutoff_cycles=2, num_samples=24)
    post_avg = lowpass_filter(post_avg, cutoff_cycles=2, num_samples=24)
    # Rename joints when ending in _ips to _r and _contra to _l
    joints = [joint.replace('_ips', '_r').replace('_contra', '_l') for joint in joints]

    # Override the recon time to actual
    surgical_post[:, 0] = stride_time
    xPrime_recon[:, 0] = stride_time
    post_avg[:, 0] = stride_time


    # Save the stride data to a mot file
    numpy_to_storage(joints, xPrime_recon, savepath_predicted, datatype='IK')
    numpy_to_storage(joints, surgical_post, savepath_genSurg, datatype='IK')
    numpy_to_storage(joints, post_avg, savepath, datatype='IK')

def compute_rmse(data_loader, surgical_effect):
    """ Computes RMSE for each patient and returns a dictionary of RMSE values. """
    rmse_dict = {}  # Store RMSE per patient
    mae_dict = {}  # Store MAE per patient

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']

        for i in range(len(metadata)):
            patient_id = metadata[i]['patientId']
            prepost_label = metadata[i]['prepost']

            if patient_id.startswith('HOA'):
                if prepost_label == 'pre' and any(
                        m['patientId'] == patient_id and m['prepost'] == 'post' for m in metadata):
                    predicted_change = features[i] + surgical_effect
                    true_post = next(features[j] for j in range(len(metadata)) if
                                     metadata[j]['patientId'] == patient_id and metadata[j]['prepost'] == 'post')

                    # Create a mask for joints that are all zero in both pre and post
                    valid_mask = (true_post != 0) | (predicted_change != 0)  # Exclude all-zero joints

                    # Apply mask before computing squared error
                    squared_error = (predicted_change - true_post) ** 2
                    absolute_error = torch.abs(predicted_change - true_post)

                    masked_squared_error = squared_error[valid_mask]  # Keep only valid joints
                    masked_absolute_error = absolute_error[valid_mask]  # Keep only valid joints

                    if masked_squared_error.numel() > 0:  # Avoid division by zero
                        patient_rmse = torch.sqrt(masked_squared_error.mean()).item()
                        rmse_dict[patient_id] = patient_rmse

                    if masked_absolute_error.numel() > 0:  # Avoid division by zero
                        patient_mae = masked_absolute_error.mean().item()
                        mae_dict[patient_id] = patient_mae

    return rmse_dict, mae_dict  # Return dictionary of RMSE values per patient


def apply_surgical_effect_to_patient_means(surgical_effect, pre_avg_data, post_avg_data):
    """
    Apply average surgical effect to patient-mean pre kinematics and compare
    against patient-mean post kinematics.

    Returns:
      rmse_dict, mae_dict : dict[patient_id] -> float
    """
    rmse_dict, mae_dict = {}, {}
    pids = sorted(set(pre_avg_data.keys()) & set(post_avg_data.keys()))

    for pid in pids:
        pre_avg = pre_avg_data[pid]
        post_avg = post_avg_data[pid]
        predicted_post = pre_avg + surgical_effect

        valid_mask = (predicted_post.abs().sum(dim=0) > 0) | (post_avg.abs().sum(dim=0) > 0)
        pred_m = predicted_post[:, valid_mask]
        true_m = post_avg[:, valid_mask]

        if true_m.numel() == 0:
            continue

        mse = torch.mean((pred_m - true_m) ** 2)
        rmse_dict[pid] = torch.sqrt(mse + 1e-8).item()
        mae_dict[pid] = torch.mean(torch.abs(pred_m - true_m)).item()

    return rmse_dict, mae_dict


def _as_joint_weight_tensor(joint_weights, n_joints, device, dtype=torch.float32):
    """
    Convert optional joint weights to a (J,) tensor on device.
    Accepts None, list/tuple/np.ndarray/torch.Tensor of length n_joints.
    """
    if joint_weights is None:
        return None
    w = torch.as_tensor(joint_weights, device=device, dtype=dtype).flatten()
    if w.numel() != n_joints:
        raise ValueError(f"joint_weights length {w.numel()} != n_joints {n_joints}")
    if torch.any(w < 0):
        raise ValueError("joint_weights must be non-negative")
    return w


def build_joint_weights(full_joint_names, weights_by_name=None, default_weight=0.0):
    """
    Build a length-J weight vector aligned to the VAE joint list (e.g. all_angles).

    full_joint_names : list[str] length J (VAE feature names)
    weights_by_name  : dict[str, float] for joints to emphasize; others get default_weight
    default_weight   : fill value for unspecified joints (0 keeps them out of recon loss)
    """
    w = np.full(len(full_joint_names), float(default_weight), dtype=np.float32)
    if weights_by_name:
        name_to_idx = {n: i for i, n in enumerate(full_joint_names)}
        for name, val in weights_by_name.items():
            if name not in name_to_idx:
                raise KeyError(f"Joint '{name}' not in full_joint_names")
            w[name_to_idx[name]] = float(val)
    return w


def weighted_kinematic_loss(pred, target, joint_weights=None, valid_mask=None, loss_type="mae"):
    """
    Joint-weighted kinematic reconstruction loss.

    pred/target : (T, J)
    joint_weights : None or (J,)  — if None, uniform weights
    valid_mask : None or (J,) bool — inactive joints excluded
    loss_type : "mae" or "mse"
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred/target shape mismatch: {pred.shape} vs {target.shape}")

    n_joints = pred.shape[-1]
    if valid_mask is None:
        valid_mask = torch.ones(n_joints, dtype=torch.bool, device=pred.device)
    else:
        valid_mask = valid_mask.to(device=pred.device, dtype=torch.bool)

    w = _as_joint_weight_tensor(joint_weights, n_joints, pred.device, pred.dtype)
    if w is None:
        w = torch.ones(n_joints, device=pred.device, dtype=pred.dtype)

    w = w * valid_mask.to(dtype=pred.dtype)
    w_sum = w.sum()
    if w_sum <= 0:
        raise ValueError("No valid joints with positive weight for reconstruction loss.")

    # per-joint error averaged over time, then weighted over joints
    if loss_type.lower() == "mae":
        per_joint = torch.mean(torch.abs(pred - target), dim=0)  # (J,)
    elif loss_type.lower() == "mse":
        per_joint = torch.mean((pred - target) ** 2, dim=0)  # (J,)
    else:
        raise ValueError("loss_type must be 'mae' or 'mse'")

    return torch.sum(w * per_joint) / w_sum


def predict_reconstruction(
    zTransistor,
    zOptim,
    vae,
    pre_avg_data,
    post_avg_data,
    device,
    numJoints,
    time_steps,
    epochs,
    verbose=False,
    joint_weights=None,
    loss_type="mae",
):
    """
    Train zTransistor with decoded kinematic reconstruction loss.

    joint_weights : optional length-J weights aligned with kinematics feature dim.
                    None -> uniform weighting (previous behavior).
    """
    vae.eval()
    zTransistor.train()

    for epoch in range(epochs):  # Number of epochs
        total_loss = 0
        num_batches = 0

        # Iterate over the patients in pre_avg_data
        for patient_id in pre_avg_data.keys():
            if patient_id in post_avg_data:
                pre_avg = pre_avg_data[patient_id].to(device)
                post_avg = post_avg_data[patient_id].to(device)

                with torch.no_grad():  # No gradient computation needed for the encoder
                    _, _, mu_pre, log_var_pre, _ = vae(pre_avg.unsqueeze(0), use_reparam=False)  # Add batch dimension

                zTransistor.zero_grad()
                mu_prime = zTransistor(mu_pre)  # Predict post-latent space from pre-latent space

                # Decode z_prime to get the reconstructed post data
                xPrime_recon = vae.decoder(mu_prime)
                xPrime_recon = xPrime_recon.view(pre_avg.shape[0], pre_avg.shape[1])  # Ensure correct shape
                xPrime_recon = xPrime_recon * vae.normalize_std + vae.normalize_mean  # Unnormalize the data

                valid_mask = (pre_avg.abs().sum(dim=0) > 0) | (post_avg.abs().sum(dim=0) > 0)  # Shape: (numJoints,)
                z_loss = weighted_kinematic_loss(
                    xPrime_recon,
                    post_avg,
                    joint_weights=joint_weights,
                    valid_mask=valid_mask,
                    loss_type=loss_type,
                ) + 1e-8

                # Backpropagation
                z_loss.backward()
                zOptim.step()

                total_loss += z_loss.item()
                num_batches += 1

        if verbose:
            avg_loss = total_loss / num_batches
            print(f"Epoch {epoch + 1}, Avg Loss: {avg_loss:.6f}")

    return zTransistor

def evaluate_model(zTransistor, vae, pre_avg_data, post_avg_data, device):
    """Evaluates the model by computing RMSE for each patient."""
    vae.eval()  # Set VAE to evaluation mode
    zTransistor.eval()  # Set ZTransistor to evaluation mode

    rmse_dict = {}  # Dictionary to store RMSE per patient
    mae_dict = {}  # Dictionary to store MAE per patient

    # Iterate over the patients in pre_avg_data
    for patient_id in pre_avg_data.keys():
        if patient_id in post_avg_data:
            pre_avg = pre_avg_data[patient_id].to(device)
            post_avg = post_avg_data[patient_id].to(device)

            with torch.no_grad():  # No gradient computation needed for the encoder
                _, _, mu_pre, log_var_pre, _ = vae(pre_avg.unsqueeze(0), use_reparam=False)  # Add batch dimension

            mu_prime = zTransistor(mu_pre)  # Predict post-latent space from pre-latent space

            # Reparameterize mu_prime to get z_prime
            # z_prime = vae.reparameterization(mu_prime, log_var_pre)

            # Decode z_prime to get the reconstructed post data
            xPrime_recon = vae.decoder(mu_prime)
            xPrime_recon = xPrime_recon.view(pre_avg.shape[0], pre_avg.shape[1])  # Ensure correct shape
            xPrime_recon = xPrime_recon * vae.normalize_std + vae.normalize_mean  # Unnormalize the data

            valid_mask = (pre_avg.abs().sum(dim=0) > 0) | (post_avg.abs().sum(dim=0) > 0)  # Shape: (numJoints,)
            xPrime_recon_masked = xPrime_recon[:, valid_mask]  # Apply mask to xPrime_recon
            post_avg_masked = post_avg[:, valid_mask]  # Apply mask to post_avg

            # Compute loss in latent space (direct comparison between xPrime_recon and post_avg)
            loss_mse = F.mse_loss(xPrime_recon_masked, post_avg_masked)
            rmse = torch.sqrt(loss_mse + 1e-8).item()  # Stability in sqrt

            rmse_dict[patient_id] = rmse  # Store RMSE per patient

            # Compute MAE
            mae = F.l1_loss(xPrime_recon_masked, post_avg_masked).item()
            mae_dict[patient_id] = mae

    return rmse_dict, mae_dict  # Return RMSE values per patient

def compute_stats(surgical_rmse, z_rmse_surgery, z_rmse_foundational, dataset_tag="Training"):
    # Collect patient IDs that are common across all three dicts
    patient_ids = set(surgical_rmse.keys()) & set(z_rmse_surgery.keys()) & set(z_rmse_foundational.keys())

    # Extract corresponding RMSE values
    paired_surgical_rmse = np.array([surgical_rmse[pid] for pid in patient_ids])
    paired_z_rmse_surgery = np.array([z_rmse_surgery[pid] for pid in patient_ids])
    paired_z_rmse_foundational = np.array([z_rmse_foundational[pid] for pid in patient_ids])

    # Check normality for each group
    shapiro_surgical = stats.shapiro(paired_surgical_rmse)
    shapiro_z_surgery = stats.shapiro(paired_z_rmse_surgery)
    shapiro_z_foundational = stats.shapiro(paired_z_rmse_foundational)

    # Determine if normality holds
    normal = (
            shapiro_surgical.pvalue > 0.05 and
            shapiro_z_surgery.pvalue > 0.05 and
            shapiro_z_foundational.pvalue > 0.05
    )

    if normal:
        # Perform one-way repeated-measures ANOVA
        f_stat, p_value = stats.f_oneway(paired_surgical_rmse, paired_z_rmse_surgery, paired_z_rmse_foundational)
        test_used = "One-Way Repeated-Measures ANOVA"
    else:
        # Perform Friedman’s test
        f_stat, p_value = stats.friedmanchisquare(paired_surgical_rmse, paired_z_rmse_surgery,
                                                  paired_z_rmse_foundational)
        test_used = "Friedman Test"

    print(f"{test_used}: Statistic = {f_stat:.4f}, p-value = {p_value:.4f}")

    # If significant, perform post-hoc tests
    alpha = 0.05
    if p_value < alpha:
        print("Significant differences found. Performing post-hoc tests...")

        if normal:
            # Paired t-tests (one-sided)
            t_stat_1, p_1 = stats.ttest_rel(paired_z_rmse_surgery, paired_surgical_rmse, alternative='less')
            t_stat_2, p_2 = stats.ttest_rel(paired_z_rmse_foundational, paired_surgical_rmse, alternative='less')
            t_stat_3, p_3 = stats.ttest_rel(paired_z_rmse_foundational, paired_z_rmse_surgery, alternative='less')

            print(f"Paired T-Test (Small AI Model vs Surgery): t-statistic = {t_stat_1:.4f}, p-value = {p_1:.4f}")
            print(f"Paired T-Test (Foundational Model vs Surgery): t-statistic = {t_stat_2:.4f}, p-value = {p_2:.4f}")
            print(
                f"Paired T-Test (Foundational Model vs Small AI Model): t-statistic = {t_stat_3:.4f}, p-value = {p_3:.4f}")

        else:
            # Wilcoxon signed-rank tests (one-sided)
            w_stat_1, p_1 = stats.wilcoxon(paired_z_rmse_surgery, paired_surgical_rmse, alternative='less')
            w_stat_2, p_2 = stats.wilcoxon(paired_z_rmse_foundational, paired_surgical_rmse, alternative='less')
            w_stat_3, p_3 = stats.wilcoxon(paired_z_rmse_foundational, paired_z_rmse_surgery, alternative='less')

            print(f"Wilcoxon Test (Small AI Model vs Surgery): W-statistic = {w_stat_1:.4f}, p-value = {p_1:.4f}")
            print(f"Wilcoxon Test (Foundational Model vs Surgery): W-statistic = {w_stat_2:.4f}, p-value = {p_2:.4f}")
            print(
                f"Wilcoxon Test (Foundational Model vs Small AI Model): W-statistic = {w_stat_3:.4f}, p-value = {p_3:.4f}")

        # Apply Bonferroni correction for multiple comparisons
        corrected_alpha = alpha / 3  # Three comparisons
        print(f"Bonferroni-corrected alpha: {corrected_alpha:.4f}")

        if p_1 < corrected_alpha:
            print("Small AI Model has significantly lower RMSE than surgery control.")
        else:
            print("No significant reduction for Small AI Model.")

        if p_2 < corrected_alpha:
            print("Foundational Model has significantly lower RMSE than surgery control.")
        else:
            print("No significant reduction for Foundational Model.")

        if p_3 < corrected_alpha:
            print("Foundational Model has significantly lower RMSE than Small AI Model.")
        else:
            print("No significant reduction for Foundational Model.")

    else:
        print("No significant difference between the three groups.")

    patient_ids = set(surgical_rmse.keys()) & set(z_rmse_foundational.keys()) & set(z_rmse_surgery.keys())

    df = pd.DataFrame({
        "Patient ID": list(patient_ids),
        "Average Surgery": [surgical_rmse[pid] for pid in patient_ids],
        "Hip OA Model": [z_rmse_surgery[pid] for pid in patient_ids],
        "Foundational Model": [z_rmse_foundational[pid] for pid in patient_ids]
    })

    # Melt the DataFrame into long format for Seaborn
    df_melted = df.melt(id_vars=["Patient ID"], var_name="Method", value_name="RMSE")

    # Set Seaborn style
    sns.set_style("ticks")

    # Create the violin plot
    plt.figure(figsize=(8, 6))
    sns.violinplot(x="Method", y="RMSE", data=df_melted, inner_kws=dict(box_width=15, whis_width=2, color=".7"),
                   hue="Method", palette=["blue", "green", "red"], legend=False, alpha=0.7)

    # Add individual points (stripplot) on top of violin plot
    # sns.stripplot(x="Method", y="RMSE", data=df_melted, color="black", alpha=0.5, jitter=True)

    # Customize the plot
    plt.title("RMSE Distribution for Surgical Control vs AI Models: " + dataset_tag, fontsize=14)
    plt.ylabel("RMSE", fontsize=12)
    plt.xlabel("Method", fontsize=12)
    plt.xticks(fontsize=10, rotation=15)
    plt.grid(axis='y', linestyle='--', alpha=0.6)

    # Show the plot
    plt.show()

    # Also make a boxplot for comparison
    plt.figure(figsize=(8, 6))
    sns.boxplot(x="Method", y="RMSE", data=df_melted, hue="Method", palette=["blue", "green", "red"])
    sns.stripplot(x="Method", y="RMSE", data=df_melted, color="black", alpha=0.5, jitter=True)
    plt.title("RMSE Distribution for Surgical Control vs AI Models: " + dataset_tag, fontsize=14)
    plt.ylabel("RMSE", fontsize=12)
    plt.xlabel("Method", fontsize=12)
    plt.xticks(fontsize=10)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.show()

def compute_paired_ttest(surgical_rmse, z_rmse_foundational, distance_metric, dataset_tag="Training", savepath = None):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats

    # --- 1. Paired T-Test ---
    patient_ids = set(surgical_rmse.keys()) & set(z_rmse_foundational.keys())
    paired_surgical = np.array([surgical_rmse[pid] for pid in patient_ids])
    paired_foundational = np.array([z_rmse_foundational[pid] for pid in patient_ids])

    t_stat, p_value = stats.ttest_rel(paired_foundational, paired_surgical)
    corrected_alpha = 0.05 / 1  # Bonferroni correction for 1 comparison

    print(f"Paired T-Test: t = {t_stat:.4f}, p = {p_value:.4f} | Bonferroni alpha = {corrected_alpha:.4f}")
    significant = p_value < corrected_alpha

    # --- 2. Create Melted DataFrame ---
    df = pd.DataFrame({
        "Patient ID": list(patient_ids),
        "Average Effect \nof Surgery": [surgical_rmse[pid] for pid in patient_ids],
        "VAE-based \nPrediction": [z_rmse_foundational[pid] for pid in patient_ids]
    })
    df_melted = df.melt(id_vars=["Patient ID"], var_name="Method", value_name=distance_metric)

    # --- 3. Cross-Style Strip Plot with Density-Scaled Width ---
    fig, ax1 = plt.subplots(figsize=(6.5, 8))
    sns.set_style("white")

    summary = df_melted.groupby("Method")[distance_metric].agg(["mean", "std", "count"]).reset_index()
    summary["SE"] = summary["std"] / np.sqrt(summary["count"])
    scaled_widths = dict(zip(summary["Method"], 0.4 * summary["SE"]))

    for _, row in summary.iterrows():
        method = row["Method"]
        width = scaled_widths[method]
        x = list(summary["Method"]).index(method)
        y = row["mean"]
        std = row["std"]
        ax1.plot([x, x], [y - std, y + std], color='black', linewidth=3)
        ax1.plot([x - width / 2, x + width / 2], [y, y], color='black', linewidth=3)

    sns.stripplot(x="Method", y=distance_metric, data=df_melted, jitter=0.1, alpha=1, hue="Method",
                  palette=["green", "blue"], dodge=False, ax=ax1)

    ax1.set_title("Hip Replacement Outcome Prediction", fontsize=24)
    ax1.set_ylabel(f"Kinematic {distance_metric} (°)", fontsize=24)
    ax1.set_xticks([0, 1])
    ax1.set_xlim(-0.5, 1.3)
    ax1.set_xticklabels(['Average Effect \nof Surgery', 'VAE-based \nPrediction'], fontsize=24)
    ax1.grid(False, axis='y')
    ax1.set_ylim(2, df_melted[distance_metric].max() * 1.1)

    if significant:
        ymax = df_melted[distance_metric].max()
        ax1.text(0.5, ymax * 1.03, "*", ha='center', va='bottom', fontweight='bold', fontsize=24)
        ax1.plot([0, 1], [ymax * 1.05, ymax * 1.05], color='black', lw=3)

    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.set_xlabel(None)
    ax1.tick_params(axis='y', labelsize=20)
    ax1.tick_params(axis='x', labelsize=24)

    plt.tight_layout()
    if savepath:
        # save as an svg file
        plt.savefig(savepath, format='svg', bbox_inches='tight', dpi=300)
    plt.show()

    return df_melted, significant


# Predicting recon with SVD
def predict_recon_SVD(zTransistor, zOptim, gait_components, pre_avg_data, post_avg_data, device, epochs, all_joints, desired_joints, verbose=False):
    zTransistor.train()

    # only use the desired joints in the pre and post data
    joint_indices = [all_joints.index(joint) for joint in desired_joints]  # Get indices of desired joints
    pre_avg_data = {k: v[:, joint_indices] for k, v in pre_avg_data.items()}
    post_avg_data = {k: v[:, joint_indices] for k, v in post_avg_data.items()}

    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0

        for patient_id in pre_avg_data.keys():
            if patient_id in post_avg_data:
                pre_avg = pre_avg_data[patient_id].to(device)
                post_avg = post_avg_data[patient_id].to(device)
                gait_components = gait_components.to(device)

                # Flatten to (1, T*J)
                pre_flat = pre_avg.view(1, -1)
                post_flat = post_avg.view(1, -1)

                # Project to low-dim space
                c_pre = pre_flat @ gait_components  # Shape: (1, num_components)

                # Predict low-dim post-op
                zTransistor.zero_grad()
                c_post_pred = zTransistor(c_pre)  # Shape: (1, num_components)

                # Reconstruct full post-op time series from predicted low-dim
                post_recon_flat = c_post_pred @ gait_components.T  # Back to (1, T*J)
                post_recon = post_recon_flat.view_as(post_avg)  # Reshape to (T, J)

                # Optional: mask out invalid joints (like you did in the VAE version)
                valid_mask = (pre_avg.abs().sum(dim=0) > 0) | (post_avg.abs().sum(dim=0) > 0)
                post_recon_masked = post_recon[:, valid_mask]
                post_avg_masked = post_avg[:, valid_mask]

                # Compute L1 loss in full kinematic space
                loss = F.l1_loss(post_recon_masked, post_avg_masked)
                loss.backward()
                zOptim.step()

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        if verbose:
            print(f"Epoch {epoch+1}, Avg MAE in post-kinematics: {avg_loss:.6f}")

    return zTransistor

def evaluate_model_SVD(zTransistor, gait_components, pre_avg_data, post_avg_data, device, all_joints, desired_joints):
    """Evaluates the SVD-based zTransistor model by computing RMSE and MAE for each patient."""
    zTransistor.eval()  # Set zTransistor to evaluation mode

    # only use the desired joints in the pre and post data
    joint_indices = [all_joints.index(joint) for joint in desired_joints]  # Get indices of desired joints
    pre_avg_data = {k: v[:, joint_indices] for k, v in pre_avg_data.items()}
    post_avg_data = {k: v[:, joint_indices] for k, v in post_avg_data.items()}


    rmse_dict = {}
    mae_dict = {}

    for patient_id in pre_avg_data.keys():
        if patient_id in post_avg_data:
            pre_avg = pre_avg_data[patient_id].to(device)
            post_avg = post_avg_data[patient_id].to(device)
            gait_components = gait_components.to(device)

            with torch.no_grad():
                # Flatten to (1, T*J)
                pre_flat = pre_avg.view(1, -1)
                post_flat = post_avg.view(1, -1)

                # Project pre-op to low-dimensional space
                c_pre = pre_flat @ gait_components  # (1, num_components)

                # Predict post-op low-dimensional representation
                c_post_pred = zTransistor(c_pre)  # (1, num_components)

                # Reconstruct high-dimensional post-op data
                post_recon_flat = c_post_pred @ gait_components.T  # (1, T*J)
                post_recon = post_recon_flat.view_as(post_avg)  # (T, J)

                # Apply mask if needed
                valid_mask = (pre_avg.abs().sum(dim=0) > 0) | (post_avg.abs().sum(dim=0) > 0)
                post_recon_masked = post_recon[:, valid_mask]
                post_avg_masked = post_avg[:, valid_mask]

                # Compute RMSE and MAE
                mse = F.mse_loss(post_recon_masked, post_avg_masked)
                rmse = torch.sqrt(mse + 1e-8).item()
                mae = F.l1_loss(post_recon_masked, post_avg_masked).item()

                rmse_dict[patient_id] = rmse
                mae_dict[patient_id] = mae

    return rmse_dict, mae_dict

def plot_ztransistor_hip_prediction(zTransistor, vae, pre_avg_data_train, post_avg_data_train,
                                     pre_avg_data_val, post_avg_data_val, joint_names, device, side='r'):
    joint_name = f"hip_flexion_{side}"
    joint_idx = joint_names.index(joint_name)

    def collect_kinematics(pre_avg_data, post_avg_data):
        true_pre_list = []
        predicted_post_list = []

        vae.eval()
        zTransistor.eval()

        for pid in pre_avg_data:
            if pid not in post_avg_data:
                continue

            pre = pre_avg_data[pid].to(device)  # shape: (time, joints)
            with torch.no_grad():
                _, _, mu_pre, _, _ = vae(pre.unsqueeze(0), use_reparam=False)
                mu_post_pred = zTransistor(mu_pre)
                x_post_pred = vae.decoder(mu_post_pred)
                x_post_pred = x_post_pred.view(pre.shape) * vae.normalize_std + vae.normalize_mean

            pre_np = pre.cpu().numpy()[:, joint_idx]
            post_pred_np = x_post_pred.cpu().numpy()[:, joint_idx]

            if not np.all(pre_np == 0) and not np.all(post_pred_np == 0):
                true_pre_list.append(pre_np)
                predicted_post_list.append(post_pred_np)

        return np.array(true_pre_list), np.array(predicted_post_list)

    # Gather kinematics
    train_pre, train_post_pred = collect_kinematics(pre_avg_data_train, post_avg_data_train)
    val_pre, val_post_pred = collect_kinematics(pre_avg_data_val, post_avg_data_val)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150, sharey=True)
    for ax, (pre_data, post_data), title in zip(
        axes,
        [(train_pre, train_post_pred), (val_pre, val_post_pred)],
        ['Training', 'Validation']
    ):
        x = np.arange(24)
        for data, color, label in zip([pre_data, post_data], ['gray', 'steelblue'], ['Pre (True)', 'Post (Predicted)']):
            if len(data) == 0:
                continue
            mean = np.mean(data, axis=0)
            std = np.std(data, axis=0)
            ax.plot(x, mean, color=color, label=label)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.3)

        ax.set_title(f'{title} Set')
        ax.set_xlabel('Gait Cycle (%)')
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
        ax.set_ylabel('Hip Flexion (deg)')
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend()

    fig.suptitle(f"zTransistor: True Pre vs Predicted Post for {joint_name}", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()



def compute_surgical_mu_means(data_loader, vae, device, hoa_prefix="HOA"):
    """
    Dampening-style surgery pairing:
      - Encode ALL strides
      - Average latent μ per patient for pre and post
    Returns:
      mu_pre_mean  : dict[patient_id] -> torch.Tensor (z,)
      mu_post_mean : dict[patient_id] -> torch.Tensor (z,)
      mu_pre_all   : dict[patient_id] -> list of torch.Tensor (z,)  (optional, useful later)
      mu_post_all  : dict[patient_id] -> list of torch.Tensor (z,)  (optional)
    """
    vae.eval()

    mu_pre_all  = defaultdict(list)
    mu_post_all = defaultdict(list)

    with torch.no_grad():
        for batch in data_loader:
            x = batch["features"].to(device)     # (B, T, J) normalized
            meta = batch["metadata"]

            _, _, mu, _, _ = vae(x, use_reparam=False)  # mu: (B, z)

            for i in range(len(meta)):
                pid = meta[i]["patientId"]
                if not str(pid).startswith(hoa_prefix):
                    continue

                pp = meta[i]["prepost"]  # 'pre' or 'post'
                if pp == "pre":
                    mu_pre_all[pid].append(mu[i].detach().cpu())
                elif pp == "post":
                    mu_post_all[pid].append(mu[i].detach().cpu())

    mu_pre_mean = {}
    mu_post_mean = {}

    # only keep patients that have both pre and post
    for pid in sorted(set(mu_pre_all.keys()) & set(mu_post_all.keys())):
        mu_pre_mean[pid]  = torch.stack(mu_pre_all[pid],  dim=0).mean(dim=0)  # (z,)
        mu_post_mean[pid] = torch.stack(mu_post_all[pid], dim=0).mean(dim=0)  # (z,)

    return mu_pre_mean, mu_post_mean, mu_pre_all, mu_post_all


def train_ztransistor_on_mu_means(
    zTransistor,
    zOptim,
    mu_pre_mean,
    mu_post_mean,
    device,
    epochs=200,
    verbose=False,
    vae=None,
    x_post_mean=None,
    joint_weights=None,
    loss_type="mae",
    unnormalize=False,
):
    """
    Train zTransistor to map patient mean μ_pre -> patient mean μ_post.

    Default: latent-space MSE (mu_pred vs mu_post).

    Optional reconstruction mode (requires vae + x_post_mean):
      decode(mu_pred) vs patient-mean post kinematics, with optional joint_weights.
      joint_weights: None (uniform) or length-J array aligned with kinematics dims.
    """
    use_recon = (vae is not None) or (x_post_mean is not None) or (joint_weights is not None)
    if use_recon and (vae is None or x_post_mean is None):
        raise ValueError(
            "Reconstruction training requires both vae and x_post_mean "
            "(joint_weights is optional)."
        )

    zTransistor.train()
    if use_recon:
        vae.eval()

    # ensure same patient set
    if use_recon:
        pids = sorted(set(mu_pre_mean.keys()) & set(x_post_mean.keys()))
    else:
        pids = sorted(set(mu_pre_mean.keys()) & set(mu_post_mean.keys()))
    if len(pids) == 0:
        raise ValueError("No patients with both pre and post targets for zTransistor training.")

    for ep in range(epochs):
        total = 0.0
        n = 0

        for pid in pids:
            mu_pre = mu_pre_mean[pid].to(device).unsqueeze(0)  # (1, z)

            zOptim.zero_grad()
            mu_pred = zTransistor(mu_pre)

            if use_recon:
                x_hat = vae.decoder(mu_pred)
                x_true = x_post_mean[pid].to(device)
                # Decoder is full VAE dimensionality; reshape from flat (B, T*J_vae)
                if x_hat.dim() == 2:
                    T = x_true.shape[0]
                    if x_hat.shape[-1] % T != 0:
                        raise ValueError(
                            f"Cannot reshape decoder output {tuple(x_hat.shape)} with T={T}"
                        )
                    J_vae = x_hat.shape[-1] // T
                    x_hat = x_hat.view(1, T, J_vae)
                x_hat = x_hat.squeeze(0)  # (T, J_vae)

                if x_hat.shape != x_true.shape:
                    raise ValueError(
                        f"Decoded kinematics shape {tuple(x_hat.shape)} != "
                        f"x_post_mean shape {tuple(x_true.shape)}. "
                        f"Use the full VAE joint set (e.g. all_angles) for surgery loaders."
                    )

                if unnormalize:
                    x_hat = x_hat * vae.normalize_std + vae.normalize_mean

                valid_mask = (x_hat.abs().sum(dim=0) > 0) | (x_true.abs().sum(dim=0) > 0)
                loss = weighted_kinematic_loss(
                    x_hat,
                    x_true,
                    joint_weights=joint_weights,
                    valid_mask=valid_mask,
                    loss_type=loss_type,
                )
            else:
                mu_post = mu_post_mean[pid].to(device).unsqueeze(0)  # (1, z)
                loss = F.mse_loss(mu_pred, mu_post)  # latent mean->mean

            loss.backward()
            zOptim.step()

            total += loss.item()
            n += 1

        if verbose and ((ep + 1) % 10 == 0 or ep == 0):
            tag = "recon" if use_recon else "latent MSE"
            print(f"Epoch {ep+1:03d} | mean {tag}: {total / max(n,1):.6f}")

    return zTransistor


def _stack_patient_cloud(values, device=None, dtype=torch.float32):
    if torch.is_tensor(values):
        out = values.to(dtype=dtype)
    else:
        out = torch.stack(
            [v if torch.is_tensor(v) else torch.as_tensor(v, dtype=dtype) for v in values],
            dim=0,
        ).to(dtype=dtype)
    if device is not None:
        out = out.to(device)
    return out


def collect_hoa_stride_clouds(data_loader, vae, device, hoa_prefix="HOA"):
    """
    Encode every HOA stride. Returns stacked tensors per patient:
      mu_pre, mu_post, x_pre, x_post : dict[pid] -> (N, z) or (N, T, J)
    """
    vae.eval()
    pre_mu, post_mu = defaultdict(list), defaultdict(list)
    pre_x, post_x = defaultdict(list), defaultdict(list)
    with torch.no_grad():
        for batch in data_loader:
            x = batch["features"].float().to(device)
            _, _, mu, _, _ = vae(x, use_reparam=False)
            for i, meta in enumerate(batch["metadata"]):
                pid = str(meta["patientId"])
                if not pid.startswith(hoa_prefix):
                    continue
                state = str(meta["prepost"])
                if state == "pre":
                    pre_mu[pid].append(mu[i].detach().cpu())
                    pre_x[pid].append(x[i].detach().cpu())
                elif state == "post":
                    post_mu[pid].append(mu[i].detach().cpu())
                    post_x[pid].append(x[i].detach().cpu())

    def _stack(store):
        return {pid: torch.stack(rows, dim=0) for pid, rows in store.items() if rows}

    return _stack(pre_mu), _stack(post_mu), _stack(pre_x), _stack(post_x)


def nearest_post_recon_loss(x_hat, x_post, joint_indices=None):
    """
    One-way Chamfer MAE: for each predicted stride, MAE to the nearest post stride.
    x_hat, x_post : (N_pre, T, J), (N_post, T, J)
    """
    if joint_indices is not None:
        idx = torch.as_tensor(joint_indices, device=x_hat.device, dtype=torch.long)
        x_hat = x_hat.index_select(-1, idx)
        x_post = x_post.index_select(-1, idx)
    dist = torch.mean(torch.abs(x_hat.unsqueeze(1) - x_post.unsqueeze(0)), dim=(2, 3))
    return dist.min(dim=1).values.mean()


def train_ztransistor_on_stride_clouds(
    zTransistor,
    zOptim,
    vae,
    mu_pre_all,
    x_post_all,
    device,
    epochs=64,
    joint_indices=None,
    unnormalize=True,
    verbose=False,
):
    """
    Train zTransistor so decode(f(μ_pre)) matches each patient's post kinematic cloud.

    For every pre-stride μ of a patient, predict μ', decode, and take MAE to the
    nearest actual post stride (same score as the stride-level personalization
    evaluation). The VAE is frozen. Assignment to the nearest post stride is the
    min over the cloud; gradients flow only through the predicted kinematics.
    """
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    zTransistor.train()

    pids = sorted(set(mu_pre_all.keys()) & set(x_post_all.keys()))
    pids = [pid for pid in pids if len(mu_pre_all[pid]) > 0 and len(x_post_all[pid]) > 0]
    if not pids:
        raise ValueError("No patients with both pre μ and post kinematics for cloud training.")

    for ep in range(epochs):
        order = np.random.permutation(len(pids))
        total = 0.0
        n = 0
        for idx in order:
            pid = pids[idx]
            mu_pre = _stack_patient_cloud(mu_pre_all[pid], device=device)
            x_post = _stack_patient_cloud(x_post_all[pid], device=device)
            if mu_pre.ndim == 1:
                mu_pre = mu_pre.unsqueeze(0)
            if x_post.ndim == 2:
                x_post = x_post.unsqueeze(0)

            zOptim.zero_grad()
            mu_pred = zTransistor(mu_pre)
            x_hat = vae.decoder(mu_pred)
            t_steps, n_joints = x_post.shape[1], x_post.shape[2]
            if x_hat.dim() == 2:
                x_hat = x_hat.view(mu_pre.shape[0], t_steps, n_joints)
            if unnormalize:
                x_hat = x_hat * vae.normalize_std.to(x_hat.device) + vae.normalize_mean.to(x_hat.device)
            loss = nearest_post_recon_loss(x_hat, x_post, joint_indices=joint_indices)
            if not torch.is_tensor(loss) or not loss.requires_grad:
                raise RuntimeError(
                    "Cloud zTransistor training needs a differentiable decoder. "
                    "Each encoder (GaitEncoder, PCA, ablations) must train its own "
                    "zTransistor in that model's latent space."
                )
            loss.backward()
            zOptim.step()
            total += float(loss.item())
            n += 1

        if verbose and ((ep + 1) % 10 == 0 or ep == 0):
            print(f"Epoch {ep + 1:03d} | mean nearest-post recon MAE: {total / max(n, 1):.6f}")

    return zTransistor


def train_multivariate_linear_on_mu_means(
    mu_pre_mean,
    mu_post_mean,
    fit_intercept=True,
    ridge_lambda=0.0,
    dtype=np.float64,
):
    """
    Train a multivariate linear model (least squares / optional ridge) to map
    patient mean latent μ_pre -> patient mean latent μ_post.

    Returns a simple model dict with parameters (no torch nn modules).
      μ_post ≈ μ_pre @ A + b
    where:
      A: (z, z)
      b: (z,)
    """
    # ensure same patient set
    pids = sorted(set(mu_pre_mean.keys()) & set(mu_post_mean.keys()))
    if len(pids) == 0:
        raise ValueError("No patients with both pre and post μ means.")

    # stack into X (N,z) and Y (N,z)
    # note: values are expected shape (z,) each
    X = np.stack([mu_pre_mean[pid].detach().cpu().numpy() for pid in pids], axis=0).astype(dtype)
    Y = np.stack([mu_post_mean[pid].detach().cpu().numpy() for pid in pids], axis=0).astype(dtype)

    N, z = X.shape
    if Y.shape != (N, z):
        raise ValueError(f"Expected Y shape (N,z)=({N},{z}), got {Y.shape}")

    if fit_intercept:
        X_aug = np.concatenate([X, np.ones((N, 1), dtype=dtype)], axis=1)  # (N, z+1)
    else:
        X_aug = X

    # Solve: X_aug @ B = Y, where B: (z (+1), z)
    if ridge_lambda and ridge_lambda > 0:
        # Ridge regression: minimize ||X_aug B - Y||^2 + λ||B||^2
        # Do not regularize intercept term (last row) if it exists.
        Bt_rows = X_aug.shape[1]  # z (+1)
        I = np.eye(Bt_rows, dtype=dtype)
        if fit_intercept:
            I[-1, -1] = 0.0
        lhs = X_aug.T @ X_aug + ridge_lambda * I
        rhs = X_aug.T @ Y
        B = np.linalg.solve(lhs, rhs)
    else:
        B, *_ = np.linalg.lstsq(X_aug, Y, rcond=None)

    # Extract A and b
    if fit_intercept:
        A = B[:z, :]            # (z, z)
        b = B[z, :]             # (z,)
    else:
        A = B[:z, :]
        b = np.zeros((z,), dtype=dtype)

    return {
        "A": A.astype(np.float32),
        "b": b.astype(np.float32),
        "fit_intercept": bool(fit_intercept),
        "pids_train": pids,
    }

def eval_ztransistor_latent(zTransistor, mu_pre_mean, mu_post_mean, device):
    zTransistor.eval()
    pids = sorted(set(mu_pre_mean.keys()) & set(mu_post_mean.keys()))
    mae_dict, rmse_dict = {}, {}

    with torch.no_grad():
        for pid in pids:
            mu_pre  = mu_pre_mean[pid].to(device).unsqueeze(0)   # (1,z)
            mu_post = mu_post_mean[pid].to(device).unsqueeze(0)

            mu_pred = zTransistor(mu_pre)

            mae = torch.mean(torch.abs(mu_pred - mu_post)).item()
            rmse = torch.sqrt(torch.mean((mu_pred - mu_post) ** 2) + 1e-8).item()

            mae_dict[pid] = mae
            rmse_dict[pid] = rmse

    return rmse_dict, mae_dict

def compute_surgical_x_means(data_loader, device, hoa_prefix="HOA"):
    pre_x, post_x = defaultdict(list), defaultdict(list)

    for batch in data_loader:
        x = batch["features"].to(device)   # (B,T,J) normalized
        meta = batch["metadata"]

        for i in range(len(meta)):
            pid = meta[i]["patientId"]
            if not str(pid).startswith(hoa_prefix):
                continue
            pp = meta[i]["prepost"]
            if pp == "pre":
                pre_x[pid].append(x[i].detach())
            elif pp == "post":
                post_x[pid].append(x[i].detach())

    x_pre_mean, x_post_mean = {}, {}
    for pid in sorted(set(pre_x.keys()) & set(post_x.keys())):
        x_pre_mean[pid]  = torch.stack(pre_x[pid],  dim=0).mean(dim=0)  # (T,J)
        x_post_mean[pid] = torch.stack(post_x[pid], dim=0).mean(dim=0)  # (T,J)
    return x_pre_mean, x_post_mean

def _reshape_decoder_output(x_hat, x_true):
    """Reshape decoder output to (T, J_vae) and validate against x_true."""
    if x_hat.dim() == 2:
        T = x_true.shape[0]
        if x_hat.shape[-1] % T != 0:
            raise ValueError(
                f"Cannot reshape decoder output {tuple(x_hat.shape)} with T={T}"
            )
        J_vae = x_hat.shape[-1] // T
        x_hat = x_hat.view(1, T, J_vae)
    x_hat = x_hat.squeeze(0)
    if x_hat.shape != x_true.shape:
        raise ValueError(
            f"Decoded kinematics shape {tuple(x_hat.shape)} != "
            f"x_post_mean shape {tuple(x_true.shape)}. "
            f"Use the full VAE joint set (e.g. all_angles) for surgery loaders."
        )
    return x_hat


def _metric_joint_mask(n_joints, joint_indices=None, device=None):
    if joint_indices is None:
        return torch.ones(n_joints, dtype=torch.bool, device=device)
    mask = torch.zeros(n_joints, dtype=torch.bool, device=device)
    idx = torch.as_tensor(joint_indices, device=device, dtype=torch.long)
    mask[idx] = True
    return mask


def eval_ztransistor_decoded(
    zTransistor, vae,
    mu_pre_mean,
    x_post_mean,   # dict pid -> (T,J) normalized OR unnormalized, but be consistent
    device,
    unnormalize=True
):
    """
    Decode predicted μ_post and compare to mean post kinematics per patient.
    """
    zTransistor.eval()
    vae.eval()

    pids = sorted(set(mu_pre_mean.keys()) & set(x_post_mean.keys()))
    rmse_dict, mae_dict = {}, {}

    with torch.no_grad():
        for pid in pids:
            mu_pre = mu_pre_mean[pid].to(device).unsqueeze(0)  # (1,z)
            mu_pred = zTransistor(mu_pre)                      # (1,z)

            x_hat = vae.decoder(mu_pred)                       # typically (1, T*J) or (1,T,J)
            # make it (T,J)
            if x_hat.dim() == 2:
                T, J = x_post_mean[pid].shape
                x_hat = x_hat.view(1, T, J)
            x_hat = x_hat.squeeze(0)                           # (T,J)

            x_true = x_post_mean[pid].to(device)               # (T,J)

            if unnormalize:
                # IMPORTANT: only do this if x_true is also unnormalized.
                x_hat = x_hat * vae.normalize_std + vae.normalize_mean

            # mask like you did
            valid_mask = (x_hat.abs().sum(dim=0) > 0) | (x_true.abs().sum(dim=0) > 0)
            x_hat_m = x_hat[:, valid_mask]
            x_true_m = x_true[:, valid_mask]

            mse = torch.mean((x_hat_m - x_true_m) ** 2)
            rmse = torch.sqrt(mse + 1e-8).item()
            mae = torch.mean(torch.abs(x_hat_m - x_true_m)).item()

            rmse_dict[pid] = rmse
            mae_dict[pid] = mae

    return rmse_dict, mae_dict

def eval_multivariate_linear_on_decoded_kinematics(
    linear_model,
    vae,
    mu_pre_mean,
    x_post_mean,  # dict pid -> (T,J) normalized OR unnormalized, but be consistent
    device,
    unnormalize=True,
    joint_indices=None,
):
    """
    Apply a trained multivariate linear μ_pre -> μ_post model, decode with the VAE,
    and compare decoded kinematics to mean post kinematics per patient (same logic
    as `eval_ztransistor_decoded`).
    """
    vae.eval()

    A_t = torch.tensor(linear_model["A"], device=device, dtype=torch.float32)  # (z,z)
    b_t = torch.tensor(linear_model["b"], device=device, dtype=torch.float32)  # (z,)

    pids = sorted(set(mu_pre_mean.keys()) & set(x_post_mean.keys()))
    rmse_dict, mae_dict = {}, {}

    with torch.no_grad():
        for pid in pids:
            mu_pre = mu_pre_mean[pid].to(device=device, dtype=torch.float32).unsqueeze(0)  # (1,z)
            mu_pred = mu_pre @ A_t + b_t  # (1,z)

            x_true = x_post_mean[pid].to(device=device, dtype=torch.float32)  # (T,J)
            x_hat = _reshape_decoder_output(vae.decoder(mu_pred), x_true)

            if unnormalize:
                # IMPORTANT: only do this if x_true is also unnormalized.
                x_hat = x_hat * vae.normalize_std + vae.normalize_mean

            eval_mask = _metric_joint_mask(x_hat.shape[-1], joint_indices, device=x_hat.device)
            valid_mask = ((x_hat.abs().sum(dim=0) > 0) | (x_true.abs().sum(dim=0) > 0)) & eval_mask
            x_hat_m = x_hat[:, valid_mask]
            x_true_m = x_true[:, valid_mask]

            mse = torch.mean((x_hat_m - x_true_m) ** 2)
            rmse = torch.sqrt(mse + 1e-8).item()
            mae = torch.mean(torch.abs(x_hat_m - x_true_m)).item()

            rmse_dict[pid] = rmse
            mae_dict[pid] = mae

    return rmse_dict, mae_dict

def compute_paired_ttest_muLevel(
    surgical_metric_dict,
    z_metric_dict,
    distance_metric="MAE",
    dataset_tag="Training",
    savepath=None,
    n_comparisons=1,
    title="Hip Replacement Outcome Prediction",
    palette=("green", "blue"),
    method_labels=("Average Effect \nof Surgery", "VAE-based \nPrediction"),
    print_effect_size=True,
    dispersion="SD",  # "SD" (default) or "SE"
):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy import stats

    dispersion = dispersion.upper()
    if dispersion not in ("SD", "SE"):
        raise ValueError("dispersion must be 'SD' or 'SE'")

    # --- Pair on intersection of patient IDs ---
    patient_ids = sorted(set(surgical_metric_dict.keys()) & set(z_metric_dict.keys()))
    if len(patient_ids) == 0:
        raise ValueError("No overlapping patient IDs between baseline and zTransistor results.")

    paired_surgical = np.array([surgical_metric_dict[pid] for pid in patient_ids], dtype=float)
    paired_z = np.array([z_metric_dict[pid] for pid in patient_ids], dtype=float)

    # Drop any NaNs in either (keeps arrays aligned)
    keep = np.isfinite(paired_surgical) & np.isfinite(paired_z)
    patient_ids = [pid for pid, k in zip(patient_ids, keep) if k]
    paired_surgical = paired_surgical[keep]
    paired_z = paired_z[keep]

    N = len(paired_z)
    if N < 2:
        raise ValueError(f"Need at least 2 paired subjects for paired t-test; got N={N}")

    # --- Paired t-test ---
    t_stat, p_value = stats.ttest_rel(paired_z, paired_surgical)
    corrected_alpha = 0.05 / max(int(n_comparisons), 1)
    significant = (p_value < corrected_alpha)

    # --- helper: mean ± SD or mean ± SE ---
    def mean_plus_dispersion(x):
        m = float(np.mean(x))
        sd = float(np.std(x, ddof=1))
        if dispersion == "SD":
            return m, sd
        else:
            se = sd / np.sqrt(len(x))
            return m, se

    mean_s, disp_s = mean_plus_dispersion(paired_surgical)
    mean_z, disp_z = mean_plus_dispersion(paired_z)

    # --- Effect size: Cohen's d for paired samples ---
    d_paired = None
    if print_effect_size:
        diff = paired_z - paired_surgical
        sd_diff = float(np.std(diff, ddof=1))
        d_paired = (float(np.mean(diff)) / sd_diff) if sd_diff > 0 else np.nan

    # --- Print summary ---
    pm = "±"
    print(f"\n[{dataset_tag}] Paired t-test (zTransistor vs Average Surgery) on {distance_metric}")
    print(f"N = {N} | t = {t_stat:.4f} | p = {p_value:.4g} | Bonferroni alpha = {corrected_alpha:.4g}")
    print(f"{method_labels[0]}: {mean_s:.4f} {pm} {disp_s:.4f} ({dispersion})")
    print(f"{method_labels[1]}: {mean_z:.4f} {pm} {disp_z:.4f} ({dispersion})")
    print(f"Mean diff (z - avg) = {float(np.mean(paired_z - paired_surgical)):.4f}")
    if print_effect_size:
        print(f"Cohen's d (paired; z-avg) = {d_paired:.4f}")

    # --- Melted DataFrame for plotting ---
    df = pd.DataFrame({
        "Patient ID": patient_ids,
        method_labels[0]: paired_surgical,
        method_labels[1]: paired_z
    })
    df_melted = df.melt(id_vars=["Patient ID"], var_name="Method", value_name=distance_metric)

    # --- Plot ---
    fig, ax1 = plt.subplots(figsize=(6.5, 8))
    sns.set_style("white")

    summary = df_melted.groupby("Method")[distance_metric].agg(["mean", "std", "count"]).reset_index()
    summary["SE"] = summary["std"] / np.sqrt(summary["count"])
    scaled_widths = dict(zip(summary["Method"], 0.4 * summary["SE"]))

    # mean ± std glyphs (kept as-is for the visual; change if you want mean±SE bars instead)
    for _, row in summary.iterrows():
        method = row["Method"]
        width = scaled_widths[method]
        x = list(summary["Method"]).index(method)
        y = row["mean"]
        std = row["std"]
        ax1.plot([x, x], [y - std, y + std], color='black', linewidth=3)
        ax1.plot([x - width / 2, x + width / 2], [y, y], color='black', linewidth=3)

    sns.stripplot(
        x="Method", y=distance_metric, data=df_melted,
        jitter=0.1, alpha=1, hue="Method",
        palette=list(palette), dodge=False, ax=ax1
    )
    if ax1.legend_:
        ax1.legend_.remove()

    ax1.set_title(title, fontsize=24)
    ax1.set_ylabel(f"Kinematic {distance_metric} (°)", fontsize=24)
    ax1.set_xlabel(None)
    ax1.set_xticklabels([method_labels[0], method_labels[1]], fontsize=24)
    ax1.grid(False, axis='y')

    ymax = float(df_melted[distance_metric].max())
    ax1.set_ylim(0, ymax * 1.15 if ymax > 0 else 1)

    if significant:
        ax1.text(0.5, ymax * 1.03, "*", ha='center', va='bottom', fontweight='bold', fontsize=24)
        ax1.plot([0, 1], [ymax * 1.05, ymax * 1.05], color='black', lw=3)

    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.tick_params(axis='y', labelsize=20)
    ax1.tick_params(axis='x', labelsize=24)
    ax1.yaxis.set_ticks_position('left')
    ax1.tick_params(axis='y', which='both', left=True, labelleft=True)
    ax1.set_yticks(ax1.get_yticks())  # force redraw

    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, format='svg', bbox_inches='tight', dpi=300)
    plt.show()

    return df_melted, significant, (t_stat, p_value, d_paired)

