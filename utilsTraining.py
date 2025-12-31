import torch
import utilsModels as uModels
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import linregress
import umap.umap_ as umap
import seaborn as sns
from scipy.spatial.distance import mahalanobis
import time
import torch.nn.functional as F
import gc
import os


# Define training loop function
def train_vae(vae, optimizer, train_loader, val_loader, device, numJoints, time_steps, num_epochs, scale_cache):
    train_losses, val_losses = [], []
    start_time = time.perf_counter()
    for epoch in range(num_epochs):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        vae.train()
        train_loss = 0
        for batch in train_loader:

            data_train, metadata, mask = batch['features'].float().to(device), batch['metadata'], batch['mask'].to(device)
            actual_gs = torch.tensor([m['gait_speed'] for m in metadata], dtype=torch.float32).to(device)
            optimizer.zero_grad()
            x_recon, z, mu, log_var, pred_gait_speed = vae(data_train)
            loss, _ = uModels.loss_function(x_recon, data_train, mu, log_var, pred_gait_speed, actual_gs, mask, scale_cache)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_losses.append(train_loss / len(train_loader))

        vae.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                data_val, metadata_val, mask = batch['features'].float().to(device), batch['metadata'], batch['mask'].to(device)
                actual_gs_val = torch.tensor([m['gait_speed'] for m in metadata_val], dtype=torch.float32).to(device)
                x_recon, z, mu, log_var, pred_gait_speed = vae(data_val, use_reparam=False)
                loss, _ = uModels.loss_function(x_recon, data_val, mu, log_var, pred_gait_speed, actual_gs_val, mask, scale_cache)
                val_loss += loss.item()
            val_losses.append(val_loss / len(val_loader))
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch + 1}, Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}")

    end_time = time.perf_counter()
    print(f"Training completed in {(end_time - start_time) / 60:.2f} minutes")

    return train_losses, val_losses

# Define function to train a model, saving the best performer
def train_vae_save_best(vae, optimizer, train_loader, val_loader, device, numJoints, time_steps, num_epochs, scale_cache, save_path, label_key = 'gait_speed'):
    best_val_loss = np.inf
    epoch_saved = 0
    best_model = None
    train_losses, val_losses = [], []
    recon_losses, kl_losses, gs_losses = [], [], []
    start_time = time.perf_counter()
    for epoch in range(num_epochs):
        vae.train()
        train_loss = 0
        for batch in train_loader:
            data_train, metadata, mask = batch['features'].float().to(device), batch['metadata'], batch['mask'].to(device)
            actual_gs = torch.tensor([m[label_key] for m in metadata], dtype=torch.float32).to(device)
            optimizer.zero_grad()
            x_recon, z, mu, log_var, pred_gait_speed = vae(data_train)
            loss, _ = uModels.loss_function(x_recon, data_train, mu, log_var, pred_gait_speed, actual_gs, mask, scale_cache)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_losses.append(train_loss / len(train_loader))

        vae.eval()
        val_loss = 0
        recon_loss = 0
        kl_loss = 0
        gs_loss = 0

        with torch.no_grad():
            for batch in val_loader:
                data_val, metadata_val, mask = batch['features'].float().to(device), batch['metadata'], batch['mask'].to(device)
                actual_gs_val = torch.tensor([m[label_key] for m in metadata_val], dtype=torch.float32).to(device)
                x_recon, z, mu, log_var, pred_gait_speed = vae(data_val, use_reparam=False)
                loss, loss_cache_val = uModels.loss_function(x_recon, data_val, mu, log_var, pred_gait_speed, actual_gs_val, mask, scale_cache)
                val_loss += loss.item()
                recon_loss += loss_cache_val[0].item()
                kl_loss += loss_cache_val[1].item()
                gs_loss += loss_cache_val[2].item()
            val_losses.append(val_loss / len(val_loader))
            recon_losses.append(recon_loss / len(val_loader))
            kl_losses.append(kl_loss / len(val_loader))
            gs_losses.append(gs_loss / len(val_loader))
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch + 1}, Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}")
        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            best_model = vae.state_dict()
            torch.save(best_model, save_path)
            epoch_saved = epoch + 1
        # if it has been >30 epochs since the last best model was saved, break
        if epoch - epoch_saved > 30:
            print("No improvement in validation loss for 30 epochs. Stopping training.")
            break

        gc.collect()
        torch.cuda.empty_cache()

    # save recon, kl and gs losses in loss_cache
    loss_dict = {
        'recon_loss': recon_losses,
        'kl_loss': kl_losses,
        'gs_loss': gs_losses
    }

    end_time = time.perf_counter()
    print(f"Training completed in {(end_time - start_time) / 60:.2f} minutes. Best model saved at epoch {epoch_saved}")

    return train_losses, val_losses, loss_dict


def train_vae_save_best_2head(vae, optimizer, train_loader, val_loader, device,
                        numJoints, time_steps, num_epochs, scale_cache, save_path,
                        label_key='gait_speed', aux_label_key=None):
    best_val_loss = np.inf
    epoch_saved = 0
    best_model = None
    start_time = time.perf_counter()
    train_losses, val_losses = [], []
    recon_losses, kl_losses, main_losses, damp_losses = [], [], [], []

    for epoch in range(num_epochs):
        vae.train()
        train_loss = 0
        for batch in train_loader:
            data_train, metadata, mask = (
                batch['features'].float().to(device),
                batch['metadata'],
                batch['mask'].to(device)
            )

            # Main label (KCF here)
            target_main = torch.tensor(
                [m[label_key] for m in metadata],
                dtype=torch.float32, device=device
            )

            # Aux label (dampening) if requested
            if aux_label_key is not None:
                target_aux = torch.tensor(
                    [m[aux_label_key] for m in metadata],
                    dtype=torch.float32, device=device
                )
            else:
                target_aux = None

            optimizer.zero_grad()

            # Model forward
            outputs = vae(data_train)
            if aux_label_key is not None:
                x_recon, z, mu, log_var, pred_main, pred_damp = outputs
            else:
                x_recon, z, mu, log_var, pred_main = outputs
                pred_damp = None

            loss, _ = uModels.loss_function_2head(
                x_recon, data_train, mu, log_var,
                pred_main, target_main,
                pred_damp, target_aux,
                mask, scale_cache
            )
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_losses.append(train_loss / len(train_loader))

        # --- Validation ---
        vae.eval()
        val_loss = 0
        recon_loss = 0
        kl_loss = 0
        main_loss = 0
        damp_loss = 0

        with torch.no_grad():
            for batch in val_loader:
                data_val, metadata_val, mask_val = (
                    batch['features'].float().to(device),
                    batch['metadata'],
                    batch['mask'].to(device)
                )

                target_main_val = torch.tensor(
                    [m[label_key] for m in metadata_val],
                    dtype=torch.float32, device=device
                )

                if aux_label_key is not None:
                    target_aux_val = torch.tensor(
                        [m[aux_label_key] for m in metadata_val],
                        dtype=torch.float32, device=device
                    )
                else:
                    target_aux_val = None

                outputs = vae(data_val, use_reparam=False)
                if aux_label_key is not None:
                    x_recon, z, mu, log_var, pred_main_val, pred_damp_val = outputs
                else:
                    x_recon, z, mu, log_var, pred_main_val = outputs
                    pred_damp_val = None

                loss, loss_cache_val = uModels.loss_function_2head(
                    x_recon, data_val, mu, log_var,
                    pred_main_val, target_main_val,
                    pred_damp_val, target_aux_val,
                    mask_val, scale_cache
                )

                val_loss += loss.item()
                recon_loss += loss_cache_val[0].item()
                kl_loss += loss_cache_val[1].item()
                main_loss += loss_cache_val[2].item()
                damp_loss += loss_cache_val[3].item()

            val_losses.append(val_loss / len(val_loader))
            recon_losses.append(recon_loss / len(val_loader))
            kl_losses.append(kl_loss / len(val_loader))
            main_losses.append(main_loss / len(val_loader))
            damp_losses.append(damp_loss / len(val_loader))

        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch + 1}, Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}")
        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            best_model = vae.state_dict()
            torch.save(best_model, save_path)
            epoch_saved = epoch + 1
        # if it has been >30 epochs since the last best model was saved, break
        if epoch - epoch_saved > 30:
            print("No improvement in validation loss for 30 epochs. Stopping training.")
            break

        gc.collect()
        torch.cuda.empty_cache()

    # save recon, kl and gs losses in loss_cache
    loss_dict = {
        'recon_loss': recon_losses,
        'kl_loss': kl_losses,
        'main_reg_loss': main_losses,   # KCF
        'damp_reg_loss': damp_losses,   # prepost
    }

    end_time = time.perf_counter()
    print(f"Training completed in {(end_time - start_time) / 60:.2f} minutes. Best model saved at epoch {epoch_saved}")

    return train_losses, val_losses, loss_dict


def fine_tune_vae_save_best(vae, classifier, train_loader, val_loader, device, numJoints, time_steps, num_epochs, scale_cache, save_path, delta=1, use_class_loss=False, class_mapping=None, early_stop=False):
    for param in vae.parameters():
        param.requires_grad = False

    for name, param in vae.encoder.named_parameters():
        if "fc_mu" in name or "fc_log_var" in name:
            param.requires_grad = True

    for i, layer in enumerate(vae.decoder.layers[:4]):
        for param in layer.parameters():
            param.requires_grad = True

    trainable_params = list(classifier.parameters()) + [p for p in vae.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=1e-3, weight_decay=1e-6)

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

            # Extract class labels
            class_labels = torch.tensor([
                class_mapping.get(m['subjectTags'], -1) for m in metadata
            ], dtype=torch.long).to(device)

            # Skip samples not in mapping
            valid_mask = class_labels != -1

            if (class_labels == -1).any():
                print("Warning: There are samples with class labels not in mapping.")
                # continue

            optimizer.zero_grad()
            x_recon, z, mu, log_var, pred_gait_speed = vae(data)
            class_logits = classifier(mu)

            # Classification loss
            # class_loss = F.cross_entropy(class_logits, class_labels) * delta
            if valid_mask.any():
                class_logits = classifier(mu[valid_mask])  # restrict to valid subset
                class_loss = F.cross_entropy(class_logits, class_labels[valid_mask]) * delta
            else:
                class_loss = torch.tensor(0.0, device=device)

            # VAE losses
            vae_loss, _ = uModels.loss_function(x_recon, data, mu, log_var, pred_gait_speed, actual_gs, mask, scale_cache)

            total_loss = vae_loss + class_loss
            total_loss.backward()
            optimizer.step()
            train_loss += total_loss.item()

        train_losses.append(train_loss / len(train_loader))

        # ----- Validation -----
        vae.eval()
        classifier.eval()
        val_loss = 0
        val_class_loss = 0
        recon_loss_total = 0
        kl_loss_total = 0
        gs_loss_total = 0

        with torch.no_grad():
            for batch in val_loader:
                data, metadata, mask = batch['features'].float().to(device), batch['metadata'], batch['mask'].to(device)
                actual_gs = torch.tensor([m['gait_speed'] for m in metadata], dtype=torch.float32).to(device)

                class_labels = torch.tensor([
                    class_mapping.get(m['subjectTags'], -1) for m in metadata
                ], dtype=torch.long).to(device)

                if (class_labels == -1).any():
                    print("Warning: There are samples with class labels not in mapping.")
                    # continue

                x_recon, z, mu, log_var, pred_gait_speed = vae(data, use_reparam=False)
                class_logits = classifier(mu)

                valid_mask = class_labels != -1
                if valid_mask.any():
                    class_logits = classifier(mu[valid_mask])
                    class_loss = F.cross_entropy(class_logits, class_labels[valid_mask]) * delta
                else:
                    class_loss = torch.tensor(0.0, device=device)

                val_class_loss += class_loss.item()

                vae_loss, (recon_l, kl_l, gs_l) = uModels.loss_function(x_recon, data, mu, log_var, pred_gait_speed, actual_gs, mask, scale_cache)
                if use_class_loss:
                    total_loss = vae_loss + class_loss
                else:
                    total_loss = vae_loss
                recon_loss_total += recon_l.item()
                kl_loss_total += kl_l.item()
                gs_loss_total += gs_l.item()
                val_loss += total_loss.item()

        val_losses.append(val_loss / len(val_loader))
        recon_losses.append(recon_loss_total / len(val_loader))
        kl_losses.append(kl_loss_total / len(val_loader))
        gs_losses.append(gs_loss_total / len(val_loader))
        class_losses.append(val_class_loss / len(val_loader))

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}, Train Loss: {train_losses[-1]:.4f}, Class Val Loss: {class_losses[-1]:.4f}")

        if use_class_loss:
            if class_losses[-1] < best_val_loss:
                best_val_loss = class_losses[-1]
                best_model = vae.state_dict()
                torch.save(best_model, save_path)
                epoch_saved = epoch + 1
                print(f"Best model saved at epoch {epoch_saved}")
        else:
            if val_losses[-1] < best_val_loss:
                best_val_loss = val_losses[-1]
                best_model = vae.state_dict()
                torch.save(best_model, save_path)
                epoch_saved = epoch + 1
                print(f"Best model saved at epoch {epoch_saved}")

        # if it has been >30 epochs since the last best model was saved, break
        if epoch - epoch_saved > 30 and early_stop:
            print("No improvement in validation loss for 30 epochs. Stopping training.")
            break
        gc.collect()
        torch.cuda.empty_cache()

    loss_dict = {
        'recon_loss': recon_losses,
        'kl_loss': kl_losses,
        'gs_loss': gs_losses,
        'class_loss': class_losses
    }

    end_time = time.perf_counter()
    print(f"Fine-tuning completed in {(end_time - start_time) / 60:.2f} minutes. Best model saved at epoch {epoch_saved}")
    
    # NOTE: Do NOT save the final model here - only the best model should remain saved.
    # Saving the final model would overwrite the best checkpoint and cause inconsistent results.

    return train_losses, val_losses, loss_dict



def plot_timeseries_comparison(x, x_recon, x_val, x_val_recon, joint_names, xnum=None, title='Joint Angle Comparison', verbose=False):
    # If xnum is None, use all features; otherwise, take the first xnum features
    if xnum is not None:
        x = x[:, :, :xnum]
        x_recon = x_recon[:, :, :xnum]
        x_val = x_val[:, :, :xnum]
        x_val_recon = x_val_recon[:, :, :xnum]
        joint_names = joint_names[:xnum]  # Slice joint names for the selected features

    batch_size = x.shape[0]
    timesteps = np.linspace(0, 100, x.shape[1])
    features = x.shape[2]

    mean_x = x.mean(axis=0)
    mean_x_recon = x_recon.mean(axis=0)
    mean_x_val = x_val.mean(axis=0)
    mean_x_val_recon = x_val_recon.mean(axis=0)

    std_x = x.std(axis=0)
    std_x_recon = x_recon.std(axis=0)
    std_x_val = x_val.std(axis=0)
    std_x_val_recon = x_val_recon.std(axis=0)

    fig, axes = plt.subplots(features, 2, figsize=(12, 4 * features))
    for i in range(features):

        ax1 = axes[i, 0]
        ax1.plot(timesteps, mean_x[:, i],  color='black')
        ax1.fill_between(timesteps, mean_x[:, i] - std_x[:, i], mean_x[:, i] + std_x[:, i], alpha=0.2, color='black')
        ax1.plot(timesteps, mean_x_recon[:, i],  color='red')
        ax1.fill_between(timesteps, mean_x_recon[:, i] - std_x_recon[:, i], mean_x_recon[:, i] + std_x_recon[:, i], alpha=0.2, color='red')
        ax1.set_title('Training: ' + joint_names[i])
        ax1.set_xlabel('Time Steps')
        ax1.set_ylabel('RoM (Degrees)')

        ax2 = axes[i, 1]
        ax2.plot(timesteps, mean_x_val[:, i],  color='black')
        ax2.fill_between(timesteps, mean_x_val[:, i] - std_x_val[:, i], mean_x_val[:, i] + std_x_val[:, i], alpha=0.2, color='black')
        ax2.plot(timesteps, mean_x_val_recon[:, i],  color='blue')
        ax2.fill_between(timesteps, mean_x_val_recon[:, i] - std_x_val_recon[:, i], mean_x_val_recon[:, i] + std_x_val_recon[:, i], alpha=0.2, color='blue')
        ax2.set_title('Validation: ' + joint_names[i])
        ax2.set_xlabel('Time Steps')
        ax2.set_ylabel('RoM (Degrees)')

    lines = [plt.Line2D([0], [0], color='black', label='Original'),
             plt.Line2D([0], [0], color='red', label='Training Reconstruction'),
             plt.Line2D([0], [0], color='blue', label='Validation Reconstruction')]
    fig.legend(handles=lines, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.02))

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.suptitle(title)
    # plt.tight_layout()
    if verbose:
        plt.show()

    return fig

# Define function to plot training and validation reconstructions
def plot_reconstruction(model, train_loader, val_loader, device, chosen_angles, numJoints_to_plot):
    model.eval()
    all_data = []
    all_recon = []
    all_data_val = []
    all_recon_val = []
    with torch.no_grad():
        for batch in train_loader:
            data_train = batch['features'].to(device)
            x_recon, z, mu, log_var, pred_gait_speed = model(data_train, use_reparam=False)
            all_data.append(data_train.cpu().numpy())
            all_recon.append(x_recon.cpu().numpy())

        all_data = np.concatenate(all_data, axis=0)
        all_recon = np.concatenate(all_recon, axis=0)

        for batch in val_loader:
            data_val = batch['features'].to(device)
            x_recon, z, mu, log_var, pred_gait_speed = model(data_val, use_reparam=False)
            all_data_val.append(data_val.cpu().numpy())
            all_recon_val.append(x_recon.cpu().numpy())

        all_data_val = np.concatenate(all_data_val, axis=0)
        all_recon_val = np.concatenate(all_recon_val, axis=0)

        return plot_timeseries_comparison(all_data, all_recon, all_data_val, all_recon_val, chosen_angles, numJoints_to_plot , verbose=True)

# Define function to plot inverse distance gait speed prediction
def plot_distance_vs_gait_speed(model, train_loader, val_loader, device):
    def scatterplot_with_inverse_fit(distance, gait_speed, class_labels, fit_params=None):
        fig = plt.figure(figsize=(12, 8))

        # Define color mapping: 0 -> Healthy (Green), 1 -> Impaired (Purple)
        color_map = {0: 'green', 1: 'purple'}
        colors = np.array([color_map[label] for label in class_labels])

        # Scatterplot of the data
        plt.scatter(distance, gait_speed, c=colors, alpha=0.3, label="Data Points")

        # Define inverse function
        def inverse(x, a, b):
            return a / x + b

        # Fit inverse curve if parameters not provided
        if fit_params is None:
            params, _ = curve_fit(inverse, distance, gait_speed, maxfev=10000)
            a, b = params
            fit_params = (a, b)
        else:
            a, b = fit_params

        # Generate fit line
        sorted_distance = np.sort(distance)
        fit_line = inverse(sorted_distance, a, b)

        plt.plot(sorted_distance, fit_line, color='black', linewidth=2, label="Inverse Fit")

        # Calculate R^2
        residual = gait_speed - inverse(distance, a, b)
        ss_res = np.sum(residual ** 2)
        ss_tot = np.sum((gait_speed - np.mean(gait_speed)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)

        # Add R^2 text
        plt.text(
            0.5, 0.9, f"$R^2$ = {r_squared:.2f}",
            ha='center', va='center', transform=plt.gca().transAxes,
            fontsize=12, color='black', verticalalignment='top'
        )

        # Add labels, legend, and grid
        plt.xlabel("Distance (Normalized)")
        plt.ylabel("Gait Speed (m/s)")
        plt.title("Scatterplot of Distance vs Actual Gait Speed with Inverse Fit")
        plt.grid(True)

        # Custom legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', label='Healthy', markerfacecolor='green', markersize=8),
            Line2D([0], [0], marker='o', color='w', label='Impaired', markerfacecolor='purple', markersize=8),
            Line2D([0], [0], color='black', linewidth=2, label="Inverse Fit")
        ]
        plt.legend(handles=legend_elements, loc="best", fontsize=10)

        plt.tight_layout()

        return fig, fit_params, r_squared

    model.eval()
    with torch.no_grad():
        train_mu_all = []
        train_actual_gs_all = []
        train_labels_all = []
        for batch in train_loader:  # Using train_loader as per your example
            data_train = batch['features'].float().to(device)
            metadata_train = batch['metadata']

            # Extract class labels from metadata['subjectTags']
            class_labels = [m['subjectTags'] for m in metadata_train]  # Assuming subjectTags contains a list of strings

            # Map the class labels to numerical values
            class_labels = np.array(
                [0 if tag == '[\'healthy\']' else 1 for tag in
                 class_labels])  # Map 'healthy' to 0, 'osteoarthritis' to 1

            # Forward pass through the model
            x_recon, z, mu, log_var, pred_gait_speed = model(data_train, use_reparam=False)
            train_mu_all.append(mu.cpu().numpy())
            train_actual_gs_all.append(
                torch.tensor([m['gait_speed'] for m in metadata_train], dtype=torch.float32).cpu().numpy())
            train_labels_all.append(class_labels)  # Use numerical class labels

        # Concatenate results
        train_mu_all = np.concatenate(train_mu_all, axis=0)
        train_actual_gs_all = np.concatenate(train_actual_gs_all, axis=0)
        train_labels_all = np.concatenate(train_labels_all, axis=0)

        # Compute distance vector (normalized by latent space dimension)
        distance_vector = np.linalg.norm(train_mu_all, axis=1) / np.sqrt(train_mu_all.shape[1])

        # Plot scatterplot with inverse fit
        fig, fit_params, r_squared = scatterplot_with_inverse_fit(
            distance_vector, train_actual_gs_all, train_labels_all
        )

        plt.show()

    model.eval()
    with torch.no_grad():
        val_mu_all = []
        val_actual_gs_all = []
        val_labels_all = []
        for batch in val_loader:  # Using val_loader as per your example
            data_val = batch['features'].float().to(device)
            metadata_val = batch['metadata']

            # Extract class labels from metadata['subjectTags']
            class_labels = [m['subjectTags'] for m in metadata_val]  # Assuming subjectTags contains a list of strings

            # Map the class labels to numerical values
            class_labels = np.array(
                [0 if tag == '[\'healthy\']' else 1 for tag in
                 class_labels])  # Map 'healthy' to 0, 'osteoarthritis' to 1

            # Forward pass through the model
            x_recon, z, mu, log_var, pred_gait_speed = model(data_val, use_reparam=False)
            val_mu_all.append(mu.cpu().numpy())
            val_actual_gs_all.append(
                torch.tensor([m['gait_speed'] for m in metadata_val], dtype=torch.float32).cpu().numpy())
            val_labels_all.append(class_labels)  # Use numerical class labels

        # Concatenate results
        val_mu_all = np.concatenate(val_mu_all, axis=0)
        val_actual_gs_all = np.concatenate(val_actual_gs_all, axis=0)
        val_labels_all = np.concatenate(val_labels_all, axis=0)

        # Compute distance vector (normalized by latent space dimension)
        distance_vector = np.linalg.norm(val_mu_all, axis=1) / np.sqrt(val_mu_all.shape[1])

        # Plot scatterplot with inverse fit
        fig, _, _ = scatterplot_with_inverse_fit(
            distance_vector, val_actual_gs_all, val_labels_all, fit_params=fit_params
        )

        plt.show()

        return train_mu_all,  train_labels_all, val_mu_all, val_labels_all


def plot_linear_fit(model, train_loader, val_loader, device, subjectTags=True):
    def scatterplot_with_linear_fit(pred_gait_speed, actual_gait_speed, class_labels, fit_params=None):
        fig = plt.figure(figsize=(12, 8))

        # Define color mapping: 0 -> Healthy (Green), 1 -> Impaired (Purple)
        color_map = {0: 'green', 1: 'purple'}
        colors = np.array([color_map[label] for label in class_labels])

        # Scatterplot of the data
        plt.scatter(pred_gait_speed, actual_gait_speed, c=colors, alpha=0.3, label="Data Points")

        # Fit linear regression if parameters are not provided
        if fit_params is None:
            slope, intercept, r_value, _, _ = linregress(pred_gait_speed, actual_gait_speed)
            fit_params = (slope, intercept, r_value)
        else:
            slope, intercept, r_value = fit_params

        # Generate fit line
        sorted_pred_gs = np.sort(pred_gait_speed)
        fit_line = slope * sorted_pred_gs + intercept
        plt.plot(sorted_pred_gs, fit_line, color='black', linewidth=2, label="Linear Fit")

        # Calculate R^2
        r_squared = r_value ** 2

        # Add R^2 text
        plt.text(
            0.1, 0.9, f"$R^2$ = {r_squared:.2f}",
            ha='center', va='center', transform=plt.gca().transAxes,
            fontsize=12, color='black', verticalalignment='top'
        )

        # Add labels, legend, and grid
        plt.xlabel("Predicted Gait Speed (m/s)")
        plt.ylabel("Actual Gait Speed (m/s)")
        plt.title("Scatterplot of Predicted vs Actual Gait Speed with Linear Fit")
        plt.grid(True)

        # Custom legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', label='Healthy', markerfacecolor='green', markersize=8),
            Line2D([0], [0], marker='o', color='w', label='Impaired', markerfacecolor='purple', markersize=8),
            Line2D([0], [0], color='black', linewidth=2, label="Linear Fit")
        ]
        plt.legend(handles=legend_elements, loc="best", fontsize=10)

        plt.tight_layout()

        return fig, fit_params, r_squared

    model.eval()
    with torch.no_grad():
        train_pred_gs_all = []
        train_actual_gs_all = []
        train_labels_all = []
        train_mu_all = []

        for batch in train_loader:
            data_train = batch['features'].float().to(device)
            metadata_train = batch['metadata']

            # Extract class labels
            if subjectTags:
                class_labels = np.array(
                    [0 if tag == '[\'healthy\']' else 1 for tag in [m['subjectTags'] for m in metadata_train]]
                )
            else:
                class_labels = np.array(
                    [0 if tag == '[\'pre\']' else 1 for tag in [m['prepost'] for m in metadata_train]]
                )

            # Forward pass through the model
            x_recon, z, mu, log_var, pred_gait_speed = model(data_train, use_reparam=False)
            train_mu_all.append(mu.cpu().numpy())
            train_pred_gs_all.append(pred_gait_speed.cpu().numpy())
            train_actual_gs_all.append(
                np.array([m['gait_speed'] for m in metadata_train], dtype=np.float32)
            )
            train_labels_all.append(class_labels)

        # Concatenate results
        train_pred_gs_all = np.concatenate(train_pred_gs_all, axis=0)
        train_actual_gs_all = np.concatenate(train_actual_gs_all, axis=0)
        train_labels_all = np.concatenate(train_labels_all, axis=0)
        train_mu_all = np.concatenate(train_mu_all, axis=0)

        # Plot scatterplot with linear fit
        fig, fit_params, r_squared = scatterplot_with_linear_fit(
            train_pred_gs_all, train_actual_gs_all, train_labels_all
        )
        plt.show()

    with torch.no_grad():
        val_pred_gs_all = []
        val_actual_gs_all = []
        val_labels_all = []
        val_mu_all = []

        for batch in val_loader:
            data_val = batch['features'].float().to(device)
            metadata_val = batch['metadata']

            # Extract class labels
            if subjectTags:
                # healthy is 0, FSHD is 1 and DM is 2
                # class_labels = np.array(
                #     [0 if tag == '[\'healthy\']' else 1 if tag == '[\'FSHD\']' else 2 for tag in
                #      [m['subjectTags'] for m in metadata_val]]
                # )
                class_labels = np.array(
                    [0 if tag == '[\'healthy\']' else 1 for tag in [m['subjectTags'] for m in metadata_val]]
                )
            else:
                class_labels = np.array(
                    [0 if tag == '[\'pre\']' else 1 for tag in [m['prepost'] for m in metadata_val]]
                )

            # Forward pass through the model
            x_recon, z, mu, log_var, pred_gait_speed = model(data_val, use_reparam=False)
            val_mu_all.append(mu.cpu().numpy())
            val_pred_gs_all.append(pred_gait_speed.cpu().numpy())
            val_actual_gs_all.append(
                np.array([m['gait_speed'] for m in metadata_val], dtype=np.float32)
            )
            val_labels_all.append(class_labels)

        # Concatenate results
        val_pred_gs_all = np.concatenate(val_pred_gs_all, axis=0)
        val_actual_gs_all = np.concatenate(val_actual_gs_all, axis=0)
        val_labels_all = np.concatenate(val_labels_all, axis=0)
        val_mu_all = np.concatenate(val_mu_all, axis=0)

        # Plot scatterplot with linear fit using train fit_params
        fig, _, _ = scatterplot_with_linear_fit(
            val_pred_gs_all, val_actual_gs_all, val_labels_all, fit_params=fit_params
        )
        plt.show()

    return train_mu_all, train_labels_all, val_mu_all, val_labels_all

# Define function to plot latent space representations
def plot_latent_space(mu_values, labels, title='Latent Space Representation', class_mapping=None):
    # Apply UMAP transformation
    mu_umap = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='euclidean').fit_transform(mu_values)

    # If class_mapping is not provided, default to a basic mapping
    if class_mapping is None:
        class_mapping = {'Healthy': 0, 'Impaired': 1}
        # class_mapping = {0: 'Healthy', 1: 'FSHD', 2: 'DM'}

    inv_class_mapping = {v: k for k, v in class_mapping.items()}



    # # Invert class_mapping to get numeric -> label mapping
    # label_mapping = {v: k for k, v in class_mapping.items()}

    # Convert numeric labels to class names
    # label_names = np.array([class_mapping[label] for label in labels])

    # Define color palette
    unique_labels = np.unique(labels)
    color_palette = sns.color_palette("tab10", len(unique_labels))
    label_to_color = {label: color_palette[i] for i, label in enumerate(unique_labels)}

    # Assign colors based on labels
    color_idx = np.array([label_to_color[label] for label in labels])

    # Plot
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(mu_umap[:, 0], mu_umap[:, 1], c=color_idx, s=50, edgecolors='k', alpha=0.4)

    # Create legend using class names
    handles = [plt.Line2D([0], [0], marker='o', color=color_palette[i], label = inv_class_mapping[label], linestyle='')
               for i, label in enumerate(unique_labels)]

    plt.legend(handles=handles, title='Classes', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xlabel("UMAP 1", fontsize=14)
    plt.ylabel("UMAP 2", fontsize=14)
    plt.title(title, fontsize=16)

    plt.grid(False)
    sns.despine(trim=True)
    plt.tight_layout()
    plt.show()


# Define function to plot latent space representations of all disorders
def plot_latent_space_all_disorders(model, data_loader, device, verbose=True):
    model.eval()
    with torch.no_grad():
        mu_all = []
        labels_all = []
        for batch in data_loader:
            data = batch['features'].float().to(device)
            metadata = batch['metadata']

            # Extract class labels
            if verbose:
                # Define a mapping for class labels
                class_mapping = {'[\'healthy\']': 0,
                                '[\'osteoarthritis\']': 1,
                                '[\'Stroke\']': 2,
                                '[\'CerebralPalsy\']': 3,
                                '[\'elderly\']': 4,
                                '[\'FSHD\']': 5,
                                '[\'DM\']': 6,
                                '[\'PD_noFoG\']': 7,
                                '[\'PD_noFoG\']': 8
                                 }
                # Encode the class labels
                class_labels = np.array([class_mapping.get(tag, -1) for tag in [m['subjectTags'] for m in metadata]])
            else:
                class_labels = np.array([0 if tag == '[\'healthy\']' else 1 for tag in [m['subjectTags'] for m in metadata]])

            # Forward pass through the model
            x_recon, z, mu, log_var, pred_gait_speed = model(data, use_reparam=False)
            mu_all.append(mu.cpu().numpy())
            labels_all.append(class_labels)

        # Concatenate results
        mu_all = np.concatenate(mu_all, axis=0)
        labels_all = np.concatenate(labels_all, axis=0)

        # Plot latent space representations
        if verbose:
            class_mapping_pretty = {'Healthy': 0,
                                    'Osteoarthritis': 1,
                                    'Stroke': 2,
                                    'Cerebral Palsy': 3,
                                    'Elderly': 4,
                                    'FSHD': 5,
                                    'Myotonic Dystrophy': 6,
                                    'Parkinson\'s Disease': 7,
                                    'Parkinson\'s Disease (FoG)': 8
                                    }
            plot_latent_space(mu_all, labels_all, title='Latent Space Representation of All Disorders', class_mapping=class_mapping_pretty)
        else:
            plot_latent_space(mu_all, labels_all, title='Latent Space Representation of Healthy and Pathological Gait')

        return mu_all, labels_all




# Define function to get peak knee flexion angles and reconstructed peak knee flexion angles
def get_peak_angle(model, data_loader, device, joint, verbose=False):
    model.eval()
    peak_angles = []
    recon_peak_angles = []
    with torch.no_grad():
        for batch in data_loader:
            data = batch['features'].float().to(device)
            x_recon, z, mu, log_var, pred_gait_speed = model(data, use_reparam=False)
            data = data.cpu().numpy()
            x_recon = x_recon.cpu().numpy()
            peak_angle = np.max(data[:, :, joint], axis=1)
            recon_peak_angle = np.max(x_recon[:, :, joint], axis=1)
            peak_angles.extend(peak_angle)
            recon_peak_angles.extend(recon_peak_angle)

    if verbose:  # Print the mean ± standard deviation of the peak angles
        peak_angles = np.array(peak_angles)
        recon_peak_angles = np.array(recon_peak_angles)

        print(f"Peak Angle (Original): {peak_angles.mean():.2f} ± {peak_angles.std():.2f}")
        print(f"Peak Angle (Reconstructed): {recon_peak_angles.mean():.2f} ± {recon_peak_angles.std():.2f}")

        # Scatterplot with regression line
        plt.figure(figsize=(8, 6))
        sns.regplot(x=peak_angles, y=recon_peak_angles, scatter_kws={'alpha': 0.5}, line_kws={'color': 'red'})

        plt.xlabel("Peak Angle (Original)")
        plt.ylabel("Peak Angle (Reconstructed)")
        plt.title("Peak Angle vs. Reconstructed Peak Angle")

        plt.grid(True)
        plt.tight_layout()
        plt.show()

    return np.array(peak_angles), np.array(recon_peak_angles)


# Get average mu values for a healthy control group
def healthy_mu_values(vae, data_loader, device, filter_by_gait_speed=True):
    vae.eval()
    healthy_mu_values = []

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            if metadata[i]['subjectTags'] == '[\'healthy\']' and 65 > metadata[i]['age'] >= 18:
                if filter_by_gait_speed:
                    if metadata[i]['gait_speed'] >= 1.2:
                        healthy_mu_values.append(mu[i].cpu().numpy())
                else:
                    healthy_mu_values.append(mu[i].cpu().numpy())




    return np.array(healthy_mu_values)

def stroke_mu_values(vae, data_loader, device):
    vae.eval()
    stroke_mu_values = []

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            if metadata[i]['subjectTags'] == '[\'Stroke\']':
                stroke_mu_values.append({'mu': mu[i].cpu().numpy()})

    return stroke_mu_values

def get_mu_values(vae, data_loader, device, condition=None, prepost=None):
    vae.eval()
    mu_values = []
    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            tags = metadata[i]['subjectTags']  # e.g., ['healthy']

            tags_prepost = metadata[i]['prepost']  # e.g., 'on'
            if (condition is None or condition in tags) and (prepost is None or prepost == tags_prepost):
                mu_values.append(mu[i].cpu().numpy())
    return np.array(mu_values)

def agematched_mu_values(vae, data_loader, device):
    vae.eval()
    agematched_mu_values = []

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            if metadata[i]['subjectTags'] == '[\'healthy\']' and 72 >= metadata[i]['age'] >= 62:
                agematched_mu_values.append(mu[i].cpu().numpy())

    return np.array(agematched_mu_values)

def get_patient_mean_distances(vae, data_loader, device, healthy_mus, condition=None, prepost=None, agg="median"):
    vae.eval()
    dmu_by_pid = defaultdict(list)

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            tags = metadata[i]['subjectTags']      # e.g., ['healthy']
            tags_prepost = metadata[i]['prepost']  # e.g., 'on'

            if (condition is None or condition in tags) and (prepost is None or prepost == tags_prepost):
                pid = metadata[i]['patientId']
                mu_i = mu[i].cpu().numpy()
                d = get_normalized_mahalanobis_distance(mu_i, healthy_mus)
                dmu_by_pid[pid].append(float(d))

    patient_distances = []
    for pid, ds in dmu_by_pid.items():
        ds = np.asarray(ds, dtype=float)
        if agg == "mean":
            patient_distances.append(ds.mean())
        else:  # median (default)
            patient_distances.append(np.median(ds))

    return np.array(patient_distances)

def get_patient_mean_distances_agematched(vae, data_loader, device, healthy_mus, agg="median"):
    vae.eval()
    dmu_by_pid = defaultdict(list)

    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features.to(device)

        with torch.no_grad():
            _, _, mu, _, _ = vae(features, use_reparam=False)

        for i in range(len(metadata)):
            if metadata[i]['subjectTags'] == '[\'healthy\']' and 72 >= metadata[i]['age'] >= 62:
                pid = metadata[i]['patientId']
                mu_i = mu[i].cpu().numpy()
                d = get_normalized_mahalanobis_distance(mu_i, healthy_mus)
                dmu_by_pid[pid].append(float(d))

    patient_distances = []
    for pid, ds in dmu_by_pid.items():
        ds = np.asarray(ds, dtype=float)
        if agg == "mean":
            patient_distances.append(ds.mean())
        else:  # median (default)
            patient_distances.append(np.median(ds))

    return np.array(patient_distances)

def get_gait_speeds(data_loader, condition=None, prepost=None, agg="mean"):
    gait_speeds_by_pid = defaultdict(list)

    for batch in data_loader:
        metadata = batch['metadata']
        for i in range(len(metadata)):
            tags = metadata[i]['subjectTags']      # e.g., ['healthy']
            tags_prepost = metadata[i]['prepost']  # e.g., 'on'

            if (condition is None or condition in tags) and \
               (prepost is None or prepost == tags_prepost):

                pid = metadata[i]['patientId']
                gait_speeds_by_pid[pid].append(metadata[i]['gait_speed'])

    gait_speeds = []
    for pid, speeds in gait_speeds_by_pid.items():
        speeds = np.asarray(speeds, dtype=float)
        if agg == "median":
            gait_speeds.append(np.median(speeds))
        else:  # default to mean
            gait_speeds.append(np.mean(speeds))

    return np.array(gait_speeds)

def get_agematched_gait_speeds(data_loader, agg="mean"):
    gait_speeds_by_pid = defaultdict(list)

    for batch in data_loader:
        metadata = batch['metadata']
        for i in range(len(metadata)):
            if (
                metadata[i]['subjectTags'] == '[\'healthy\']'
                and 72 >= metadata[i]['age'] >= 62
            ):
                pid = metadata[i]['patientId']
                gait_speeds_by_pid[pid].append(metadata[i]['gait_speed'])

    gait_speeds = []
    for pid, speeds in gait_speeds_by_pid.items():
        speeds = np.asarray(speeds, dtype=float)
        if agg == "median":
            gait_speeds.append(np.median(speeds))
        else:  # default to mean
            gait_speeds.append(np.mean(speeds))

    return np.array(gait_speeds)


# Get average svd values for a healthy control group
def healthy_svd_values(components, data_loader, all_joints, desired_joints):
    joint_indices = [all_joints.index(joint) for joint in desired_joints]

    healthy_mu_values = []
    for batch in data_loader:
        features, metadata = batch['features'], batch['metadata']
        features = features[:, :, joint_indices]  # Select desired joints

        # Flatten: (B, T, J) -> (B, T*J)
        flat_features = features.reshape(features.shape[0], -1)

        # Project onto components: (B, T*J) x (T*J, 15) -> (B, 15)
        projected = torch.matmul(flat_features, components)
        projected = projected.cpu().numpy()
        for i in range(len(metadata)):
            if metadata[i]['subjectTags'] == '[\'healthy\']' and 65 > metadata[i]['age'] >= 18:
                healthy_mu_values.append(projected[i])
    return np.array(healthy_mu_values)



# # Define function to determine average number of standard deviations from the mean healthy mu value
# def get_mahalanobis_distance(patient_mu_value, healthy_mu_values):
#     # Compute the mean and covariance of the healthy mu values
#     healthy_mu_mean = np.mean(healthy_mu_values, axis=0)
#     cov_matrix = np.cov(healthy_mu_values, rowvar=False)
#
#     # save covariance matrix to file if it doesn't exist
#     if not os.path.exists('healthy_cov_matrix_v02.npy'):
#         # save covariance matrix to file
#         np.save('healthy_cov_matrix_v02.npy', cov_matrix)
#     # save mean to file if it doesn't exist
#     if not os.path.exists('healthy_mean_mu_v02.npy'):
#         np.save('healthy_mean_mu_v02.npy', healthy_mu_mean)
#
#     # Compute the inverse covariance matrix (handle singular case)
#     inv_cov = np.linalg.pinv(cov_matrix)
#
#     return mahalanobis(patient_mu_value.flatten(), healthy_mu_mean.flatten(), inv_cov)

def get_normalized_mahalanobis_distance(patient_mu_value, healthy_mu_values):
    """
    Computes the normalized Mahalanobis distance between a sample and the healthy distribution.
    The normalization is done by squaring the Mahalanobis distance and dividing by latent dimension size,
    so the expected value is ~1 if the sample is from the same distribution.
    """
    # Compute the mean and covariance of the healthy mu values
    healthy_mu_mean = np.mean(healthy_mu_values, axis=0)
    cov_matrix = np.cov(healthy_mu_values, rowvar=False)
    # save covariance matrix to file if it doesn't exist
    if not os.path.exists('healthy_cov_matrix.npy'):
        # save covariance matrix to file
        np.save('healthy_cov_matrix.npy', cov_matrix)
    # save mean to file if it doesn't exist
    if not os.path.exists('healthy_mean_mu.npy'):
        np.save('healthy_mean_mu.npy', healthy_mu_mean)
    # Invert the covariance matrix (pseudoinverse handles singularity)
    inv_cov = np.linalg.pinv(cov_matrix)

    # Raw Mahalanobis distance
    d = mahalanobis(patient_mu_value.flatten(), healthy_mu_mean.flatten(), inv_cov)

    # Normalize: square and divide by dimensionality
    normalized_distance = (d ** 2) / healthy_mu_values.shape[1]

    return normalized_distance

def get_normalized_mahalanobis_distance_agematched(patient_mu_value, age_matched_mu_values):
    """
    Computes the normalized Mahalanobis distance between a sample and the age-matched healthy distribution.
    The normalization is done by squaring the Mahalanobis distance and dividing by latent dimension size,
    so the expected value is ~1 if the sample is from the same distribution.
    """
    # Compute the mean and covariance of the age-matched healthy mu values
    healthy_mu_mean = np.mean(age_matched_mu_values, axis=0)
    cov_matrix = np.cov(age_matched_mu_values, rowvar=False)

    # save covariance matrix to file if it doesn't exist
    if not os.path.exists('agematched_cov_matrix.npy'):
        # save covariance matrix to file
        np.save('agematched_cov_matrix.npy', cov_matrix)
    # save mean to file if it doesn't exist
    if not os.path.exists('agematched_mean_mu.npy'):
        np.save('agematched_mean_mu.npy', healthy_mu_mean)

    # Invert the covariance matrix (pseudoinverse handles singularity)
    inv_cov = np.linalg.pinv(cov_matrix)

    # Raw Mahalanobis distance
    d = mahalanobis(patient_mu_value.flatten(), healthy_mu_mean.flatten(), inv_cov)

    # Normalize: square and divide by dimensionality
    normalized_distance = (d ** 2) / age_matched_mu_values.shape[1]

    return normalized_distance


# Define function to print MAE of specific joint reconstructions
def print_joint_reconstruction_mae(model, data_loader, val_loader, device, joint_names, joint, verbose=True):
    model.eval()
    mae_values = []
    val_values = []
    joint_idx = joint_names.index(joint)

    with torch.no_grad():
        for batch in data_loader:
            data = batch['features'].float().to(device)
            x_recon, *_ = model(data, use_reparam=False)
            data = data.cpu().numpy()
            x_recon = x_recon.cpu().numpy()
            mask = batch['mask'].cpu().numpy()  # shape: (batch_size, n_joints)

            joint_mask = mask[:, joint_idx]  # shape: (batch_size,)
            joint_mae = np.mean(np.abs(data[:, :, joint_idx] - x_recon[:, :, joint_idx]), axis=1)

            # Apply the mask: keep only unmasked subjects
            mae_values.extend(joint_mae[joint_mask == 1])

        for batch in val_loader:
            data = batch['features'].float().to(device)
            x_recon, *_ = model(data, use_reparam=False)
            data = data.cpu().numpy()
            x_recon = x_recon.cpu().numpy()
            mask = batch['mask'].cpu().numpy()

            joint_mask = mask[:, joint_idx]
            joint_mae = np.mean(np.abs(data[:, :, joint_idx] - x_recon[:, :, joint_idx]), axis=1)
            val_values.extend(joint_mae[joint_mask == 1])

    mae_values = np.array(mae_values)
    val_values = np.array(val_values)
    if verbose:
        print(f"Training MAE for {joint}: {mae_values.mean():.3f} ± {mae_values.std():.3f}")
        print(f"Validation MAE for {joint}: {val_values.mean():.3f} ± {val_values.std():.3f}")

    return mae_values, val_values

# Define function to print MAE of a list of joint reconstructions
def print_joint_reconstruction_mae_list(model, data_loader, val_loader, device, joint_names, joints):
    mae_values = []
    val_values = []
    for joint in joints:
        mae, val = print_joint_reconstruction_mae(model, data_loader, val_loader, device, joint_names, joint, verbose=False)
        if len(mae)>0 and len(val)>0:
            mae_values.append(np.mean(mae))
            val_values.append(np.mean(val))

    mae_values = np.array(mae_values)
    val_values = np.array(val_values)
    print(f"Training MAE for subset of joints: {mae_values.mean():.3f} ± {mae_values.std():.3f}")
    print(f"Validation MAE for subset of joints: {val_values.mean():.3f} ± {val_values.std():.3f}")

    return mae_values.mean(), val_values.mean()


import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import torch

def plot_hip_flexion_kinematics(model, data_loader, val_loader, device, joint_names, side='r'):
    joint_name = f"hip_flexion_{side}"
    joint_idx = joint_names.index(joint_name)

    def collect_kinematics(loader):
        kinematics = {'pre': [], 'post': []}
        model.eval()

        with torch.no_grad():
            for batch in loader:
                data = batch['features'].float().to(device)
                x_recon, *_ = model(data, use_reparam=False)
                x_recon = x_recon.cpu().numpy()
                mask = batch['mask'].cpu().numpy()
                metadata = batch['metadata']

                for i, meta in enumerate(metadata):
                    label = meta['prepost']
                    if label not in ['pre', 'post']:
                        continue

                    if mask[i, joint_idx] == 1:
                        # Append the full time series (24,) for this stride
                        kinematics[label].append(x_recon[i, :, joint_idx])

        kinematics['pre'] = np.array(kinematics['pre'])
        kinematics['post'] = np.array(kinematics['post'])
        return kinematics

    train_kin = collect_kinematics(data_loader)
    val_kin = collect_kinematics(val_loader)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150, sharey=True)
    plt.subplots_adjust(wspace=0.3)

    for ax, kin_dict, title in zip(axes, [train_kin, val_kin], ['Training', 'Validation']):
        x = np.arange(24)
        for label, color in zip(['pre', 'post'], ['gray', 'steelblue']):
            if kin_dict[label].shape[0] == 0:
                continue
            mean = np.mean(kin_dict[label], axis=0)
            std = np.std(kin_dict[label], axis=0)
            ax.plot(x, mean, color=color, label=label.capitalize())
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.3)

        ax.set_title(f'{title} Set')
        ax.set_xlabel('Gait Cycle (%)')
        ax.set_ylabel('Joint Angle (deg)')
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)

    fig.suptitle(f'{joint_name.replace("_", " ").capitalize()} Reconstruction (Mean ± STD)', fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()
