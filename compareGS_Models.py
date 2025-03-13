# %% Importing Data
import umap.umap_ as umap

from utilsDatasets import *
from utilsModels import *
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy.optimize import curve_fit

time_steps = 24
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: " + str(device))

batch_size = 64

dataFile = Path(r'C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_DataFrame.csv')
data_arr = pd.read_csv(dataFile)

# hip_flexion = ['hip_flexion_ips', 'hip_flexion_contra']

lower_body_angles_reorder = ['mtp_angle_contra','ankle_angle_contra', 'knee_angle_contra', 'hip_rotation_contra', 'hip_adduction_contra', 'hip_flexion_contra',
                             'pelvis_tilt', 'pelvis_list', 'pelvis_rotation','pelvis_tx', 'pelvis_ty','pelvis_tz',
                             'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips', 'time',
                             'xAnkle_ips', 'yAnkle_ips', 'zAnkle_ips', 'xAnkle_contra', 'yAnkle_contra', 'zAnkle_contra']

chosen_angles = lower_body_angles_reorder #this is the list of angles that will be used for the model

data_arr = data_arr[chosen_angles]

num_sensors = data_arr.shape[1]
num_rows = data_arr.shape[0]
num_strides = num_rows // time_steps
if not num_rows % time_steps == 0:
    raise ValueError("The number of rows is not a multiple of %d" % time_steps)

data_tensor = torch.tensor(data_arr.to_numpy(), dtype=torch.float32)
data = data_tensor.view(num_strides, time_steps, num_sensors)
# print("Data shape:" + str(data.shape))

metaFile = Path(r'C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_Metadata.csv')
metaData = pd.read_csv(metaFile)

print(f"All Unique patients: {metaData['patientId'].unique()}")

# compute ideal gait
pca, mean_stride = compute_ideal_gait(data)

# automatically clean the data
data, metaData = automated_quality_check_and_clean(data, metaData, lower_body_angles_reorder, pca, pca_threshold=3, stride_threshold=4, verbose=False)

labels = metaData['gait_speed'].to_numpy()
labels_tensor = torch.tensor(labels, dtype=torch.float)

labels_secondary = metaData['status'].to_numpy()
label_encoder_secondary = LabelEncoder()
label_encoder_secondary.fit(['HEA', 'HOA', 'THA'])
encoded_labels_secondary = label_encoder_secondary.transform(labels_secondary)
labels_tensor_secondary = torch.tensor(encoded_labels_secondary, dtype=torch.long)

dataset = BertauxDataset(data, labels_tensor, secondary_label=labels_tensor_secondary)

loader, loader_val, loader_test = dataset.build_loaders(metaData,
                                                        split=[0.7, 0.2, 0.1],
                                                        batch_size=batch_size,
                                                        seed=42, group_by='patientId',
                                                        last_stride=False,
                                                        HOAvsHEA=False,
                                                        HOAvsTHA=False,
                                                        HEAvsTHA=False,)

# %% Define a simple VAE model
input_dim = time_steps*num_sensors
hidden_layers = [128, 64, 32] # the first element is the hidden layer of the LSTM
z_dims = 20
dropout = 0.2
joint_masks = 2
timepoint_masks = .2
alpha = 1 # weight for the reconstruction loss
beta = 1 # weight for the KL divergence
gamma = 4 # weight for the gait speed loss
c_gs = 1

learning_rate = 1e-4
weight_decay = 1e-6
num_epochs = 1000

model = VariationalAutoEncoder(input_dim, hidden_layers, z_dims, dropout=dropout, num_masked=joint_masks, timepoint_mask=timepoint_masks, c_gs=c_gs).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

# %% Train the model
train_losses = []
val_losses = []

for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    recon_loss_sum, kl_loss_sum, gs_loss_sum = 0, 0, 0

    for i, (data_train, actual_gs, __) in enumerate(loader):
        data_train = data_train.to(device)
        actual_gs = actual_gs.to(device)

        optimizer.zero_grad()
        x_recon, z, mu, log_var, pred_gait_speed = model(data_train)
        x_recon = x_recon.view(data_train.shape)
        loss, (recon_loss, kl_loss, gs_loss) = loss_function(x_recon, data_train, mu, log_var, pred_gait_speed, actual_gs, alpha=alpha, beta=beta, gamma=gamma)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        recon_loss_sum += recon_loss
        kl_loss_sum += kl_loss
        gs_loss_sum += gs_loss

    train_losses.append(train_loss / len(loader))

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for i, (data_val, actual_gs_val, __) in enumerate(loader_val):
            data_val = data_val.to(device)
            actual_gs_val = actual_gs_val.to(device)

            x_recon, z, mu, log_var, pred_gait_speed = model(data_val)
            x_recon = x_recon.view(data_val.shape)

            loss, _ = loss_function(x_recon, data_val, mu, log_var, pred_gait_speed, actual_gs_val, beta=beta, alpha=alpha, gamma=gamma)
            val_loss += loss.item()

        val_losses.append(val_loss / len(loader_val))
    print(f"Epoch {epoch+1}, Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}, Recon Loss: {recon_loss_sum / len(loader):.4f}, KL Loss: {kl_loss_sum / len(loader):.4f}, GS Loss: {gs_loss_sum / len(loader):.4f}")

# Plot the losses
plot_losses(train_losses, val_losses)

# Plot the reconstructions
model.eval()
all_data = []
all_recon = []
all_data_val = []
all_recon_val = []
with torch.no_grad():
    for i, (data_train, _, _) in enumerate(loader):
        data_train = data_train.to(device)

        x_recon, z, mu, log_var, pred_gait_speed = model(data_train)
        x_recon = x_recon.view(data_train.shape)
        all_data.append(data_train.cpu().numpy())
        all_recon.append(x_recon.cpu().numpy())

    all_data = np.concatenate(all_data, axis=0)
    all_recon = np.concatenate(all_recon, axis=0)

    for i, (data_val, _, _) in enumerate(loader_val):
        data_val = data_val.to(device)

        x_recon, z, mu, log_var, pred_gait_speed = model(data_val)
        x_recon = x_recon.view(data_val.shape)
        all_data_val.append(data_val.cpu().numpy())
        all_recon_val.append(x_recon.cpu().numpy())

    all_data_val = np.concatenate(all_data_val, axis=0)
    all_recon_val = np.concatenate(all_recon_val, axis=0)

    recon_plot = plot_timeseries_comparison(all_data, all_recon, all_data_val, all_recon_val, chosen_angles, verbose=True)


# Plot the latent space for the training set
model.eval()
with torch.no_grad():
    z_all = []
    labels_all = []
    for i, (data, __, classes) in enumerate(loader):
        if i % 4 == 0:
            continue
        data = data.to(device)
        classes = classes.to(device)

        # Forward pass through the model
        x_recon, z, mu, log_var, pred_gait_speed = model(data)

        # Collect the latent representations and the labels
        z_all.append(z.cpu().numpy())
        labels_all.append(classes.cpu().numpy())

    # Concatenate all the batches
    z_all = np.concatenate(z_all, axis=0)
    labels_all = np.concatenate(labels_all, axis=0)

    # Inverse transform the labels
    labels_all = label_encoder_secondary.inverse_transform(labels_all)

    # Get unique labels and map them to colors
    unique_labels = np.unique(labels_all)

    # Assign a color to each unique label from the color palette
    color_palette = sns.color_palette("pastel", len(unique_labels))
    label_to_color = {label: color_palette[i] for i, label in enumerate(unique_labels)}

    # Map each label to its corresponding color
    color_idx = np.array([label_to_color[label] for label in labels_all])

    # Perform UMAP dimensionality reduction
    z_umap = umap.UMAP().fit_transform(z_all)

    # Create the scatter plot with the correct color mapping
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(z_umap[:, 0], z_umap[:, 1], c=color_idx, s=50, edgecolors='k')

    # Create custom legend with consistent colors
    handles = [plt.Line2D([0], [0], marker='o', color=color_palette[i], label=str(label), linestyle='')
               for i, label in enumerate(unique_labels)]
    plt.legend(handles=handles, title='Classes', bbox_to_anchor=(1.05, 1), loc='upper left')

    # Set axis labels and title
    plt.xlabel("UMAP 1", fontsize=14)
    plt.ylabel("UMAP 2", fontsize=14)
    plt.title("Latent Space UMAP Projection: Training", fontsize=16)

    # Clean up plot appearance
    plt.grid(False)
    sns.despine(trim=True)
    plt.tight_layout()

    # Show the plot
    plt.show()

# Plot the latent space for validation set
model.eval()
with torch.no_grad():
    z_all = []
    labels_all = []
    for i, (data, __, classes) in enumerate(loader_val):
        if i % 2 == 0:
            continue

        data = data.to(device)
        classes = classes.to(device)

        # Forward pass through the model
        x_recon, z, mu, log_var, pred_gait_speed = model(data)

        # Collect the latent representations and the labels
        z_all.append(z.cpu().numpy())
        labels_all.append(classes.cpu().numpy())

    # Concatenate all the batches
    z_all = np.concatenate(z_all, axis=0)
    labels_all = np.concatenate(labels_all, axis=0)

    # Inverse transform the labels
    labels_all = label_encoder_secondary.inverse_transform(labels_all)

    # Get unique labels and map them to colors
    unique_labels = np.unique(labels_all)

    # Assign a color to each unique label from the color palette
    color_palette = sns.color_palette("pastel", len(unique_labels))
    label_to_color = {label: color_palette[i] for i, label in enumerate(unique_labels)}

    # Map each label to its corresponding color
    color_idx = np.array([label_to_color[label] for label in labels_all])

    # Perform UMAP dimensionality reduction
    z_umap = umap.UMAP().fit_transform(z_all)

    # Create the scatter plot with the correct color mapping
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(z_umap[:, 0], z_umap[:, 1], c=color_idx, s=50, edgecolors='k')

    # Create custom legend with consistent colors
    handles = [plt.Line2D([0], [0], marker='o', color=color_palette[i], label=str(label), linestyle='')
               for i, label in enumerate(unique_labels)]
    plt.legend(handles=handles, title='Classes', bbox_to_anchor=(1.05, 1), loc='upper left')

    # Set axis labels and title
    plt.xlabel("UMAP 1", fontsize=14)
    plt.ylabel("UMAP 2", fontsize=14)
    plt.title("Latent Space UMAP Projection: Validation", fontsize=16)

    # Clean up plot appearance
    plt.grid(False)
    sns.despine(trim=True)
    plt.tight_layout()

    # Show the plot
    plt.show()

# Scatterplot of predicted vs actual gait speed for training set
model.eval()
with torch.no_grad():
    pred_gs_all = []
    actual_gs_all = []
    for i, (data, actual_gs, __) in enumerate(loader):
        if i % 4 == 0:
            continue
        data = data.to(device)
        actual_gs = actual_gs.to(device)

        x_recon, z, mu, log_var, pred_gait_speed = model(data)
        pred_gs_all.append(pred_gait_speed.cpu().numpy())
        actual_gs_all.append(actual_gs.cpu().numpy())

    pred_gs_all = np.concatenate(pred_gs_all, axis=0)
    actual_gs_all = np.concatenate(actual_gs_all, axis=0)

    plt.scatter(actual_gs_all, pred_gs_all)
    plt.xlabel('Actual Gait Speed')
    plt.ylabel('Predicted Gait Speed')
    plt.title("Training Set")
    plt.show()

# Scatterplot of predicted vs actual gait speed for validation set
model.eval()
with torch.no_grad():
    pred_gs_all = []
    actual_gs_all = []
    for i, (data, actual_gs, __) in enumerate(loader_val):
        if i % 2 == 0:
            continue
        data = data.to(device)
        actual_gs = actual_gs.to(device)

        x_recon, z, mu, log_var, pred_gait_speed = model(data)
        pred_gs_all.append(pred_gait_speed.cpu().numpy())
        actual_gs_all.append(actual_gs.cpu().numpy())

    pred_gs_all = np.concatenate(pred_gs_all, axis=0)
    actual_gs_all = np.concatenate(actual_gs_all, axis=0)

    plt.scatter(actual_gs_all, pred_gs_all)
    plt.xlabel('Actual Gait Speed')
    plt.ylabel('Predicted Gait Speed')
    plt.title("Validation Set")
    plt.show()

# %% Scatterplot of distance vector vs actual gait speed
def scatterplot_with_inverse_fit(distance, gait_speed, labelEnc, class_labels, fit_params=None):
    fig = plt.figure(figsize=(12, 8))

    # Map class labels to colors
    class_labels = labelEnc.inverse_transform(class_labels)
    unique_labels, color_idx = np.unique(class_labels, return_inverse=True)
    cmap = plt.get_cmap('viridis', len(unique_labels))

    # Scatterplot of the data
    plt.scatter(distance, gait_speed, c=color_idx, cmap=cmap, alpha=0.3, label=unique_labels)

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
    plt.legend(loc="best", fontsize=10)
    plt.tight_layout()

    return fig, fit_params, r_squared

model.eval()
with torch.no_grad():
    mu_all = []
    actual_gs_all = []
    labels_all = []
    for i, (data, actual_gs, classes) in enumerate(loader):
        data = data.to(device)
        actual_gs = actual_gs.to(device)
        classes = classes.to(device)

        # Forward pass through the model
        x_recon, z, mu, log_var, pred_gait_speed = model(data)
        mu_all.append(mu.cpu().numpy())
        actual_gs_all.append(actual_gs.cpu().numpy())
        labels_all.append(classes.cpu().numpy())

    # Concatenate results
    mu_all = np.concatenate(mu_all, axis=0)
    actual_gs_all = np.concatenate(actual_gs_all, axis=0)
    labels_all = np.concatenate(labels_all, axis=0)

    # Compute distance vector (normalized by latent space dimension)
    distance_vector = np.linalg.norm(mu_all, axis=1) / np.sqrt(mu_all.shape[1])

    # Plot scatterplot with inverse fit
    fig, fit_params, r_squared = scatterplot_with_inverse_fit(
        distance_vector, actual_gs_all, label_encoder_secondary, labels_all
    )

    plt.show()


model.eval()
with torch.no_grad():
    mu_all = []
    actual_gs_all = []
    labels_all = []
    for i, (data, actual_gs, classes) in enumerate(loader_val):
        data = data.to(device)
        actual_gs = actual_gs.to(device)
        classes = classes.to(device)

        # Forward pass through the model
        x_recon, z, mu, log_var, pred_gait_speed = model(data)
        mu_all.append(mu.cpu().numpy())
        actual_gs_all.append(actual_gs.cpu().numpy())
        labels_all.append(classes.cpu().numpy())

    # Concatenate results
    mu_all = np.concatenate(mu_all, axis=0)
    actual_gs_all = np.concatenate(actual_gs_all, axis=0)
    labels_all = np.concatenate(labels_all, axis=0)

    # Compute distance vector (normalized by latent space dimension)
    distance_vector = np.linalg.norm(mu_all, axis=1) / np.sqrt(mu_all.shape[1])

    # Plot scatterplot with inverse fit
    fig, fit_params, r_squared = scatterplot_with_inverse_fit(
        distance_vector, actual_gs_all, label_encoder_secondary, labels_all
    )

    plt.show()

# %% Save the model
model_name = "VAE_GaitSpeedPrediction.pth"









