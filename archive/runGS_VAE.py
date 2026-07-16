import umap.umap_ as umap
import seaborn as sns
from openpyxl.styles.alignment import vertical_aligments

from utilsDatasets import *
from utilsModels import *
from utilsWandB import *
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy.optimize import curve_fit

time_steps = 24
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: " + str(device))

batch_size = 32

wandb, sweep_id = initialize_wandb_specifics(project_name = "Gait VAE")

dataFile = Path(r'C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_DataFrame.csv')
data_arr = pd.read_csv(dataFile)
data_arr = data_arr.drop(columns=['time'])

# hip_flexion = ['hip_flexion_ips', 'hip_flexion_contra']
sagittal_angles = ['hip_flexion_ips', 'hip_flexion_contra', 'knee_angle_ips', 'knee_angle_contra', 'ankle_angle_ips', 'ankle_angle_contra']
lower_body_angles = ['pelvis_tilt', 'pelvis_list', 'pelvis_rotation','pelvis_tx', 'pelvis_ty','pelvis_tz',
                     'hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra', 'subtalar_angle_contra', 'mtp_angle_contra',
                     'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips', 'subtalar_angle_ips', 'mtp_angle_ips']
lower_body_angles_reorder = ['mtp_angle_contra', 'subtalar_angle_contra', 'ankle_angle_contra', 'knee_angle_contra', 'hip_rotation_contra', 'hip_adduction_contra', 'hip_flexion_contra',
                             'pelvis_tilt', 'pelvis_list', 'pelvis_rotation','pelvis_tx', 'pelvis_ty','pelvis_tz',
                             'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips', 'subtalar_angle_ips', 'mtp_angle_ips']
leg_angles = ['hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra', 'subtalar_angle_contra', 'mtp_angle_contra',
              'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips', 'subtalar_angle_ips', 'mtp_angle_ips']

chosen_angles = lower_body_angles_reorder #this is the list of angles that will be used for the model

data_arr = data_arr[chosen_angles]

num_sensors = data_arr.shape[1]
num_rows = data_arr.shape[0]
num_strides = num_rows // time_steps
if not num_rows % time_steps == 0:
    raise ValueError("The number of rows is not a multiple of %d" % time_steps)

data_tensor = torch.tensor(data_arr.to_numpy(), dtype=torch.float32)
data = data_tensor.view(num_strides, time_steps, num_sensors)
dataDim = [data.shape[1], data.shape[2]] # [time_steps, num_sensors]
# print("Data shape:" + str(data.shape))

# iterations = int(data.size/config.samples/config.atten_dim) #so I don't need to know how many data collections
metaFile = Path(r'C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_Metadata.csv')
metaData = pd.read_csv(metaFile)

labels = metaData['gait_speed'].to_numpy()
labels_tensor = torch.tensor(labels, dtype=torch.float)



labels_secondary = metaData['status'].to_numpy()
# data[labels_leg == 'L'] = data[labels_leg == 'L'].flip(dims=[1]) # flip the left leg data
label_encoder_secondary = LabelEncoder()
label_encoder_secondary.fit(['HEA', 'HOA', 'THA'])
encoded_labels_secondary = label_encoder_secondary.transform(labels_secondary)
labels_tensor_secondary = torch.tensor(encoded_labels_secondary, dtype=torch.long)

# labels_secondary = metaData['laterality'].to_numpy()
# # data[labels_leg == 'L'] = data[labels_leg == 'L'].flip(dims=[1]) # flip the left leg data
# label_encoder_secondary = LabelEncoder()
# label_encoder_secondary.fit(['L', 'R', 'N'])
# encoded_labels_secondary = label_encoder_secondary.transform(labels_secondary)
# labels_tensor_secondary = torch.tensor(encoded_labels_secondary, dtype=torch.long)

# labels_secondary = metaData['leg'].to_numpy()
# # data[labels_leg == 'L'] = data[labels_leg == 'L'].flip(dims=[1]) # flip the left leg data
# label_encoder_secondary = LabelEncoder()
# label_encoder_secondary.fit(['r', 'L'])
# encoded_labels_secondary = label_encoder_secondary.transform(labels_secondary)
# labels_tensor_secondary = torch.tensor(encoded_labels_secondary, dtype=torch.long)

dataset = BertauxDataset(data, labels_tensor, secondary_label=labels_tensor_secondary)

loader, loader_val, loader_test = dataset.build_loaders(metaData,
                                                        split=[0.7, 0.2, 0.1],
                                                        batch_size=batch_size,
                                                        seed=42, group_by='patientId',
                                                        last_stride=False,
                                                        HOAvsHEA=False,
                                                        HOAvsTHA=False,
                                                        HEAvsTHA=False,)
#HOAvsHEA is only used for determining if we can identify patient vs non-patient

# plot_class_distribution(loader, label_encoder,'Training Data', reduce_num_batches=1)
# plot_class_distribution(loader_val, label_encoder,'Validation Data', reduce_num_batches=1)
# plot_class_distribution(loader_test, label_encoder, 'Test Data', reduce_num_batches=1)

# class_counts = torch.tensor([25, 42, 33], dtype=torch.float32)
# class_weights = 1.0 / class_counts
# class_weights = class_weights / class_weights.sum()
# class_weights = class_weights.to(device)
# print("Class Weights:", class_weights)





def train_epoch_VAE(vae, loader_train, loader_validate, optimizer, epoch=1, B_value=1, GS_loss_scale=1):  # simple epoch training loop
    cumu_loss = 0

    train_preds = []
    train_targets = []
    for __, (data_epoch, target, __) in enumerate(loader_train):  # go through all the data, in chucks of batch_size
        data_epoch, target = data_epoch.to(device), target.to(device)

        batch_size, time_steps, num_sensors = data_epoch.size()

        optimizer.zero_grad()
        x_recon, z, logit, __, pred_gs = vae(data_epoch, target)
        pred_labels = torch.argmax(logit, dim=1)
        train_preds.append(pred_labels.cpu().numpy())
        train_targets.append(target.cpu().numpy())
        #scale cross entropy by the log(epoch) if epoch is not None

        # loss = vae.encoder.cross_entropy
        # loss = F.mse_loss(x_recon, data_epoch) + vae.encoder.kl + vae.encoder.cross_entropy * 10#torch.sqrt(torch.tensor(epoch, dtype=torch.float32))

        loss_mse = F.mse_loss(x_recon, data_epoch) / (time_steps*num_sensors)
        loss = loss_mse + vae.encoder.kl*B_value + F.mse_loss(pred_gs, target)*GS_loss_scale

        cumu_loss += loss.item()
        loss.backward()
        optimizer.step()

        wandb.log({"batch loss": loss.item()})  # loss of each effort
        wandb.log({"kl loss": vae.encoder.kl.item()})
        wandb.log({"Gait Speed loss": F.mse_loss(pred_gs, target).item()})
        wandb.log({"reconstruction loss": F.mse_loss(x_recon, data_epoch).item()})

    # train_f1 = f1_score(np.concatenate(train_targets), np.concatenate(train_preds), average='macro')
    # wandb.log({"train f1": train_f1})


    with torch.no_grad():  # this temporarily shuts off gradients so you don't need to worry about model.eval() etc.
        val_loss_accum = 0
        total_correct = 0
        total_samples = 0

        val_preds = []
        val_targets = []
        for i, (batch_data, target, __) in enumerate(loader_validate):
            batch_data, target = batch_data.to(device), target.to(device)

            batch_size, time_steps, num_sensors = batch_data.size()

            x_recon, z, logit, mu, pred_gs = vae(batch_data, target)
            # loss =  vae.encoder.cross_entropy
            # loss = F.mse_loss(x_recon, batch_data)+ vae.encoder.kl + vae.encoder.cross_entropy * 10

            loss_mse = F.mse_loss(x_recon, batch_data) / (time_steps*num_sensors)
            loss = loss_mse + vae.encoder.kl*B_value + F.mse_loss(pred_gs, target)*GS_loss_scale
            val_loss_accum += loss.item()

            pred_labels = torch.argmax(logit, dim=1)

            correct_pred = (pred_labels == target).sum().item()
            total_correct += correct_pred
            total_samples += target.size(0)

            val_preds.append(pred_labels.cpu().numpy())
            val_targets.append(target.cpu().numpy())

        # train_f1 = f1_score(np.concatenate(val_targets), np.concatenate(val_preds), average='macro')

        val_loss_accum /= (i + 1)
        accuracy = total_correct / total_samples
        wandb.log({"val loss": val_loss_accum, "val accuracy": accuracy})
        # wandb.log({"val f1": train_f1})


    return cumu_loss / len(loader)





def validate_and_plot_confusion_matrix(vae, loader, label_encoder, title='Confusion Matrix'):
    with torch.no_grad():
        all_preds = []
        all_targets = []
        for i, (data_epoch, target, __) in enumerate(loader):
            data_epoch, target = data_epoch.to(device), target.to(device)
            __, __, logit, __ = vae(data_epoch, target)
            pred_labels = torch.argmax(logit, dim=1)
            all_preds.append(pred_labels.cpu().numpy())
            all_targets.append(target.cpu().numpy())
        # print("F1 score:", f1_score(np.concatenate(all_targets), np.concatenate(all_preds), average='weighted'))
        wandb.log({title: wandb.plot.confusion_matrix(
            probs=None, y_true=np.concatenate(all_targets),
            preds=np.concatenate(all_preds),
            class_names=label_encoder.classes_)})



def train_ConvTempVAE(config=None):
    with wandb.init(config=config):  # Things need to be tabbed into the with or else config is not defined
        config = wandb.config

        #vae = VariationalAutoencoder(dataDim, config.z_size, config.classes, hidden_layers=config.hidden_layers, dropout=config.AE_dropout).to(device)
        # vae = TemporalVAE(dataDim, config.z_size, config.classes, hidden_lstm=config.hidden_lstm_dim, lstm_layers=config.hidden_lstm_layers, hidden_layers=config.hidden_layers, dropout=config.AE_dropout, lstm_dropout=config.lstm_dropout).to(device)
        # c = torch.nn.Parameter(torch.tensor(1.0, requires_grad=True))
        vae = ConvTemporalVAE(dataDim, config.z_size, config.classes, hidden_lstm=config.hidden_lstm_dim, lstm_layers=config.hidden_lstm_layers, hidden_layers=config.hidden_layers, dropout=config.AE_dropout, lstm_dropout=config.lstm_dropout, conv_kernels=config.conv_kernels, c=config.gs_scale, input_dropout=config.input_dropout, num_masked=config.num_joint_masks).to(device)

        optimizer = build_optimizer(vae, config.optimizer, config.learning_rate, config.weight_decay)

        # optimizer.add_param_group({'params': [c]})

        val_loss_logger = []

        for epoch in range(config.epochs):
            avg_loss = train_epoch_VAE(vae, loader, loader_val, optimizer, epoch, B_value=config.B_value, GS_loss_scale=config.GS_loss_scale)
            val_loss_logger.append(avg_loss)
            # print("Epoch", epoch, "Validation Loss:", avg_loss)
            wandb.log({"loss": avg_loss, "epoch": epoch})

        # validate_and_plot_confusion_matrix(vae, loader, label_encoder_secondary, title='Confusion Matrix Training')
        # validate_and_plot_confusion_matrix(vae, loader_val, label_encoder_secondary, title='Confusion Matrix Validation')

        print("Done Training")

        sns.set_theme(style='white', context='poster', rc={'figure.figsize': (14, 10)})

        latents, pred_label_train, actual_label_train, classes_train = get_mu_space(vae, loader, reduce_num_batches=3)
        plt.figure()
        fig = call_UMAP_gs(latents, pred_label_train, 15, min_dist = 0.1)
        wandb.log({"UMAP Training": wandb.Image(fig)})
        plt.clf()
        plt.close()


        latents_val, pred_label_val, actual_label_val, classes_val = get_mu_space(vae, loader_val, reduce_num_batches=3)
        plt.figure()
        fig_val = call_UMAP_gs(latents_val, pred_label_val, 15, min_dist = 0.1)
        wandb.log({"UMAP Validation": wandb.Image(fig_val)})
        plt.clf()
        plt.close()

        plt.figure()
        fig = call_UMAP(latents, classes_train, label_encoder_secondary, 15, min_dist=0.1)
        wandb.log({"UMAP Training, Classes": wandb.Image(fig)})
        plt.clf()
        plt.close()

        # fig3d = plt.figure(figsize=(16,8))
        #
        # ax = fig3d.add_subplot(121, projection='3d')
        # plot = call_UMAP_3d(latents, pred_label_train, 5, min_dist = 0.1)
        # ax = fig3d.add_subplot(122, projection='3d')
        # plot = call_UMAP_3d(latents_val, pred_label_val, 5, min_dist = 0.1)
        # plt.tight_layout()
        # plt.show()

        with torch.no_grad():
            all_data = []
            all_recons = []
            for i, (data_epoch, target, __) in enumerate(loader):
                data_epoch, target = data_epoch.to(device), target.to(device)
                x_recon, z, logit, mu, pred_gs = vae(data_epoch, target)
                all_data.append(data_epoch.cpu().numpy())
                all_recons.append(x_recon.cpu().numpy())
            all_data = np.concatenate(all_data)
            all_recons = np.concatenate(all_recons)

            all_data_val = []
            all_recons_val = []
            for i, (data_epoch, target, __) in enumerate(loader_val):
                data_epoch, target = data_epoch.to(device), target.to(device)
                x_recon, z, logit, mu, pred_gs = vae(data_epoch, target)
                all_data_val.append(data_epoch.cpu().numpy())
                all_recons_val.append(x_recon.cpu().numpy())
            all_data_val = np.concatenate(all_data_val)
            all_recons_val = np.concatenate(all_recons_val)

            recon_plot = plot_timeseries_comparison(all_data, all_recons, all_data_val, all_recons_val, chosen_angles, verbose=False)
            wandb.log({"Reconstruction Comparison": wandb.Image(recon_plot)})
            plt.clf()
            plt.close()

        # find the best fit line for the gait speed and distances
        regression_plot_train, fit_regression, __ = scatterplot_with_regression(pred_label_train, actual_label_train,
                                                                  label_encoder_secondary, classes_train)
        wandb.log({"Training Gait Speed Scatterplot": wandb.Image(regression_plot_train)})

        mu_distance = np.linalg.norm(latents, axis=1)
        regression_plot_2_train, fit_inverse, __ = scatterplot_with_inverse_fit(mu_distance, actual_label_train,
                                                         label_encoder_secondary, classes_train)
        wandb.log({"Training Mu vs GS Scatterplot": wandb.Image(regression_plot_2_train)})


        # use the fit from the training data to plot the validation data
        regression_plot, __, r_squared_gs = scatterplot_with_regression(pred_label_val, actual_label_val,
                                                                  label_encoder_secondary, classes_val,
                                                                  fit_params=fit_regression)
        wandb.log({"Validation Gait Speed Scatterplot": wandb.Image(regression_plot)})

        mu_distance = np.linalg.norm(latents_val, axis=1)
        regression_plot_2, __, r_squared_distance = scatterplot_with_inverse_fit(mu_distance, actual_label_val,
                                                         label_encoder_secondary, classes_val,
                                                         fit_params=fit_inverse)
        wandb.log({"Validation Mu vs GS Scatterplot": wandb.Image(regression_plot_2)})

        wandb.log({"R^2 GS Validation": r_squared_gs, "R^2 Distance Validation": r_squared_distance})

        pytorch_total_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)
        wandb.log({"total_params": pytorch_total_params})

        print("Done")

def get_mu_space(vae, data_loader, mu_space=None, target_pred=None, target_actual=None, secondary_label=None, reduce_num_batches=1):
    if mu_space is None:
        mu_space = []
    if target_pred is None:
        target_pred = []
    if target_actual is None:
        target_actual = []
    if secondary_label is None:
        secondary_label = []
    with torch.no_grad():
        for i, (data_epoch, target, secondary) in enumerate(data_loader):
            if i % reduce_num_batches == 0:
                data_epoch, target = data_epoch.to(device), target.to(device)
                __, __, __, mu, pred_gs = vae(data_epoch, target)
                mu_space.append(mu.cpu())
                target_pred.append(pred_gs.cpu()) #this is the predicted gait speed
                target_actual.append(target.cpu()) #this is the actual gait speed
                secondary_label.append(secondary.cpu()) #this is the secondary label

    mu_space = torch.cat(mu_space, dim=0).numpy()
    target_pred = torch.cat(target_pred, dim=0).numpy()
    target_actual = torch.cat(target_actual, dim=0).numpy()
    secondary_label = torch.cat(secondary_label, dim=0).numpy()
    # print("First Z value:", z_space[0])
    # print("First label value:", labels[0])
    # print("Z Space Shape:", z_space.shape)

    return mu_space, target_pred, target_actual, secondary_label


def call_UMAP_gs(feature_set, feature_labels, k, min_dist=0.0, verbose=False):
    if verbose:
        print("Features:", feature_set.shape)
        print("Labels:", feature_labels.shape)

    # Initialize UMAP with the specified parameters
    reducer = umap.UMAP(n_neighbors=k, min_dist=min_dist, n_components=2, verbose=verbose)
    mapping = reducer.fit_transform(feature_set)

    # Use a continuous color scale based on feature_labels
    norm = plt.Normalize(vmin=np.min(feature_labels), vmax=np.max(feature_labels))
    cmap = plt.get_cmap('viridis')  # Continuous colormap

    # Plot with continuous color based on feature_labels
    plot = plt.scatter(mapping[:, 0], mapping[:, 1], c=feature_labels, cmap=cmap, norm=norm, alpha=0.5)
    plt.colorbar(plot, label='Gait Speed: Predicted')  # Add a color bar for the continuous scale

    plt.tight_layout()
    return plot

def call_UMAP(feature_set, feature_labels, labelEnc, k, min_dist=0.0, verbose=False):
    if verbose:
        print("Features:", feature_set.shape)
        print("Labels:", feature_labels.shape)

    reducer = umap.UMAP(n_neighbors=k, min_dist=min_dist, n_components=2,
                        verbose=verbose)  # n_neighbors=k, min_dist=min_dist)
    mapping = reducer.fit_transform(feature_set)

    feature_labels = labelEnc.inverse_transform(feature_labels)
    unique_labels, color_idx = np.unique(feature_labels, return_inverse=True)
    cmap = plt.get_cmap('viridis', len(unique_labels))
    plot = plt.scatter(mapping[:,0], mapping[:,1], c=color_idx, cmap=cmap, alpha=0.5)

    if verbose:
        print("Unique Labels:", unique_labels)
    handles =[plt.Line2D([0], [0], marker='o', color=cmap(i), label=str(label), markersize=10) for i, label in enumerate(unique_labels)]
    # for label in unique_labels:
    #     handles.append(plt.Line2D([0], [0], marker='o', color='w', label=str(label), markersize=10))
    plt.legend(handles=handles, title='Classes', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    return plot


def scatterplot_with_regression(labels, target, labelEnc, class_labels, fit_params=None):
    fig = plt.figure(figsize=(12, 8))

    class_labels = labelEnc.inverse_transform(class_labels)
    unique_labels, color_idx = np.unique(class_labels, return_inverse=True)
    cmap = plt.get_cmap('viridis', len(unique_labels))
    plt.scatter(labels, target, c=color_idx, cmap=cmap, alpha=0.3)

    if fit_params is None:
        slope, intercept, r_value, p_value, std_err = linregress(labels, target)
        fit_params = (slope, intercept)
    else:
        slope, intercept = fit_params

    # Calculate the regression line
    regression_line = slope * np.array(labels) + intercept

    # Calculate the residual
    residual = target - regression_line
    ss_res = np.sum(residual**2)
    ss_tot = np.sum((target - np.mean(target))**2)
    r_squared = 1 - (ss_res / ss_tot)

    # Plot regression line
    plt.plot(labels, regression_line, color='black', linewidth=2)

    plt.text(0.5, 0.9, f"R^2 = {r_squared:.2f}", ha='center', va='center', transform=plt.gca().transAxes)


    # Adding labels and title
    plt.xlabel("Predicted (m/s)")
    plt.ylabel("Actual (m/s)")
    plt.title("Scatterplot of Pred vs Actual Gait Speed")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    return fig, fit_params, r_squared

def scatterplot_with_inverse_fit(labels, target, labelEnc, class_labels, fit_params=None):
    fig = plt.figure(figsize=(12, 8))

    class_labels = labelEnc.inverse_transform(class_labels)
    unique_labels, color_idx = np.unique(class_labels, return_inverse=True)
    cmap = plt.get_cmap('viridis', len(unique_labels))
    plt.scatter(labels, target, c=color_idx, cmap=cmap, alpha=0.3)

    def inverse(x, a, b):
        return a/x + b

    if fit_params is None:
        params, covariance = curve_fit(inverse, labels, target)
        a, b = params
        fit_params = (a, b)
    else:
        a, b = fit_params

    sorted_labels = np.sort(labels)
    fit_line = inverse(sorted_labels, a, b)

    plt.plot(sorted_labels, fit_line, color='black', linewidth=2)

    # Calculate the residual
    residual = target - fit_line
    ss_res = np.sum(residual**2)
    ss_tot = np.sum((target - np.mean(target))**2)
    r_squared = 1 - (ss_res / ss_tot)

    plt.text(0.5, 0.9, f"R^2 = {r_squared:.2f}", ha='center', va='center', transform=plt.gca().transAxes,
             fontsize=12, color='black', verticalalignment='top')


    # Adding labels and title
    plt.xlabel("Distance")
    plt.ylabel("Gait Speed (m/s)")
    plt.title("Scatterplot of Labels vs Target with Regression Line")
    plt.grid(True)
    plt.tight_layout()
    return fig, fit_params, r_squared


# Example call

wandb.agent(sweep_id, function=train_ConvTempVAE, count=50)