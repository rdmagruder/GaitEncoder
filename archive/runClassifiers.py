import umap.umap_ as umap
import seaborn as sns
from torch.nn.functional import mse_loss

from utilsDatasets import *
from utilsClassifiers import *
from utilsWandB import *
from sklearn.metrics import confusion_matrix, f1_score

time_steps = 24
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: " + str(device))

batch_size = 64

wandb, sweep_id = initialize_wandb_VAE(project_name = "Gait VAE")

dataFile = Path(r'C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_DataFrame.csv')
data_arr = pd.read_csv(dataFile)

# hip_flexion = ['hip_flexion_ips', 'hip_flexion_contra']
sagittal_angles = ['hip_flexion_ips', 'hip_flexion_contra', 'knee_angle_ips', 'knee_angle_contra', 'ankle_angle_ips', 'ankle_angle_contra']
lower_body_angles = ['pelvis_tilt', 'pelvis_list', 'pelvis_rotation','pelvis_tx', 'pelvis_ty','pelvis_tz',
                     'hip_flexion_contra', 'hip_adduction_contra', 'hip_rotation_contra', 'knee_angle_contra', 'ankle_angle_contra', 'subtalar_angle_contra', 'mtp_angle_contra',
                     'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips', 'subtalar_angle_ips', 'mtp_angle_ips']
lower_body_angles_reorder = ['ankle_angle_contra', 'knee_angle_contra', 'hip_rotation_contra', 'hip_adduction_contra', 'hip_flexion_contra',
                             'pelvis_tilt', 'pelvis_list', 'pelvis_rotation','pelvis_tx', 'pelvis_ty','pelvis_tz',
                             'hip_flexion_ips', 'hip_adduction_ips', 'hip_rotation_ips', 'knee_angle_ips', 'ankle_angle_ips', 'time',
                             'xAnkle_ips', 'yAnkle_ips', 'zAnkle_ips', 'xAnkle_contra', 'yAnkle_contra', 'zAnkle_contra']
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

labels = metaData['status'].to_numpy()
label_encoder = LabelEncoder()
label_encoder.fit(['HEA', 'HOA', 'THA'])
encoded_labels = label_encoder.transform(labels)
labels_tensor = torch.tensor(encoded_labels, dtype=torch.long)

labels_secondary = metaData['laterality'].to_numpy()
# data[labels_leg == 'L'] = data[labels_leg == 'L'].flip(dims=[1]) # flip the left leg data
label_encoder_secondary = LabelEncoder()
label_encoder_secondary.fit(['L', 'R', 'N'])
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


# train_avg_data = dataset.get_avg_data(mask=dataset.train_mask, joint_name='hip_flexion_ips')
# val_avg_data = dataset.get_avg_data(mask=dataset.val_mask, joint_name='hip_flexion_ips')
# test_avg_data = dataset.get_avg_data(mask=dataset.test_mask, joint_name='hip_flexion_ips')
#
# train_avg_dataset = PrePostDataset(train_avg_data)
# val_avg_dataset = PrePostDataset(val_avg_data)
# test_avg_dataset = PrePostDataset(test_avg_data)
#
# train_avg_loader = DataLoader(train_avg_dataset, batch_size=8, shuffle=True)
# val_avg_loader = DataLoader(val_avg_dataset, batch_size=8, shuffle=False)
# test_avg_loader = DataLoader(test_avg_dataset, batch_size=8, shuffle=False)

#HOAvsHEA is only used for determining if we can identify patient vs non-patient

# plot_class_distribution(loader, label_encoder,'Training Data', reduce_num_batches=1)
# plot_class_distribution(loader_val, label_encoder,'Validation Data', reduce_num_batches=1)
# plot_class_distribution(loader_test, label_encoder, 'Test Data', reduce_num_batches=1)

# class_counts = torch.tensor([25, 42, 33], dtype=torch.float32)
# class_weights = 1.0 / class_counts
# class_weights = class_weights / class_weights.sum()
# class_weights = class_weights.to(device)
# print("Class Weights:", class_weights)

def train_epoch_logit(NN, loader_train, loader_validate, optimizer, vae=None):  # simple epoch training loop
    NN.train()
    cumu_loss = 0

    train_preds = []
    train_targets = []
    for __, (data_epoch, target, __) in enumerate(loader_train):  # go through all the data, in chucks of batch_size

        data_epoch, target = data_epoch.to(device), target.to(device)

        if vae is not None:
            # get the latent space from the VAE
            __, __, __, data_epoch = vae(data_epoch, target)

        optimizer.zero_grad()
        logit = NN(data_epoch)
        pred_labels = torch.argmax(logit, dim=1)
        train_preds.append(pred_labels.cpu().numpy())
        train_targets.append(target.cpu().numpy())

        loss = F.cross_entropy(logit, target)
        cumu_loss += loss.item()
        loss.backward()
        optimizer.step()

        wandb.log({"Linear batch loss": loss.item()})  # loss of each effort

        train_f1 = f1_score(np.concatenate(train_targets), np.concatenate(train_preds), average='macro')
        wandb.log({"train f1": train_f1})

    train_f1 = f1_score(np.concatenate(train_targets), np.concatenate(train_preds), average='macro')
    wandb.log({"train f1": train_f1})

    NN.eval()
    with torch.no_grad():  # this temporarily shuts off gradients so you don't need to worry about model.eval() etc.
        val_loss_accum = 0
        total_correct = 0
        total_samples = 0

        val_preds = []
        val_targets = []
        for i, (batch_data, target, __) in enumerate(loader_validate):
            batch_data, target = batch_data.to(device), target.to(device)

            if vae is not None:
                # get the latent space from the VAE
                __, __, __, batch_data = vae(batch_data, target)

            logit = NN(batch_data)

            loss = F.cross_entropy(logit, target)
            val_loss_accum += loss.item()

            pred_labels = torch.argmax(logit, dim=1)

            correct_pred = (pred_labels == target).sum().item()
            total_correct += correct_pred
            total_samples += target.size(0)

            val_preds.append(pred_labels.cpu().numpy())
            val_targets.append(target.cpu().numpy())
        val_f1 = f1_score(np.concatenate(val_targets), np.concatenate(val_preds), average='macro')

        val_loss_accum /= (i + 1)
        accuracy = total_correct / total_samples
        wandb.log({"Linear val loss": val_loss_accum, "val accuracy": accuracy})
        wandb.log({"val f1": val_f1})
    return cumu_loss / len(loader)


def train_epoch_VAE(vae, loader_train, loader_validate, optimizer, epoch=1, config = None):  # simple epoch training loop
    vae.train()

    cumu_loss = 0

    train_preds = []
    train_targets = []
    for __, (data_epoch, target, __) in enumerate(loader_train):  # go through all the data, in chucks of batch_size
        data_epoch, target = data_epoch.to(device), target.to(device)

        batch_size, time_steps, num_sensors = data_epoch.size()

        optimizer.zero_grad()
        x_recon, z, logit, mu = vae(data_epoch, target)
        pred_labels = torch.argmax(logit, dim=1)
        train_preds.append(pred_labels.cpu().numpy())
        train_targets.append(target.cpu().numpy())
        #scale cross entropy by the log(epoch) if epoch is not None

        loss_mse = torch.mean(torch.mean((x_recon - data_epoch) ** 2, dim=(1,2))) * config.MSE_value  # mean squared error
        loss_kl = vae.encoder.kl * config.B_value
        loss_cross_entropy = vae.encoder.cross_entropy * config.CE_value

        loss = loss_mse + loss_kl + loss_cross_entropy
        # loss = F.mse_loss(x_recon, data_epoch) + vae.encoder.kl + F.mse_loss(pred_gs, target)

        cumu_loss += loss.item()
        loss.backward()
        optimizer.step()

        wandb.log({"batch loss": loss.item()})  # loss of each effort
        wandb.log({"kl loss": loss_kl.item()})
        wandb.log({"classification loss": loss_cross_entropy.item()})
        wandb.log({"reconstruction loss": loss_mse.item()})

    train_f1 = f1_score(np.concatenate(train_targets), np.concatenate(train_preds), average='macro')
    wandb.log({"train f1": train_f1})

    vae.eval()
    with torch.no_grad():  # this temporarily shuts off gradients so you don't need to worry about model.eval() etc.
        val_loss_accum = 0
        total_correct = 0
        total_samples = 0

        val_preds = []
        val_targets = []
        for i, (batch_data, target, __) in enumerate(loader_validate):
            batch_data, target = batch_data.to(device), target.to(device)
            batch_size, time_steps, num_sensors = batch_data.size()

            x_recon, z, logit, mu = vae(batch_data, target)

            loss_mse = torch.mean(torch.mean((x_recon - batch_data) ** 2, dim=(1, 2))) * config.MSE_value  # mean squared error
            # loss_mse = F.mse_loss(x_recon, data_epoch) / (time_steps * num_sensors) * config.MSE_value  # mean squared error
            loss_kl = vae.encoder.kl * config.B_value
            loss_cross_entropy = vae.encoder.cross_entropy * config.CE_value

            loss = loss_mse + loss_kl + loss_cross_entropy

            val_loss_accum += loss.item()

            pred_labels = torch.argmax(logit, dim=1)

            correct_pred = (pred_labels == target).sum().item()
            total_correct += correct_pred
            total_samples += target.size(0)

            val_preds.append(pred_labels.cpu().numpy())
            val_targets.append(target.cpu().numpy())

        val_f1 = f1_score(np.concatenate(val_targets), np.concatenate(val_preds), average='macro')

        val_loss_accum /= (i + 1)
        accuracy = total_correct / total_samples
        wandb.log({"val loss": val_loss_accum})#, "val accuracy": accuracy})
        wandb.log({"val f1": val_f1})
    return cumu_loss / len(loader)

def validate_and_plot_confusion_matrix(vae, loader, label_encoder, title='Confusion Matrix'):
    vae.eval()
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

def validate_and_plot_confusion_matrix_mlp(mlp, loader, label_encoder, title='Confusion Matrix'):
    mlp.eval()
    with torch.no_grad():
        all_preds = []
        all_targets = []
        for i, (data_epoch, target, __) in enumerate(loader):
            data_epoch, target = data_epoch.to(device), target.to(device)
            logit = mlp(data_epoch)
            pred_labels = torch.argmax(logit, dim=1)
            all_preds.append(pred_labels.cpu().numpy())
            all_targets.append(target.cpu().numpy())
        # print("F1 score:", f1_score(np.concatenate(all_targets), np.concatenate(all_preds), average='weighted'))
        wandb.log({title: wandb.plot.confusion_matrix(
            probs=None, y_true=np.concatenate(all_targets),
            preds=np.concatenate(all_preds),
            class_names=label_encoder.classes_)})

def train_linear(config=None):
    with wandb.init(config=config):  # Things need to be tabbed into the with or else config is not defined
        config = wandb.config

        linear_classifier = LinearClassifier(dataDim, config.classes).to(device)
        optimizer = build_optimizer(linear_classifier, config.optimizer, config.learning_rate, config.weight_decay)

        val_loss_logger = []
        for epoch in range(config.epochs):
            avg_loss = train_epoch_logit(linear_classifier, loader, loader_val, optimizer)
            val_loss_logger.append(avg_loss)
            wandb.log({"loss": avg_loss, "epoch": epoch})

        validate_and_plot_confusion_matrix_mlp(linear_classifier, loader_val, label_encoder)

def train_MLP(config=None):
    with wandb.init(config=config):  # Things need to be tabbed into the with or else config is not defined
        config = wandb.config

        mlp_classifier = MLP(dataDim, config.classes, hidden_layers=config.hidden_layers,
                             dropout=config.AE_dropout, num_masked=config.num_joint_masks,
                             timepoint_mask=config.timepoint_mask).to(device)
        optimizer = build_optimizer(mlp_classifier, config.optimizer, config.learning_rate, config.weight_decay)

        val_loss_logger = []
        for epoch in range(config.epochs):
            avg_loss = train_epoch_logit(mlp_classifier, loader, loader_val, optimizer)
            val_loss_logger.append(avg_loss)
            wandb.log({"loss": avg_loss, "epoch": epoch})

        validate_and_plot_confusion_matrix_mlp(mlp_classifier, loader_val, label_encoder)
        pytorch_total_params = sum(p.numel() for p in mlp_classifier.parameters() if p.requires_grad)
        wandb.log({"total_params": pytorch_total_params})

def train_VAE(config=None):
    with wandb.init(config=config):  # Things need to be tabbed into the with or else config is not defined
        config = wandb.config

        # Training a VAE with classifier (cVAE)
        vae = VariationalAutoEncoder(dataDim, config.z_size, config.classes, config.hidden_layers,
                                     dropout=config.AE_dropout, num_masked=config.num_joint_masks,
                                     timepoint_mask=config.timepoint_mask).to(device)
        # # Training a cVAE with an LSTM
        # vae = TemporalVAE(dataDim, config.z_size, config.classes, config.hidden_layers,
        #                   hidden_lstm=config.hidden_lstm_dim, lstm_layers=config.hidden_lstm_layers,
        #                   dropout=config.AE_dropout, lstm_dropout=config.lstm_dropout,
        #                   num_masked=config.num_joint_masks, timepoint_mask=config.timepoint_mask).to(device)
        #
        # # Training a cVAE with an LSTM and Convolutional Layers
        # vae = ConvTemporalVAE(dataDim, config.z_size, config.classes, hidden_lstm=config.hidden_lstm_dim,
        #                       lstm_layers=config.hidden_lstm_layers, hidden_layers=config.hidden_layers,
        #                       dropout=config.AE_dropout, lstm_dropout=config.lstm_dropout,
        #                       conv_kernels=config.conv_kernels, extra_features=config.expand_conv_features,
        #                       num_masked=config.num_joint_masks, timepoint_mask=config.timepoint_mask).to(device)
        optimizer = build_optimizer(vae, config.optimizer, config.learning_rate, config.weight_decay)

        val_loss_logger = []

        for epoch in range(config.epochs):
            avg_loss = train_epoch_VAE(vae, loader, loader_val, optimizer, epoch, config)
            val_loss_logger.append(avg_loss)
            # print("Epoch", epoch, "Validation Loss:", avg_loss)
            wandb.log({"loss": avg_loss, "epoch": epoch})

        validate_and_plot_confusion_matrix(vae, loader, label_encoder, title='Confusion Matrix Training')
        validate_and_plot_confusion_matrix(vae, loader_val, label_encoder, title='Confusion Matrix Validation')

        print("Done Training")
        vae.eval() #set the model to evaluation mode

        #train a linear classifier on the latent space
        # linear_classifier = zClassifier(config.z_size, config.classes).to(device)
        # optimizer_lin = build_optimizer(linear_classifier, config.optimizer, config.learning_rate, config.weight_decay)
        # val_loss_logger = []
        # for epoch in range(10):
        #     avg_loss = train_epoch_logit(linear_classifier, loader, loader_val, optimizer_lin, vae)
        #     val_loss_logger.append(avg_loss)
        #     wandb.log({"loss": avg_loss, "epoch": epoch})

        sns.set_theme(style='white', context='poster', rc={'figure.figsize': (14, 10)})

        latents, labels_train, secondary_train = get_mu_space(vae, loader, reduce_num_batches=5)
        plt.figure()
        fig = call_UMAP(latents, labels_train, label_encoder, 15, min_dist = 0.1)
        wandb.log({"UMAP Training": wandb.Image(fig)})
        plt.clf()
        plt.close()

        latents_val, labels_val, secondary_val = get_mu_space(vae, loader_val, reduce_num_batches=1)
        plt.figure()
        fig_val = call_UMAP(latents_val, labels_val, label_encoder, 15, min_dist = 0.1)
        wandb.log({"UMAP Validation": wandb.Image(fig_val)})
        plt.clf()
        plt.close()

        plt.figure()
        fig = call_UMAP(latents, secondary_train, label_encoder_secondary, 15, min_dist=0.1)
        wandb.log({"UMAP Training, Leg": wandb.Image(fig)})
        plt.clf()
        plt.close()

        # fig3d = plt.figure(figsize=(16,8))
        #
        # ax = fig3d.add_subplot(121, projection='3d')
        # plot = call_UMAP_3d(latents, labels_train, 5, min_dist = 0.1)
        # ax = fig3d.add_subplot(122, projection='3d')
        # plot = call_UMAP_3d(latents_val, labels_val, 5, min_dist = 0.1)
        # plt.tight_layout()
        # plt.show()

        with torch.no_grad():
            all_data = []
            all_recons = []
            for i, (data_epoch, target, __) in enumerate(loader):
                data_epoch, target = data_epoch.to(device), target.to(device)
                x_recon, z, logit, mu = vae(data_epoch, target)
                all_data.append(data_epoch.cpu().numpy())
                all_recons.append(x_recon.cpu().numpy())
            all_data = np.concatenate(all_data)
            all_recons = np.concatenate(all_recons)

            all_data_val = []
            all_recons_val = []
            for i, (data_epoch, target, __) in enumerate(loader_val):
                data_epoch, target = data_epoch.to(device), target.to(device)
                x_recon, z, logit, mu = vae(data_epoch, target)
                all_data_val.append(data_epoch.cpu().numpy())
                all_recons_val.append(x_recon.cpu().numpy())
            all_data_val = np.concatenate(all_data_val)
            all_recons_val = np.concatenate(all_recons_val)

            recon_plot = plot_timeseries_comparison(all_data, all_recons, all_data_val, all_recons_val, chosen_angles, verbose=False)
            wandb.log({"Reconstruction Comparison": wandb.Image(recon_plot)})
            pytorch_total_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)
            wandb.log({"total_params": pytorch_total_params})

        # zTransistor = Z_to_Zprime(vae.z_dims)
        # zOptim = torch.optim.Adam(zTransistor.parameters(), lr=0.01)
        # zTransistor = predict_reconstruction(zTransistor, zOptim, vae, loader)
        # zTransistor.eval()
        #
        # z_rmse_train = []
        # z_rmse_val = []
        #
        # for patient in train_avg_data['patientId'].unique():
        #     pre_data = train_avg_data[train_avg_data['patientId'] == patient]['pre']
        #     post_data = train_avg_data[train_avg_data['patientId'] == patient]['post']
        #     pre_data = torch.tensor(pre_data.to_numpy(), dtype=torch.float32).to(device)
        #     post_data = torch.tensor(post_data.to_numpy(), dtype=torch.float32).to(device)
        #     pre_z = vae.encoder(pre_data)
        #     post_z = zTransistor(pre_z)
        #     predicted_change = vae.decoder(zTransistor(post_z))
        #     true_change = post_data
        #     z_rmse_train.append(np.sqrt(np.mean((predicted_change - true_change) ** 2)))
        #
        # for patient in val_avg_data['patientId'].unique():
        #     pre_data = val_avg_data[val_avg_data['patientId'] == patient]['pre']
        #     post_data = val_avg_data[val_avg_data['patientId'] == patient]['post']
        #     pre_data = torch.tensor(pre_data.to_numpy(), dtype=torch.float32).to(device)
        #     post_data = torch.tensor(post_data.to_numpy(), dtype=torch.float32).to(device)
        #     pre_z = vae.encoder(pre_data)
        #     post_z = zTransistor(pre_z)
        #     predicted_change = vae.decoder(zTransistor(post_z))
        #     true_change = post_data
        #     z_rmse_val.append(np.sqrt(np.mean((predicted_change - true_change) ** 2)))
        # wandb.log({"Z RMSE Train": np.mean(z_rmse_train), "Z RMSE Val": np.mean(z_rmse_val)})


        print("Done")

def get_mu_space(vae, data_loader, mu_space=None, example_labels=None, example_seconds=None, reduce_num_batches=1):
    if mu_space is None:
        mu_space = []
    if example_labels is None:
        example_labels = []
    if example_seconds is None:
        example_seconds = []
    with torch.no_grad():
        for i, (data_epoch, target, secondary) in enumerate(data_loader):
            if i % reduce_num_batches == 0:
                data_epoch, target = data_epoch.to(device), target.to(device)
                __, __, __, mu = vae(data_epoch, target)
                mu_space.append(mu.cpu())
                example_labels.append(target.cpu())
                example_seconds.append(secondary.cpu())

    mu_space = torch.cat(mu_space, dim=0).numpy()
    example_labels = torch.cat(example_labels, dim=0).numpy()
    example_seconds = torch.cat(example_seconds, dim=0).numpy()
    # print("First Z value:", z_space[0])
    # print("First label value:", labels[0])
    # print("Z Space Shape:", z_space.shape)

    return mu_space, example_labels, example_seconds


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

def call_UMAP_3d(feature_set, feature_labels, k, min_dist=0.0, verbose=False):
    if verbose:
        print("Features:", feature_set.shape)
        print("Labels:", feature_labels.shape)

    reducer3d = umap.UMAP(n_neighbors=k, min_dist=min_dist, n_components=3,
                        verbose=verbose)  # n_neighbors=k, min_dist=min_dist)
    mapping3d = reducer3d.fit_transform(feature_set)

    feature_labels = label_encoder.inverse_transform(feature_labels)
    unique_labels, color_idx = np.unique(feature_labels, return_inverse=True)
    cmap = plt.get_cmap('viridis', len(unique_labels))
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    plot = ax.scatter(mapping3d[:,0], mapping3d[:,1], mapping3d[:,2], c=color_idx, cmap=cmap, alpha=0.5)

    if verbose:
        print("Unique Labels:", unique_labels)
    handles =[plt.Line2D([0], [0], marker='o', color=cmap(i), label=str(label), markersize=10) for i, label in enumerate(unique_labels)]
    # for label in unique_labels:
    #     handles.append(plt.Line2D([0], [0], marker='o', color='w', label=str(label), markersize=10))
    plt.legend(handles=handles, title='Classes', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    return plot

def predict_reconstruction(zTransistor, zOptim, vae, data_loader, verbose=False):
    vae.eval()
    for epoch in range(10): #number of epochs
        for inputs, targets in data_loader:
            inputs = torch.tensor(inputs, dtype=torch.float32).to(device)
            targets = torch.tensor(targets, dtype=torch.long).to(device)

            x_recon, z, logit, mu = vae(inputs, targets)
            zTransistor.zero_grad()
            zPrime = zTransistor(z)
            xPrime_recon = vae.decoder(zPrime)
            zLoss = mse_loss(xPrime_recon, targets)
            zLoss.backward()
            zOptim.step()
            wandb.log({"xPrime Loss": zLoss.item()})
    return zTransistor

# wandb.agent(sweep_id, function=train_linear)
# wandb.agent(sweep_id, function=train_MLP)
wandb.agent(sweep_id, function=train_VAE)