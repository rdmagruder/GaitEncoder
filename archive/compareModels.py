import numpy as np
import umap.umap_ as umap
import seaborn as sns
from numba.core.cgutils import sizeof

from utilsDatasets import *
from utilsClassifiers import *
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder
from torch.nn.functional import mse_loss

# %% Define the dataset and data loaders
time_steps = 24
classes = 3
weight_decay = 1e-6
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: " + str(device))

batch_size = 64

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
metaData.fillna('NA', inplace=True)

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

dataset = BertauxDataset(data, labels_tensor, secondary_label=labels_tensor_secondary, meta_data=metaData, joint_names=chosen_angles)

loader, loader_val, loader_test = dataset.build_loaders(metaData,
                                                        split=[0.7, 0.2, 0.1],
                                                        batch_size=batch_size,
                                                        seed=42, group_by='patientId',
                                                        last_stride=False,
                                                        HOAvsHEA=False,
                                                        HOAvsTHA=False,
                                                        HEAvsTHA=False,)
# check the dimensions of a sample batch
# print(next(iter(loader))[0].shape)



train_avg_data = dataset.get_avg_data(mask=dataset.train_mask, joint_name='hip_flexion_ips')
val_avg_data = dataset.get_avg_data(mask=dataset.val_mask, joint_name='hip_flexion_ips')
test_avg_data = dataset.get_avg_data(mask=dataset.test_mask, joint_name='hip_flexion_ips')

train_avg_dataset = PrePostDataset(train_avg_data)
val_avg_dataset = PrePostDataset(val_avg_data)
test_avg_dataset = PrePostDataset(test_avg_data)

train_avg_loader = DataLoader(train_avg_dataset, batch_size=8, shuffle=True)
val_avg_loader = DataLoader(val_avg_dataset, batch_size=8, shuffle=False)
test_avg_loader = DataLoader(test_avg_dataset, batch_size=8, shuffle=False)


plot_class_distribution(loader, label_encoder,'Training Data', reduce_num_batches=1)
plot_class_distribution(loader_val, label_encoder,'Validation Data', reduce_num_batches=1)
plot_class_distribution(loader_test, label_encoder, 'Test Data', reduce_num_batches=1)
# %% Define epoch training loops

def train_epoch_logit(NN, loader_train, loader_validate, optimizer):  # simple epoch training loop
    NN.train()

    cumu_loss = 0

    train_preds = []
    train_targets = []
    for __, (data_epoch, target, __) in enumerate(loader_train):  # go through all the data, in chucks of batch_size
        data_epoch, target = data_epoch.to(device), target.to(device)

        optimizer.zero_grad()
        logit = NN(data_epoch)
        pred_labels = torch.argmax(logit, dim=1)
        train_preds.append(pred_labels.cpu().numpy())
        train_targets.append(target.cpu().numpy())

        loss = F.cross_entropy(logit, target)
        cumu_loss += loss.item()
        loss.backward()
        optimizer.step()
        train_f1 = f1_score(np.concatenate(train_targets), np.concatenate(train_preds), average='macro')

    train_f1 = f1_score(np.concatenate(train_targets), np.concatenate(train_preds), average='macro')

    NN.eval()
    with torch.no_grad():  # this temporarily shuts off gradients so you don't need to worry about model.eval() etc.
        val_loss_accum = 0
        total_correct = 0
        total_samples = 0

        val_preds = []
        val_targets = []
        for i, (batch_data, target, __) in enumerate(loader_validate):
            batch_data, target = batch_data.to(device), target.to(device)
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
    return cumu_loss / len(loader), train_f1, val_f1

def train_epoch_VAE(NN, loader_train, loader_validate, optimizer, scale_cache):  # simple epoch training loop
    NN.train()

    vae_B_value, vae_CE_value, vae_mse_value = scale_cache

    cumu_loss = 0

    train_preds = []
    train_targets = []
    for __, (data_epoch, target, __) in enumerate(loader_train):  # go through all the data, in chucks of batch_size
        data_epoch, target = data_epoch.to(device), target.to(device)

        optimizer.zero_grad()
        x_recon, z, logit, mu = NN(data_epoch, target)

        pred_labels = torch.argmax(logit, dim=1)
        train_preds.append(pred_labels.cpu().numpy())
        train_targets.append(target.cpu().numpy())

        loss_mse = F.mse_loss(x_recon, data_epoch) / (time_steps * num_sensors)  # mean squared error
        loss_rmse = torch.sqrt(loss_mse + 1e-8) * vae_mse_value
        loss_kl = NN.encoder.kl * vae_B_value
        loss_cross_entropy = NN.encoder.cross_entropy * vae_CE_value

        loss = loss_rmse + loss_kl + loss_cross_entropy
        cumu_loss += loss.item()
        loss.backward()
        optimizer.step()


    train_f1 = f1_score(np.concatenate(train_targets), np.concatenate(train_preds), average='macro')

    NN.eval()
    with torch.no_grad():  # this temporarily shuts off gradients so you don't need to worry about model.eval() etc.
        val_loss_accum = 0
        total_correct = 0
        total_samples = 0

        val_preds = []
        val_targets = []
        for i, (batch_data, target, __) in enumerate(loader_validate):
            batch_data, target = batch_data.to(device), target.to(device)
            x_recon, z, logit, mu = NN(batch_data, target)

            loss_mse = F.mse_loss(x_recon, batch_data) / (time_steps * num_sensors)  # mean squared error
            loss_rmse = torch.sqrt(loss_mse + 1e-8) * vae_mse_value
            loss_kl = NN.encoder.kl * vae_B_value
            loss_cross_entropy = NN.encoder.cross_entropy * vae_CE_value

            loss = loss_rmse + loss_kl + loss_cross_entropy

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
    return cumu_loss / len(loader), train_f1, val_f1

def predict_reconstruction(zTransistor, zOptim, vae, data_loader, verbose=False):
    vae.eval()
    for epoch in range(30): #number of epochs
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            # create fake class label tensor
            fake_labels = torch.zeros(targets.size(0), dtype=torch.long).to(device)

            x_recon, z, logit, mu = vae(inputs, fake_labels)
            zTransistor.zero_grad()
            zPrime = zTransistor(z)
            xPrime_recon = vae.decoder(zPrime)
            loss_mse = mse_loss(xPrime_recon, targets)/ (time_steps * num_sensors)
            zLoss = torch.sqrt(loss_mse + 1e-8)
            zLoss.backward()
            zOptim.step()
        if verbose:
            if (epoch+1) % 10 == 0:
                print(f"Epoch {epoch+1}, loss: {zLoss.item()}")
    return zTransistor

def get_mu_space(vae, data_loader):
    vae.eval()
    mu_space = []
    for inputs, targets, __ in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        # create fake class label tensor
        fake_labels = torch.zeros(targets.size(0), dtype=torch.long).to(device)

        x_recon, z, logit, mu = vae(inputs, fake_labels)
        mu_space.append(mu.cpu().numpy())
    return np.concatenate(mu_space)

def call_umap(data, labels, label_enc, n_neighbors=15, min_dist=0.1, n_components=2):
    umap_reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=n_components)
    umap_data = umap_reducer.fit_transform(data)
    labels = label_enc.inverse_transform(labels)
    sns.scatterplot(x=umap_data[:, 0], y=umap_data[:, 1], hue=labels, palette='viridis')
    plt.title('UMAP of latent space')
    plt.show()
# %% Train a linear classifier on the data

linear_optimizer = 'adam'
linear_learning_rate = 1e-4
linear_epochs = 30

linear_classifier = LinearClassifier(dataDim, classes).to(device)
linear_optimizer = build_optimizer(linear_classifier, linear_optimizer, linear_learning_rate, weight_decay)

linear_total_params = sum(p.numel() for p in linear_classifier.parameters() if p.requires_grad)

linear_val_loss_logger = []
linear_train_f1_logger = []
linear_val_f1_logger = []
for epoch in range(linear_epochs):
    avg_loss, train_f1_epoch, val_f1_epoch = train_epoch_logit(linear_classifier, loader, loader_val, linear_optimizer)
    linear_val_loss_logger.append(avg_loss)
    linear_train_f1_logger.append(train_f1_epoch)
    linear_val_f1_logger.append(val_f1_epoch)
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}, loss: {avg_loss}, train f1: {train_f1_epoch}, val f1: {val_f1_epoch}")
print("Linear classifier trained")

# %% Train an MLP on the data
mlp_optimizer = 'adam'
mlp_learning_rate = 1e-4
mlp_epochs = 30
mlp_hidden_layers = [256, 64]
mlp_dropout = 0.4
mlp_num_joint_masks = 0
mlp_timepoint_mask = 0.1

mlp_classifier = MLP(dataDim, classes, hidden_layers=mlp_hidden_layers, dropout=mlp_dropout,
                                 num_masked=mlp_num_joint_masks, timepoint_mask=mlp_timepoint_mask).to(device)
mlp_optimizer = build_optimizer(mlp_classifier, mlp_optimizer, mlp_learning_rate, weight_decay)

mlp_total_params = sum(p.numel() for p in mlp_classifier.parameters() if p.requires_grad)

mlp_val_loss_logger = []
mlp_train_f1_logger = []
mlp_val_f1_logger = []
for epoch in range(mlp_epochs):
    avg_loss, train_f1_epoch, val_f1_epoch = train_epoch_logit(mlp_classifier, loader, loader_val, mlp_optimizer)
    mlp_val_loss_logger.append(avg_loss)
    mlp_train_f1_logger.append(train_f1_epoch)
    mlp_val_f1_logger.append(val_f1_epoch)
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}, loss: {avg_loss}, train f1: {train_f1_epoch}, val f1: {val_f1_epoch}")
print("MLP classifier trained")

# %% Train a VAE on the data
vae_optimizer = 'adam'
vae_learning_rate = 5e-4
vae_epochs = 100
vae_hidden_layers = [128, 32]#[256, 128, 64]
vae_dropout = 0.4
vae_num_joint_masks = 0
vae_timepoint_mask = 0.99
vae_z_dim = 20

vae_B_value = 1
vae_CE_value = 1
vae_mse_value = 1

vae_scale_cache = vae_B_value, vae_CE_value, vae_mse_value

vae = VariationalAutoEncoder(dataDim, vae_z_dim, classes, hidden_layers=vae_hidden_layers, dropout=vae_dropout,
                             num_masked=vae_num_joint_masks, timepoint_mask=vae_timepoint_mask).to(device)
vae_optimizer = build_optimizer(vae, vae_optimizer, vae_learning_rate, weight_decay)

vae_total_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)

vae_val_loss_logger = []
vae_train_f1_logger = []
vae_val_f1_logger = []
for epoch in range(vae_epochs):
    avg_loss, train_f1_epoch, val_f1_epoch = train_epoch_VAE(vae, loader, loader_val, vae_optimizer, vae_scale_cache)
    vae_val_loss_logger.append(avg_loss)
    vae_train_f1_logger.append(train_f1_epoch)
    vae_val_f1_logger.append(val_f1_epoch)
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}, loss: {avg_loss}, train f1: {train_f1_epoch}, val f1: {val_f1_epoch}")
print("VAE trained")

evaluate_vae_classifier(vae, loader, loader_val, loader_test, device, True)


# %% Train a BiLSTM-VAE on the data
bilstm_vae_optimizer = 'adam'
bilstm_vae_learning_rate = 1e-4
bilstm_vae_epochs = 200
bilstm_vae_hidden_layers = [128, 32]
bilstm_vae_dropout = 0.4
bilstm_vae_num_joint_masks = 0
bilstm_vae_timepoint_mask = 0.1
bilstm_vae_z_dim = 20

bilstm_vae_B_value = 1
bilstm_vae_CE_value = 4
bilstm_vae_mse_value = 1

bilstm_vae_hidden_lstm_dim = 20
bilstm_vae_hidden_lstm_layers = 1
bilstm_vae_lstm_dropout = 0.4

bilstm_vae_scale_cache = bilstm_vae_B_value, bilstm_vae_CE_value, bilstm_vae_mse_value

bilstm_vae = TemporalVAE(dataDim, bilstm_vae_z_dim, classes, hidden_layers=bilstm_vae_hidden_layers, dropout=bilstm_vae_dropout,
                                num_masked=bilstm_vae_num_joint_masks, timepoint_mask=bilstm_vae_timepoint_mask,
                                hidden_lstm=bilstm_vae_hidden_lstm_dim, lstm_layers=bilstm_vae_hidden_lstm_layers,
                                lstm_dropout=bilstm_vae_lstm_dropout).to(device)
bilstm_vae_optimizer = build_optimizer(bilstm_vae, bilstm_vae_optimizer, bilstm_vae_learning_rate, weight_decay)

bilstm_vae_total_params = sum(p.numel() for p in bilstm_vae.parameters() if p.requires_grad)

bilstm_vae_val_loss_logger = []
bilstm_vae_train_f1_logger = []
bilstm_vae_val_f1_logger = []
for epoch in range(bilstm_vae_epochs):
    avg_loss, train_f1_epoch, val_f1_epoch = train_epoch_VAE(bilstm_vae, loader, loader_val, bilstm_vae_optimizer, bilstm_vae_scale_cache)
    bilstm_vae_val_loss_logger.append(avg_loss)
    bilstm_vae_train_f1_logger.append(train_f1_epoch)
    bilstm_vae_val_f1_logger.append(val_f1_epoch)
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}, loss: {avg_loss}, train f1: {train_f1_epoch}, val f1: {val_f1_epoch}")
print("BiLSTM-VAE trained")

# # %% Train a Convolutional VAE on the data

# conv_vae_optimizer = 'adam'
# conv_vae_learning_rate = 1e-5
# conv_vae_epochs = 20
# conv_vae_hidden_layers = [64]
# conv_vae_dropout = 0.4
# conv_vae_num_joint_masks = 0
# conv_vae_timepoint_mask = 0.2
# conv_vae_z_dim = 10
#
# conv_vae_B_value = 1
# conv_vae_CE_value = 1
# conv_vae_mse_value = 1
#
# conv_vae_hidden_lstm_dim = 32
# conv_vae_hidden_lstm_layers = 1
# conv_vae_lstm_dropout = 0.4
#
# conv_vae_kernels = [3, 5, 7]
#
# conv_vae_scale_cache = conv_vae_B_value, conv_vae_CE_value, conv_vae_mse_value
#
# conv_vae = ConvTemporalVAE(dataDim, conv_vae_z_dim, classes, hidden_layers=conv_vae_hidden_layers, dropout=conv_vae_dropout,
#                                 num_masked=conv_vae_num_joint_masks, timepoint_mask=conv_vae_timepoint_mask,
#                                 hidden_lstm=conv_vae_hidden_lstm_dim, lstm_layers=conv_vae_hidden_lstm_layers,
#                                 lstm_dropout=conv_vae_lstm_dropout, conv_kernels=conv_vae_kernels).to(device)
# conv_vae_optimizer = build_optimizer(conv_vae, conv_vae_optimizer, conv_vae_learning_rate, weight_decay)
#
# conv_vae_total_params = sum(p.numel() for p in conv_vae.parameters() if p.requires_grad)
#
# conv_vae_val_loss_logger = []
# conv_vae_train_f1_logger = []
# conv_vae_val_f1_logger = []
# for epoch in range(conv_vae_epochs):
#     avg_loss, train_f1_epoch, val_f1_epoch = train_epoch_VAE(conv_vae, loader, loader_val, conv_vae_optimizer, conv_vae_scale_cache)
#     conv_vae_val_loss_logger.append(avg_loss)
#     conv_vae_train_f1_logger.append(train_f1_epoch)
#     conv_vae_val_f1_logger.append(val_f1_epoch)
#     if (epoch + 1) % 10 == 0:
#         print(f"Epoch {epoch + 1}, loss: {avg_loss}, train f1: {train_f1_epoch}, val f1: {val_f1_epoch}")
# print("Convolutional VAE trained")

# %% Evaluate classifiers


evaluate_logit_classifier(linear_classifier, loader, loader_val, loader_test, device, True)
evaluate_logit_classifier(mlp_classifier, loader, loader_val, loader_test, device, True)
evaluate_vae_classifier(vae, loader, loader_val, loader_test, device, True)
evaluate_vae_classifier(bilstm_vae, loader, loader_val, loader_test, device, True)
# evaluate_vae_classifier(conv_vae, loader, loader_val, loader_test, device, False)

print(f"Size of Models: Linear: {linear_total_params}, MLP: {mlp_total_params}, VAE: {vae_total_params}, BiLSTM-VAE: {bilstm_vae_total_params}")#, Conv-VAE: {conv_vae_total_params}")


# %% Evaluate the average change in gait metrics due to surgery
rmse_train, rmse_val, rmse_test = [], [], []

surgery_effect = np.zeros(dataDim)
counter = 0
for patient in train_avg_data:
    if patient['patientId'].startswith('HEA'):
        continue

    counter += 1
    surgery_effect += (patient['post'] - patient['pre']).numpy()
surgery_effect /= counter

for patient in train_avg_data:
    if patient['patientId'].startswith('HEA'):
        continue
    predicted_change = patient['pre'] + surgery_effect
    true_change = patient['post']
    rmse_train.append(torch.sqrt(torch.mean((predicted_change - true_change) ** 2)))
for patient in val_avg_data:
    if patient['patientId'].startswith('HEA'):
        continue
    predicted_change = patient['pre'] + surgery_effect
    true_change = patient['post']
    rmse_val.append(torch.sqrt(torch.mean((predicted_change - true_change) ** 2)))
for patient in test_avg_data:
    if patient['patientId'].startswith('HEA'):
        continue
    predicted_change = patient['pre'] + surgery_effect
    true_change = patient['post']
    rmse_test.append(torch.sqrt(torch.mean((predicted_change - true_change) ** 2)))




# %% Predict the average change in gait metrics due to surgery
zTransistor = Z_to_Zprime(z_dims=bilstm_vae.z_dims, hidden_layers=[20]).to(device)
zTransistor_optimizer = torch.optim.Adam(zTransistor.parameters(), lr=1e-3)
zTransistor = predict_reconstruction(zTransistor, zTransistor_optimizer, bilstm_vae, train_avg_loader, verbose=True)
zTransistor.eval()

# %% Evaluate the average change in gait metrics due to surgery
z_rmse_train = []
z_rmse_val = []
z_rmse_test = []

for patient in train_avg_data:
    # Only test HOA patients
    if patient['patientId'].startswith('HEA'):
        continue

    pre_data = patient['pre'].unsqueeze(0)
    true_change = patient['post'].unsqueeze(0)
    pre_data = pre_data.to(device)
    true_change = true_change.to(device)

    fake_labels = torch.tensor(0).unsqueeze(0).to(device)

    pre_z, _, _ = bilstm_vae.encoder(pre_data, fake_labels)
    post_z = zTransistor(pre_z)
    predicted_change = bilstm_vae.decoder(post_z)
    z_rmse_train.append(torch.sqrt(torch.mean((predicted_change - true_change) ** 2)).item())

for patient in val_avg_data:
    if patient['patientId'].startswith('HEA'):
        continue
    pre_data = patient['pre'].unsqueeze(0)
    true_change = patient['post'].unsqueeze(0)
    pre_data = pre_data.to(device)
    true_change = true_change.to(device)

    fake_labels = torch.tensor(0).unsqueeze(0).to(device)

    pre_z, _, _ = bilstm_vae.encoder(pre_data, fake_labels)
    post_z = zTransistor(pre_z)
    predicted_change = bilstm_vae.decoder(post_z)
    z_rmse_val.append(torch.sqrt(torch.mean((predicted_change - true_change) ** 2)).item())

for patient in test_avg_data:
    if patient['patientId'].startswith('HEA'):
        continue
    pre_data = patient['pre'].unsqueeze(0)
    true_change = patient['post'].unsqueeze(0)
    pre_data = pre_data.to(device)
    true_change = true_change.to(device)

    fake_labels = torch.tensor(0).unsqueeze(0).to(device)

    pre_z, _, _ = bilstm_vae.encoder(pre_data, fake_labels)
    post_z = zTransistor(pre_z)
    predicted_change = bilstm_vae.decoder(post_z)
    z_rmse_test.append(torch.sqrt(torch.mean((predicted_change - true_change) ** 2)).item())

# %% Compare the average change in gait metrics due to surgery between the models
print(f"Surgical Average RMSE train: {np.mean(rmse_train):.4f} ± {(np.std(rmse_train)/np.sqrt(len(rmse_train))):.4f}") # mean and sem
print(f"Surgical Average RMSE val: {np.mean(rmse_val):.4f} ± {(np.std(rmse_val)/np.sqrt(len(rmse_val))):.4f}")
print(f"Surgical Average RMSE test: {np.mean(rmse_test):.4f} ± {(np.std(rmse_test)/np.sqrt(len(rmse_test))):.4f}")

print()

print(f"Predicted Average RMSE train: {np.mean(z_rmse_train):.4f} ± {(np.std(z_rmse_train)/np.sqrt(len(z_rmse_train))):.4f}") # mean and sem
print(f"Predicted Average RMSE val: {np.mean(z_rmse_val):.4f} ± {(np.std(z_rmse_val)/np.sqrt(len(z_rmse_val))):.4f}")
print(f"Predicted Average RMSE test: {np.mean(z_rmse_test):.4f} ± {(np.std(rmse_test)/np.sqrt(len(z_rmse_test))):.4f}")

# %% Test different timepoint masks with the VAE
vae_num_joint_masks = 0
vae_timepoint_mask_logger = []
vae_timepoint_mask_train_logger = []
vae_timepoint_mask_val_logger = []
vae_timepoint_mask_test_logger = []

vae_learning_rate = 5e-4

vae_CE_value = 10
vae_scale_cache = vae_B_value, vae_CE_value, vae_mse_value

for mask in np.linspace(0, 0.9, 10):
    vae_timepoint_mask = mask
    vae = VariationalAutoEncoder(dataDim, vae_z_dim, classes, hidden_layers=vae_hidden_layers, dropout=vae_dropout,
                                  num_masked=vae_num_joint_masks, timepoint_mask=vae_timepoint_mask).to(device)
    vae_optimizer = build_optimizer(vae, vae_optimizer, vae_learning_rate, weight_decay)

    vae_total_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)

    vae_val_loss_logger = []
    vae_train_f1_logger = []
    vae_val_f1_logger = []
    for epoch in range(vae_epochs):
        avg_loss, train_f1_epoch, val_f1_epoch = train_epoch_VAE(vae, loader, loader_val, vae_optimizer, vae_scale_cache)
        vae_val_loss_logger.append(avg_loss)
        vae_train_f1_logger.append(train_f1_epoch)
        vae_val_f1_logger.append(val_f1_epoch)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}, loss: {avg_loss}, train f1: {train_f1_epoch}, val f1: {val_f1_epoch}")
    print(f"VAE trained with timepoint mask: {mask}")

    vae_timepoint_mask_logger.append(mask)
    vae_timepoint_mask_train_logger.append(train_f1_epoch)
    vae_timepoint_mask_val_logger.append(val_f1_epoch)
    vae_timepoint_mask_test_logger.append(evaluate_vae_classifier(vae, loader, loader_val, loader_test, device, True))

# %% Plot the effect of the timepoint mask on the VAE
plt.figure()
plt.plot(vae_timepoint_mask_logger, vae_timepoint_mask_train_logger, label='Train F1')
plt.plot(vae_timepoint_mask_logger, vae_timepoint_mask_val_logger, label='Val F1')
plt.plot(vae_timepoint_mask_logger, vae_timepoint_mask_test_logger, label='Test F1')
plt.xlabel('Timepoint Mask')
plt.ylabel('F1 Score')
plt.legend()
plt.title('Effect of Timepoint Mask on VAE')
plt.show()

print("Timepoint Masks: " + str(vae_timepoint_mask_logger))
print(vae_timepoint_mask_test_logger)








