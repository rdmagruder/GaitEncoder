import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
import umap.umap_ as umap
import matplotlib.pyplot as plt


class LinearClassifier(nn.Module):
    def __init__(self, input_dim, classes):
        super(LinearClassifier, self).__init__()
        self.input_dim_flat = input_dim[0] * input_dim[1]
        self.fc = nn.Linear(self.input_dim_flat, classes)

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        scores = self.fc(x)
        return scores

class zClassifier(nn.Module):
    def __init__(self, input_dim, classes):
        super(zClassifier, self).__init__()
        self.fc = nn.Linear(input_dim, classes)

    def forward(self, x):
        scores = self.fc(x)
        return scores

class MLP(nn.Module):
    def __init__(self, input_dim,  classes, hidden_layers=[256, 128, 64], dropout=0.2, num_masked=0, timepoint_mask=0.2):
        super(MLP, self).__init__()
        self.num_masked = num_masked
        self.timepoint_mask = timepoint_mask
        self.percent_remaining_inputs = (1-timepoint_mask) * (1-num_masked)
        self.input_dim_flat = input_dim[0] * input_dim[1]
        num_layers = len(hidden_layers)
        for i in range(num_layers):
            if i == 0:
                setattr(self, f'fc{i}', nn.Linear(self.input_dim_flat, hidden_layers[i]))
            else:
                setattr(self, f'fc{i}', nn.Linear(hidden_layers[i-1], hidden_layers[i]))
            setattr(self, f'relu{i}', nn.ReLU())
            setattr(self, f'dropout{i}', nn.Dropout(dropout))
        setattr(self, f'fc{num_layers}', nn.Linear(hidden_layers[-1], classes))
        self.num_layers = num_layers
        self.hidden_layers = hidden_layers
        self.dropout = dropout

    def forward(self, x):
        if self.training:
            x = mask_joint_timeseries(x, num_masked=self.num_masked)
            x = mask_timepoints(x, self.timepoint_mask)

        x = x.reshape(x.shape[0], -1)
        for i in range(self.num_layers):
            x = getattr(self, f'fc{i}')(x)
            x = getattr(self, f'relu{i}')(x)
            x = getattr(self, f'dropout{i}')(x)
        scores = getattr(self, f'fc{self.num_layers}')(x)
        return scores

class VariationalEncoder(nn.Module):
    def __init__(self, input_dim, z_dims, classes, hidden_layers, dropout=0.2):
        super(VariationalEncoder, self).__init__()
        self.input_dim_flat = input_dim
        num_layers = len(hidden_layers)
        for i in range(num_layers):
            if i == 0:
                setattr(self, f'fc{i}', nn.Linear(self.input_dim_flat, hidden_layers[i]))
                setattr(self, f'layer_norm{i}', nn.LayerNorm(hidden_layers[i]))
            else:
                setattr(self, f'fc{i}', nn.Linear(hidden_layers[i-1], hidden_layers[i]))
                setattr(self, f'layer_norm{i}', nn.LayerNorm(hidden_layers[i]))
            setattr(self, f'dropout{i}', nn.Dropout(dropout))
        setattr(self, f'fc_mean', nn.Linear(hidden_layers[-1], z_dims))
        setattr(self, f'fc_var', nn.Linear(hidden_layers[-1], z_dims))
        setattr(self,f'fc_classify', nn.Linear(z_dims, classes))
        setattr(self,f'dropout_classify', nn.Dropout(0.2))
        self.num_layers = num_layers
        self.hidden_layers = hidden_layers
        self.dropout = dropout

        self.N = torch.distributions.Normal(0, 1)
        self.N.loc = self.N.loc.cuda() #This is to make sure the distribution is on the GPU
        self.N.scale = self.N.scale.cuda()
        self.kl = 0
        self.cross_entropy = 0
        self.zeros_tensor = torch.zeros(1).cuda()
        self.z_dims = z_dims

    def forward(self, x, y):
        x = x.reshape(x.shape[0], -1)
        for i in range(self.num_layers):
            x = getattr(self, f'fc{i}')(x)
            x = getattr(self, f'layer_norm{i}')(x)
            x = torch.relu(x)
            x = getattr(self, f'dropout{i}')(x)
        mu = getattr(self, f'fc_mean')(x)
        log_var = getattr(self, f'fc_var')(x)

        sigma = torch.exp(0.5 * log_var)
        epsilon = torch.randn_like(sigma).to(x.device)

        z = mu + sigma * epsilon

        self.kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / x.shape[0]

        logit = getattr(self, f'fc_classify')(mu)

        self.cross_entropy = torch.nn.functional.cross_entropy(logit, y)

        return z, logit, mu

class VariationalDecoder(nn.Module):
    def __init__(self, input_dim, z_dims, hidden_layers, dropout=0.2):
        super(VariationalDecoder, self).__init__()
        self.input_dim_flat = input_dim[0] * input_dim[1]
        self.input_dim = input_dim
        num_layers = len(hidden_layers)
        for i in range(num_layers):
            if i == 0:
                setattr(self, f'fc{i}', nn.Linear(z_dims, hidden_layers[i]))
                setattr(self, f'layer_norm{i}', nn.LayerNorm(hidden_layers[i]))
            else:
                setattr(self, f'fc{i}', nn.Linear(hidden_layers[i-1], hidden_layers[i]))
                setattr(self, f'layer_norm{i}', nn.LayerNorm(hidden_layers[i]))
            setattr(self, f'dropout{i}', nn.Dropout(dropout))
        setattr(self, f'fc{num_layers}', nn.Linear(hidden_layers[-1], self.input_dim_flat))
        self.num_layers = num_layers
        self.hidden_layers = hidden_layers
        self.dropout = dropout

    def forward(self, x):
        for i in range(self.num_layers):
            x = getattr(self, f'fc{i}')(x)
            x = getattr(self, f'layer_norm{i}')(x)
            x = torch.relu(x)
            x = getattr(self, f'dropout{i}')(x)
        x = getattr(self, f'fc{self.num_layers}')(x)
        x = x.reshape(-1, self.input_dim[0], self.input_dim[1])
        return x

class VariationalAutoEncoder(nn.Module):
    def __init__(self, input_dim, z_dims, classes, hidden_layers, dropout=0.2, num_masked=0, timepoint_mask=0.2):
        super(VariationalAutoEncoder, self).__init__()
        self.num_masked = num_masked
        self.timepoint_mask = timepoint_mask
        self.z_dims = z_dims
        self.percent_remaining_inputs = (1-timepoint_mask) * (1-num_masked)
        self.encoder = VariationalEncoder(input_dim, z_dims, classes, hidden_layers, dropout)
        self.decoder = VariationalDecoder(input_dim, z_dims, list(reversed(hidden_layers)), dropout)

    def forward(self, x, y):
        if self.training:
            x = mask_joint_timeseries(x, num_masked=self.num_masked)
            x = mask_timepoints(x, self.timepoint_mask)

        z, logit, mu = self.encoder(x, y)
        x_recon = self.decoder(z)
        return x_recon, z, logit, mu


class MultiVariateBiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, layers=1, dropout=0.2):
        super(MultiVariateBiLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = layers
        self.bilstm = nn.LSTM(input_dim, hidden_dim, num_layers=layers, dropout=dropout,
                            batch_first=True, bidirectional=True)

    def forward(self, x):
        lstm_out, _ = self.bilstm(x)
        return lstm_out

class TemporalVAE(nn.Module):
    def __init__(self, input_dim, z_dims, classes, hidden_layers, dropout=0.2, hidden_lstm=32, lstm_layers=1, lstm_dropout=0.2, num_masked=0, timepoint_mask=0.2):
        super(TemporalVAE, self).__init__()
        self.timepoint_mask = timepoint_mask
        self.num_masked = num_masked
        self.z_dims = z_dims
        self.percent_remaining_inputs = (1-timepoint_mask) * (1-num_masked)
        self.lstm = MultiVariateBiLSTM(input_dim[1], hidden_dim=hidden_lstm, layers=lstm_layers, dropout=lstm_dropout)
        self.encoder = VariationalEncoder([input_dim[0], hidden_lstm*2], z_dims, classes, hidden_layers, dropout)
        self.decoder = VariationalDecoder(input_dim, z_dims, list(reversed(hidden_layers)), dropout)

    def forward(self, x, y):

        if self.training:
            x = mask_joint_timeseries(x, num_masked=self.num_masked)
            x = mask_timepoints(x, self.timepoint_mask)

        x = torch.relu(self.lstm(x))
        z, logit, mu = self.encoder(x, y)
        x_recon = self.decoder(z)
        return x_recon, z, logit, mu

class FeatureConvolutionLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dropout):
        super(FeatureConvolutionLayer, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2, stride=1)
        self.relu = nn.ReLU()
        self.batch_norm = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)


    def forward(self, x):
        # print("Conv input shape:", x.shape)
        x = x.permute(0, 2, 1)
        x = self.conv(x) #convolve over the feature dimension
        x = self.batch_norm(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = x.permute(0, 2, 1)
        return x

class ConvTemporalVAE(nn.Module):
    def __init__(self, input_dim, z_dims, classes, hidden_layers, dropout=0.2, hidden_lstm=32, lstm_layers=1, lstm_dropout=0.2, conv_kernels=[3, 3, 3], extra_features=True, timepoint_mask=0.2, num_masked=0):
        super(ConvTemporalVAE, self).__init__()
        self.conv_kernels = conv_kernels
        self.features = input_dim[1]
        self.timepoint_mask = timepoint_mask
        self.num_masked = num_masked
        self.percent_remaining_inputs = (1-timepoint_mask) * (1-num_masked)
        if extra_features:
            for i, kernel in enumerate(conv_kernels):
                in_channels = self.features if i == 0 else self.features * (i + 1)
                out_channels = self.features * (i + 1)
                setattr(self, f'conv{i}', FeatureConvolutionLayer(in_channels, out_channels, kernel, dropout))
            self.lstm = MultiVariateBiLSTM(self.features*len(conv_kernels), hidden_dim=hidden_lstm, layers=lstm_layers, dropout=lstm_dropout)
            self.encoder = VariationalEncoder([input_dim[0], hidden_lstm*2+self.features], z_dims, classes, hidden_layers, dropout)
            self.decoder = VariationalDecoder(input_dim, z_dims, list(reversed(hidden_layers)), dropout)
        else:
            if len(conv_kernels) == 1:
                setattr(self, f'conv0', FeatureConvolutionLayer(self.features, self.features, conv_kernels[0], dropout))
            elif len(conv_kernels) == 2:
                setattr(self, f'conv0', FeatureConvolutionLayer(self.features, self.features*2, conv_kernels[0], dropout))
                setattr(self, f'conv1', FeatureConvolutionLayer(self.features*2, self.features, conv_kernels[1], dropout))
            elif len(conv_kernels) == 3:
                setattr(self, f'conv0', FeatureConvolutionLayer(self.features, self.features*2, conv_kernels[0], dropout))
                setattr(self, f'conv1', FeatureConvolutionLayer(self.features*2, self.features*2, conv_kernels[1], dropout))
                setattr(self, f'conv2', FeatureConvolutionLayer(self.features*2, self.features, conv_kernels[2], dropout))
            elif len(conv_kernels) == 4:
                setattr(self, f'conv0', FeatureConvolutionLayer(self.features, self.features*2, conv_kernels[0], dropout))
                setattr(self, f'conv1', FeatureConvolutionLayer(self.features*2, self.features*4, conv_kernels[1], dropout))
                setattr(self, f'conv2', FeatureConvolutionLayer(self.features*4, self.features*2, conv_kernels[2], dropout))
                setattr(self, f'conv3', FeatureConvolutionLayer(self.features*2, self.features, conv_kernels[3], dropout))
            self.lstm = MultiVariateBiLSTM(self.features, hidden_dim=hidden_lstm, layers=lstm_layers, dropout=lstm_dropout)
            self.encoder = VariationalEncoder([input_dim[0], hidden_lstm*2+self.features], z_dims, classes, hidden_layers, dropout)
            self.decoder = VariationalDecoder(input_dim, z_dims, list(reversed(hidden_layers)), dropout)
        self.dropout = dropout

    def forward(self, x, y):
        if self.training:
            x = mask_joint_timeseries(x, num_masked=self.num_masked)
            x = mask_timepoints(x, self.timepoint_mask)

        original_x = x.clone()

        # print("Input shape:", x.shape)
        for i, kernel in enumerate(self.conv_kernels):
            x = getattr(self, f'conv{i}')(x)

        # print("Conv output shape:", x.shape)
        x = torch.relu(self.lstm(x))
        # print("LSTM output shape:", x.shape)

        x = torch.cat((x, original_x), dim=2)

        z, logit, mu = self.encoder(x, y)
        # print("Encoder output shape:", z.shape)
        x_recon = self.decoder(z)
        return x_recon, z, logit, mu

def mask_joint_timeseries(x, num_masked):
    batch_size, time, features = x.shape
    masked_data = x.clone()
    for i in range(batch_size):
        # n_mask = torch.randint(0, num_masked+1, (1,)).item() #randomly choose HOW MANY time series to mask (i.e. averages half of num_masked)
        n_mask = num_masked # mask high percentage of time series
        if n_mask > 0:
            mask = torch.randperm(features)[:n_mask] #randomly choose WHICH time series to mask
            masked_data[i, :, mask] = 0
    return masked_data

def mask_timepoints(x, timepoint_mask):
    batch_size, time, features = x.shape
    masked_data = x.clone()
    for i in range(batch_size):
        mask = torch.randperm(time)[:int(timepoint_mask*time)] #randomly choose WHICH time points to mask
        masked_data[i, mask, :] = 0
    return masked_data


def evaluate_logit_classifier(model, loader_train, loader_validate, loader_testing, device, include_test=True):
    print("Evaluating Logit Classifier")
    model.eval()
    def evaluate_each_dataset(dataLoader, model):
        preds = []
        targets = []
        for i, (batch_data, target, __) in enumerate(dataLoader):
            batch_data, target = batch_data.to(device), target.to(device)
            logit = model(batch_data)
            pred_labels = torch.argmax(logit, dim=1)
            preds.append(pred_labels.cpu().numpy())
            targets.append(target.cpu().numpy())
        return f1_score(np.concatenate(targets), np.concatenate(preds), average='macro')

    train_f1 = evaluate_each_dataset(loader_train, model)
    val_f1 = evaluate_each_dataset(loader_validate, model)
    if include_test:
        test_f1 = evaluate_each_dataset(loader_testing, model)
        print(f"Train F1: {train_f1}, Val F1: {val_f1}, Test F1: {test_f1}")
    else:
        print(f"Train F1: {train_f1}, Val F1: {val_f1}")

def evaluate_vae_classifier(model, loader_train, loader_validate, loader_testing, device, include_test=True):
    print("Evaluating VAE Classifier")
    model.eval()
    def evaluate_each_dataset(dataLoader, test_model):
        preds = []
        targets = []
        for i, (batch_data, target, __) in enumerate(dataLoader):
            batch_data, target = batch_data.to(device), target.to(device)
            __, __, logit, __ = test_model(batch_data, target)
            pred_labels = torch.argmax(logit, dim=1)
            preds.append(pred_labels.cpu().numpy())
            targets.append(target.cpu().numpy())
        return f1_score(np.concatenate(targets), np.concatenate(preds), average='macro')

    train_f1 = evaluate_each_dataset(loader_train, model)
    val_f1 = evaluate_each_dataset(loader_validate, model)
    if include_test:
        test_f1 = evaluate_each_dataset(loader_testing, model)
        print(f"Train F1: {train_f1}, Val F1: {val_f1}, Test F1: {test_f1}")
    else:
        print(f"Train F1: {train_f1}, Val F1: {val_f1}")


class Z_to_Zprime(nn.Module):
    def __init__(self, z_dims, hidden_layers=[64, 64, 64], dropout=0.2):
        super(Z_to_Zprime, self).__init__()
        num_layers = len(hidden_layers)
        for i in range(num_layers):
            if i == 0:
                setattr(self, f'fc{i}', nn.Linear(z_dims, hidden_layers[i]))
            else:
                setattr(self, f'fc{i}', nn.Linear(hidden_layers[i - 1], hidden_layers[i]))
            setattr(self, f'dropout{i}', nn.Dropout(dropout))
        setattr(self, f'fc{num_layers}', nn.Linear(hidden_layers[-1], z_dims))
        self.num_layers = num_layers
        self.hidden_layers = hidden_layers
        self.dropout = dropout

    def forward(self, z):
        for i in range(self.num_layers):
            z = getattr(self, f'fc{i}')(z)
            z = torch.relu(z)
            z = getattr(self, f'dropout{i}')(z)
        z = getattr(self, f'fc{self.num_layers}')(z)
        return z

