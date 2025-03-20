import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_layers, latent_dim, dropout=0.2):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(len(hidden_layers)):
            if i == 0:
                self.layers.append(nn.Linear(input_dim, hidden_layers[i]))
            else:
                self.layers.append(nn.Linear(hidden_layers[i-1], hidden_layers[i]))
            self.layers.append(nn.ReLU())  # Apply ReLU before normalization
            self.layers.append(nn.LayerNorm(hidden_layers[i]))
            self.layers.append(nn.Dropout(dropout))  # Dropout applied after LayerNorm

        self.fc_mu = nn.Linear(hidden_layers[-1], latent_dim)
        self.fc_log_var = nn.Linear(hidden_layers[-1], latent_dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)  # Sequentially apply each layer
        mu = self.fc_mu(x)
        log_var = self.fc_log_var(x)
        return mu, log_var

class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_layers, output_dim, dropout=0.2):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(len(hidden_layers)):
            if i == 0:
                self.layers.append(nn.Linear(latent_dim, hidden_layers[i]))
            else:
                self.layers.append(nn.Linear(hidden_layers[i-1], hidden_layers[i]))
            self.layers.append(nn.ReLU())  # Apply ReLU before normalization
            self.layers.append(nn.LayerNorm(hidden_layers[i]))
            self.layers.append(nn.Dropout(dropout))  # Dropout after LayerNorm

        self.fc_out = nn.Linear(hidden_layers[-1], output_dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)  # Sequentially apply each layer
        x = self.fc_out(x)
        return x


class VariationalAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_layers, z_dims, dropout=0.2, num_masked=0, timepoint_mask=0, c_gs=1, use_gs_regressor=False):
        super(VariationalAutoEncoder, self).__init__()
        self.encoder = Encoder(input_dim, hidden_layers, z_dims, dropout)
        self.decoder = Decoder(z_dims, list(reversed(hidden_layers)), input_dim, dropout)
        self.num_masked = num_masked
        self.timepoint_mask = timepoint_mask
        self.c_gs = c_gs
        self.gait_speed_regressor = nn.Linear(z_dims, 1)
        self.use_gs_regressor = use_gs_regressor

    def reparameterization(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        if self.training:
            x = mask_joint_timeseries(x, num_masked=self.num_masked)
            x = mask_timepoints(x, timepoint_mask=self.timepoint_mask)

        x = x.view(x.shape[0], -1)
        mu, log_var = self.encoder(x)
        z = self.reparameterization(mu, log_var)
        x_recon = self.decoder(z)

        # Gait speed distance
        norm_z_distance = torch.norm(mu, p=2, dim=1) / torch.sqrt(torch.tensor(mu.shape[1], device=mu.device, dtype=mu.dtype))

        if self.use_gs_regressor:
            pred_gait_speed = self.gait_speed_regressor(mu).squeeze(-1)
        else:
            pred_gait_speed = self.c_gs / (norm_z_distance + 1e-8)

        return x_recon, z, mu, log_var, pred_gait_speed

class BiLSTM_VariationalAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_layers, z_dims, lstm_dim, dropout=0.2, num_masked=0, timepoint_mask=0, c_gs=1, use_gs_regressor=False):
        super(BiLSTM_VariationalAutoEncoder, self).__init__()
        self.lstm = nn.LSTM(input_dim//24, lstm_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.encoder = Encoder(int(lstm_dim*48), hidden_layers, z_dims, dropout)
        self.decoder = Decoder(z_dims, list(reversed(hidden_layers)), input_dim, dropout)
        self.num_masked = num_masked
        self.timepoint_mask = timepoint_mask
        self.c_gs = c_gs
        self.gait_speed_regressor = nn.Linear(z_dims, 1)
        self.use_gs_regressor = use_gs_regressor

    def reparameterization(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        if self.training:
            x = mask_joint_timeseries(x, num_masked=self.num_masked)
            x = mask_timepoints(x, timepoint_mask=self.timepoint_mask)

        x, _ = self.lstm(x)

        x = x.contiguous().view(x.shape[0], -1)
        mu, log_var = self.encoder(x)
        z = self.reparameterization(mu, log_var)
        x_recon = self.decoder(z)

        # Gait speed distance
        norm_z_distance = torch.norm(mu, p=2, dim=1) / torch.sqrt(torch.tensor(mu.shape[1], device=mu.device, dtype=mu.dtype))

        if self.use_gs_regressor:
            pred_gait_speed = self.gait_speed_regressor(mu).squeeze(-1)
        else:
            pred_gait_speed = self.c_gs / (norm_z_distance + 1e-8)

        return x_recon, z, mu, log_var, pred_gait_speed

def GS_loss(pred_gait_speed, gait_speed):#L2 loss
    return torch.mean((pred_gait_speed - gait_speed)**2)

def KL_divergence(mu, log_var):
    # Can be normalized or not to batch size, not sure what's better
    return -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / mu.numel()


def Recon_loss_old(x_recon, x, loss_type="MSE"):
    mask = torch.ones_like(x)
    variance_per_joint = torch.var(x, dim=(0,1), keepdim=True)
    locked_mask = variance_per_joint < 1e-6
    mask = mask * ~locked_mask

    masked_elements = mask.sum()
    if masked_elements == 0:
        masked_elements = 1

    if loss_type == "MAE":
        loss = torch.sum(torch.abs(x_recon - x) * mask) / masked_elements  # Mean Absolute Error
    elif loss_type == "RMSE":
        loss = torch.sqrt(torch.sum((x_recon - x) ** 2 * mask) / masked_elements)  # Root Mean Squared Error
    else:  # Default to MSE
        loss = torch.sum((x_recon - x) ** 2 * mask) / masked_elements  # Mean Squared Error

    return loss

def Recon_loss(x_recon, x, loss_type="MSE"): # About 40% faster than the old version
    mask = torch.var(x, dim=(0,1), keepdim=True) >= 1e-6  # Compute mask directly
    masked_elements = mask.sum().clamp(min=1)  # Avoid zero division

    diff = (x_recon - x) * mask  # Apply mask once
    if loss_type == "MAE":
        loss = torch.sum(diff.abs()) / masked_elements
    elif loss_type == "RMSE":
        loss = torch.sqrt(torch.sum(diff ** 2) / masked_elements)
    else:  # MSE
        loss = torch.sum(diff ** 2) / masked_elements

    return loss

def loss_function(x_recon, x, mu, log_var, pred_gait_speed, gait_speed, cache = (1, 1, 1, "MAE")):
    alpha, beta, gamma, loss_type = cache

    recon_loss = Recon_loss(x_recon, x, loss_type=loss_type)
    kl_loss = KL_divergence(mu, log_var)
    gs_loss = GS_loss(pred_gait_speed, gait_speed)

    updated_cache = (recon_loss, kl_loss, gs_loss)

    return alpha*recon_loss + beta*kl_loss + gamma*gs_loss, updated_cache

def mask_joint_timeseries(x, num_masked):
    batch_size, time, features = x.shape
    masked_data = x.clone()
    for i in range(batch_size):
        # n_mask = torch.randint(0, num_masked+1, (1,)).item() #randomly choose HOW MANY time series to mask
        n_mask = num_masked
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

def plot_losses(training_loss, validation_loss, test_loss=None, title="Training and Validation Loss Over Epochs"):
    epochs = np.arange(1, len(training_loss) + 1)
    sns.set_theme(style="whitegrid", context="talk")
    plt.figure(figsize=(10, 6))

    colors = ['#498467', '#52b788', '#b2d3a8']

    sns.lineplot(x=epochs, y=training_loss, label="Training Loss", color=colors[0], linewidth=2)
    sns.lineplot(x=epochs, y=validation_loss, label="Validation Loss", color=colors[1], linewidth=2)
    if test_loss is not None:
        sns.lineplot(x=epochs, y=test_loss, label="Test Loss", color=colors[2], linewidth=2)

    plt.title(title, fontsize=16, weight="bold")
    plt.xlabel("Epochs", fontsize=14)
    plt.ylabel("Loss", fontsize=14)

    plt.legend(title="Loss Type", fontsize=12, title_fontsize=12, loc="upper right")
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    sns.despine(trim=True)
    plt.tight_layout()
    plt.show()

    # Optionally save as a high-resolution figure
    # plt.savefig("loss_plot.png", dpi=300, bbox_inches="tight")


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
