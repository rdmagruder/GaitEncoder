import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class LinearClassifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearClassifier, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.fc(x)

class NonLinearClassifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(NonLinearClassifier, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 8),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(8, output_dim)
        )

    def forward(self, x):
        return self.model(x)

class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_layers, latent_dim, dropout=0.2):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList()
        for i in range(len(hidden_layers)):
            if i == 0:
                self.layers.append(nn.Linear(input_dim, hidden_layers[i]))
            else:
                self.layers.append(nn.Linear(hidden_layers[i-1], hidden_layers[i]))
            self.layers.append(nn.LayerNorm(hidden_layers[i]))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout))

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
            self.layers.append(nn.LayerNorm(hidden_layers[i]))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout))  # Dropout after LayerNorm

        self.fc_out = nn.Linear(hidden_layers[-1], output_dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)  # Sequentially apply each layer
        x = self.fc_out(x)
        return x


class VariationalAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_layers, z_dims, dropout=0.2, num_masked=0, timepoint_mask=0, c_gs=1, use_gs_regressor=True, normalize=(0, 1)):
        super(VariationalAutoEncoder, self).__init__()
        self.encoder = Encoder(input_dim, hidden_layers, z_dims, dropout)
        self.decoder = Decoder(z_dims, list(reversed(hidden_layers)), input_dim, dropout)
        self.num_masked = num_masked
        self.timepoint_mask = timepoint_mask
        self.c_gs = c_gs
        self.gait_speed_regressor = nn.Linear(z_dims, 1)
        self.use_gs_regressor = use_gs_regressor
        self.normalize_mean = normalize[0]
        self.normalize_std = normalize[1]

    def reparameterization(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, use_reparam=True):
        if self.training:
            x = mask_joint_timeseries(x, num_masked=self.num_masked)
            x = mask_timepoints(x, timepoint_mask=self.timepoint_mask)

        # Normalization
        x = (x - self.normalize_mean) / self.normalize_std

        x = x.view(x.shape[0], -1)
        mu, log_var = self.encoder(x)

        if use_reparam:
            z = self.reparameterization(mu, log_var)
        else:
            z = mu

        x_recon = self.decoder(z)
        x_recon = x_recon.view(x.shape[0], 24, -1)

        # Un-normalization
        x_recon = x_recon * self.normalize_std + self.normalize_mean

        # Gait speed distance
        norm_z_distance = torch.norm(mu, p=2, dim=1) / torch.sqrt(torch.tensor(mu.shape[1], device=mu.device, dtype=mu.dtype))

        if self.use_gs_regressor:
            pred_gait_speed = self.gait_speed_regressor(mu).squeeze(-1)
        else:
            pred_gait_speed = self.c_gs / (norm_z_distance + 1e-8)

        return x_recon, z, mu, log_var, pred_gait_speed

class Transformer_VariationalAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_layers, z_dims, transformer_dim, num_heads, num_layers, dropout=0.2,
                 num_masked=0, timepoint_mask=0, c_gs=1, use_gs_regressor=True, normalize=(0, 1)):
        super(Transformer_VariationalAutoEncoder, self).__init__()

        self.num_masked = num_masked
        self.timepoint_mask = timepoint_mask
        self.c_gs = c_gs
        self.use_gs_regressor = use_gs_regressor

        self.input_proj = nn.Linear(input_dim // 24, transformer_dim)

        encoder_layers = nn.TransformerEncoderLayer(d_model=transformer_dim, nhead=num_heads,
                                                    dim_feedforward=4 * transformer_dim, dropout=dropout,
                                                    batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        self.pos_embedding = nn.Parameter(torch.randn(1, 24, transformer_dim))

        self.encoder = Encoder(transformer_dim * 24, hidden_layers, z_dims, dropout)
        self.decoder = Decoder(z_dims, list(reversed(hidden_layers)), input_dim, dropout)

        self.gait_speed_regressor = nn.Linear(z_dims, 1)

        self.normalize_mean = normalize[0]
        self.normalize_std = normalize[1]

    def reparameterization(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, use_reparam=True):
        if self.training:
            x = mask_joint_timeseries(x, num_masked=self.num_masked)
            x = mask_timepoints(x, timepoint_mask=self.timepoint_mask)

        # Normalization
        x = (x - self.normalize_mean) / self.normalize_std

        x = self.input_proj(x) + self.pos_embedding  # Project input to transformer dimension and add positional embedding
        x = self.transformer_encoder(x)
        x = x.contiguous().view(x.shape[0], -1)

        mu, log_var = self.encoder(x)
        if use_reparam:
            z = self.reparameterization(mu, log_var)
        else:
            z = mu
        x_recon = self.decoder(z)

        x_recon = x_recon.view(x.shape[0], 24, -1)
        # Un-normalization
        x_recon = x_recon * self.normalize_std + self.normalize_mean

        norm_z_distance = torch.norm(mu, p=2, dim=1) / torch.sqrt(
            torch.tensor(mu.shape[1], device=mu.device, dtype=mu.dtype))

        if self.use_gs_regressor:
            pred_gait_speed = self.gait_speed_regressor(mu).squeeze(-1)
        else:
            pred_gait_speed = self.c_gs / (norm_z_distance + 1e-8)

        return x_recon, z, mu, log_var, pred_gait_speed


class BiLSTM_VariationalAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_layers, z_dims, lstm_dim, num_layers, dropout=0.2, num_masked=0, timepoint_mask=0, c_gs=1, use_gs_regressor=False, use_reparam=True):
        super(BiLSTM_VariationalAutoEncoder, self).__init__()
        self.lstm = nn.LSTM(input_dim//24, lstm_dim, num_layers=num_layers, batch_first=True, bidirectional=True)
        self.encoder = Encoder(int(lstm_dim*48), hidden_layers, z_dims, dropout)
        self.decoder = Decoder(z_dims, list(reversed(hidden_layers)), input_dim, dropout)
        self.num_masked = num_masked
        self.timepoint_mask = timepoint_mask
        self.c_gs = c_gs
        self.gait_speed_regressor = nn.Linear(z_dims, 1)
        self.use_gs_regressor = use_gs_regressor
        self.use_reparam = use_reparam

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
        if self.use_reparam:
            z = self.reparameterization(mu, log_var)
        else:
            z = mu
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

def Recon_loss(x_recon, x, mask, loss_type="MSE"): # About 40% faster than the old version
    masked_elements = mask.sum().clamp(min=1) * x.shape[1]  # Number of elements in the mask
    diff = (x_recon - x) * mask.unsqueeze(1)  # Apply mask

    # # joints 5, 6, and 7 should be scaled 10x
    # diff[:, :, 5:6] *= 10
    # diff[:, :, 6:8] *= 1000

    if loss_type == "MAE":
        loss = torch.sum(diff.abs()) / masked_elements
    elif loss_type == "RMSE":
        loss = torch.sqrt(torch.sum(diff ** 2) / masked_elements)
    else:  # MSE
        loss = torch.sum(diff ** 2) / masked_elements

    return loss

def loss_function(x_recon, x, mu, log_var, pred_gait_speed, gait_speed, mask, cache = (1, 1, 1, "MAE")):
    alpha, beta, gamma, loss_type = cache

    recon_loss = Recon_loss(x_recon, x, mask, loss_type=loss_type)
    kl_loss = KL_divergence(mu, log_var)
    gs_loss = GS_loss(pred_gait_speed, gait_speed)

    updated_cache = (recon_loss, kl_loss, gs_loss)

    return alpha*recon_loss + beta*kl_loss + gamma*gs_loss, updated_cache

def loss_function_with_classification(x_recon, x, mu, log_var, pred_gait_speed, gait_speed, class_logits, true_labels, mask, cache=(1, 1, 1, 1, "MAE")):
    """
    Extended VAE loss function that includes classification loss.

    Parameters:
        x_recon: reconstructed input
        x: original input
        mu, log_var: latent variables
        pred_gait_speed: gait speed prediction from mu
        gait_speed: actual gait speed
        class_logits: output of classifier from mu
        true_labels: true class labels (LongTensor)
        mask: input mask
        cache: (alpha, beta, gamma, delta, loss_type)
            alpha: weight for reconstruction loss
            beta: weight for KL divergence
            gamma: weight for gait speed loss
            delta: weight for classification loss
            loss_type: "MAE", "MSE", or "RMSE"

    Returns:
        total loss, (recon_loss, kl_loss, gs_loss, class_loss)
    """
    alpha, beta, gamma, delta, loss_type = cache

    recon_loss = Recon_loss(x_recon, x, mask, loss_type=loss_type)
    kl_loss = KL_divergence(mu, log_var)
    gs_loss = GS_loss(pred_gait_speed, gait_speed)
    class_loss = F.cross_entropy(class_logits, true_labels)

    updated_cache = (recon_loss, kl_loss, gs_loss, class_loss)

    total_loss = (
        alpha * recon_loss +
        beta * kl_loss +
        gamma * gs_loss +
        delta * class_loss
    )

    return total_loss, updated_cache

def mask_joint_timeseries(x, num_masked):
    batch_size, time, features = x.shape
    if num_masked == 0:
        return x  # No masking needed

    # Create mask indices for the whole batch at once
    mask_indices = torch.randint(0, features, (batch_size, num_masked), device=x.device)

    # Create a mask tensor (default: all ones, set selected features to zero)
    mask = torch.ones_like(x)
    batch_idx = torch.arange(batch_size, device=x.device).repeat_interleave(num_masked)

    # Apply masking in a vectorized way
    mask[batch_idx, :, mask_indices.view(-1)] = 0  # Zero out selected features across all time steps

    return x * mask  # Apply the mask directly to the input


def mask_timepoints(x, timepoint_mask):
    batch_size, time, features = x.shape
    num_masked_timepoints = int(timepoint_mask * time)

    if num_masked_timepoints == 0:
        return x  # No masking needed

    # Create mask indices for the whole batch at once
    mask_indices = torch.randint(0, time, (batch_size, num_masked_timepoints), device=x.device)

    # Create a mask tensor (default: all ones, set selected timepoints to zero)
    mask = torch.ones_like(x)
    batch_idx = torch.arange(batch_size, device=x.device).repeat_interleave(num_masked_timepoints)

    # Apply masking in a vectorized way
    mask[batch_idx, mask_indices.view(-1), :] = 0  # Zero out selected time points across all features

    return x * mask  # Apply the mask directly to the input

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

# Define a function to plot recon, kl and gs loss from a loss_dict
def plot_loss_dict(loss_dict, title="Losses Over Epochs"):
    epochs = np.arange(1, len(loss_dict['recon_loss']) + 1)
    sns.set_theme(style="whitegrid", context="talk")
    plt.figure(figsize=(10, 6))

    colors = ['#8c1c13', '#7c9eb2', '#735751']

    sns.lineplot(x=epochs, y=loss_dict['recon_loss'], label="Reconstruction Loss", color=colors[0], linewidth=2)
    sns.lineplot(x=epochs, y=loss_dict['kl_loss'], label="KL Divergence Loss", color=colors[1], linewidth=2)
    sns.lineplot(x=epochs, y=loss_dict['gs_loss'], label="Gait Speed Loss", color=colors[2], linewidth=2)

    plt.title(title, fontsize=16, weight="bold")
    plt.xlabel("Epochs", fontsize=14)
    plt.ylabel("Loss", fontsize=14)

    plt.legend(title="Loss Type", fontsize=12, title_fontsize=12, loc="upper right")
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # sns.despine(trim=True)
    plt.tight_layout()
    plt.show()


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


class TemporalConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dropout=0.2):
        super(TemporalConvBlock, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding=kernel_size // 2)
        self.norm = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = F.relu(x)
        return self.dropout(x)


class TC_Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, z_dims, dropout):
        super(TC_Encoder, self).__init__()
        layers = []
        in_channels = input_dim
        for h_dim in hidden_dims:
            layers.append(TemporalConvBlock(in_channels, h_dim, dropout=dropout))
            in_channels = h_dim

        self.conv_layers = nn.Sequential(*layers)
        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(hidden_dims[-1] * 24, z_dims)  # Assuming 24 timepoints
        self.fc_log_var = nn.Linear(hidden_dims[-1] * 24, z_dims)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # Change (batch, timepoints, joints) -> (batch, joints, timepoints)
        x = self.conv_layers(x)
        x = self.flatten(x)
        mu = self.fc_mu(x)
        log_var = self.fc_log_var(x)
        return mu, log_var


class TC_Decoder(nn.Module):
    def __init__(self, z_dims, hidden_dims, output_dim, dropout):
        super(TC_Decoder, self).__init__()
        self.fc = nn.Linear(z_dims, hidden_dims[0] * 24)

        layers = []
        for i in range(len(hidden_dims) - 1):
            layers.append(TemporalConvBlock(hidden_dims[i], hidden_dims[i + 1], dropout=dropout))

        self.conv_layers = nn.Sequential(*layers)
        self.output_layer = nn.Conv1d(hidden_dims[-1], output_dim, kernel_size=3, padding=1)

    def forward(self, z):
        x = self.fc(z).view(z.shape[0], -1, 24)
        x = self.conv_layers(x)
        x = self.output_layer(x)
        return x.permute(0, 2, 1)  # Change back to (batch, timepoints, joints)


class TemporalConvAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_layers, z_dims, dropout=0.2, c_gs=1, use_gs_regressor=False, num_masked=0, timepoint_mask=0,kernel_size=3, stride=1):
        super(TemporalConvAutoencoder, self).__init__()
        self.encoder = TC_Encoder(input_dim, hidden_layers, z_dims, dropout)
        self.decoder = TC_Decoder(z_dims, list(reversed(hidden_layers)), input_dim, dropout)
        self.c_gs = c_gs
        self.use_gs_regressor = use_gs_regressor
        self.gait_speed_regressor = nn.Linear(z_dims, 1)
        self.num_masked = num_masked
        self.timepoint_mask = timepoint_mask

    def reparameterization(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        if self.training:
            x = mask_joint_timeseries(x, num_masked=0)
            x = mask_timepoints(x, timepoint_mask=0)
        mu, log_var = self.encoder(x)
        z = self.reparameterization(mu, log_var)
        x_recon = self.decoder(z)

        norm_z_distance = torch.norm(mu, p=2, dim=1) / torch.sqrt(
            torch.tensor(mu.shape[1], device=mu.device, dtype=mu.dtype))

        if self.use_gs_regressor:
            pred_gait_speed = self.gait_speed_regressor(mu).squeeze(-1)
        else:
            pred_gait_speed = self.c_gs / (norm_z_distance + 1e-8)

        return x_recon, z, mu, log_var, pred_gait_speed


class VariationalAutoEncoder_2head(nn.Module):
    def __init__(self, input_dim, hidden_layers, z_dims, dropout=0.2, num_masked=0, timepoint_mask=0, c_gs=1, use_gs_regressor=True, normalize=(0, 1)):
        super(VariationalAutoEncoder_2head, self).__init__()
        self.encoder = Encoder(input_dim, hidden_layers, z_dims, dropout)
        self.decoder = Decoder(z_dims, list(reversed(hidden_layers)), input_dim, dropout)
        self.num_masked = num_masked
        self.timepoint_mask = timepoint_mask
        self.c_gs = c_gs
        self.gait_speed_regressor = nn.Linear(z_dims, 1)
        self.dampening_regressor = nn.Linear(z_dims, 1)
        self.use_gs_regressor = use_gs_regressor
        self.normalize_mean = normalize[0]
        self.normalize_std = normalize[1]

    def reparameterization(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, use_reparam=True):
        if self.training:
            x = mask_joint_timeseries(x, num_masked=self.num_masked)
            x = mask_timepoints(x, timepoint_mask=self.timepoint_mask)

        # Normalization
        x = (x - self.normalize_mean) / self.normalize_std

        x = x.view(x.shape[0], -1)
        mu, log_var = self.encoder(x)

        if use_reparam:
            z = self.reparameterization(mu, log_var)
        else:
            z = mu

        x_recon = self.decoder(z)
        x_recon = x_recon.view(x.shape[0], 24, -1)

        # Un-normalization
        x_recon = x_recon * self.normalize_std + self.normalize_mean

        # Gait speed distance
        norm_z_distance = torch.norm(mu, p=2, dim=1) / torch.sqrt(torch.tensor(mu.shape[1], device=mu.device, dtype=mu.dtype))

        if self.use_gs_regressor:
            pred_gait_speed = self.gait_speed_regressor(mu).squeeze(-1)
        else:
            pred_gait_speed = self.c_gs / (norm_z_distance + 1e-8)

        pred_damp = self.dampening_regressor(mu).squeeze(-1)

        return x_recon, z, mu, log_var, pred_gait_speed, pred_damp


def loss_function_2head(x_recon, x, mu, log_var,
                  pred_main, target_main,
                  pred_damp=None, target_damp=None,
                  mask=None, cache=(1, 1, 1, "MAE")):
    """
    cache:
      4-tuple: (alpha, beta, gamma_main, loss_type), gamma_damp=0
      5-tuple: (alpha, beta, gamma_main, gamma_damp, loss_type)
    """
    if len(cache) == 4:
        alpha, beta, gamma_main, loss_type = cache
        gamma_damp = 0.0
    else:
        alpha, beta, gamma_main, gamma_damp, loss_type = cache

    recon_loss = Recon_loss(x_recon, x, mask, loss_type=loss_type)
    kl_loss = KL_divergence(mu, log_var)
    main_loss = GS_loss(pred_main, target_main)

    # NEW: dampening loss
    damp_loss = recon_loss.new_tensor(0.0)
    if (pred_damp is not None) and (target_damp is not None) and gamma_damp != 0:
        damp_loss = GS_loss(pred_damp, target_damp)

    total = (alpha * recon_loss +
             beta  * kl_loss +
             gamma_main * main_loss +
             gamma_damp * damp_loss)

    updated_cache = (recon_loss, kl_loss, main_loss, damp_loss)
    return total, updated_cache