import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

def get_top_15_eigenvectors(data_loader):
    all_data = []
    for batch in data_loader:
        all_data.append(batch)
    all_data = torch.cat(all_data, dim=0)

    # Perform SVD
    U, S, V = torch.svd(all_data)

    # Get the top 15 eigenvectors
    top_15_eigenvectors = V[:, :15]

    return top_15_eigenvectors

def reconstruct_time_series(eigenvectors, data_loader):
    all_data = []
    for batch in data_loader:
        all_data.append(batch)
    all_data = torch.cat(all_data, dim=0)

    # Project data onto the top 15 eigenvectors
    projected_data = torch.matmul(all_data, eigenvectors)

    # Reconstruct the data
    reconstructed_data = torch.matmul(projected_data, eigenvectors.t())

    return reconstructed_data

def calculate_mae(original_data, reconstructed_data):
    mae = F.l1_loss(original_data, reconstructed_data, reduction='mean')
    return mae.item()

# Example usage
if __name__ == "__main__":
    # Assuming train_loader, val_loader, and test_loader are defined
    train_loader = DataLoader(...)  # Define your DataLoader
    val_loader = DataLoader(...)    # Define your DataLoader
    test_loader = DataLoader(...)   # Define your DataLoader

    # Get the top 15 eigenvectors from the training data
    top_15_eigenvectors = get_top_15_eigenvectors(train_loader)

    # Reconstruct the time series for training, validation, and test sets
    train_reconstructed = reconstruct_time_series(top_15_eigenvectors, train_loader)
    val_reconstructed = reconstruct_time_series(top_15_eigenvectors, val_loader)
    test_reconstructed = reconstruct_time_series(top_15_eigenvectors, test_loader)

    # Calculate MAE for training, validation, and test sets
    train_mae = calculate_mae(torch.cat([batch for batch in train_loader], dim=0), train_reconstructed)
    val_mae = calculate_mae(torch.cat([batch for batch in val_loader], dim=0), val_reconstructed)
    test_mae = calculate_mae(torch.cat([batch for batch in test_loader], dim=0), test_reconstructed)

    print(f"Training MAE: {train_mae}")
    print(f"Validation MAE: {val_mae}")
    print(f"Test MAE: {test_mae}")