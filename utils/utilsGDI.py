import torch
import torch.nn.functional as F

def get_top_eigenvectors(data_loader, all_joints, desired_joints, num_vectors=15):
    joint_indices = [all_joints.index(joint) for joint in desired_joints]  # Get indices of desired joints

    all_data = []
    for batch in data_loader:
        batch_data = batch["features"]  # Shape: (batch_size, timesteps, nJoints)
        batch_data = batch_data[:, :, joint_indices]  # Select only the desired joints
        batch_data = batch_data.reshape(batch_data.shape[0], -1)  # Flatten to (batch_size, timesteps * selected_joints)
        all_data.append(batch_data)

    G = torch.cat(all_data, dim=0).T  # Shape: (features, N_strides), where features = timesteps * selected_joints

    # Perform SVD
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)  # Vh is (N_strides, N_strides)

    # Get the top 15 eigenvectors (right singular vectors)
    gait_components = U[:, :num_vectors]  # Shape: (features, 15)
    singular_values = S[:num_vectors]  # Shape: (15,)
    return gait_components, singular_values

def reconstruct_time_series(components, data_loader, all_joints, desired_joints):
    joint_indices = [all_joints.index(joint) for joint in desired_joints]

    original_data = []
    processed_data = []
    for batch in data_loader:
        batch_data = batch["features"]
        batch_data = batch_data[:, :, joint_indices]  # Select desired joints
        original_data.append(batch_data)

        batch_data = batch_data.reshape(batch_data.shape[0], -1)  # Flatten
        processed_data.append(batch_data)

    all_data = torch.cat(processed_data, dim=0)


    # Project data onto the top 15 eigenvectors
    projected_data = torch.matmul(all_data, components)  # Shape: (N_strides, 15)

    # Reconstruct the data
    reconstructed_data = torch.matmul(projected_data, components.T)

    # Reshape the data back to the original shape
    reconstructed_data = reconstructed_data.reshape(reconstructed_data.shape[0], -1, len(desired_joints))

    original_data = torch.cat(original_data, dim=0)

    return original_data, reconstructed_data

def calculate_mae(original_data, reconstructed_data):
    original_flat = original_data.reshape(original_data.shape[0], -1)
    reconstructed_flat = reconstructed_data.reshape(reconstructed_data.shape[0], -1)
    mae = F.l1_loss(original_flat, reconstructed_flat, reduction='mean')
    return mae.item()
