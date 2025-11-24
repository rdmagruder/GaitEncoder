# Fine-Tuning Example for gVAE Model

This example demonstrates how to fine-tune the gVAE model with your own data and perform Leave-One-Subject-Out (LOSO) cross-validation to predict a custom label (e.g., 'KCF').

## Overview

The `example_finetune.py` script provides a complete workflow for:
1. Loading a pre-trained VAE model and normalization parameters
2. Loading your custom gait data from a folder
3. Creating an 80-20 train/validation split **by strides** (not by participants)
4. Fine-tuning the model with all participant data combined
5. Performing LOSO cross-validation to train a regressor for predicting 'KCF'
6. Calculating and displaying the aggregated R² score

## Requirements

- Pre-trained model files in `Final_model_VAE/`:
  - `vae_model_mu16.pth` - Pre-trained VAE weights
  - `mean_v01.npy` - Normalization mean values
  - `std_v01.npy` - Normalization standard deviation values

## Data Format

Your data should be organized as follows:

```
your_data_folder/
├── Subject_01/
│   ├── Subject_01_DataFrame.csv
│   └── Subject_01_MetaData.csv
├── Subject_02/
│   ├── Subject_02_DataFrame.csv
│   └── Subject_02_MetaData.csv
└── ...
```

### DataFrame.csv Format
- Each row represents one time point (24 rows per stride)
- Columns are joint angles (e.g., `pelvis_tilt`, `hip_flexion_ips`, etc.)
- Total rows should be divisible by 24

### MetaData.csv Format
- One row per stride
- Must include:
  - `patientId`: Unique identifier for each subject
  - `gait_speed`: Gait speed for each stride
  - `KCF`: The target label you want to predict (NEW COLUMN)
- Number of rows = (Number of rows in DataFrame.csv) / 24

### Adding the KCF Column

**IMPORTANT**: You need to add a `KCF` column to your metadata files. This is the target variable that will be predicted using LOSO regression.

For example, your MetaData.csv should look like:
```csv
patientId,gait_speed,KCF,...
SUB01,1.2,0.85,...
SUB01,1.15,0.82,...
...
```

## Usage

### Basic Usage

```bash
python example_finetune.py --data_folder /path/to/your/data
```

### Advanced Options

```bash
python example_finetune.py \
    --data_folder /path/to/your/data \
    --num_epochs 150 \
    --learning_rate 5e-5 \
    --save_path my_finetuned_model.pth
```

### Skip Fine-tuning (Only Run LOSO)

If you just want to test LOSO regression with the pre-trained model without fine-tuning:

```bash
python example_finetune.py \
    --data_folder /path/to/your/data \
    --skip_finetuning
```

## Command-Line Arguments

- `--data_folder`: (Required) Path to folder containing subject data
- `--num_epochs`: Number of epochs for fine-tuning (default: 100)
- `--learning_rate`: Learning rate for fine-tuning (default: 1e-4)
- `--save_path`: Path to save fine-tuned model (default: finetuned_model.pth)
- `--skip_finetuning`: Skip fine-tuning and only perform LOSO regression

## Output

The script will:
1. Print progress for each step
2. Save the fine-tuned model to the specified path
3. Display LOSO regression results including:
   - R² score
   - Pearson correlation coefficient (r) and p-value
4. Generate a plot saved as `loso_kcf_regression.png`

Example output:
```
================================================================================
Fine-tuning gVAE Model - Example Script
================================================================================

[1/5] Loading pre-trained model...
  Model loaded successfully from Final_model_VAE/vae_model_mu16.pth

[2/5] Loading data from /path/to/your/data...
  Loaded 10 subjects
    - SUB01: 145 strides
    - SUB02: 132 strides
    ...

[3/5] Creating 80-20 train/validation split by strides...
  Training strides: 1124
  Validation strides: 281

[4/5] Fine-tuning model...
Fine-tuning model for 100 epochs...
...

[5/5] Performing LOSO regression for KCF prediction...
Performing LOSO regression with 10 subjects...
  Subject 1/10 (SUB01): True KCF = 0.850, Pred KCF = 0.823
  ...

LOSO: Regression μ → KCF
  R² Score: 0.7245
  Pearson r: 0.8511, p-value: 0.0023

================================================================================
Fine-tuning Complete!
================================================================================
Final Results:
  R² Score: 0.7245
  Pearson r: 0.8511, p-value: 0.0023
================================================================================
```

## Customization

### Changing Joint Names

If your data has different joint names or a different number of joints, update the `joint_names` list in the `main()` function:

```python
joint_names = [
    'time',
    'pelvis_tilt', 'pelvis_list', 'pelvis_rotation',
    # ... add or remove joints as needed
]
```

### Changing Time Steps Per Stride

The script assumes 24 time points per stride (gait cycle). If your data uses a different number of time points, update the constant at the top of the script:

```python
TIME_STEPS_PER_STRIDE = 24  # Change this to match your data
```

### Changing Model Architecture

To use a different model architecture, update these parameters in `main()`:

```python
hidden_layers = [256, 128]  # Hidden layer sizes
z_dims = 16  # Latent dimension size
```

Make sure these match the architecture of your pre-trained model!

### Changing Loss Weights

In the `finetune_model()` function call, you can adjust the loss weights:

```python
model = finetune_model(
    model, train_loader, val_loader, 
    num_epochs=args.num_epochs,
    learning_rate=args.learning_rate,
    alpha=4,    # Reconstruction loss weight
    beta=1,     # KL divergence weight
    gamma=1,    # Gait speed loss weight
    save_path=args.save_path
)
```

## Notes

- **80-20 Split by Strides**: Unlike typical cross-validation which splits by participants, this example splits by individual strides. This means training and validation sets may contain strides from the same participants.
- **LOSO for Regression**: The Leave-One-Subject-Out approach is used for the regression step, ensuring each subject is left out once as a test case.
- **GPU Support**: The script automatically uses GPU if available, otherwise falls back to CPU.
- **Reproducibility**: Random seeds are set for reproducibility (seed=42).

## Troubleshooting

### "KCF column not found"
- Make sure you've added the `KCF` column to all your MetaData.csv files
- Check that the column name is exactly `KCF` (case-sensitive)

### "Need at least 2 subjects for LOSO"
- LOSO regression requires at least 2 subjects
- Make sure your data folder contains multiple subject subfolders

### "DataFrame length is not a multiple of 24"
- Each stride must have exactly 24 time points
- Check your DataFrame.csv files to ensure they have the correct number of rows

### Memory Issues
- If you run out of memory, reduce the batch size in `split_by_strides()` function
- Or reduce the number of strides by using a subset of your data

## Citation

If you use this code, please cite the original gVAE paper and repository.
