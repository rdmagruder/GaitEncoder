import os
import pandas as pd

print("Starting the script...")

# List of root dataset folders
remove_columns_datasets = [
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_healthy",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Criekinge_healthy",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Meyns_healthy",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\OpenCap_healthy",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_HOA",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Criekinge_stroke",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Meyns_CP",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Niu_elderly",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\GaitRetraining_KOA",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\OpenCap_NM",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Boari_PD"
]

# Columns to remove
columns_to_remove = [
    'mtp_angle_ips', 'mtp_angle_contra',
    'xAngle_ips', 'xAngle_contra',
    'yAngle_ips', 'yAngle_contra',
    'zAngle_ips', 'zAngle_contra',
]
# Loop through each dataset
for dataset_root in remove_columns_datasets:
    for patient_folder in os.listdir(dataset_root):
        patient_path = os.path.join(dataset_root, patient_folder)
        if not os.path.isdir(patient_path):
            continue

        # Look for the Dataframe CSV file
        for file in os.listdir(patient_path):
            if file.endswith("DataFrame.csv"):
                csv_path = os.path.join(patient_path, file)

                try:
                    df = pd.read_csv(csv_path)
                    existing_cols_to_remove = [col for col in columns_to_remove if col in df.columns]
                    if existing_cols_to_remove:
                        df.drop(columns=existing_cols_to_remove, inplace=True)
                        df.to_csv(csv_path, index=False)
                        print(f"Updated: {csv_path} (removed {len(existing_cols_to_remove)} columns)")
                    else:
                        print(f"No target columns found in: {csv_path}")
                except Exception as e:
                    print(f"Error processing {csv_path}: {e}")

# List of root dataset folders
dataset_roots = [
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_healthy",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Criekinge_healthy",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Meyns_healthy",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\OpenCap_healthy",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Bertaux_HOA",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Criekinge_stroke",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Meyns_CP",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Niu_elderly",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\GaitRetraining_KOA",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\OpenCap_NM",
    r"C:\Users\MoBL2\DATA\ProcessedStrides\Boari_PD"
]

negate_columns = ['lumbar_bending', 'lumbar_rotation', 'pelvis_list', 'pelvis_rotation']
rows_per_stride = 24

for dataset_root in dataset_roots:
    for patient_folder in os.listdir(dataset_root):
        patient_path = os.path.join(dataset_root, patient_folder)
        if not os.path.isdir(patient_path):
            continue

        files = os.listdir(patient_path)
        df_files = [f for f in files if f.endswith("DataFrame.csv")]
        meta_files = [f for f in files if f.endswith("Metadata.csv")]

        for df_file in df_files:
            base_name = df_file.replace("DataFrame.csv", "")
            matching_meta = f"{base_name}Metadata.csv"

            if matching_meta not in meta_files:
                print(f"Metadata not found for {df_file}, skipping.")
                continue

            df_path = os.path.join(patient_path, df_file)
            meta_path = os.path.join(patient_path, matching_meta)

            try:
                df = pd.read_csv(df_path)
                meta = pd.read_csv(meta_path)

                if 'leg' not in meta.columns:
                    print(f"'leg' column missing in {meta_path}, skipping.")
                    continue

                n_strides = len(meta)
                expected_df_rows = n_strides * rows_per_stride
                if len(df) != expected_df_rows:
                    print(f"Mismatch in row count: {df_file} has {len(df)} rows but expected {expected_df_rows} from metadata.")
                    continue

                modified = False
                for i, leg in enumerate(meta['leg'].str.lower()):
                    if leg == 'l':
                        start = i * rows_per_stride
                        end = (i + 1) * rows_per_stride
                        for col in negate_columns:
                            if col in df.columns:
                                df.loc[start:end, col] = -df.loc[start:end, col]
                                modified = True

                if modified:
                    df.to_csv(df_path, index=False)
                    print(f"Updated: {df_path} (lumbar negation for left-leg strides)")
                else:
                    print(f"No changes needed: {df_path}")

            except Exception as e:
                print(f"Error processing {df_path}: {e}")

