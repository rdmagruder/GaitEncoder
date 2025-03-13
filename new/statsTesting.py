import pandas as pd
from scipy.stats import wilcoxon

# Step 1: Load the data from your Excel file
file_path = r'C:\Users\MoBL2\DATA\Boari\Metadata.xlsx'  # Change to your file path
df = pd.read_excel(file_path)

df.replace('-', pd.NA, inplace=True)

# Step 2: Drop rows where either 'off' or 'on' is missing
df_clean = df.dropna(subset=['OFF - UPDRS-III - walking', 'ON - UPDRS-III - walking'])

# Step 3: Extract the "off" and "on" columns
off_scores = df_clean['OFF - UPDRS-III - walking']
on_scores = df_clean['ON - UPDRS-III - walking']

# Step 4: Perform the Wilcoxon Signed-Rank test
stat, p_value = wilcoxon(off_scores, on_scores)

# Step 5: Print the result
print(f"Wilcoxon statistic: {stat}, p-value: {p_value}")

# Step 6: Interpretation
if p_value < 0.05:
    print("The differences between 'off' and 'on' mobility scores are statistically significant.")
else:
    print("The differences between 'off' and 'on' mobility scores are not statistically significant.")

# Step 2: Drop rows where either 'off' or 'on' is missing
df_clean = df.dropna(subset=['OFF - UPDRS-III', 'ON - UPDRS-III'])

# Step 3: Extract the "off" and "on" columns
off_scores = df_clean['OFF - UPDRS-III']
on_scores = df_clean['ON - UPDRS-III']

# Step 4: Perform the Wilcoxon Signed-Rank test
stat, p_value = wilcoxon(off_scores, on_scores)

# Step 5: Print the result
print(f"Wilcoxon statistic: {stat}, p-value: {p_value}")

# Step 6: Interpretation
if p_value < 0.05:
    print("The differences between 'off' and 'on' whole body scores are statistically significant.")
else:
    print("The differences between 'off' and 'on' whole body scores are not statistically significant.")

# Step 2: Drop rows where either 'off' or 'on' is missing
df_clean = df.dropna(subset=['GIS'])

# Step 3: Extract the "off" and "on" columns
off_scores = df_clean['GIS']

# Step 4: Perform the Wilcoxon Signed-Rank test
stat, p_value = wilcoxon(off_scores)

# Step 5: Print the result
print(f"Wilcoxon statistic: {stat}, p-value: {p_value}")

# Step 6: Interpretation
if p_value < 0.05:
    print("The differences between 'off' and 'on' GIS are statistically significant.")
else:
    print("The differences between 'off' and 'on' GIS are not statistically significant.")

# Step 2: Drop rows where either 'off' or 'on' is missing
df_clean = df.dropna(subset=['gait_speed'])

# Step 3: Extract the "off" and "on" columns
off_scores = df_clean['gait_speed']

# Step 4: Perform the Wilcoxon Signed-Rank test
stat, p_value = wilcoxon(off_scores)

# Step 5: Print the result
print(f"Wilcoxon statistic: {stat}, p-value: {p_value}")

# Step 6: Interpretation
if p_value < 0.05:
    print("The differences between 'off' and 'on' gait_speed are statistically significant.")
else:
    print("The differences between 'off' and 'on' gait_speed are not statistically significant.")
