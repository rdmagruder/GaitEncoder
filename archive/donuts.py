# %% Donut Chart
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Set the default font size for all text in the plot
plt.rcParams.update({'font.size': 12})

# Counts per tag
train_healthy_count = 182 + 32
train_counts = {
    'Pediatric': 2, 'Young Adults': 128, 'Geriatric': 84,
    'Cerebral Palsy': 4, 'Hip OA': 73, 'Knee OA': 58,
    'Stroke': 32,
}
val_healthy_count = 66 + 15
val_counts = {
    'Pediatric': 1, 'Young Adults': 44, 'Geriatric': 36,
    'Cerebral Palsy': 2, 'Hip OA': 32, 'Knee OA': 25,
    'Stroke': 15,
}
test_healthy_count = 13
test_counts = {
    'Young Adults': 12, 'Geriatric': 1,
    'Parkinson\'s': 26,
    'Stroke': 1, 'Myotonic dystrophy': 55,
    'FSHD': 26,
}

# Consistent colors
tag_color_map = {
    'Pediatric': "#A8E6CF",
    'Young Adults': "#80D9BD",
    'Geriatric': "#64C1AB",
    'Parkinson\'s': "#D8B4E2",
    'Stroke': "#FFF275",
    'Cerebral Palsy': "#F28CAC",
    'Hip OA': "#87CEFA",
    'Knee OA': "#A6A1E0",
    'FSHD': "#FFBCB3",
    'Myotonic dystrophy': "#FFB570"
}

# Totals
train_total = sum(train_counts.values())
val_total = sum(val_counts.values())
test_total = sum(test_counts.values())

print(f"Train total: {train_total}, Val total: {val_total}, Test total: {test_total}")
print(f"Dataset Total: {train_total + val_total + test_total}")

# Scaled radii (based on perceptual area ∝ sqrt(N))
base_radius = 1.2
train_radius = base_radius
val_radius = base_radius * (val_total / train_total) ** 0.5
test_radius = base_radius * (test_total / train_total) ** 0.5

# Create figure with custom grid layout
fig = plt.figure(figsize=(16, 10))
gs = GridSpec(2, 3, figure=fig)

# Assign subplots
ax_train = fig.add_subplot(gs[:, :2])  # 2x2 block
ax_val = fig.add_subplot(gs[0, 2])
ax_test = fig.add_subplot(gs[1, 2])

def plot_donut(ax, data, radius, title):
    labels = list(data.keys())
    sizes = list(data.values())
    colors = [tag_color_map[label] for label in labels]
    labels_with_n = [f"{label}\n(n={n})" for label, n in zip(labels, sizes)]

    # Plot donut by adjusting width based on outer radius
    wedges, _ = ax.pie(
        sizes,
        radius=radius,
        labels=labels_with_n,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=radius*0.45, edgecolor='white'),
        textprops={'fontsize': 10}
    )

    # ax.set_title(title, fontsize=14, weight='bold')
    ax.text(0, 0, f"{title}\n(n={sum(sizes)})", ha='center', va='center', fontsize=16, weight='bold')
    ax.axis('equal')

# Plot each donut
plot_donut(ax_train, train_counts, train_radius, f"Training")
plot_donut(ax_val, val_counts, val_radius, f"Validation")
plot_donut(ax_test, test_counts, test_radius, f"Testing")

plt.tight_layout()
plt.savefig("participant_distribution_donuts.svg", format='svg', bbox_inches='tight')
plt.show()

#make a single donut with all participants:
total_population_counts = {
    'Young Adults': train_counts['Young Adults'] + val_counts['Young Adults'] + test_counts.get('Young Adults', 0) + train_counts['Pediatric'] + val_counts['Pediatric'] + test_counts.get('Pediatric', 0),
    'Geriatric': train_counts['Geriatric'] + val_counts['Geriatric'] + test_counts.get('Geriatric', 0),
    'Cerebral Palsy': train_counts['Cerebral Palsy'] + val_counts['Cerebral Palsy'] + test_counts.get('Cerebral Palsy', 0),
    'Hip OA': train_counts['Hip OA'] + val_counts['Hip OA'] + test_counts.get('Hip OA', 0),
    'Knee OA': train_counts['Knee OA'] + val_counts['Knee OA'] + test_counts.get('Knee OA', 0),
    'Stroke': train_counts['Stroke'] + val_counts['Stroke'] + test_counts.get('Stroke', 0),
    'Parkinson\'s': test_counts.get('Parkinson\'s', 0),
    'Myotonic dystrophy': test_counts.get('Myotonic dystrophy', 0),
    'FSHD': test_counts.get('FSHD', 0),
}

fig = plt.figure(figsize=(8, 8))
ax_total = fig.add_subplot(1, 1, 1)
plot_donut(ax_total, total_population_counts, base_radius, f"Total Population")
plt.tight_layout()
plt.savefig("participant_distribution_total_donut.svg", format='svg', bbox_inches='tight')
plt.show()


# import pandas as pd
# import seaborn as sns
# import numpy as np
# plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})
#
# # Main model MAE data
# df_main = pd.DataFrame({
#     'Model': ['VAE 4', 'VAE 8', 'VAE 12', 'VAE 16', 'VAE 20', 'VAE 25', 'VAE 40', '', 'Transformer\nVAE 16'],
#     'All Disorders (MAE)': [5.293, 4.404, 3.724, 3.473, 3.424, 3.697, 3.381, 0, 3.714],
# })
#
# # All vs Unimpaired data
# df_side = pd.DataFrame({
#     'Population': ['All Disorders', 'Unimpaired'],
#     'MAE': [3.473, 2.967],
# })
#
# # Color palette
# feature_palette = {
#     'Unimpaired (MAE)': '#a1c9f4',
#     'All Disorders': '#ffb482',
# }
#
# # Create figure and subplots
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True, gridspec_kw={'width_ratios': [3.5, 1]})
#
# # --- Left subplot: all model errors ---
# bars = ax1.bar(df_main['Model'], df_main['All Disorders (MAE)'], color=feature_palette['Unimpaired (MAE)'])
#
# for i, label in enumerate(df_main['Model']):
#     if label != '':
#         height = df_main['All Disorders (MAE)'][i]
#         ax1.annotate(f"{height:.2f}", (i, height + 0.05), ha='center', va='bottom', fontsize=8)
#
# # Horizontal reference line
# unimpaired_mae = 2.967
#
# # Labels and formatting for left
# ax1.set_ylabel("Mean Absolute Error", fontsize=10)
# ax1.set_title("Reconstruction Error by Model", fontsize=10)
# ax1.set_xticks(range(len(df_main['Model'])))
# ax1.set_xticklabels(df_main['Model'], rotation=0)
# ax1.tick_params(axis='x', which='both', bottom=False)
# sns.despine(ax=ax1, trim=True)
#
# # --- Right subplot: comparison between All vs Unimpaired ---
# colors = [feature_palette['Unimpaired (MAE)'], feature_palette['All Disorders']]
# bars2 = ax2.bar(df_side['Population'], df_side['MAE'], color=colors)
#
# for i, val in enumerate(df_side['MAE']):
#     ax2.annotate(f"{val:.2f}", (i, val + 0.05), ha='center', va='bottom', fontsize=8)
#
# # Format right subplot
# ax2.set_title("VAE 16 Error by Group", fontsize=10)
# ax2.tick_params(axis='x', which='both', bottom=False)
# sns.despine(ax=ax2, trim=True)
# ax2.set_xlabel('')
#
#
# # Set y-limits
# y_min = 2.5
# y_max = max(df_main['All Disorders (MAE)']) + 0.8
# ax1.set_ylim(y_min, y_max)
# ax2.set_ylim(y_min, y_max)
#
# # Trim left spine to only show y in [2, y_max]
# ax1.spines['left'].set_bounds(y_min, y_max)
# ax2.spines['left'].set_bounds(y_min, y_max)
#
# # Move x-axis spine to y=2 (optional since matplotlib handles it visually)
# ax1.spines['bottom'].set_position(('data', y_min))
# ax2.spines['bottom'].set_position(('data', y_min))
#
# # Optional: only show ticks above y=2
# ax1.set_yticks(np.arange(y_min, y_max, 0.5))
# ax2.set_yticks(np.arange(y_min, y_max, 0.5))
#
# plt.tight_layout()
# plt.savefig("VAE_Reconstruction_Error_Comparison.svg", format="svg", bbox_inches="tight", dpi=300)
# plt.show()
#
# sns.reset_defaults()
# plt.rcParams.update({'font.size': 8, 'font.family': 'Arial'})
#
# # Create a DataFrame for the bar graph
# data = {
#     'Features': ['DMU', 'DMU', 'mu', 'mu'],
#     'UPDRS': ['UPDRS-II', 'UPDRS-III', 'UPDRS-II', 'UPDRS-III'],
#     'Balanced Accuracy': [0.37, 0.43, 0.63, 0.65]
# }
# df = pd.DataFrame(data)
#
# # Create a bar plot
# plt.figure(figsize=(4, 3.5))
# ax = sns.barplot(data=df, x='UPDRS', y='Balanced Accuracy', hue='Features', palette=['#1f77b4', '#ff7f0e'])
#
# # Annotate the bars
# for container in ax.containers:
#     for bar in container:
#         height = bar.get_height()
#         ax.text(
#             bar.get_x() + bar.get_width() / 2,
#             height + 0.015,
#             f"{height:.2f}",
#             ha='center',
#             va='bottom'
#         )
#
# plt.ylabel('UPDRS Correlation Coefficient')
# plt.xlabel('')
# plt.title('')
# plt.ylim(0, 0.8)
# plt.legend(title='Features', loc='upper left')
# plt.tight_layout()
# sns.despine(trim=True, top=True, right=True, bottom=True)
#
# plt.savefig("DMU_mu_UPDRS_bar_graph.svg", format="svg", bbox_inches="tight")
# plt.show()