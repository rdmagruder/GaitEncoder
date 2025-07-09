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
    'Neuromuscular (FSHD)': 26, 'Neuromuscular (DM)': 55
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
    'Neuromuscular (FSHD)': "#FFBCB3",
    'Neuromuscular (DM)': "#FFB570"
}

# Totals
train_total = sum(train_counts.values())
val_total = sum(val_counts.values())
test_total = sum(test_counts.values())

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