import matplotlib.pyplot as plt

# Set default font size
plt.rcParams.update({'font.size': 12})

# Total counts
total_counts = {
    'FSHD': 48,
    'Longitudinal FSHD': 22,
    'Myotonic dystrophy': 143,
    'Control': 79,
    'Other neuromuscular': 138,
}

# Color map
color_map = {
    'FSHD': '#B39DDB',              # light purple
    'Longitudinal FSHD': '#7E57C2', # dark purple
    'Myotonic dystrophy': '#FF9800',# orange
    'Control': '#66BB6A',           # green
    'Other neuromuscular': '#BDBDBD'# grey
}

# Prepare data
labels = list(total_counts.keys())
sizes = list(total_counts.values())
colors = [color_map[label] for label in labels]
labels_with_n = [f"{label}\n(n={n})" for label, n in zip(labels, sizes)]

# Create figure
fig, ax = plt.subplots(figsize=(8, 8))

# Plot donut
ax.pie(
    sizes,
    labels=labels_with_n,
    colors=colors,
    startangle=90,
    counterclock=False,
    wedgeprops=dict(width=0.45, edgecolor='white'),
    textprops={'fontsize': 11}
)

# Center label
ax.text(
    0, 0,
    f"Total\n(n={sum(sizes)})",
    ha='center',
    va='center',
    fontsize=18,
    weight='bold'
)

ax.axis('equal')

plt.tight_layout()
plt.savefig("participant_distribution_total_donut.svg", format='svg', bbox_inches='tight')
plt.show()
