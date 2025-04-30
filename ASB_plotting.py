import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.stats import ttest_rel, pearsonr
import numpy as np
from scipy.stats import wilcoxon



def plot_combined_figure(df_melted, patient_dict, significant, distance_metric="RMSE"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))  # Two subplots side by side

    # --- Left Plot: Cross-Style Strip Plot with Density-Scaled Width ---
    summary = df_melted.groupby("Method")[distance_metric].agg(["mean", "std", "count"]).reset_index()
    summary["SE"] = summary["std"] / np.sqrt(summary["count"])  # Compute standard error
    scaled_widths = dict(zip(summary["Method"], 0.25 * summary["SE"]))  # Scale width

    # Add cross bars with SE-based width
    for _, row in summary.iterrows():
        method = row["Method"]
        width = scaled_widths[method]  # Extract width

        x = list(summary["Method"]).index(method)  # Convert method to an integer index
        y = row["mean"]
        std = row["std"]

        # Vertical line (mean ± std)
        axes[0].plot([x, x], [y - std, y + std], color='black', linewidth=3)

        # Horizontal line (width = 25% of SE)
        axes[0].plot([x - width / 2, x + width / 2], [y, y], color='black', linewidth=3)

    sns.stripplot(x="Method", y=distance_metric, data=df_melted, jitter=.05, alpha=0.6, hue="Method",
                  palette=["blue", "red"], ax=axes[0])

    # Styling
    axes[0].set_title(f"Total Hip Replacement Kinematic Outcome Prediction")
    axes[0].set_ylabel(f"Kinematic {distance_metric} (deg)")
    axes[0].set_xlabel(None)
    # axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(['Average Effect \nof Surgery', 'Personalized Effect \nPrediction'])
    # axes[0].set_xlim(-0.3, 1.3)
    axes[0].grid(False, axis='y')
    # axes[0].grid(axis='y', linestyle='--', alpha=0.6)
    # sns.despine(trim=True, ax=axes[0])
    axes[0].layout = "tight"

    max_y = df_melted[distance_metric].max()
    bar_height = max_y * 1.01  # Significance threshold line position
    axes[0].set_ylim(None, max_y * 1.1)

    if significant:
        x1, x2 = 0, 1  # Positions of "Average Surgery" and "Foundational Model"
        axes[0].plot([x1, x2], [bar_height, bar_height],
                     color='black', lw=3)
        axes[0].text((x1 + x2) / 2, bar_height, "*", ha='center', va='bottom', fontsize=24,
                     fontweight='bold')

    # --- Right Plot: Correlation of UPDRS-III - Walking ---
    data = {
        "Delta Distance to Healthy": [patient_dict[patient_id][0][0] for patient_id in patient_dict.keys()],
        "Change in UPDRS-III - walking": [patient_dict[patient_id][2] for patient_id in patient_dict.keys()]
    }
    df_updrs = pd.DataFrame(data)

    sns.regplot(x=df_updrs["Change in UPDRS-III - walking"], y=df_updrs["Delta Distance to Healthy"], ax=axes[1],
                scatter_kws={"s": 50}, line_kws={"color": "green"}, color="black")

    # Compute Pearson correlation
    r, p_value = pearsonr(df_updrs["Change in UPDRS-III - walking"], df_updrs["Delta Distance to Healthy"])

    # Annotate correlation plot
    axes[1].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                      bbox=dict(facecolor="white", alpha=0.6))

    axes[1].set_title("Change in Gait Performance Due to L-DOPA")
    axes[1].set_xlabel("Change in UPDRS-III: Walking")
    axes[1].set_ylabel("Change in Gait Impairment Score")
    # axes[1].grid(axis='y', linestyle='--', alpha=0.6)
    axes[1].grid(False, axis='x')
    axes[1].grid(False, axis='y')
    axes[1].layout = "tight"

    # sns.despine(trim=True, ax=axes[1])
    axes[1].set_xticks([-1, 0, 1, 2])

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    # Adjust layout
    plt.tight_layout()
    plt.show()

    # print()
    # print(f"Patient Data:")
    # print(df_updrs)

    print()
    print(f"Statistical testing:")
    stat, p_value = wilcoxon(df_updrs["Change in UPDRS-III - walking"])
    print(f"Wilcoxon statistic: {stat}, p-value: {p_value}")
    if p_value < 0.05:
        print("The differences between 'off' and 'on' UPDRS-III: walking scores are statistically significant.")
    else:
        print("The differences between 'off' and 'on' UPDRS-III: walking scores are not statistically significant.")

def plot_combined_figure_whole_body(df_melted, patient_dict, significant, gait_speed_dict, distance_metric="RMSE"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))  # Two subplots side by side

    # --- Left Plot: Cross-Style Strip Plot with Density-Scaled Width ---
    summary = df_melted.groupby("Method")[distance_metric].agg(["mean", "std", "count"]).reset_index()
    summary["SE"] = summary["std"] / np.sqrt(summary["count"])  # Compute standard error
    scaled_widths = dict(zip(summary["Method"], 0.25 * summary["SE"]))  # Scale width

    # Add cross bars with SE-based width
    for _, row in summary.iterrows():
        method = row["Method"]
        width = scaled_widths[method]  # Extract width

        x = list(summary["Method"]).index(method)  # Convert method to an integer index
        y = row["mean"]
        std = row["std"]

        # Vertical line (mean ± std)
        axes[0].plot([x, x], [y - std, y + std], color='black', linewidth=3)

        # Horizontal line (width = 25% of SE)
        axes[0].plot([x - width / 2, x + width / 2], [y, y], color='black', linewidth=3)

    sns.stripplot(x="Method", y=distance_metric, data=df_melted, jitter=.05, alpha=0.6, hue="Method",
                  palette=["blue", "red"], ax=axes[0])

    # Styling
    axes[0].set_title(f"Total Hip Replacement Kinematic Outcome Prediction")
    axes[0].set_ylabel(f"Kinematic {distance_metric} (deg)")
    axes[0].set_xlabel(None)
    # axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(['Average Effect \nof Surgery', 'Personalized Effect \nPrediction'])
    # axes[0].set_xlim(-0.3, 1.3)
    axes[0].grid(False, axis='y')
    # axes[0].grid(axis='y', linestyle='--', alpha=0.6)
    # sns.despine(trim=True, ax=axes[0])
    axes[0].layout = "tight"

    max_y = df_melted[distance_metric].max()
    bar_height = max_y * 1.05  # Significance threshold line position
    axes[0].set_ylim(None, max_y * 1.1)

    if significant:
        x1, x2 = 0, 1  # Positions of "Average Surgery" and "Foundational Model"
        axes[0].plot([x1, x2], [bar_height, bar_height],
                     color='black', lw=3)
        axes[0].text((x1 + x2) / 2, bar_height, "*", ha='center', va='bottom', fontsize=24,
                     fontweight='bold')

    # --- Right Plot: Correlation of UPDRS-III - Walking ---
    data = {
        "Delta Distance to Healthy": [patient_dict[patient_id][0][0] for patient_id in patient_dict.keys()],
        "Change in UPDRS-III": [patient_dict[patient_id][4] for patient_id in patient_dict.keys()],
        "Delta Gait Speed": [gait_speed_dict[patient_id][0] - gait_speed_dict[patient_id][1] for patient_id in
                             patient_dict.keys()],
    }
    df_updrs = pd.DataFrame(data)

    sns.regplot(x=df_updrs["Change in UPDRS-III"], y=df_updrs["Delta Distance to Healthy"], ax=axes[1],
                scatter_kws={"s": 50}, line_kws={"color": "green"}, color="black")

    # Compute Pearson correlation
    r, p_value = pearsonr(df_updrs["Change in UPDRS-III"], df_updrs["Delta Distance to Healthy"])

    # Annotate correlation plot
    axes[1].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                      bbox=dict(facecolor="white", alpha=0.6))

    axes[1].set_title("Change in Gait Performance Due to L-DOPA")
    axes[1].set_xlabel("Change in UPDRS-III")
    axes[1].set_ylabel("Change in Gait Impairment Score")
    # axes[1].grid(axis='y', linestyle='--', alpha=0.6)
    axes[1].grid(False, axis='x')
    axes[1].grid(False, axis='y')
    axes[1].layout = "tight"

    # sns.despine(trim=True, ax=axes[1])

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    # Adjust layout
    plt.tight_layout()
    plt.show()


    stat, p_value = wilcoxon(df_updrs["Change in UPDRS-III"])
    print(f"Wilcoxon statistic: {stat}, p-value: {p_value}")
    if p_value < 0.05:
        print("The differences between 'off' and 'on' whole-body UPDRS-III scores are statistically significant.")
    else:
        print("The differences between 'off' and 'on' whole body UPDRS-III scores are not statistically significant.")

    stat, p_value = wilcoxon(df_updrs["Delta Distance to Healthy"])
    print(f"Wilcoxon statistic: {stat}, p-value: {p_value}")
    if p_value < 0.05:
        print("The differences between 'off' and 'on' distance to healthy are statistically significant.")
    else:
        print("The differences between 'off' and 'on' distance to healthy are not statistically significant.")

    stat, p_value = wilcoxon(df_updrs["Delta Gait Speed"])
    print(f"Wilcoxon statistic: {stat}, p-value: {p_value}")
    if p_value < 0.05:
        print("The differences between 'off' and 'on' gait speed are statistically significant.")
    else:
        print("The differences between 'off' and 'on' gait speed are not statistically significant.")

def plot_combined_figure_raw_UPDRS(df_melted, patient_dict, significant, distance_metric="RMSE"):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))  # Three rows, two columns

    # --- First Row: Cross-Style Strip Plot with Density-Scaled Width ---
    summary = df_melted.groupby("Method")[distance_metric].agg(["mean", "std", "count"]).reset_index()
    summary["SE"] = summary["std"] / np.sqrt(summary["count"])  # Compute standard error
    scaled_widths = dict(zip(summary["Method"], 0.25 * summary["SE"]))  # Scale width

    # Add cross bars with SE-based width
    for _, row in summary.iterrows():
        method = row["Method"]
        width = scaled_widths[method]  # Extract width
        x = list(summary["Method"]).index(method)  # Convert method to an integer index
        y = row["mean"]
        std = row["std"]

        # Vertical line (mean ± std)
        axes[0, 0].plot([x, x], [y - std, y + std], color='black', linewidth=3)

        # Horizontal line (width = 25% of SE)
        axes[0, 0].plot([x - width / 2, x + width / 2], [y, y], color='black', linewidth=3)

    sns.stripplot(x="Method", y=distance_metric, data=df_melted, jitter=.05, alpha=0.6, hue="Method",
                  palette=["blue", "red"], ax=axes[0, 0])

    # Styling
    axes[0, 0].set_title("Hip Replacement Outcome Prediction")
    axes[0, 0].set_ylabel(f"Kinematic {distance_metric} (deg)")
    axes[0, 0].set_xlabel(None)
    axes[0, 0].set_xticks([0, 1])
    axes[0, 0].set_xticklabels(['Average Effect \nof Surgery', 'VAE-based \nPrediction'])
    axes[0, 0].grid(False, axis='y')
    axes[0, 0].set_ylim(None, df_melted[distance_metric].max() * 1.1)

    if significant:
        x1, x2 = 0, 1
        bar_height = df_melted[distance_metric].max() * 1.05
        axes[0, 0].plot([x1, x2], [bar_height, bar_height], color='black', lw=3)
        axes[0, 0].text((x1 + x2) / 2, bar_height, "*", ha='center', va='bottom', fontweight='bold')

    # Prepare data for correlation plots
    df_updrs = pd.DataFrame({
        "OFF Distance to Healthy": [patient_dict[pid][0][0][0] for pid in patient_dict.keys()],
        "ON Distance to Healthy": [patient_dict[pid][0][0][1] for pid in patient_dict.keys()],
        "UPDRS-III - walking (OFF)": [patient_dict[pid][3] for pid in patient_dict.keys()],
        "UPDRS-III - walking (ON)": [patient_dict[pid][4] for pid in patient_dict.keys()],
    })

    # --- Second Row: OFF L-DOPA ---
    sns.regplot(x=df_updrs["UPDRS-III - walking (OFF)"], y=df_updrs["OFF Distance to Healthy"], ax=axes[0, 1],
                scatter_kws={"s": 50}, line_kws={"color": "green"}, color="black")
    r, p_value = pearsonr(df_updrs["UPDRS-III - walking (OFF)"], df_updrs["OFF Distance to Healthy"])
    axes[0, 1].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                        bbox=dict(facecolor="white", alpha=0.6))
    axes[0, 1].set_title("Gait Performance OFF L-DOPA")
    axes[0, 1].set_xlabel("UPDRS-III: Walking")
    axes[0, 1].set_ylabel("Gait Impairment Score")

    # --- Third Row: ON L-DOPA ---
    sns.regplot(x=df_updrs["UPDRS-III - walking (ON)"], y=df_updrs["ON Distance to Healthy"], ax=axes[1, 0],
                scatter_kws={"s": 50}, line_kws={"color": "green"}, color="black")
    r, p_value = pearsonr(df_updrs["UPDRS-III - walking (ON)"], df_updrs["ON Distance to Healthy"])
    axes[1, 0].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                        bbox=dict(facecolor="white", alpha=0.6))
    axes[1, 0].set_title("Gait Performance ON L-DOPA")
    axes[1, 0].set_xlabel("UPDRS-III: Walking")
    axes[1, 0].set_ylabel("Gait Impairment Score")

    df_updrs = pd.DataFrame({
        "Distance to Healthy (Combined)": [patient_dict[pid][0][0][0] for pid in patient_dict.keys()] + [patient_dict[pid][0][0][1] for pid in patient_dict.keys()],
        "UPDRS-III - walking (Combined)": [patient_dict[pid][3] for pid in patient_dict.keys()] + [patient_dict[pid][4] for pid in patient_dict.keys()],
    })
    # --- Third Row: Combined ---
    sns.regplot(x=df_updrs["UPDRS-III - walking (Combined)"], y=df_updrs["Distance to Healthy (Combined)"],
                ax=axes[1, 1],
                scatter_kws={"s": 50}, line_kws={"color": "green"}, color="black")
    r, p_value = pearsonr(df_updrs["UPDRS-III - walking (Combined)"], df_updrs["Distance to Healthy (Combined)"])
    axes[1, 1].annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                        bbox=dict(facecolor="white", alpha=0.6))
    axes[1, 1].set_title("Gait Performance Combined L-DOPA")
    axes[1, 1].set_xlabel("UPDRS-III: Walking")
    axes[1, 1].set_ylabel("Gait Impairment Score")


    # Styling
    for ax in axes.flat:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(False, axis='x')
        ax.grid(False, axis='y')

    plt.tight_layout()
    plt.show()


def plot_separate_figures_raw_UPDRS(df_melted, patient_dict, significant, gait_speed_dict, distance_metric="RMSE"):
    # --- Figure 1: Cross-Style Strip Plot with Density-Scaled Width ---
    fig1, ax1 = plt.subplots(figsize=(6.5, 8))
    summary = df_melted.groupby("Method")[distance_metric].agg(["mean", "std", "count"]).reset_index()
    summary["SE"] = summary["std"] / np.sqrt(summary["count"])
    scaled_widths = dict(zip(summary["Method"], 0.4 * summary["SE"]))

    for _, row in summary.iterrows():
        method = row["Method"]
        width = scaled_widths[method]
        x = list(summary["Method"]).index(method)
        y = row["mean"]
        std = row["std"]
        ax1.plot([x, x], [y - std, y + std], color='black', linewidth=3)
        ax1.plot([x - width / 2, x + width / 2], [y, y], color='black', linewidth=3)

    sns.stripplot(x="Method", y=distance_metric, data=df_melted, jitter=.1, alpha=0.6, hue="Method",
                  palette=["blue", "red"], ax=ax1)
    ax1.set_title("Hip Replacement Outcome Prediction", fontsize=24)
    ax1.set_ylabel(f"Kinematic {distance_metric} (deg)", fontsize=24)
    ax1.set_xticks([0, 1])
    ax1.set_xlim(-0.5, 1.3)
    ax1.set_xticklabels(['Average Effect \nof Surgery', 'VAE-based \nPrediction'], fontsize=24)
    ax1.grid(False, axis='y')
    ax1.set_ylim(None, df_melted[distance_metric].max() * 1.1)
    if significant:
        ax1.text(0.5, df_melted[distance_metric].max() * 1.03, "*", ha='center', va='bottom',
                 fontweight='bold', fontsize=24)
        ax1.plot([0, 1], [df_melted[distance_metric].max() * 1.05, df_melted[distance_metric].max() * 1.05],
                    color='black', lw=3)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.set_xlabel(None)
    ax1.tick_params(axis='y', which='major', labelsize=20)
    ax1.tick_params(axis='x', which='major', labelsize=24)
    plt.show()

    df_updrs = pd.DataFrame({
        "OFF Distance to Healthy": [patient_dict[pid][0][0][0] for pid in patient_dict.keys()],
        "ON Distance to Healthy": [patient_dict[pid][0][0][1] for pid in patient_dict.keys()],
        "UPDRS-III - walking (OFF)": [patient_dict[pid][3] for pid in patient_dict.keys()],
        "UPDRS-III - walking (ON)": [patient_dict[pid][4] for pid in patient_dict.keys()],
        "Gait Speed (OFF)": [gait_speed_dict[pid][0] for pid in patient_dict.keys()],
        "Gait Speed (ON)": [gait_speed_dict[pid][1] for pid in patient_dict.keys()],
    })

    # --- Figure 2: OFF L-DOPA ---
    fig2, ax2 = plt.subplots(figsize=(8, 8))
    sns.regplot(x=df_updrs["UPDRS-III - walking (OFF)"], y=df_updrs["OFF Distance to Healthy"], ax=ax2,
                scatter_kws={"s": 50}, line_kws={"color": "green"}, color="black")
    r, p_value = pearsonr(df_updrs["UPDRS-III - walking (OFF)"], df_updrs["OFF Distance to Healthy"])
    ax2.annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                 bbox=dict(facecolor="white", alpha=0.6))
    ax2.set_title("Gait Performance OFF L-DOPA")
    ax2.set_xlabel("UPDRS-III: Walking")
    ax2.set_ylabel("Gait Impairment Score")
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(False, axis='x')
    ax2.grid(False, axis='y')
    ax2.set_xticks([0, 1, 2])
    plt.show()

    # --- Figure 3: ON L-DOPA ---
    fig3, ax3 = plt.subplots(figsize=(8, 8))
    sns.regplot(x=df_updrs["UPDRS-III - walking (ON)"], y=df_updrs["ON Distance to Healthy"], ax=ax3,
                scatter_kws={"s": 50}, line_kws={"color": "green"}, color="black")
    r, p_value = pearsonr(df_updrs["UPDRS-III - walking (ON)"], df_updrs["ON Distance to Healthy"])
    ax3.annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                 bbox=dict(facecolor="white", alpha=0.6))
    ax3.set_title("Gait Performance ON L-DOPA")
    ax3.set_xlabel("UPDRS-III: Walking")
    ax3.set_ylabel("Gait Impairment Score")
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.grid(False, axis='x')
    ax3.grid(False, axis='y')
    ax3.set_xticks([0, 1, 2])
    plt.show()

    df_updrs_combined = pd.DataFrame({
        "Distance to Healthy (Combined)": [patient_dict[pid][0][0][0] for pid in patient_dict.keys()] + [
            patient_dict[pid][0][1] for pid in patient_dict.keys()],
        "UPDRS-III - walking (Combined)": [patient_dict[pid][3] for pid in patient_dict.keys()] + [patient_dict[pid][4]
                                                                                                   for pid in
                                                                                                   patient_dict.keys()],
        "Gait Speed (Combined)": [gait_speed_dict[pid][0] for pid in patient_dict.keys()] + [gait_speed_dict[pid][1]
                                                                                             for pid in patient_dict.keys()],
    })

    # --- Figure 4: Combined ---
    fig4, ax4 = plt.subplots(figsize=(8, 8))
    sns.regplot(x=df_updrs_combined["UPDRS-III - walking (Combined)"],
                y=df_updrs_combined["Distance to Healthy (Combined)"], ax=ax4, scatter_kws={"s": 50},
                line_kws={"color": "green"}, color="black")
    r, p_value = pearsonr(df_updrs_combined["UPDRS-III - walking (Combined)"],
                          df_updrs_combined["Distance to Healthy (Combined)"])
    ax4.annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                 bbox=dict(facecolor="white", alpha=0.6))
    ax4.set_title("Gait Performance Both ON and OFF L-DOPA")
    ax4.set_xlabel("UPDRS-III: Walking")
    ax4.set_ylabel("Gait Impairment Score")
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.grid(False, axis='x')
    ax4.grid(False, axis='y')
    ax4.set_xticks([0, 1, 2])
    plt.show()

    fig5, ax5 = plt.subplots(figsize=(8, 8))
    sns.regplot(x=df_updrs["Gait Speed (OFF)"], y=df_updrs["OFF Distance to Healthy"], ax=ax5,
                scatter_kws={"s": 50}, line_kws={"color": "green"}, color="black")
    r, p_value = pearsonr(df_updrs["Gait Speed (OFF)"], df_updrs["OFF Distance to Healthy"])
    ax5.annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                 bbox=dict(facecolor="white", alpha=0.6))
    ax5.set_title("Gait Performance OFF L-DOPA")
    ax5.set_xlabel("Gait Speed")
    ax5.set_ylabel("Gait Impairment Score")
    ax5.spines['top'].set_visible(False)
    ax5.spines['right'].set_visible(False)
    ax5.grid(False, axis='x')
    ax5.grid(False, axis='y')
    plt.show()

    fig6, ax6 = plt.subplots(figsize=(8, 8))
    sns.regplot(x=df_updrs["Gait Speed (ON)"], y=df_updrs["ON Distance to Healthy"], ax=ax6,
                scatter_kws={"s": 50}, line_kws={"color": "green"}, color="black")
    r, p_value = pearsonr(df_updrs["Gait Speed (ON)"], df_updrs["ON Distance to Healthy"])
    ax6.annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                 bbox=dict(facecolor="white", alpha=0.6))
    ax6.set_title("Gait Performance ON L-DOPA")
    ax6.set_xlabel("Gait Speed")
    ax6.set_ylabel("Gait Impairment Score")
    ax6.spines['top'].set_visible(False)
    ax6.spines['right'].set_visible(False)
    ax6.grid(False, axis='x')
    ax6.grid(False, axis='y')
    plt.show()

    fig7, ax7 = plt.subplots(figsize=(8, 8))
    sns.regplot(x=df_updrs_combined["Gait Speed (Combined)"],
                y=df_updrs_combined["Distance to Healthy (Combined)"], ax=ax7, scatter_kws={"s": 50},
                line_kws={"color": "green"}, color="black")
    r, p_value = pearsonr(df_updrs_combined["Gait Speed (Combined)"],
                          df_updrs_combined["Distance to Healthy (Combined)"])
    ax7.annotate(f"r = {r:.2f}\np = {p_value:.3f}", xy=(0.05, 0.85), xycoords="axes fraction",
                    bbox=dict(facecolor="white", alpha=0.6))
    ax7.set_title("Gait Performance Both ON and OFF L-DOPA")
    ax7.set_xlabel("Gait Speed")
    ax7.set_ylabel("Gait Impairment Score")
    ax7.spines['top'].set_visible(False)
    ax7.spines['right'].set_visible(False)
    ax7.grid(False, axis='x')
    ax7.grid(False, axis='y')
    plt.show()

    return fig1


