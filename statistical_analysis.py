import numpy as np
import matplotlib.pyplot as plt
import mne
from pathlib import Path
from scipy import stats

# Set file path
data_dir = Path(__file__).resolve().parent / "data" / "SubjectNY394"

# Load ERP and HGP trial data
ERP = np.load(data_dir / "ERP_trials.npz")
HGP = np.load(data_dir / "HGP_trials.npz")

# Extract experimental conditions
ERP_object = ERP["objects"]
ERP_face = ERP["faces"]

HGP_object = HGP["objects"]
HGP_face = HGP["faces"]

# Extract time and channel information
times = ERP["times"]
channels = ERP["channels"]

# Verify dimensions
print(ERP_object.shape)
print(ERP_face.shape)
print(HGP_object.shape)
print(HGP_face.shape)

# Select time interval from 0 to 600 ms
time_mask = (times >= 0) & (times <= 0.6)
ERP_object_stat = ERP_object[:, :, time_mask]
ERP_face_stat = ERP_face[:, :, time_mask]
HGP_object_stat = HGP_object[:, :, time_mask]
HGP_face_stat = HGP_face[:, :, time_mask]
stat_times = times[time_mask]
print(ERP_object_stat.shape)

# Calculate degrees of freedom
n_objects = ERP_object_stat.shape[0]
n_faces = ERP_face_stat.shape[0]
df = n_objects + n_faces - 2
print(df)

# Calculate critical t-value for a two-tailed test
alpha = 0.05
t_threshold = stats.t.ppf(1 - alpha / 2, df)
print(t_threshold)

# Independent samples t-test for ERP
t_ERP, p_ERP = stats.ttest_ind(ERP_object_stat, ERP_face_stat, axis=0, equal_var=True)

# Independent samples t-test for HGP
t_HGP, p_HGP = stats.ttest_ind(HGP_object_stat, HGP_face_stat, axis=0, equal_var=True)

print(t_ERP.shape)
print(p_ERP.shape)
print(t_HGP.shape)
print(p_HGP.shape)

# Count uncorrected significant comparisons
print("ERP:", np.sum(p_ERP < alpha))
print("HGP:", np.sum(p_HGP < alpha))

# Get number of channels and time samples
n_channels = ERP_object_stat.shape[1]
n_times = ERP_object_stat.shape[2]

# Create empty spatial adjacency matrix
channel_adjacency = np.zeros((n_channels, n_channels))

# Allow temporal clustering but prevent spatial clustering
adjacency = mne.stats.combine_adjacency(channel_adjacency, n_times)

print(channel_adjacency.shape)
print(adjacency.shape)


# Perform cluster-based permutation testing
def cluster_test(objects, faces):
    return mne.stats.permutation_cluster_test(
        X=[objects, faces],
        threshold=t_threshold,
        n_permutations=500,
        tail=0,
        stat_fun=mne.stats.ttest_ind_no_p,
        adjacency=adjacency,
        out_type="mask",
        seed=42,
        n_jobs=1,
    )


# Run ERP permutation test
T_ERP, clusters_ERP, cluster_p_ERP, H0_ERP = cluster_test(
    ERP_object_stat, ERP_face_stat
)

# Run HGP permutation test
T_HGP, clusters_HGP, cluster_p_HGP, H0_HGP = cluster_test(
    HGP_object_stat, HGP_face_stat
)

# Count significant clusters after correction
print("Significant ERP clusters:", np.sum(cluster_p_ERP < alpha))
print("Significant HGP clusters:", np.sum(cluster_p_HGP < alpha))

# Display significant cluster p-values
print(cluster_p_ERP[cluster_p_ERP < alpha])
print(cluster_p_HGP[cluster_p_HGP < alpha])

# Get indices of statistically significant HGP clusters
significant_clusters = np.where(cluster_p_HGP < alpha)[0]

# Identify electrodes and time intervals for significant clusters
for i in significant_clusters:
    cluster_mask = clusters_HGP[i]

    channel_indices, time_indices = np.where(cluster_mask)

    channel_index = channel_indices[0]
    channel_name = channels[channel_index]

    start_time = stat_times[time_indices.min()]
    end_time = stat_times[time_indices.max()]

    print("Channel:", channel_name)
    print("P-value:", cluster_p_HGP[i])
    print("Start time:", start_time)
    print("End time:", end_time)
    print()

#----------------------------------------------------------------------------------------
#Plotting ERP and HGP results for the selected electrode

# Average HGP across trials
HGP_object_avg = np.mean(HGP_object, axis=0)
HGP_face_avg = np.mean(HGP_face, axis=0)

# Set scaling factor for visualization
scale_factor = 1e12 * (512 / 2)

# Create directory for statistical figures
figures_dir = Path(__file__).resolve().parent / "figures"
figures_dir.mkdir(exist_ok=True)

# Select plotting time interval
plot_mask = (times >= -0.3) & (times <= 0.6)

# Plot statistically significant HGP clusters even though the tutorial only shows 2 of the 6 plots
for i in significant_clusters:
    cluster_mask = clusters_HGP[i]

    channel_indices, time_indices = np.where(cluster_mask)

    channel_index = channel_indices[0]
    channel_name = channels[channel_index]

    start_time = stat_times[time_indices.min()]
    end_time = stat_times[time_indices.max()]

    # Extract HGP data for selected electrode
    object_power = HGP_object_avg[channel_index, plot_mask]
    face_power = HGP_face_avg[channel_index, plot_mask]

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot object and face responses
    ax.plot(
        times[plot_mask], object_power * scale_factor, color="blue", label="Objects"
    )

    ax.plot(times[plot_mask], face_power * scale_factor, color="red", label="Faces")

    # Shade statistically significant cluster
    ax.axvspan(
        start_time,
        end_time,
        color="gray",
        alpha=0.3,
        label=f"Significant cluster (p = {cluster_p_HGP[i]:.3f})",
    )

    # Mark stimulus onset and baseline
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.axhline(0, color="black", linewidth=1)

    # Configure plot
    ax.set_xlim(-0.3, 0.6)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Baseline-corrected weighted HGP (a.u.)")
    ax.set_title(f"HGP Comparison - {channel_name}")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.legend()

    plt.tight_layout()

    # Save figures dynamically based on channel name
    fig.savefig(
        figures_dir / f"HGP_stat_{channel_name}.png", dpi=300, bbox_inches="tight"
    )

plt.show()
