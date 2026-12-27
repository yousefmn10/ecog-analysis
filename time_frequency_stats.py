import numpy as np
import matplotlib.pyplot as plt
import mne
from pathlib import Path
from scipy import stats

# Set file path
data_dir = Path(__file__).resolve().parent / "data" / "SubjectNY394"

# Load time-frequency data
TFR = np.load(data_dir / "TFR_trials.npz")

TFR_object = TFR["objects"]
TFR_face = TFR["faces"]

times = TFR["times"]
freqs = TFR["freqs"]
channels = TFR["channels"]

# Select statistical time interval
time_mask = (times >= 0) & (times <= 0.6)

TFR_object_stat = TFR_object[:, :, :, time_mask]
TFR_face_stat = TFR_face[:, :, :, time_mask]

stat_times = times[time_mask]

print(TFR_object_stat.shape)
print(TFR_face_stat.shape)

# Identify valid time-frequency measurements across all trials
valid_mask = np.all(np.isfinite(TFR_object_stat), axis=0) & np.all(
    np.isfinite(TFR_face_stat), axis=0
)

print(valid_mask.shape)
print("Valid measurements:", np.sum(valid_mask))
print("Missing measurements:", np.sum(~valid_mask))

# Calculate degrees of freedom
n_objects = TFR_object_stat.shape[0]
n_faces = TFR_face_stat.shape[0]

df = n_objects + n_faces - 2

# Calculate critical t-value
alpha = 0.05
t_threshold = stats.t.ppf(1 - alpha / 2, df)

print(df)
print(t_threshold)

# Get dimensions of time-frequency data
n_channels = TFR_object_stat.shape[1]
n_freqs = TFR_object_stat.shape[2]
n_times = TFR_object_stat.shape[3]

# Prevent spatial clustering
channel_adjacency = np.zeros((n_channels, n_channels))

# Allow clustering across frequency and time
adjacency = mne.stats.combine_adjacency(channel_adjacency, n_freqs, n_times)

print(adjacency.shape)

# Select valid measurements from both conditions
TFR_object_valid = TFR_object_stat[:, valid_mask]
TFR_face_valid = TFR_face_stat[:, valid_mask]

# Flatten validity mask
flat_mask = valid_mask.ravel()

# Remove invalid measurements from adjacency matrix
adjacency = adjacency.tocsr()
adjacency = adjacency[flat_mask][:, flat_mask]

# Verify dimensions
print(TFR_object_valid.shape)
print(TFR_face_valid.shape)
print(adjacency.shape)

valid_mask.shape  # (125, 46, 31)
valid_mask.ravel().shape  # (178250,)

# Perform time-frequency cluster-based permutation testing
T_TFR, clusters_TFR, cluster_p_TFR, H0_TFR = mne.stats.permutation_cluster_test(
    X=[TFR_object_valid, TFR_face_valid],
    threshold=t_threshold,
    n_permutations=500,
    tail=0,
    stat_fun=mne.stats.ttest_ind_no_p,
    adjacency=adjacency,
    out_type="indices",
    rng=42,
    n_jobs=1,
)

# Identify statistically significant clusters
significant_clusters = np.where(cluster_p_TFR < alpha)[0]

print("Total clusters:", len(clusters_TFR))
print("Significant clusters:", len(significant_clusters))
print("Significant p-values:", cluster_p_TFR[significant_clusters])

# Reconstruct original dimensions of t-statistics
T_full = np.full(valid_mask.shape, np.nan)

# Insert calculated t-values into valid positions
T_full[valid_mask] = T_TFR

print(T_full.shape)

# Create Boolean mask for significant measurements
significant_mask = np.zeros(valid_mask.shape, dtype=bool)

# Retrieve original flattened indices of valid measurements
valid_indices = np.where(flat_mask)[0]

# Reconstruct significant clusters
for i in significant_clusters:
    # Get indices of measurements belonging to the cluster
    cluster_indices = clusters_TFR[i][0]

    # Map back to original flattened positions
    original_indices = valid_indices[cluster_indices]

    # Convert flattened indices into channel, frequency, and time indices
    channel_idx, freq_idx, time_idx = np.unravel_index(
        original_indices, valid_mask.shape
    )

    # Mark significant measurements
    significant_mask[channel_idx, freq_idx, time_idx] = True

    # Display cluster information
    print("Channel:", channels[channel_idx[0]])
    print("P-value:", cluster_p_TFR[i])
    print("Frequency range:", freqs[freq_idx].min(), "-", freqs[freq_idx].max())
    print("Time range:", stat_times[time_idx].min(), "-", stat_times[time_idx].max())
    print()

    # Find electrodes containing significant clusters
significant_channels = np.where(np.any(significant_mask, axis=(1, 2)))[0]

print("Significant electrodes:", channels[significant_channels])

#--------------------------------------------------------------
#Plotting

# Create directory for figures
figures_dir = Path(__file__).resolve().parent / "figures"
figures_dir.mkdir(exist_ok=True)

# Plot statistical time-frequency representations. Plotting all 4 even though tutorial showed 2
for ch in significant_channels:
    fig, ax = plt.subplots(figsize=(12, 6))

    # Extract electrode data
    channel_name = channels[ch]
    t_values = T_full[ch]
    mask = significant_mask[ch]

    # Set opacity based on cluster significance
    opacity = np.where(mask, 1.0, 0.4)

    # Plot masked statistical heatmap
    mesh = ax.pcolormesh(
        stat_times,
        freqs,
        t_values,
        shading="auto",
        cmap="jet",
        vmin=-4,
        vmax=4,
        alpha=opacity,
    )

    # Add colorbar
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("t-value")

    # Configure graph
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"Time-Frequency Statistics - {channel_name}")

    ax.set_xlim(0, 0.6)
    ax.set_ylim(4, 200)

    plt.tight_layout()

    # Save figure
    fig.savefig(
        figures_dir / f"TFR_stats_{channel_name}.png", dpi=300, bbox_inches="tight"
    )

plt.show()
