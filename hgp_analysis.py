import numpy as np
import matplotlib.pyplot as plt
import mne
from pathlib import Path

# Set file path
data_dir = Path(__file__).resolve().parent / "data" / "SubjectNY394"

# Load preprocessed epochs
epochs_final = mne.read_epochs(
    data_dir / "NY394-clean-epo.fif", preload=True, verbose=False
)

# Select object and face trials
object_epochs = epochs_final["3"]
face_epochs = epochs_final["7"]

#obtain frequencies of interest (foi) from 80 to 190 Hz in steps of 5 Hz, excluding 120 and 180 Hz since they are harmonics of 60
foi = np.arange(80, 191, 5)
foi = foi[~np.isin(foi, [120, 180])]

#Create time-frequency representations (TFRs) for object and face trials using Morlet wavelets with 10 cycles
TFR_object = object_epochs.compute_tfr(
    freqs=foi, method="morlet", n_cycles=10, verbose=False
)
TFR_face = face_epochs.compute_tfr(
    freqs=foi, method="morlet", n_cycles=10, verbose=False
)

# Calculate squared frequency weights
frequency_weights = TFR_object.freqs**2

print(frequency_weights)
print(frequency_weights.shape)

#reshape frequency weights to match TFR data shape for broadcasting
frequency_weights = frequency_weights.reshape(1, 1, 21, 1)

# Weight power by squared frequency and average across frequencies
HGP_object = np.mean(TFR_object.data * frequency_weights, axis=2)
HGP_face = np.mean(TFR_face.data * frequency_weights, axis=2)

# Convert HGP numpy arrays into MNE Epochs objects to make baseline correction and averaging easier
HGP_object_epochs = mne.EpochsArray(
    data=HGP_object,
    info=object_epochs.info.copy(),
    events=object_epochs.events,
    event_id=object_epochs.event_id,
    tmin=object_epochs.tmin,
    verbose=False,
)
HGP_face_epochs = mne.EpochsArray(
    data=HGP_face,
    info=face_epochs.info.copy(),
    events=face_epochs.events,
    event_id=face_epochs.event_id,
    tmin=face_epochs.tmin,
    verbose=False,
)

# Set baseline interval
baseline = (-0.3, -0.05)

# Apply baseline correction
HGP_object_epochs.apply_baseline(baseline)
HGP_face_epochs.apply_baseline(baseline)

# Average HGP across trials also converts to evokeds
HGP_object_avg = HGP_object_epochs.average()
HGP_face_avg = HGP_face_epochs.average()

# Verify dimensions
print(HGP_object_avg.data.shape)
print(HGP_face_avg.data.shape)

# Select electrode for HGP comparison
channel = "EEG IO_03-REF"
channel_index = HGP_object_avg.ch_names.index(channel)

# Extract time points and HGP values for selected electrode
times = HGP_object_avg.times
object_power = HGP_object_avg.data[channel_index, :]
face_power = HGP_face_avg.data[channel_index, :]

# Create figure and axes
fig, ax = plt.subplots(figsize=(12, 6))

# Plot HGP responses
# Approximate FieldTrip power scaling since the tutorial uses FieldTrip's ft_freqbaseline function which scales the power by the sampling frequency divided by 2, and then multiplies by 1e12 to convert to microvolts squared. This is an approximation since MNE does not have a direct equivalent to ft_freqbaseline.
scale_factor = 1e12 * (object_epochs.info["sfreq"] / 2)

ax.plot(times, object_power * scale_factor, color="blue", label="Objects")
ax.plot(times, face_power * scale_factor, color="red", label="Faces")

# Mark stimulus onset and zero power change
ax.axvline(x=0, color="black", linestyle="--", linewidth=1)
ax.axhline(y=0, color="black", linewidth=1)

# Set time interval
ax.set_xlim(-0.3, 0.6)
ax.set_ylim(-1e8, 14e8)
ax.ticklabel_format(axis="y", style="sci", scilimits=(8, 8))

# Set labels and title
ax.set_xlabel("Time (s)")
ax.set_ylabel("Baseline-corrected weighted HGP (a.u.)")
ax.set_title("High-Gamma Power Comparison - EEG IO_03-REF")

ax.legend()
plt.tight_layout()

#Save figure
fig.savefig(
    Path(__file__).resolve().parent / "figures" / "hgp_comparison.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# Save baseline-corrected HGP trials for statistical analysis
np.savez(
    data_dir / "HGP_trials.npz",
    objects=HGP_object_epochs.get_data(),
    faces=HGP_face_epochs.get_data(),
    times=HGP_object_epochs.times,
    channels=HGP_object_epochs.ch_names,
)
