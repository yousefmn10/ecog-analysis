# Imports for time-frequency analysis
import numpy as np
import matplotlib.pyplot as plt
import mne
from pathlib import Path
from scipy.signal import fftconvolve

# Set file path
data_dir = Path(__file__).resolve().parent / "data" / "SubjectNY394"

# Load preprocessed epochs
epochs_final = mne.read_epochs(
    data_dir / "NY394-clean-epo.fif", preload=True, verbose=False
)

# Separate object and face trials
object_epochs = epochs_final["3"]
face_epochs = epochs_final["7"]

# Define frequencies of interest
foi = np.concatenate(
    (np.arange(4, 41, 2), np.arange(44, 101, 4), np.arange(108, 201, 8))
)

print(foi)
print(foi.shape)

# Define times of interest
toi = np.linspace(-0.3, 0.6, 46)

print(toi)
print(toi.shape)

time_indices = object_epochs.time_as_index(toi, use_rounding=True)

print(time_indices)
print(time_indices.shape)

# Investigate Morlet wavelet lengths
wavelets = mne.time_frequency.morlet(
    sfreq=object_epochs.info["sfreq"], freqs=foi, n_cycles=7
)

for frequency, wavelet in zip(foi, wavelets):
    print(frequency, "Hz:", len(wavelet), "samples")


# Calculate time-frequency power and relative baseline correction
def compute_relative_power(epochs):
    # Extract data and remove the mean
    x = epochs.get_data()
    x = x - x.mean(axis=-1, keepdims=True)

    # Get sampling frequency and number of samples
    fs = epochs.info["sfreq"]
    n = x.shape[-1]

    # Convert requested times into sample indices
    idx = epochs.time_as_index(toi, use_rounding=True)
    times = epochs.times[idx]

    # Match frequencies to available frequency bins
    freqs = np.round(foi * n / fs) * fs / n

    # Initialize output array with missing values
    result = np.full((*x.shape[:2], len(freqs), len(times)), np.nan)

    # Generate a Morlet wavelet for each frequency
    for k, f in enumerate(freqs):
        sigma = 7 / (2 * np.pi * f)

        t = np.arange(-3 * sigma, 3 * sigma, 1 / fs)

        wave = np.exp(-0.5 * (t / sigma) ** 2 + 2j * np.pi * f * t)

        # Identify valid time samples
        half = len(wave) / 2

        valid = (idx + 1 >= half) & (idx + 1 < n - half)

        # Select valid baseline samples
        baseline = valid & (times >= -0.3) & (times <= 0.05)

        if not baseline.any():
            continue

        # Perform wavelet convolution
        conv = fftconvolve(x, wave[None, None, :], mode="full", axes=-1)

        # Calculate power
        power = np.abs(conv[..., idx + len(wave) // 2]) ** 2

        # Calculate baseline mean
        ref = power[..., baseline].mean(axis=-1, keepdims=True)

        # Calculate relative change from baseline
        result[:, :, k, valid] = (power[..., valid] - ref) / ref

    return result, freqs, times


# Calculate baseline-corrected TFRs for all electrodes
# Calculate TFRs for all electrodes
TFR_object_bl, freqs, times = compute_relative_power(object_epochs)
TFR_face_bl, freqs, times = compute_relative_power(face_epochs)

# Store all electrode names
channels = np.array(object_epochs.ch_names)

# Select individual electrode for plotting
channel = "EEG IO_03-REF"
channel_index = object_epochs.ch_names.index(channel)

# Average across trials
TFR_object_avg = np.mean(TFR_object_bl, axis=0)
TFR_face_avg = np.mean(TFR_face_bl, axis=0)

# Extract selected electrode
object_power = TFR_object_avg[channel_index]
face_power = TFR_face_avg[channel_index]

print(object_power.shape)
print(face_power.shape)


#--------------------------------------------------------------
#Plotting
# Create function for plotting time-frequency representations
def plot_tfr(power, condition):
    fig, ax = plt.subplots(figsize=(12, 6))

    # Generate time-frequency heatmap
    mesh = ax.pcolormesh(
        times, freqs, power, shading="auto", cmap="jet", vmin=-10, vmax=10
    )

    # Add colorbar
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Relative Change in Power")

    # Mark stimulus onset
    ax.axvline(0, color="black", linestyle="--", linewidth=1)

    # Set axis limits
    ax.set_xlim(-0.3, 0.6)
    ax.set_ylim(4, 200)

    # Set labels and title
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"Time-Frequency Representation - {condition} - {channel}")

    plt.tight_layout()

    # Save figure
    figures_dir = Path(__file__).resolve().parent / "figures"
    figures_dir.mkdir(exist_ok=True)

    fig.savefig(figures_dir / f"TFR_{condition}.png", dpi=300, bbox_inches="tight")


# Plot object and face time-frequency representations
plot_tfr(object_power, "Objects")
plot_tfr(face_power, "Faces")

plt.show()

# Save time-frequency data for statistical analysis
np.savez(
    data_dir / "TFR_trials.npz",
    objects=TFR_object_bl,
    faces=TFR_face_bl,
    times=times,
    freqs=freqs,
    channels=channels,
)
