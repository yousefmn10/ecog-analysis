import numpy as np
import matplotlib.pyplot as plt
import mne
from pathlib import Path
from scipy.signal import detrend

# Set file path
data_dir = Path(__file__).resolve().parent / "data" / "SubjectNY394"

# Load preprocessed epochs
epochs_final = mne.read_epochs(
    data_dir / "NY394-clean-epo.fif", preload=True, verbose=False
)

# Select object and face trials
object_epochs = epochs_final["3"]
face_epochs = epochs_final["7"]

#using MNE's filter function to filter the epochs between 1 and 30 Hz using a Butterworth filter
object_filtered = object_epochs.copy().filter(
    l_freq=1,
    h_freq=30,
    method="iir",
    iir_params=dict(order=4, ftype="butter"),
    verbose=False,
)

face_filtered = face_epochs.copy().filter(
    l_freq=1,
    h_freq=30,
    method="iir",
    iir_params=dict(order=4, ftype="butter"),
    verbose=False,
)

#using MNE's apply_function to detrend the filtered epochs using a linear detrending method from scipy.signal.detrend
object_filtered.apply_function(detrend, type="linear")
face_filtered.apply_function(detrend, type="linear")

# Set baseline interval
baseline = (-0.3, -0.05)

# Apply baseline correction
base_obj = object_filtered.copy().apply_baseline(baseline)
base_face = face_filtered.copy().apply_baseline(baseline)

# Calculate average ERPs
object_erp = base_obj.average()
face_erp = base_face.average()

# Set up dictionary for ERP comparison
evokeds = {"Objects": object_erp, "Faces": face_erp}

channel = "EEG IO_03-REF"  # Replace with the desired channel name

# Create figure and axes
fig, ax = plt.subplots(figsize=(12, 6))

# Compare evoked responses
mne.viz.plot_compare_evokeds(
    evokeds,
    picks=channel,
    colors={"Objects": "blue", "Faces": "red"},
    axes=ax,
    show_sensors=False,
    ci=False,
    truncate_xaxis=False,
    truncate_yaxis=False,
    title="ERP Comparison - EEG IO_03-REF",
    show=False,
)

# Set time interval
ax.set_xlim(-0.3, 0.6)

# Prevent lines from extending beyond the axes
for line in ax.get_lines():
    line.set_clip_on(True)
    line.set_clip_path(ax.patch)

plt.tight_layout()

fig.savefig(
    Path(__file__).resolve().parent / "figures" / "erp_comparison.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# Save baseline-corrected ERP trials for statistical analysis
np.savez(
    data_dir / "ERP_trials.npz",
    objects=base_obj.get_data(),
    faces=base_face.get_data(),
    times=base_obj.times,
    channels=base_obj.ch_names,
)
