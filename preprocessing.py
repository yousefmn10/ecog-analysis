#All imports for preprocessing
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import mne
import scipy.io as sio

#file path setting/organization. In need of further analysis
data_dir = Path(__file__).resolve().parent / "data" / "SubjectNY394"
trial_file = data_dir / "NY394_trl.mat"
edf_file = data_dir / "NY394_VisualLoc_R1.edf"

#extracitng experimental data files using scipy to convert to numpy arrays
trial_data = sio.loadmat(trial_file)

#Gets datatype
print(type(trial_data))

#Gets Keys
print(trial_data.keys())

#convert to numpy array
trials = trial_data["trl"]

#prints properties of data
print(trials.shape)
print(trials.dtype)
print(trials.ndim)
print(trials[:10])

#Set up event array with trigger data
onsets = trials[:, 0] - trials[:, 2] - 1
previous_values = np.zeros(len(trials), dtype=int)
stimulus_codes = trials[:, 3]
events = np.column_stack((onsets, previous_values, stimulus_codes)).astype(int)

#setting up raw data with MNE
raw = mne.io.read_raw_edf(edf_file, preload=True)

#sets sampling frequency to a variable
sfreq = 512.0
#print(raw)

#filter eeg

#creates dictionary
channel_types = {}

#loops through edf_file to determine channel types and assign correct types
for channel in raw.ch_names:
    if channel.startswith("EEG"):
        channel_types[channel] = "ecog"
    elif channel.startswith("ECG"):
        channel_types[channel] = "ecg"
    elif channel.startswith("Pulse"):
        channel_types[channel] = "misc"
    elif channel.startswith("DC"):
        channel_types[channel] = "misc"

#sets the channel types 
raw.set_channel_types(channel_types)

#.copy() copies the data set so we don't do something irreversible. Then picks only the ecog channel types for the set and assigns it to ecog
ecog = raw.copy().pick("ecog")

#epoch the data and set the parameters
sfreq = raw.info["sfreq"]  #set sampling frequency to a variable
epochs = mne.Epochs(ecog, events=events, tmin=-0.5, tmax=1, baseline=None, preload=True)
data = epochs.get_data()
print(data)

bad_channels = epochs.ch_names[22]  # sets channel 23 to variable
epochs.info["bads"].append(
    bad_channels
)  # adds channel 23 to the list of bad channels in the epochs info

epochs_clean = epochs.copy().drop_channels(
    epochs.info["bads"]
)  # creates a copy of the epochs object and drops channel 23 from it

data = epochs_clean.get_data()

#determine outliers in maxabs zvalue(deviation from the standard deviation) and maxzvalue(the maximum deviation)
mean = np.mean(
    data, axis=(0, 2), keepdims=True
)  # gets the mean while keeping the dimentsions of the original array
standard_deviation = np.std(data, axis=(0, 2), keepdims=True)

maxabs = np.max(np.abs(data), axis=2)  #maxabs

z_scores = (data - mean) / standard_deviation  # zscore calculation
zvalue = np.mean(np.abs(z_scores), axis=2)  # zvalues calculation
maxzvalue = np.max(np.abs(z_scores), axis=2)

print(data.shape)
print(mean.shape)
print(z_scores.shape)
print(maxabs.shape)
print(zvalue.shape)
print(maxzvalue.shape)

trial_maxabs = np.max(maxabs, axis=1)  # gets the maximum absolute value for each trial
trial_maxzvalue = np.max(maxzvalue, axis=1)  # gets the maximum z value for each trial
trial_zvalue = np.max(zvalue, axis=1)  # gets the maximum z value for each trial


#fucntion for finding outliers in the data using the interquartile range method
def find_outliers(data):
    q1 = np.percentile(data, 25)  # gets the first quartile
    q3 = np.percentile(data, 75)  # gets the third quartile
    iqr = q3 - q1  # calculates the interquartile range

    threshold = q3 + (1.5 * iqr)  # calculates the threshold for outliers

    outliers = np.where(data > threshold)[0]  # finds the indices of the outliers

    return outliers, threshold


# initializing results for outliers and thresholds for maxabs, maxzvalue, and zvalue
out_maxabs, threshold_maxabs = find_outliers(trial_maxabs)
out_maxzvalue, threshold_maxzvalue = find_outliers(trial_maxzvalue)
out_zvalue, threshold_zvalue = find_outliers(trial_zvalue)


#function for plotting outliers in the data
def plot_outliers(trial, outliers, threshold, title, ylabel):
    plt.figure(figsize=(14, 5))
    plt.scatter(range(len(trial)), trial, color="blue", s=15)
    plt.scatter(
        outliers, trial[outliers], color="red", s=30, label="Potential artifacts"
    )
    plt.axhline(y=threshold, color="red", linestyle="--", label="IQR threshold")
    plt.xlabel("Trial index")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()


plot_outliers(
    trial_maxabs,
    out_maxabs,
    threshold_maxabs,
    "Max Absolute Value Outliers",
    "Max Absolute Value",
)
plot_outliers(
    trial_maxzvalue,
    out_maxzvalue,
    threshold_maxzvalue,
    "Max Z-Value Outliers",
    "Max Z-Value",
)
plot_outliers(trial_zvalue, out_zvalue, threshold_zvalue, "Z-Value Outliers", "Z-Value")

#plt.show()

flagged_trials = np.unique(
    np.concatenate((out_maxabs, out_maxzvalue, out_zvalue))
)  # combines the indices of the outliers from maxabs, maxzvalue, and zvalue   

flagged_epochs = epochs_clean[
    flagged_trials
]  # creates a new epochs object with only the flagged trials
flagged_data = flagged_epochs.get_data()  # gets the data from the flagged epochs
print(flagged_data.shape)  # prints the shape of the flagged data

maxabs_channels = np.argmax(maxabs, axis=1)
maxzvalue_channels = np.argmax(maxzvalue, axis=1)
zvalue_channels = np.argmax(zvalue, axis=1)

for trial in out_maxabs:
    channel = maxabs_channels[trial]
    print(trial, epochs_clean.ch_names[channel])

for trial in out_maxzvalue:
    channel = maxzvalue_channels[trial]
    print(trial, epochs_clean.ch_names[channel])

for trial in out_zvalue:
    channel = zvalue_channels[trial]
    print(trial, epochs_clean.ch_names[channel])

unique_channels = np.unique(
    np.concatenate(
        (
            maxabs_channels[out_maxabs],
            maxzvalue_channels[out_maxzvalue],
            zvalue_channels[out_zvalue],
        )
    )
)

#Visualization of flagged epochs for further analysis. This section is commented out to avoid blocking the script execution, but can be uncommented for interactive exploration.
#flagged_epochs.plot(
#   n_epochs=5,
#  n_channels=15,
# scalings="auto",
#block=True
#)

#Finalizing preprocessing
epochs_final = (
    epochs_clean.copy()
)  #Final epochs. Outliers in flagged_epochs are not removed from the final epochs object.

# Investigate stimulus conditions and how many events belong to each condition. 
print(epochs_final.event_id)
print(np.unique(epochs_final.events[:, 2], return_counts=True))

# Save preprocessed epochs for future analysis
epochs_final.save(data_dir / "NY394-clean-epo.fif", overwrite=True, fmt="double")
