# ECoG analysis of faces and objects

Python was used to recreate the figures starting with the ERP plot in the [FieldTrip ECoG tutorial](https://www.fieldtriptoolbox.org/example/spectral/ecog_ny/). The NY394 recording was used to compare how the same electrodes responded when the participant saw faces and objects.

One thing that was interesting was how different the two ERP curves looked at IO_03 around 180 ms. Even with that difference, none of the ERP clusters were significant after correction. There were six significant clusters for high-gamma power and five for the time-frequency analysis using the tutorial on the FieldTrip website linked above.

All the plots are in the [figures folder](figures/).

## Running the code

Download [SubjectNY394.zip](https://download.fieldtriptoolbox.org/tutorial/SubjectNY394.zip) and put the extracted `SubjectNY394` folder inside `data/`. The scripts look for `NY394_VisualLoc_R1.edf` and `NY394_trl.mat` in `data/SubjectNY394/`.

The scripts are ran in this order from the project folder.

```bash
python -m pip install -r requirements.txt
python preprocessing.py
python erp_analysis.py
python hgp_analysis.py
python statistical_analysis.py
python time_frequency.py
python time_frequency_stats.py
```

Close the plot windows to let each script finish. The intermediate results were saved so I could rerun the statistics without having to preprocess the recording every time.
