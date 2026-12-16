# ECG-CAST weights

The ECG-CAST contributors dedicate their rights in the [epoch-20 model weights](ecg-cast.pt) to the public domain under [CC0 1.0 Universal](../LICENSES/CC0-1.0.txt). The [ordered output labels](../configs/pretraining/classes.json) accompany the weights.

ECG-CAST uses information from MIMIC-IV-ECG v1.0 by Gow et al., available under the Open Database License 1.0. The [preparation guide](../docs/data.md#mimic-pretraining) and [implementation](../ecg_cast/data/mimic/) provide the method for recreating the training cohort, targets, masks, and waveform pack from that release. The derived training database is governed by the same ODbL terms. [MIMIC-IV-ECG source and citation](https://doi.org/10.13026/4nqg-sb35) · [MIMIC-IV-ECG license](https://physionet.org/content/mimic-iv-ecg/view-license/1.0/)
