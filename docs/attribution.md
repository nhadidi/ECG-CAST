# Licenses and attribution

## ECG-CAST

The ECG-CAST contributors license their original software under [0BSD](../LICENSE). They dedicate their rights in the trained parameters, 86-label definitions, and project-generated aggregate results under [CC0 1.0 Universal](../LICENSES/CC0-1.0.txt). The pretrained weights carry the [MIMIC-IV-ECG source notice](../checkpoints/README.md). Published comparator scores are credited to their authors in the [results guide](../results/README.md).

## S4 and Reality Check

The bundled `s42.py` and `s4_model.py` derive from AI4HealthUOL’s MIT-licensed ECG-MIMIC implementation, copyright 2023 AI4HealthUOL. The files reproduce the Reality Check version byte for byte. Relative to the MIT source, they use the benchmark’s import path, remove an unused import, and differ in whitespace. The source files retain their S4 credits to HazyResearch. [ECG-MIMIC source](https://github.com/AI4HealthUOL/ECG-MIMIC/tree/556f09c029fe770b8a7832e63eaaf43f13487d9d/src/clinical_ts) · [AI4HealthUOL MIT license](../LICENSES/MIT-AI4HealthUOL.txt) · [Original S4 source](https://github.com/state-spaces/s4) · [S4 Apache-2.0 license](../LICENSES/Apache-2.0.txt)

The comparator runner binds the separately obtained Reality Check source at commit `238409835ef55358a10bbc3459dfa9aaa91ad5e5` and verifies its source files. The comparator checkpoints retain their original authors’ terms. [Reality Check paper](https://arxiv.org/abs/2509.25095) · [Pinned benchmark repository](https://github.com/AI4HealthUOL/ecg-fm-benchmarking/tree/238409835ef55358a10bbc3459dfa9aaa91ad5e5) · [ECG-CPC weights and YAML](https://figshare.com/articles/dataset/ECG-CPC_Checkpoint_zip/30192604?file=58173919) · [ECG-JEPA weights](https://drive.google.com/file/d/1gMOT4xjQQg0GZkY1iE6NuDzua4ALw00l/view) · [ECGFounder weights](https://huggingface.co/PKUDigitalHealth/ECGFounder/tree/main)

## Dataset releases

- ECG-CAST pretraining uses MIMIC-IV-ECG v1.0 by Gow et al. under ODbL 1.0. The preparation pipeline describes the transformations needed to reproduce the derived training database, which follows the source ODbL terms. [Dataset and citation](https://doi.org/10.13026/4nqg-sb35) · [Dataset license](https://physionet.org/content/mimic-iv-ecg/view-license/1.0/) · [Preparation guide](data.md#mimic-pretraining)
- PTB-XL diagnostic mappings organize the standard and hierarchical ECG statements from Wagner et al.’s PTB-XL v1.0.3 under CC BY 4.0. Challenge diagnosis mappings are extracted from the official 2021 Challenge workbook linked by Reyna et al. [PTB-XL source and citation](https://doi.org/10.13026/kfzx-aw45) · [PTB-XL license](https://physionet.org/content/ptb-xl/view-license/1.0.3/) · [Challenge source and workbook](https://moody-challenge.physionet.org/2021/#data) · [Challenge license](https://physionet.org/content/challenge-2021/view-license/1.0.3/)
- The EchoNext evaluation uses release v1.1.1 under its research data use agreement, which calls for sharing code associated with publications with the research community. Obtain the data from PhysioNet under those terms. [EchoNext source](https://physionet.org/content/echonext/1.1.1/) · [EchoNext data use agreement](https://physionet.org/content/echonext/view-dua/1.1.1/)

Obtain benchmark ECGs and follow the release-specific terms in the [dataset guide](data.md).
