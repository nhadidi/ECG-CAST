# Prepare the ECG datasets

Use the original dataset releases below. Store the downloaded files, prepared waveforms, patient-linked manifests, and run outputs in a private data workspace. The repository provides preprocessing code, class definitions, and input checksums. [Cohort inventory](../configs/benchmarks/data/cohorts.json)

| Task | Release | Prepared directory under `$DATA` |
| --- | --- | --- |
| CPSC-Extra, CPSC 2018, Georgia, Ningbo | [PhysioNet Challenge 2021 v1.0.3](https://physionet.org/content/challenge-2021/1.0.3/) | `cpsc250`, `cpsc2018250`, `georgia250`, `ningbo250` |
| PTB-XL all, subclasses, superclasses | [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | `ptbxl250`, `ptbxl250_sub`, `ptbxl250_super` |
| EchoNext | [EchoNext v1.1.1](https://physionet.org/content/echonext/1.1.1/) | `echonext250` |
| ZZU pECG | [ZZU pECG v1](https://doi.org/10.6084/m9.figshare.27078763.v1) | `zzupecg250` |
| Chapman | [Chapman ECG v2](https://figshare.com/collections/ChapmanECG/4560497/2) | `chapman250` |
| SPH | [SPH ECG v1](https://springernature.figshare.com/collections/5779802/1) | `sph250` |
| MIMIC-IV-ECG | [MIMIC-IV-ECG v1.0](https://physionet.org/content/mimic-iv-ecg/1.0/) | Set a separate `$MIMIC` directory |

Run the commands from the repository root with the [preparation dependencies](../requirements/data.txt). Set `$DATA` to a new or existing private data root and `$UPSTREAM` to a checkout of the Reality Check benchmark at `238409835ef55358a10bbc3459dfa9aaa91ad5e5`. Keep linked files and their targets below `$DATA` when using the 250 Hz verifier. [Pinned upstream checkout](https://github.com/AI4HealthUOL/ecg-fm-benchmarking/tree/238409835ef55358a10bbc3459dfa9aaa91ad5e5)

## MIMIC pretraining

Download the release ZIP, including `machine_measurements.csv` and the ECG waveform files. Allow about 220 GiB for the archive, extracted files, and packed waveforms. [MIMIC-IV-ECG release](https://physionet.org/content/mimic-iv-ecg/1.0/)

```sh
MIMIC=/path/to/prepared/mimic
python -m ecg_cast prepare mimic --archive /path/to/mimic-iv-ecg-1.0.zip --output "$MIMIC"
```

The command verifies the release, checks waveform eligibility, aligns each study with its machine report, and writes `labels/`, `packed/`, and `archive_verified.json`. The 20-epoch training configuration uses the patient-disjoint cohorts of 709,587 train, 40,271 validation, and 39,101 held-out recordings. [Label extraction methods](labels.md)

## CPSC 2018, Georgia, and Ningbo

Preserve the release-relative `training/cpsc_2018/`, `training/georgia/`, and `training/ningbo/` directories in `$CHALLENGE_RAW`. Set `$CHALLENGE_SUMS` to the full published checksum index. The preparer reads the diagnosis mappings from the workbook in `$UPSTREAM` and checks them against the paper's fingerprints. It uses lexicographic record order, the task's minimum recording length, and the seed-0 Reality Check stratifier. [Official checksum index](https://physionet.org/files/challenge-2021/1.0.3/SHA256SUMS.txt)

```sh
mkdir -p "$DATA"
for task in cpsc2018 georgia ningbo; do
  python -m ecg_cast prepare challenge "$task" --raw-root "$CHALLENGE_RAW" \
    --checksums "$CHALLENGE_SUMS" --upstream "$UPSTREAM" \
    --output "$DATA/${task}250/processed"
done
```

The benchmark authors' original file ordering was unavailable. The reported model comparisons use the same reconstructed folds.

## CPSC-Extra

Place the release's 3,453 `.hea` and `.mat` pairs in `$CPSC_RAW`. The command preserves the released diagnosis mapping and this study's seed-0 split and 10-second filter. It verifies the resulting 33-target cohort against the paper input fingerprints. [CPSC-Extra release files](https://physionet.org/files/challenge-2021/1.0.3/training/cpsc_2018_extra/)

```sh
mkdir -p "$DATA/.prepare"
python -m ecg_cast prepare cpsc-extra --raw-dir "$CPSC_RAW" \
  --sha256-manifest "$CHALLENGE_SUMS" --upstream "$UPSTREAM" \
  --output-root "$DATA/.prepare/cpsc"
ln -s .prepare/cpsc/data "$DATA/cpsc250"
```

An existing `cpsc250/processed` tree can be used directly. The optional `--prepared-dir` and `--original-lock` arguments to the CPSC-Extra preparer also support rebinding the archived native pack with its original private file inventory.

## PTB-XL

Set `$PTBXL_RAW` to the release directory containing both label CSVs and `records500/`. The commands preserve the official folds and 71-label order, and prepare four nonoverlapping crop-first evaluation windows per ECG. The two hierarchy tasks share the same waveforms and folds with separate 23- and 5-label matrices.

```sh
mkdir -p "$DATA/.prepare"
PTBXL_NATIVE="$DATA/.prepare/ptbxl-native"
python -m ecg_cast prepare ptbxl-native \
  --raw-dir "$PTBXL_RAW" --output-dir "$PTBXL_NATIVE" --upstream "$UPSTREAM"
python -m ecg_cast prepare ptbxl-250hz \
  --source-dir "$PTBXL_NATIVE" --output-root "$DATA/.prepare/ptbxl250" --upstream "$UPSTREAM"
ln -s .prepare/ptbxl250/data "$DATA/ptbxl250"
python -m ecg_cast prepare ptbxl-hierarchy --data-root "$DATA"
```

For the 100 Hz S4 comparator, add the 100 Hz evaluation caches and row maps to the **native** directory. The 250 Hz view stores its own crop caches and can share the native waveform file.

```sh
python -m ecg_cast prepare ptbxl-100hz --processed-dir "$PTBXL_NATIVE" --upstream "$UPSTREAM"
```

`prepare ptbxl-250hz --bind-existing` can also verify and link an existing native pack that already contains the 250 Hz caches.

## EchoNext

Use the release CSV `echonext_metadata_100k.csv` and the three `EchoNext_{train,val,test}_waveforms.npy` files. For the full 11-target S4 benchmark, place these four files in `$DATA/echonext250/raw` and generate the finite-input masks.

```sh
python -m ecg_cast prepare s4-inputs echo-masks --data-root "$DATA"
```

For the 11-target comparator pack, use `prepare comparator-echonext --raw-dir "$ECHO_RAW" --output "$ECHO_NATIVE"` before the comparator binder. For the six-target label-efficiency experiment, use `prepare label-efficiency` directly on the release. The latter deduplicates train and validation by patient and builds eight cohorts. [Experiment commands](experiments.md)

## ZZU pECG

Place `AttributesDictionary.csv`, `DiseaseCode.csv`, and `ECGCode.csv` in `$ZZU_METADATA`. Extract the native WFDB waveforms into `$ZZU_WAVEFORMS`, preserving their original layout.

```sh
python -m ecg_cast prepare zzu --raw "$ZZU_METADATA" --waveforms "$ZZU_WAVEFORMS" \
  --out "$DATA/zzupecg250/processed"
```

## Chapman and SPH

For Chapman, set `$CHAPMAN_RAW` to a directory containing `ECGData.zip` and `Diagnostics.xlsx`. For SPH, place `metadata.csv`, `code.csv`, and `records.tar.gz` in `$SPH_RAW`. The SPH preparer checks their published checksums. [SPH ECG metadata](https://api.figshare.com/v2/articles/17912441) · [SPH codebook](https://api.figshare.com/v2/articles/17912507) · [SPH waveforms](https://api.figshare.com/v2/articles/17912444)

```sh
python -m ecg_cast prepare chapman --raw-root "$CHAPMAN_RAW" --output "$DATA/chapman250/processed"
python -m ecg_cast prepare sph --raw-root "$SPH_RAW" --output "$DATA/sph250/processed"
```

Chapman retains workbook order. SPH retains metadata order and groups recordings by patient. Both use the same exact 500-to-250 Hz crop resampler as MIMIC.

## Verify 250 Hz S4 inputs

You can check a prepared tree independently of a GPU run. The verifier writes the input manifest and `reports/<task>_verified_inputs.json` into the named run directory. Tasks with a separate receipt for the full data also write `reports/<task>_verified_inputs_with_test.json`. It checks file bytes and records current file identities for resume.

```sh
python -m ecg_cast prepare s4-inputs verify ptbxl --data-root "$DATA" --run-dir /path/to/ptbxl-run
```

Use the task identifier from `configs/benchmarks/s4`. Recordings and labels are scored only when the selected model is evaluated. [Training and evaluation commands](experiments.md)
