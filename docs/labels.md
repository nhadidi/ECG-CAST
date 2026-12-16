# Machine-report pretraining labels

ECG-CAST uses the automated interpretations distributed with the open MIMIC-IV-ECG v1.0 release. Each row in `machine_measurements.csv` is one ECG, and the 18 fields `report_0` through `report_17` contain individual statements or empty strings. Preparation joins on both study and subject identifiers, retains technically eligible ECGs with a nonempty normalized report, and sorts the cohort by waveform path. It assigns splits by a fixed hash of the patient identifier, so repeated ECGs from the same patient stay together while their labels are extracted independently. [MIMIC-IV-ECG v1.0](https://physionet.org/content/mimic-iv-ecg/1.0/)

## Matching and aggregation

The full ordered vocabulary and exact matching rules live in [ecg_cast/labels.py](../ecg_cast/labels.py). They encode machine-report language and have not been independently validated as clinical diagnoses. The authoritative definitions include aliases, exclusion patterns, and patterns for differential and unresolved statements.

1. Normalize each field using Unicode NFKC and case folding. Remove a leading `Summary:`, collapse whitespace, and trim surrounding whitespace, dots, and asterisks. Parse each field separately.
2. Match the patterns against the field. Commas, semicolons, and the words `with` and `and` bound the local clause around a match. Apply target exclusions within that clause. A comparison marker anywhere in the field makes its findings comparative. Otherwise, uncertainty cues in the local prefix or immediate postfix take priority, then applicable negation in the clause, then affirmation.
3. An explicit differential masks the candidate findings as uncertain when the clause would otherwise affirm them. Overlapping ordinary matches are handled by the differential rule. Independent mentions still count. An unresolved phrase such as `indeterminate QRS axis` or `regular supraventricular rhythm` can make multiple targets uncertain and sets a report annotation. These phrases do not establish a positive diagnosis.
4. Combine mentions across all 18 fields of that ECG. Affirmation and explicit negation together produce a conflicting state. Otherwise the priority is affirmation, uncertainty, comparison, explicit negation, then unmentioned.

| Resolved state | Numeric state | Binary target | Observed for loss |
|---|---:|---:|---:|
| Affirmed | 1 | 1 | Yes |
| Explicitly negative | 0 | 0 | Yes |
| Unmentioned | −1 | 0 | Yes |
| Uncertain | 2 | 0 | No |
| Comparative | 3 | 0 | No |
| Conflicting | 4 | 0 | No |

The final three rows have a stored target of zero and a false mask, so they contribute no loss. A finding that is unmentioned in a usable report contributes as an observed negative.

## Candidate and retained targets

There are **94 current-finding definitions** after folding the nonsustained subtype into ventricular tachycardia. Preparation retains a finding if **at least one eligible training ECG** has an affirmed state. The threshold is applied to ECGs rather than patients, and the first affirmative ECG suffices. The eight exclusions each had zero affirmed ECGs in training, validation, and test.

- Multifocal atrial tachycardia
- Junctional bradycardia
- Ventricular fibrillation
- Wide QRS rhythm
- Junctional escape
- Bifascicular block
- Pericarditis pattern
- Biventricular pacing

The rule table also includes three report-wide categories with the `global_summary` role. They are outside the 94 findings and the 86-output classifier.

| Global summary | Affirmed training ECGs | Validation | Test |
|---|---:|---:|---:|
| Normal ECG | 139,434 | 7,889 | 7,675 |
| Borderline ECG | 153,554 | 8,656 | 8,380 |
| Abnormal ECG | 317,520 | 18,350 | 17,386 |

## Prepared files

Run `python -m ecg_cast prepare mimic --archive /path/to/mimic-iv-ecg-1.0.zip --output /path/to/prepared`. The archive is verified before extraction. Waveform QC and packing use the native 500 Hz data, with canonical lead order and calibration stored for 250 Hz processing during training. The output includes `labels/`, `packed/`, and `archive_verified.json`. Allow about 220 GiB for the archive, extracted waveforms, and packed data. The preparation guide in the repository README covers environment installation and pretraining.

The training bundle contains ordered ECG identifiers and split indices, the 86 class names, `int8` states, `float32` binary targets, and boolean observation masks. These six files are checked against the [paper inputs' fingerprints](../configs/pretraining/mimic-inputs.sha256). The annotations file also retains the nonsustained VT state for provenance. Pretraining consumes the binary target matrix. The waveform measurements and report flags are not additional regression targets.

| Partition | ECGs | Positive label entries | Observed label entries | Masked label entries |
|---|---:|---:|---:|---:|
| Train | 709,587 | 1,847,027 | 60,569,104 | 455,378 |
| Validation | 40,271 | 104,961 | 3,437,652 | 25,654 |
| Test | 39,101 | 100,624 | 3,338,353 | 24,333 |
