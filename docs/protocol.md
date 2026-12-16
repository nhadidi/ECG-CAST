# Paper protocol

The same prepared record IDs, split indices and ordered target columns are used across the models for each task. The [cohort inventory](../configs/benchmarks/data/cohorts.json) identifies the data pack and class file for each task. The [input fingerprints](../configs/benchmarks/data/prepared-input-fingerprints.json) bind the ordered metadata, split arrays, labels and waveform files. Follow the [data preparation guide](data.md) to recreate these inputs.

## Cohorts and optimizer updates

| Dataset or view | Train / validation / test ECGs | Targets | Native rate | Cohort definition | Updates per epoch |
| --- | --- | ---: | ---: | --- | ---: |
| Ningbo | 27,836 / 3,490 / 3,482 | 68 | 500 Hz | Challenge folds from sorted IDs. The input specification permits 2.5 s and the shortest retained ECG is 10 s. | 434 |
| CPSC 2018 | 5,484 / 694 / 689 | 9 | 500 Hz | Challenge folds from sorted IDs, 10 s minimum | 85 |
| CPSC-Extra | 2,755 / 341 / 345 | 33 | 500 Hz | Challenge folds from sorted IDs, 10 s minimum | 43 |
| Georgia | 8,213 / 1,045 / 1,028 | 50 | 500 Hz | Challenge folds from sorted IDs, 10 s minimum | 128 |
| Chapman | 8,520 / 1,062 / 1,064 | 42 | 500 Hz | Workbook order, one 10 s ECG per patient | 133 |
| SPH | 20,616 / 2,577 / 2,577 | 35 | 500 Hz | Metadata order and patient-grouped folds. Complete native windows from variable-length ECGs. | 322 |
| PTB-XL | 17,418 / 2,183 / 2,198 | 71, 23, or 5 | 500 Hz | Official patient folds and 10 s ECGs. The three tasks share waveform rows and use separate target matrices. | 272 |
| ZZU pECG | 9,860 / 1,234 / 1,234 | 58 | 500 Hz | Prepared patient-disjoint folds, 10 s minimum | 154 |
| EchoNext benchmark | 72,475 / 4,626 / 5,442 | 11 | 250 Hz | Release splits in release order, 10 s ECGs | 1,132 |
| EchoNext Figure 1 | 204–26,218 / 36–4,626 / 5,442 | 6 | 250 Hz | Eight fixed, patient-deduplicated training and validation cohorts, stratified by targets, age and sex. The release test split is fixed. | 3, 6, 12, 25, 51, 102, 204, 409 |
| MIMIC-IV-ECG pretraining | 709,587 / 40,271 / 39,101 | 86 | 500 Hz | Technically eligible 10 s ECGs with machine reports, sorted by waveform path and split by patient hash | 11,087 |

An update uses one complete batch of 64 distinct crops. Each downstream epoch drops the incomplete final training batch. MIMIC uses a global batch of 64 across four ranks with 16 crops each. Figure 1 uses training seeds 42, 43, and 44 on the same sample at each budget.

## Optimization and windowing

| Arm | Model rate and crop | Objective and initialization | Optimization and precision |
| --- | --- | --- | --- |
| MIMIC S4 pretraining | 250 Hz, 2.5 s | Random initialization. The mean BCE across two dropout passes plus symmetric Bernoulli KL. Both terms are summed over observed entries and normalized by the global observed count. | 20 epochs, AdamW, constant 0.001 learning rate and 0.001 weight decay, FP32 |
| S4 250 Hz | 250 Hz, 2.5 s | Random initialization, one BCE pass | 100 epochs, uniform AdamW, constant 0.001 learning rate and 0.001 weight decay, FP32 |
| S4 250 Hz + R-Drop | 250 Hz, 2.5 s | Random initialization, averaged BCE and symmetric Bernoulli KL from two dropout passes of the same crop | Same 250 Hz downstream optimizer |
| ECG-CAST | 250 Hz, 2.5 s | Epoch-20 pretrained encoder, new task head and fresh optimizer. Same R-Drop objective as the matched scratch arm. | Same 250 Hz downstream optimizer |
| S4 100 Hz | 100 Hz, 2.5 s | Random initialization, BCE | 100 epochs, AdamW, constant 0.001 learning rate and 0.001 weight decay, FP32 |
| Net1D | 500 Hz, 2.5 s | Random initialization, BCE | 100 epochs, AdamW, constant 0.001 learning rate and 0.001 weight decay, FP16 mixed precision with gradient scaling |
| ECG-CPC | 240 Hz, 2.5 s | Released encoder, fresh head, BCE | 100 epochs, AdamW, constant head/later/earlier rates of 0.001/0.0001/0.00001, weight decay 0.001, FP32 |
| ECG-JEPA | 250 Hz, 10 s | Released encoder, fresh head, BCE | Same differential rates, FP16 mixed precision |
| ECGFounder | 500 Hz, 2.5 s | Released encoder, fresh head, BCE | Same differential rates, FP16 mixed precision |

The four-layer S4 has width 512, state dimension 8, bidirectional blocks, dropout 0.2, and mean temporal pooling. R-Drop increases its KL coefficient on each optimizer update until it reaches 5 at the end of epoch 3. Downstream labels are binary. MIMIC's observation masks exclude uncertain, comparative, and conflicting findings from both terms. [MIMIC label rules](labels.md)

All 250 Hz S4 downstream arms use batch and microbatch size 64. They check gradient norms for nonfinite values and use a fixed epoch budget. They use no finite gradient clipping threshold, EMA, or early stopping. The comparator paths also take one batch of 64 crops per update, use constant rates and apply no gradient clipping. Mixed-precision paths use gradient scaling. The original CPSC-Extra runs used three AdamW groups at the same rate and decay. The uniform optimizer uses those same settings for every parameter.

Waveforms are read from CPU memory or memory-mapped arrays. The trainers take one random native-rate crop per training ECG. For resampled arms, they crop first and then resample to the model rate with the Resampy Kaiser filter. The 500-to-250 Hz S4 paths share a batched implementation with the same tap order and rounding. MIMIC calibrates the native integer samples to millivolts before the float32 resampler. Benchmark native packs supply float waveforms in canonical lead order. EchoNext supplies 250 Hz waveforms after lead-wise median filtering, percentile clipping and dataset-level standardization. The runner casts these values to float32. The native 500 Hz benchmark arms use the prepared amplitudes in millivolts.

The 250 Hz native-rate NumPy streams retain their dataset-specific constants and exclusive crop bound. EchoNext generates its discrete permutation and crop starts with the original PyTorch CUDA streams, including an advance of the crop generator between batches. The waveform reads and transfers follow those starts. Comparator training uses the original DataLoader permutation and worker crop streams. The S4 100 Hz, Net1D, and foundation paths keep their evaluation sigmoid device and dtype.

## Selection and evaluation

Downstream models select the earliest checkpoint attaining the maximum recording-level validation macro AUROC. The foundation models monitor the float32 representation of that score. All 171 archived foundation runs give the same winner using the unrounded score. Within each ECG, evaluation averages the probabilities across complete nonoverlapping crops. A downstream class with an undefined AUROC contributes 0.5. MIMIC's validation selection uses macro AUROC over defined classes for its held-out evaluation. The downstream initialization is the fixed epoch-20 weights.

The eligible recording IDs matched across the three foundation comparators for each Table II task and Figure 1 fraction. Each retained the complete prepared split. This includes the 27,836 / 3,490 / 3,482 Ningbo ECGs at the 10 s JEPA window. The ordered test targets and class labels in the saved prediction arrays matched the prepared inputs for all 171 foundation runs.

## Net1D numerical handling

Net1D runs with FP16 autocast and gradient scaling. The paper runs use the pinned per-seed and per-task recovery schedule. From the recorded recovery epoch, the trainer replaces input NaNs with zero and applies `torch.nan_to_num` to logits in their original dtype before computing loss or probabilities. For a run with recovery, the final test uses the same forward rule. See the [comparator settings](../configs/benchmarks/comparators/experiment.json).

Of 33 Net1D runs, 21 switched to this rule. The archived counters record nonfinite logits during training or validation for 19 of those runs. Seven validation winners came from epochs using recovery. Those winners had zero nonfinite validation logits, and all 21 recovered runs had zero nonfinite test logits from the selected checkpoints. The original selected-checkpoint scores remain the paper scores.
