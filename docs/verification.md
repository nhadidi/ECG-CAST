# Verification

The [protocol matrix](protocol.md) lists data membership, crop, optimizer, precision and selection settings. The comparisons below use original experiment configurations, saved validation histories and selected models as references. The published score files and the released epoch-20 weights retain their original checksums.

## Archive checks

- All 264 Table II scores and all 120 Figure 1 scores match the archived test metrics from the selected checkpoints, at their stored precision. The Figure 1 launch plans and eight subset fingerprints agree with the archived plans and prepared cohorts.
- The 99 Table II 250 Hz S4 histories each contain 100 validation epochs. Their earliest best validation epochs and test scores match the reported results. EchoNext and Ningbo BCE seed 42 have completed 100-epoch histories with the same selected epochs as earlier checkpoint snapshots.
- The 99 Table II and 72 Figure 1 foundation histories select the same checkpoint with Python and float32 scores. Their prepared cohorts retain every recording under the corresponding model's minimum window length. Their saved test targets and classes match the ordered prepared split.
- EchoNext validation originally motivated increasing the S4 rate from 100 to 250 Hz and choosing an R-Drop coefficient of 5. The exploratory PTB-XL checks followed those choices. The published 100 Hz comparator keeps the benchmark's S4 time-step setting.
- The Net1D archives identify the runs and epochs that used numerical recovery. The [protocol](protocol.md#net1d-numerical-handling) gives the recorded counts and the scope of the forward rule.

## Data and model checks

- All 86 MIMIC output labels and released tensors match the paper checkpoint. The packed cohort passed the release receipt, all 386 shard records, and the target and observation-mask hash checks. The parser rules, patient hash namespace, cohort logic, masks and training objective keep the same definitions.
- Compared the revised MIMIC loader on a packed-waveform fixture with the reference loader. Calibrated crops, cached and uncached batch values, ordered predictions, per-rank targets, observation masks and global observed counts matched exactly. Four-rank CPU checks covered prediction gathering on uneven and empty rank slices and a distributed masked update. The loss, gradients, parameters, AdamW state and random-number state matched the reference update exactly.
- The 250 Hz native data checks used prepared CPSC-Extra, CPSC 2018, Georgia, Ningbo, Chapman, SPH, PTB-XL and ZZU pECG. The checks cover all three PTB-XL target sets. The compared row IDs, ordered targets, seeded training plans, crops and evaluation windows matched exactly. EchoNext matched the original CUDA crop streams and selected windows on the full benchmark and tested Figure 1 budgets (1/128, 1/16, and 100%). The shared stratifier recreated the prepared CPSC 2018, Georgia, Ningbo, Chapman, SPH, and ZZU pECG splits.

## Executable checks

- The 250 Hz S4 entry points resolved all 99 Table II and 48 Figure 1 S4 recipes. On CPSC-Extra, replacing the three identical AdamW groups with uniform AdamW reproduced the representative first update for all three arms bit for bit. Crop order, model state, forward logits, loss, gradients, and random-number state matched. The actual CPSC-Extra entry point ran all three arms through optimization, validation, checkpoint selection and test export. The Figure 1 transfer entry point performed the same checks at 1/128 budget with six-target predictions for the fixed 5,442-record test split.
- The shared 250 Hz trainer replayed the archived PTB-XL seed-42 BCE winner at epoch 27. All 2,198 test predictions and their ordered IDs, targets, and label names exactly matched the previous reproduction implementation. The replay macro AUROC was 0.943585389. The CPSC-Extra seed-42 ECG-CAST winner at epoch 32 also produced bit-identical test predictions from the original and shared trainers on the same GPU. Its replay macro AUROC differs from the archived host's score by 0.00000057.
- The shared 100 Hz S4 comparator evaluated the saved PTB-XL seed-43 winner at epoch 36 on all 2,198 test ECGs. On the same GPU, the original and unified trainers produced bit-identical four-crop probabilities, recording probabilities, and targets. Local test macro AUROC was 0.942738272 versus 0.942740782 on the original run host.
- All 165 Table II comparator configurations were checked against the archived settings and results. The compact configuration resolves to the same settings, including the Figure 1 foundation weights and source hashes. Short fits on real PTB-XL recordings exercised all five comparator paths through optimization, validation, checkpoint selection and test export. The three foundation paths loaded the pinned pretrained weights. With deterministic kernels for comparison, representative updates matched the reference logits, BCE, gradients, updated state and random-number state for S4 100 Hz, both Net1D numerical paths, and all three foundation models.
- The results build regenerated Tables I and II, Figure 1 and the numerical outputs from the pinned aggregate files. These match the reference render after accounting for PDF creation metadata.

## Scope

Equivalence checks describe the inputs and operations that were compared. Exact fixed-input results and short training checks do not establish identical full training trajectories across hardware and software. The distributed objective was tested across four CPU ranks. The full four-GPU pretraining trajectory was outside the verification scope. The benchmark authors' original ordering is unavailable for some reconstructed cohorts. The compared models use the same reconstruction. Published results use training seeds 42, 43, and 44. Figure 1 uses the same data selections across those seeds at each budget.

[Upstream sources and distribution terms](attribution.md)
