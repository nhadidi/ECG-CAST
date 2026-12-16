# Rebuild the ECG-CAST paper results

The paper tables and both panels of the EchoNext figure build offline from the aggregate CSVs in `data/`. The default build uses training seeds 42, 43, and 44 for Table II and Figure 1.

Use Python 3.10 with the pinned figure dependencies.

```sh
python -m pip install -r requirements.txt
python reproduce.py --output-dir build
```

`python reproduce.py --tables-only --output-dir build` builds both tables and the published-comparator summary with the standard library.

- `table-I.csv` and `table-I.tex` give the nine dataset cohorts and the three PTB-XL label counts.
- `table-II.csv` and `table-II.tex` give the eight rerun arms and ECG-CAST's gain over matched scratch S4. Gains and means are computed from full-precision scores and rounded at display. The mean counts PTB-XL all once. The three-seed LaTeX table uses the paired-bootstrap markings described below.
- `figure-1.pdf` and `figure-1.png` draw the measured outcomes and fitted error curves in panel A and the paired per-outcome test gain in panel B. `figure-1b-gains.csv` gives the heatmap annotations in AUROC percentage points. The figure uses all six outcomes and the same fixed 5,442 test ECGs for every point.
- `published-comparator-means.csv` supplies the three nine-dataset published means and their differences from the reruns used in the Results text. These published scores come from the original comparator columns. [Reality Check Table 3](https://arxiv.org/html/2509.25095v2#A1.T3)

The data directory includes the benchmark cohort sizes, 264 full-precision AUROCs for Table II, and 27 published scores for the comparison in the text. The downstream CSV has one row per seed and task, with a score for each of the eight models. [Downstream AUROCs](data/downstream-auroc.csv)

## Table II and Figure 1 across three seeds

The 120 EchoNext scaling runs cover five models, eight training fractions, and seeds 42, 43, and 44. The 720 per-label scores cover all six outcomes for each validation-selected checkpoint. The three seeds use the same cohorts and pretrained checkpoints. [Run scores](data/echonext-scaling.csv) · [Per-label scores](data/echonext-per-label.csv)

Table II reports the mean AUROC across the selected seeds for each model and task. Figure 1A fits the curves to the mean score across seeds at each data size. Panel B averages the paired ECG-CAST minus scratch S4 difference for each outcome and size. Use `--benchmark-seeds` and `--scaling-seeds` to build outputs for a specific subset of training seeds.

## Table II significance

Each task's highest unrounded three-seed mean is the reference. For each comparison we draw 1,000 samples of test ECG recordings with replacement, each the size of the original test cohort. Both models and all three seeds use the same recordings within a draw. We compute macro AUROC within each seed, average the three scores for each model, and take their difference. An undefined label AUROC contributes 0.5 to the macro average. The 2.5th and 97.5th percentiles of the differences give the paired 95% interval. This follows the record-level, per-comparison bootstrap of Al-Masud et al., with the mean of seed-specific macro AUROCs as the score. [Reality Check methods](https://arxiv.org/html/2509.25095v2#S3.SS3) · [Ranking code](https://github.com/AI4HealthUOL/ecg-fm-benchmarking/blob/238409835ef55358a10bbc3459dfa9aaa91ad5e5/mimic_evaluation.py#L48-L101)

The LaTeX table bolds and underlines the reference. Other bold entries have a paired interval that includes zero. Intervals are unadjusted for multiple comparisons and reflect test-set sampling for the three fitted runs. The nine-dataset mean is descriptive. The three-seed build reads the released aggregate intervals and checks them against the reported scores. [Table II comparisons](data/table-ii-bootstrap.csv) · [Recompute from authorized test predictions](significance/)
