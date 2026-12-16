# Run the paper experiments

The commands assume the [datasets are prepared](data.md) and run from the repository root. Use one output directory per task, model, and seed. A training seed controls model initialization, dropout, and sampling during training.

## MIMIC pretraining

Run the 86-output model for 20 epochs on four visible GPUs. The global training batch is 64. The distributed trainer reduces BCE and R-Drop KL over observed target entries across the four ranks. The paper's downstream transfer runs initialize the encoder with the released epoch-20 weights.

```sh
MIMIC=/path/to/prepared/mimic
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m ecg_cast pretrain \
  --config configs/pretraining/ecg-cast.json --labels "$MIMIC/labels" \
  --packed "$MIMIC/packed" --archive-receipt "$MIMIC/archive_verified.json" \
  --run-dir /path/to/runs/pretraining
```

Use `--dry-run` to print the resolved settings. A completed pretraining run saves `epochs/020/checkpoint.pt`. To reproduce the paper's downstream initialization, use [the released ECG-CAST weights](../checkpoints/ecg-cast.pt).

## Table II benchmark runs

The 250 Hz S4 arms use 2.5-second crops, a training batch of 64, FP32, 100 epochs, and AdamW with a constant learning rate and weight decay both set to 0.001. Each run uses the shared 250 Hz recipe. The input projection, S4 blocks, and task head use the same learning rate. `bce.json` uses a single forward pass. `rdrop.json` and `ecg-cast.json` use two dropout passes of the same input and a symmetric Bernoulli KL term, with its weight ramped to 5 over the first three epochs. The ECG-CAST arm fine-tunes all parameters after replacing the classifier. The matched scratch arm starts from random weights. The trainer reads waveforms from CPU memory and transfers each batch to CUDA. [Protocol matrix](protocol.md)

The ten task directory names shared by both benchmark workflow families are `ningbo`, `cpsc2018`, `cpsc`, `georgia`, `chapman`, `sph`, `zzupecg`, `echonext`, `ptbxl_sub`, and `ptbxl_super`. Use `ptbxl` for the 250 Hz all-label task and `ptbxl_all` for its comparator equivalent. The class and waveform layouts stay tied to the task.

```sh
DATA=/path/to/prepared/ecg-data
TASK=ptbxl
for seed in 42 43 44; do
  for arm in bce rdrop ecg-cast; do
    python -m ecg_cast train s4 --config "configs/benchmarks/s4/$TASK/$arm.json" \
      --data-root "$DATA" --run-dir "/path/to/runs/$TASK/$arm/seed-$seed" \
      --seed "$seed" --gpu 0 || exit
  done
done
```

`plan s4 --config PATH` prints the recipe without data or GPU access. Training verifies the inputs, logs validation metrics, selects the earliest maximum validation macro AUROC, and scores that checkpoint on test at the end. Each run has `config.json`, `history.jsonl`, checkpoint files, `test_metrics.json`, and `test_predictions.npz`. Use `--resume` from the same code revision with the original arguments to continue a run. To check installation and data bindings, add `--smoke` and use a fresh run directory. It exercises two training updates and the validation and test commands.

To evaluate a saved 250 Hz downstream checkpoint separately, supply its task configuration and a separate output directory. This also works with checkpoints from the earlier implementation.

```sh
python -m ecg_cast evaluate s4 --config configs/benchmarks/s4/ptbxl/ecg-cast.json \
  --data-root "$DATA" --checkpoint /path/to/runs/ptbxl/ecg-cast/seed-42/best.pt \
  --split test --output /path/to/evaluations/ptbxl-42 --gpu 0
```

### Comparators

| `--model` | Input | Training |
| --- | --- | --- |
| `s4` | 100 Hz, 2.5 seconds | Scratch, FP32 |
| `net1d` | 500 Hz, 2.5 seconds | Scratch, FP16 mixed precision |
| `ecg_cpc` | 240 Hz, 2.5 seconds | Fine-tuning, FP32 |
| `ecg_jepa` | 250 Hz, 10 seconds | Fine-tuning, FP16 mixed precision |
| `ecg_founder` | 500 Hz, 2.5 seconds | Fine-tuning, FP16 mixed precision |

The three pretrained comparators use learning rates of 0.001, 0.0001, and 0.00001 for the head and the two successive backbone groups. The model wrappers check the pinned workbook, code, and weight files wherever the experiment uses them. ECG-CPC requires its released YAML and the complete 71-label PTB-XL metadata. [Comparator configs](../configs/benchmarks/comparators/experiment.json) · [Upstream checkpoints and code](attribution.md)

Stage each comparator input pack from its prepared native waveform files. For instance:

```sh
python -m ecg_cast prepare comparator cpsc --source "$DATA/cpsc250/processed" \
  --output /path/to/comparators/cpsc
```

For `ptbxl_all`, use the all-label native directory after building the 100 Hz evaluation caches. Use the matching subclass or superclass source and add `--ptbxl-100hz /path/to/comparators/ptbxl_all` for `ptbxl_sub` and `ptbxl_super`. For `echonext`, first assemble the 11-label native pack using `prepare comparator-echonext`. [Data guide](data.md#echonext)

Copy `configs/benchmarks/comparators/inputs.example.json` to a private `inputs.local.json`. Set the upstream checkout, prepared inputs, receipts, and external weight paths. Relative paths resolve from the bindings file. Then run each model and seed for the desired task. Both commands take the same task, model, and input bindings.

```sh
INPUTS=/path/to/comparator-inputs.local.json
for seed in 42 43 44; do
  RUN="/path/to/runs/cpsc/ecg-cpc/seed-$seed"
  python -m ecg_cast train comparator --model ecg_cpc --task cpsc \
    --inputs "$INPUTS" --run-dir "$RUN" --seed "$seed" --gpu 0 --allow-relocated-receipt || exit
  python -m ecg_cast evaluate comparator --model ecg_cpc --task cpsc \
    --inputs "$INPUTS" --run-dir "$RUN" --seed "$seed" --gpu 0 --allow-relocated-receipt || exit
done
```

To evaluate an archived comparator, pass its `best.pt` with `--checkpoint` and give the command a new `--run-dir`. Keep the complete validation history next to the saved checkpoint.

## Figure 1 label efficiency

This experiment has six EchoNext targets, one ECG per patient in the train and validation pools, eight train and validation budgets, and one fixed 5,442-record test cohort. The 120 reported runs come from five models, eight budgets, and three training seeds. The paper cohort uses patient-deduplication seed 42 and stratifier seed 0. All three training seeds see that same cohort membership at each budget.

```sh
ECHO_RAW=/path/to/echonext-1.1.1
SCALE=/path/to/private/echonext-scaling
python -m ecg_cast prepare label-efficiency --raw-dir "$ECHO_RAW" \
  --output "$SCALE" --prepare-waveforms
python -m ecg_cast plan label-efficiency --seed 42
```

Copy and edit [the input bindings example](../configs/label_efficiency/inputs.example.json). Use the same pretrained weights and upstream sources as the Table II comparators. Run the full grid or narrow it with `--model` and `--budget`.

```sh
INPUTS=/path/to/scaling-inputs.local.json
for seed in 42 43 44; do
  python -m ecg_cast train label-efficiency --workspace "$SCALE" --inputs "$INPUTS" \
    --seed "$seed" --gpu 0 || exit
done
```

The five model keys are `s4_scratch`, `s4_mimic_e20`, `ecg_cpc`, `ecg_jepa`, and `ecg_founder`. A single job can use `--model s4_mimic_e20 --budget 1of128`. `evaluate label-efficiency` evaluates a completed fit with the same flags. Training and evaluation retain separate output directories by training seed. [Sampling specifications](../configs/label_efficiency/echonext.json)

## Render the paper artifacts

```sh
python -m ecg_cast results --output-dir build
```

`table-I.*` summarizes the downstream data, `table-II.*` contains benchmark scores and the three-seed bootstrap markings, and `figure-1.*` draws both EchoNext panels. `--tables-only` builds the tables without plotting dependencies. Use the separate Python 3.10 environment from the results guide for plotting. The default build uses the three training seeds in the paper. [Results and significance commands](../results/README.md)
