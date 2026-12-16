# ECG-CAST

ECG-CAST is a four-layer bidirectional S4 encoder for 12-lead ECGs at 250 Hz. It was pretrained to predict 86 findings extracted from machine-generated MIMIC-IV-ECG reports and fine-tuned on 11 downstream tasks. This repository provides a curated reproduction of the experimental protocol and results reported in the paper.

## Installation

Use a Python 3.12 environment on CUDA-capable Linux for training and evaluation. The reference environment used PyTorch 2.7.1, CUDA 12.8, and PyKeOps 2.3. Install Git LFS for the model weights if you use a Git checkout, and install a C++ build toolchain for PyKeOps. The preparation commands can run on CPU. Install from the repository root or extracted source release so the commands can find the experiment configs and input fingerprints.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/training.txt -r requirements/data.txt
python -m pip install -e .
python -m ecg_cast --help
```

Use the [dataset guide](docs/data.md) to obtain and prepare the releases. The [label methods](docs/labels.md) explain the 94 current-finding candidates, the 86 retained labels, and the exact masking rules. [Authoritative label definitions](ecg_cast/labels.py)

## Load ECG-CAST

The source-and-weights archive includes the checkpoint. In a Git checkout, download it with Git LFS from the repository root.

```sh
git lfs pull --include=checkpoints/ecg-cast.pt
```

[`ecg-cast.pt`](checkpoints/ecg-cast.pt) contains the trained parameters from epoch 20 of the MIMIC-IV-ECG pretraining run, including the classifier. Its output order follows the [86 pretraining labels](configs/pretraining/classes.json).

```python
import json
from pathlib import Path

import torch

from ecg_cast.models.s4 import create_model, use_linear_projection
from ecg_cast.training.common import seed_all

classes = json.loads(Path("configs/pretraining/classes.json").read_text())
weights = torch.load("checkpoints/ecg-cast.pt", map_location="cpu", weights_only=True)
seed_all(42)
model = create_model(len(classes), cache_dir=Path(".cache/ecg-cast")).cuda()
use_linear_projection(model)
model.load_state_dict(weights, strict=True)
model.eval()
```

The model takes float32 ECGs in millivolts at 250 Hz. Each 2.5-second crop has shape `[batch, 12, 625]` in lead order `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`. For native 500 Hz recordings, prepare each 1,250-sample crop with [the 250 Hz resampler](ecg_cast/data/resampling.py). The classifier returns one logit per finding. Recording scores average sigmoid probabilities over complete, nonoverlapping crops.

## Reproduce the experiments

| Paper workflow | Command | Configuration |
| --- | --- | --- |
| 20-epoch MIMIC pretraining | `python -m ecg_cast pretrain` | [`configs/pretraining/ecg-cast.json`](configs/pretraining/ecg-cast.json) |
| 250 Hz S4 and ECG-CAST, Table II | `python -m ecg_cast train s4` | [`configs/benchmarks/s4/`](configs/benchmarks/s4/) |
| Reality Check comparators, Table II | `python -m ecg_cast train comparator` and `evaluate comparator` | [`configs/benchmarks/comparators/`](configs/benchmarks/comparators/) |
| EchoNext label efficiency, Figure 1 | `python -m ecg_cast prepare label-efficiency` and `train label-efficiency` | [`configs/label_efficiency/`](configs/label_efficiency/) |

The [experiment guide](docs/experiments.md) gives the full commands, maps model arms to configurations, and explains checkpoint selection and evaluation. [Protocol matrix](docs/protocol.md)

## Rebuild Tables I and II and Figure 1

This uses the committed aggregate scores. Use a separate Python 3.10 environment for the pinned figure dependencies. The results build runs on CPU with no ECG data. The default build uses training seeds **42, 43, and 44**. For Figure 1, each training fraction uses the same EchoNext records across the three seeds. [Results and bootstrap guide](results/)

```sh
python -m pip install -r results/requirements.txt
python -m ecg_cast results --output-dir build
```

## Code layout

- `ecg_cast/labels.py` defines the ordered MIMIC vocabulary and extraction rules.
- `ecg_cast/data/` prepares and verifies data releases.
- `ecg_cast/models/` contains the shared S4 model.
- `ecg_cast/training/downstream.py` runs 250 Hz downstream S4 and the S4 label-efficiency arms. Its `datasets/` package defines the CPU waveform readers and crop streams.
- `ecg_cast/training/mimic/` implements the distributed masked pretraining objective.
- `ecg_cast/benchmarks/` runs the S4, Net1D, and foundation comparators. `ecg_cast/efficiency/` prepares and launches the fixed EchoNext cohorts.
- `configs/` defines the recipes and inputs. `results/` generates the paper artifacts.

[Implementation and verification notes](docs/verification.md) · [Data and upstream attribution](docs/attribution.md)

## License

Original ECG-CAST code is available under [0BSD](LICENSE). The project’s rights in the trained weights and its aggregate results are dedicated under [CC0 1.0](LICENSES/CC0-1.0.txt). The [checkpoint notice](checkpoints/README.md) and [third-party notices](docs/attribution.md) accompany the release.
