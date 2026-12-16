# Recompute the Table II comparisons

The three-seed paper table builds from the [aggregate comparisons](../data/table-ii-bootstrap.csv) with `python results/reproduce.py --tables-only --benchmark-seeds 42 43 44`. Recomputing the intervals requires the recording-level test predictions in an authorized workspace. The predictions must come from the validation-selected checkpoint for each of the eight models and seeds 42, 43, and 44.

## Obtain and align test predictions

Use the [benchmark commands](../../docs/experiments.md#table-ii-benchmark-runs) to train and evaluate the three seeds. Use the final `test_predictions.npz` from each run.

Create a local JSON manifest with one `tasks` entry per benchmark and one `jobs` entry per model and seed. This example shows the entry for one run. Each task requires all 24 jobs.

```json
{
  "tasks": {"echonext": {"prepared_dir": "prepared/echonext"}},
  "jobs": [
    {
      "task": "echonext",
      "model": "ecg_cpc",
      "seed": 42,
      "predictions": "runs/ecg-cpc/42/echonext/test_predictions.npz",
      "test_metrics": "runs/ecg-cpc/42/echonext/test_metrics.json",
      "source_prepared_dir": "prepared/echonext"
    }
  ]
}
```

Paths resolve relative to the manifest. The prepared directory supplies `classes.json`, `records.csv`, `targets.npy`, and `splits.npz`. The packer checks that predictions refer to the same test ECGs and that the reordered label matrix matches the frozen targets. For a prediction archive without ECG IDs, give the exact `source_prepared_dir` when the evaluator emits predictions in that directory's frozen test order. If the archive uses a legacy ID namespace but stores verified original row positions, set `"row_alignment": "row_indices"`. The packer also accepts ordered `record_ids` and `labels` sidecars as JSON or NPY vectors.

Use task keys `ningbo`, `cpsc2018`, `cpsc`, `georgia`, `chapman`, `sph`, `ptbxl_all`, `zzupecg`, `echonext`, `ptbxl_sub`, and `ptbxl_super`. Model keys are `net1d`, `s4_100`, `s4_250`, `s4_250_rdrop`, `ecg_cpc`, `ecg_jepa`, `ecg_founder`, and `ecg_cast`. The EchoNext input is the 11-outcome downstream evaluation used in Table II.

## Regenerate predictions for an existing 250 Hz checkpoint

Use the already selected checkpoint from the archived run and its matching task configuration. The evaluator checks the prepared cohort and writes the test predictions into a separate directory. Use the original selected test metrics in the manifest to cross-check the regenerated prediction scores.

```sh
python -m ecg_cast evaluate s4 --config configs/benchmarks/s4/ningbo/ecg-cast.json \
  --data-root /private/ecg-data --checkpoint /private/completed-run/best.pt \
  --split test --gpu 0 --output /private/ningbo-evaluation
```

## Run the bootstrap

Use Python 3.12 and the pinned analysis dependencies.

```sh
python -m pip install -r results/significance/requirements.txt
python results/significance/pack_predictions.py /private/manifest.json /private/aligned
python results/significance/bootstrap.py --input /private/aligned/*.npz \
  --output /private/table-ii-bootstrap.json --csv /private/table-ii-bootstrap.csv
```

The bootstrap uses a fixed random stream per task and model pair. Recording-level inputs and aligned prediction archives stay in the authorized workspace. The CSV and JSON outputs contain aggregate results.
