"""Regression check for restarting transfer before any epoch was committed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ecg_cast.training.downstream import train
from ecg_cast.training.recipe import s4_recipe


class S4RestartTest(unittest.TestCase):
    def test_first_epoch_restart_repeats_transfer(self):
        def build_model(classes, *, cache_dir):
            model = torch.nn.Linear(2, classes)
            model.cuda = lambda: model
            return model

        def transfer(model, *_args, **_kwargs):
            with torch.no_grad():
                model.weight.fill_(3)
            return {"source_epoch": 20}

        data = SimpleNamespace(classes=["criterion"], n_train=64, n_val=4, sampler_backend="fixture")
        config = {**s4_recipe("cpsc", "ecg-cast"), "gpu": "0", "tensorboard_root": "unused"}
        with TemporaryDirectory() as directory, patch.multiple(
            "torch.cuda", is_available=lambda: True, get_device_name=lambda: "fixture",
            reset_peak_memory_stats=lambda: None,
        ), patch.multiple(
            "ecg_cast.training.downstream", verified_inputs=lambda *_args, **_kwargs: "fixture",
            configure_runtime=lambda _: None, train_epoch=lambda *_args, **_kwargs: None,
        ), patch("ecg_cast.models.s4.create_model", side_effect=build_model), patch(
            "ecg_cast.training.datasets.benchmark_data", return_value=data
        ), patch("ecg_cast.training.transfer.load_backbone", side_effect=transfer) as apply_transfer, patch(
            "torch.utils.tensorboard.SummaryWriter"
        ):
            run = Path(directory)
            train(config, run)
            initialization = (run / "initialization.json").read_bytes()
            self.assertEqual(json.loads((run / "status.json").read_text())["epoch"], 0)
            self.assertFalse((run / "epochs").exists())

            train(config, run, resume=True)
            self.assertEqual(apply_transfer.call_count, 2)
            self.assertEqual((run / "initialization.json").read_bytes(), initialization)


if __name__ == "__main__":
    unittest.main()
