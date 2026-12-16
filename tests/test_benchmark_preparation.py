import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ecg_cast.__main__ import main


class BenchmarkPreparationTest(unittest.TestCase):
    def test_preparers_reach_raw_source_validation(self):
        for task, first_input in (("chapman", "ECGData.zip"), ("sph", "metadata.csv")):
            with self.subTest(task=task), TemporaryDirectory() as work:
                raw = Path(work) / "raw"
                raw.mkdir()
                output = Path(work) / "prepared"

                with self.assertRaises(FileNotFoundError) as error:
                    main(["prepare", task, "--raw-root", str(raw), "--output", str(output)])

                self.assertEqual(Path(error.exception.filename), raw / first_input)
                self.assertFalse(output.exists())
