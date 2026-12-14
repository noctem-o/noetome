import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from noetome.experiment import run_to
from noetome.provenance import tasks


class Provenance(unittest.TestCase):
    def test_settings_are_not_thread_counts(self):
        with TemporaryDirectory() as d, patch.dict(os.environ, OMP_NUM_THREADS="6"):
            with patch("noetome.experiment.tasks", side_effect=[3, 5]):
                meta = run_to([1], {}, Path(d) / "run")
            info = meta["host"]["threads"]
            self.assertEqual(info["configured"]["OMP_NUM_THREADS"], "6")
            self.assertEqual(info["process_tasks_before"], 3)
            self.assertEqual(info["process_tasks_after"], 5)
            self.assertIsNone(info["executed"])

    def test_unavailable_task_observation_is_unknown(self):
        with patch("os.listdir", side_effect=OSError):
            self.assertIsNone(tasks())
