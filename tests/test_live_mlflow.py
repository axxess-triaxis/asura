"""Live test: MLflow tracking through the integration's own log_mlflow_run, against a real local store.

Skipped unless mlflow is installed (requirements-integrations.txt), so the offline suite needs no extra
packages. The integration only allows local tracking stores, so this runs the real MLflow client against a
temporary SQLite store, with no network or credentials: it logs a run, then reads it back through MlflowClient.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from asura.integrations.tracking import log_mlflow_run


@unittest.skipUnless(importlib.util.find_spec("mlflow"), "mlflow not installed; live MLflow test skipped")
class LiveMlflowTest(unittest.TestCase):
    def test_run_is_logged_and_read_back(self):
        from mlflow.tracking import MlflowClient

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            uri = "sqlite:///" + Path(tmp, "mlflow.db").resolve().as_posix()
            config = {
                "name": "live-mlflow",
                "model": {"layers": 2, "dim": 64},
                "train": {"steps": 10, "api_key": "must-not-be-logged"},
                "tracking": {"enabled": True, "uri": uri, "experiment": "asura-live-test"},
            }
            log_mlflow_run(config, {"val_loss": 1.25, "steps": 10, "ok": True}, seed=7)

            client = MlflowClient(tracking_uri=uri)
            experiment = client.get_experiment_by_name("asura-live-test")
            self.assertIsNotNone(experiment)
            runs = client.search_runs([experiment.experiment_id])
            self.assertEqual(len(runs), 1)
            run = runs[0]
            self.assertEqual(run.info.run_name, "live-mlflow-seed7")
            self.assertEqual(run.data.params["seed"], "7")
            self.assertEqual(run.data.params["model.layers"], "2")
            self.assertNotIn("train.api_key", run.data.params)
            self.assertEqual(run.data.metrics, {"val_loss": 1.25, "steps": 10.0})


if __name__ == "__main__":
    unittest.main()
