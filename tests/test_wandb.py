import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from asura.integrations.wandb_tracking import WandbRun, require_wandb, wandb_settings


class WandbSettingsTests(unittest.TestCase):
    def test_off_by_default(self):
        self.assertIsNone(wandb_settings({}))
        self.assertIsNone(wandb_settings({"wandb": {"enabled": False}}))

    def test_defaults_when_enabled(self):
        s = wandb_settings({"wandb": {"enabled": True}})
        self.assertEqual((s["mode"], s["project"], s["tags"]), ("online", "asura", []))

    def test_rejects_bad_values_and_credentials(self):
        for bad in ({"enabled": "yes"}, {"enabled": True, "mode": "cloud"},
                    {"enabled": True, "api_key": "x"}, {"enabled": True, "tags": "a"},
                    {"enabled": True, "project": 3}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                wandb_settings({"wandb": bad})
        with self.assertRaises(ValueError):
            wandb_settings({"wandb": True})

    def test_missing_dependency_is_reported(self):
        with patch.dict(sys.modules, {"wandb": None}):
            with self.assertRaises(RuntimeError):
                require_wandb()


class WandbRunTests(unittest.TestCase):
    def test_logs_scalars_and_final_summary(self):
        run = MagicMock()
        run.summary = {}
        fake = SimpleNamespace(init=MagicMock(return_value=run))
        cfg = {"name": "smoke", "model": {"d_model": 64}, "train": {"lr": 1e-3}}
        settings = wandb_settings({"wandb": {"enabled": True, "mode": "offline"}})
        with patch.dict(sys.modules, {"wandb": fake}):
            wb = WandbRun(cfg, settings, seed=2)
            wb.log({"step": 5, "loss": 1.5, "note": "x", "flag": True})
            wb.finish({"acc_add": 0.9, "seed": 2})
        kwargs = fake.init.call_args.kwargs
        self.assertEqual((kwargs["mode"], kwargs["name"], kwargs["group"]), ("offline", "smoke-seed2", "smoke"))
        self.assertEqual(kwargs["config"]["model"]["d_model"], 64)
        run.log.assert_called_once_with({"loss": 1.5}, step=5)
        self.assertEqual(run.summary["final/acc_add"], 0.9)
        run.finish.assert_called_once_with(exit_code=0)


class TrainWiringTests(unittest.TestCase):
    def test_train_streams_records_and_closes_run(self):
        import tempfile, json
        from pathlib import Path
        from asura.train import train
        cfg = json.loads(Path("experiments/configs/smoke.json").read_text())
        cfg["name"] = "wbwire"
        cfg["train"].update({"steps": 2, "log_every": 1, "eval_every": 100})
        cfg["wandb"] = {"enabled": True, "mode": "disabled"}
        run = MagicMock()
        run.summary = {}
        fake = SimpleNamespace(init=MagicMock(return_value=run))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"wandb": fake}),                 patch("asura.train.evaluate", return_value={"acc_all": 1.0}):
            train(cfg, seed=0, out_root=tmp, verbose=False)
        logged_steps = [c.kwargs["step"] for c in run.log.call_args_list]
        self.assertEqual(logged_steps, [0, 1])
        run.finish.assert_called_once_with(exit_code=0)


if __name__ == "__main__":
    unittest.main()
