import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

RUN_PY = Path(__file__).resolve().parents[1] / "experiments" / "run.py"


def load_run_module():
    """Import experiments/run.py with asura.train stubbed, so these tests need no torch."""
    stub = types.ModuleType("asura.train")
    stub.train = lambda *a, **k: None
    stub.apply_overrides = lambda cfg, sets: cfg
    spec = importlib.util.spec_from_file_location("asura_run_under_test", RUN_PY)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"asura.train": stub}):
        spec.loader.exec_module(module)
    return module


run = load_run_module()


def fake_train(cfg, seed=0, verbose=False):
    out = Path("runs") / cfg["name"] / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    final = {"val_loss": 1.0 + seed, "params": 1000}
    (out / "final.json").write_text(json.dumps(final))
    return final


class CodeRevisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.repo), *args], check=True, capture_output=True, env=run.git_env())

    def commit_file(self, name="a.py", text="x = 1\n"):
        self.git("init", "-q")
        (self.repo / name).write_text(text)
        self.git("add", name)
        self.git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "init")

    def test_outside_git_is_none(self):
        self.assertIsNone(run.code_revision(self.repo))

    def test_clean_dirty_and_distinct_edits(self):
        self.commit_file()
        clean = run.code_revision(self.repo)
        self.assertRegex(clean, r"^[0-9a-f]{40}$")
        (self.repo / "untracked.json").write_text("{}")
        self.assertEqual(run.code_revision(self.repo), clean)  # untracked configs do not count
        (self.repo / "a.py").write_text("x = 2\n")
        dirty_a = run.code_revision(self.repo)
        self.assertTrue(dirty_a.startswith(clean + "+dirty-"))
        (self.repo / "a.py").write_text("x = 3\n")
        self.assertNotEqual(run.code_revision(self.repo), dirty_a)


    def test_untracked_python_files_count(self):
        self.commit_file()
        clean = run.code_revision(self.repo)
        (self.repo / "new_module.py").write_text("y = 1\n")
        one = run.code_revision(self.repo)
        self.assertTrue(one.startswith(clean + "+dirty-"))
        (self.repo / "new_module.py").write_text("y = 2\n")
        self.assertNotEqual(run.code_revision(self.repo), one)

    def test_broken_untracked_symlink_still_detects_tracked_edits(self):
        self.commit_file()
        clean = run.code_revision(self.repo)
        (self.repo / "stale.py").symlink_to(self.repo / "missing.py")  # broken link
        one = run.code_revision(self.repo)
        self.assertTrue(one.startswith(clean + "+dirty-"))
        (self.repo / "a.py").write_text("x = 2\n")  # a tracked edit still changes the stamp
        self.assertNotEqual(run.code_revision(self.repo), one)

    def test_edits_behind_a_symlink_change_the_stamp(self):
        self.commit_file()
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        target = Path(outside.name) / "custom_task.py"
        target.write_text("k = 1\n")
        (self.repo / "custom_task.py").symlink_to(target)
        one = run.code_revision(self.repo)
        target.write_text("k = 2\n")
        self.assertNotEqual(run.code_revision(self.repo), one)

    def test_untracked_symlink_to_a_folder_does_not_stop_the_run(self):
        self.commit_file()
        (self.repo / "pkg").mkdir()
        (self.repo / "linked.py").symlink_to(self.repo / "pkg")
        self.assertIn("+dirty-", run.code_revision(self.repo))

    def test_unreadable_untracked_file_stops_instead_of_disabling_the_check(self):
        self.commit_file()
        (self.repo / "new_module.py").write_text("y = 1\n")
        real_read = Path.read_bytes

        def failing_read(path):
            if path.name == "new_module.py":
                raise PermissionError("denied")
            return real_read(path)

        with patch.object(Path, "read_bytes", failing_read), self.assertRaises(SystemExit) as cm:
            run.code_revision(self.repo)
        self.assertIn("could not work out the code revision", str(cm.exception.code))
        self.assertIn("new_module.py", str(cm.exception.code))

    def test_git_failure_after_head_reports_the_command(self):
        self.commit_file()
        real_run = subprocess.run

        def failing_status(cmd, *a, **k):
            if "status" in cmd:
                raise subprocess.CalledProcessError(128, cmd, stderr="fatal: index broken")
            return real_run(cmd, *a, **k)

        with patch.object(run.subprocess, "run", failing_status), self.assertRaises(SystemExit) as cm:
            run.code_revision(self.repo)
        self.assertIn("git -C", str(cm.exception.code))
        self.assertIn("index broken", str(cm.exception.code))

    def test_inherited_git_location_is_ignored(self):
        self.commit_file()
        own = run.code_revision(self.repo)
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        subprocess.run(["git", "init", "-q", other.name], check=True, env=run.git_env())
        with patch.dict(os.environ, {"GIT_DIR": str(Path(other.name) / ".git"), "GIT_WORK_TREE": other.name}):
            self.assertEqual(run.code_revision(self.repo), own)
            (self.repo / "a.py").write_text("x = 9\n")
            self.assertNotEqual(run.code_revision(self.repo), own)


class ReuseFinishedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seed = Path(self.tmp.name) / "seed0"
        self.seed.mkdir()

    def finish(self, revision=None):
        (self.seed / "final.json").write_text(json.dumps({"val_loss": 0.5}))
        if revision is not None:
            (self.seed / "revision.txt").write_text(revision + "\n")

    def test_unfinished_seed_is_trained(self):
        self.assertIsNone(run.reuse_finished(self.seed, "abc"))

    def test_same_revision_is_reused(self):
        self.finish("abc")
        self.assertEqual(run.reuse_finished(self.seed, "abc"), {"val_loss": 0.5})

    def test_other_revision_stops(self):
        self.finish("old")
        with self.assertRaises(SystemExit) as cm:
            run.reuse_finished(self.seed, "new")
        self.assertIn("old", str(cm.exception.code))
        self.assertIn("--allow-mixed-revisions", str(cm.exception.code))

    def test_other_revision_allowed_when_asked(self):
        self.finish("old")
        self.assertEqual(run.reuse_finished(self.seed, "new", allow_mixed=True), {"val_loss": 0.5})

    def test_unknown_revisions_are_reused(self):
        self.finish()  # run made before revisions were recorded
        with patch("sys.stderr", io.StringIO()) as err:
            self.assertEqual(run.reuse_finished(self.seed, "abc"), {"val_loss": 0.5})
        self.assertIn("no recorded code revision", err.getvalue())
        self.finish("old")
        self.assertEqual(run.reuse_finished(self.seed, None), {"val_loss": 0.5})  # not in a git checkout


class SweepResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, cwd)
        Path("base.json").write_text("{}")
        Path("sweep.json").write_text(json.dumps(
            {"base": "base.json", "name": "s", "seeds": [0, 1], "metric": "val_loss"}))

    def sweep(self, revision, allow_mixed=False):
        calls = []

        def counting_train(cfg, seed=0, verbose=False):
            calls.append(seed)
            return fake_train(cfg, seed, verbose)

        with patch.object(run, "code_revision", return_value=revision), \
                patch.object(run, "train", counting_train), redirect_stdout(io.StringIO()):
            run.main("sweep.json", allow_mixed=allow_mixed)
        return calls

    def test_resume_on_same_revision_does_not_retrain(self):
        self.assertEqual(self.sweep("rev1"), [0, 1])
        self.assertEqual(Path("runs/s/base/seed0/revision.txt").read_text().strip(), "rev1")
        self.assertEqual(self.sweep("rev1"), [])
        summary = json.loads(Path("runs/s/summary.json").read_text())
        self.assertEqual(summary["code_revision"], "rev1")

    def test_revision_recorded_even_if_training_fails_after_final_json(self):
        def crashing_train(cfg, seed=0, verbose=False):
            fake_train(cfg, seed, verbose)  # final.json written, then the checkpoint save fails
            raise OSError("disk full")

        with patch.object(run, "code_revision", return_value="rev1"), \
                patch.object(run, "train", crashing_train), redirect_stdout(io.StringIO()):
            with self.assertRaises(OSError):
                run.main("sweep.json")
        self.assertEqual(Path("runs/s/base/seed0/revision.txt").read_text().strip(), "rev1")
        with self.assertRaises(SystemExit):  # not silently reused as a legacy seed
            self.sweep("rev2")

    def test_stale_stamp_without_result_is_retrained(self):
        seed = Path("runs/s/base/seed0")
        seed.mkdir(parents=True)
        (seed / "revision.txt").write_text("old\n")
        self.assertEqual(self.sweep("rev1"), [0, 1])
        self.assertEqual((seed / "revision.txt").read_text().strip(), "rev1")

    def test_names_cannot_leave_runs_folder(self):
        self.assertEqual(run.run_path("s", "seed0"), (Path("runs") / "s" / "seed0").resolve())
        for bad in (("..", "x"), ("s/../../x",), ("/tmp/x",)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run.run_path(*bad)
        Path("sweep.json").write_text(json.dumps(
            {"base": "base.json", "name": "../escape", "seeds": [0], "metric": "val_loss"}))
        with self.assertRaises(ValueError):
            self.sweep("rev1")
        self.assertFalse(Path("../escape").exists())

    def test_resume_after_code_change_stops(self):
        self.sweep("rev1")
        with self.assertRaises(SystemExit):
            self.sweep("rev2")
        self.assertEqual(self.sweep("rev2", allow_mixed=True), [])
        summary = json.loads(Path("runs/s/summary.json").read_text())
        self.assertEqual(summary["code_revision"], "rev2")
        self.assertEqual(summary["revision_status"], "mixed")
        self.assertEqual(summary["rows"][0]["seed_revisions"], {"0": "rev1", "1": "rev1"})

    def test_summary_marks_consistent_and_legacy_sweeps(self):
        self.sweep("rev1")
        summary = json.loads(Path("runs/s/summary.json").read_text())
        self.assertEqual(summary["revision_status"], "consistent")
        self.assertEqual(summary["rows"][0]["seed_revisions"], {"0": "rev1", "1": "rev1"})
        Path("runs/s/base/seed1/revision.txt").unlink()  # as if seed 1 predates revision stamps
        with patch("sys.stderr", io.StringIO()):
            self.sweep("rev1")
        summary = json.loads(Path("runs/s/summary.json").read_text())
        self.assertEqual(summary["revision_status"], "unknown")
        self.assertEqual(summary["rows"][0]["seed_revisions"], {"0": "rev1", "1": None})

    def test_revision_status(self):
        self.assertEqual(run.revision_status("a", ["a", "a"]), "consistent")
        self.assertEqual(run.revision_status("a", ["a", "b"]), "mixed")
        self.assertEqual(run.revision_status("a", ["b", None]), "mixed")
        self.assertEqual(run.revision_status("a", ["a", None]), "unknown")
        self.assertEqual(run.revision_status(None, ["a"]), "unknown")


if __name__ == "__main__":
    unittest.main()
