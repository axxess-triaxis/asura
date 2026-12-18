"""Tests for asura.finetune. The pipeline tests use a tiny random model on CPU, with no network.

They need requirements-finetune.txt and are skipped without it, unless ASURA_REQUIRE_FINETUNE=1
(set in CI, so that a broken install cannot pass as a skip).
"""
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
for folder in (REPO / "experiments", REPO / "scripts", REPO / "serving"):
    sys.path.insert(0, str(folder))

import finetune_assamese  # noqa: E402
import kaggle_finetune  # noqa: E402
import load_test  # noqa: E402
from asura.finetune import data, paths, report, stats  # noqa: E402

HAVE_LIBS = all(importlib.util.find_spec(m) for m in ("transformers", "peft", "trl", "datasets", "mlflow"))
needs_libs = unittest.skipUnless(HAVE_LIBS or os.environ.get("ASURA_REQUIRE_FINETUNE"),
                                 "needs requirements-finetune.txt")
CONFIG = REPO / "experiments/configs/assamese_lora.json"


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [{"id": str(i), "text": " ".join(f"শব্দ{i}ক{j}" for j in range(20))} for i in range(200)]
        self.cfg = {"corpus": {"path": str(self.root / "c.jsonl")}, "split_salt": "s", "heldout_frac": 0.1,
                    "overlap_ngram": 5, "min_chars": 10}

    def write(self, rows):
        Path(self.cfg["corpus"]["path"]).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    def test_split_does_not_depend_on_row_order(self):
        self.write(self.rows)
        first = data.build_split(self.cfg)[2]
        self.write(self.rows[::-1])
        self.assertEqual(first, data.build_split(self.cfg)[2])
        self.assertTrue(5 < first["counts"]["heldout"] < 40)

    def test_training_document_that_quotes_heldout_text_is_dropped(self):
        self.write(self.rows)
        _, heldout, before = data.build_split(self.cfg)
        train_id = next(r["id"] for r in self.rows if r["id"] not in before["heldout_ids"])
        # five shared words, with different punctuation and spacing
        quote = ",  ".join(heldout[0]["text"].split()[3:8])
        self.write([{**r, "text": r["text"] + "। " + quote} if r["id"] == train_id else r for r in self.rows])
        train, _, after = data.build_split(self.cfg)
        self.assertNotIn(train_id, {d["id"] for d in train})
        self.assertEqual(after["counts"]["train_dropped_for_heldout_overlap"], 1)
        self.assertEqual(after["heldout_sha256"], before["heldout_sha256"])

    def test_changed_corpus_fails_the_frozen_manifest(self):
        self.write(self.rows)
        self.cfg["manifest"] = str(self.root / "m.json")
        Path(self.cfg["manifest"]).write_text(json.dumps(data.build_split(self.cfg)[2]), encoding="utf-8")
        data.load_split(self.cfg)
        self.rows[0]["text"] += " নতুন"
        self.write(self.rows)
        with self.assertRaisesRegex(ValueError, "frozen manifest"):
            data.load_split(self.cfg)

    def test_final_check_catches_a_leak(self):
        doc = {"id": "a", "text": "এক দুই তিনি চাৰি পাঁচ ছয়"}
        with self.assertRaisesRegex(ValueError, "5-word"):
            data.check_no_overlap([doc], data.ngrams("দুই তিনি চাৰি পাঁচ ছয়", 5), set(), 5)
        with self.assertRaisesRegex(ValueError, "both"):
            data.check_no_overlap([doc], set(), {"a"}, 5)

    def test_vowel_signs_stay_inside_words(self):
        self.assertEqual(data.words("অসমীয়া, ভাষা।"), [data.normalize("অসমীয়া"), "ভাষা"])

    def test_committed_manifest_belongs_to_the_committed_config(self):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))["data"]
        manifest = json.loads((REPO / cfg["manifest"]).read_text(encoding="utf-8"))
        self.assertEqual(manifest["corpus"], cfg["corpus"])
        self.assertEqual(manifest["rules"], {k: cfg[k] for k in manifest["rules"]})
        self.assertEqual(len(set(manifest["heldout_ids"])), manifest["counts"]["heldout"])


class ConfigCheckTests(unittest.TestCase):
    def test_paths_must_stay_in_the_allowed_folders(self):
        self.assertEqual(paths.inside(REPO / "runs/../asura"), (REPO / "asura").resolve())
        outside = REPO.parent / "elsewhere"
        with patch.dict(os.environ, {"ASURA_PATH_ROOTS": ""}), \
                patch.object(paths.tempfile, "gettempdir", return_value=str(REPO / "tmp")):
            # the second only shares the start of its name with the repository folder
            for path in (outside / "x.json", f"{REPO}-other/x.json", REPO / "runs/../../x.json", REPO):
                with self.subTest(path), self.assertRaisesRegex(ValueError, "outside the allowed folders"):
                    paths.inside(path)
            os.environ["ASURA_PATH_ROOTS"] = os.pathsep.join([str(REPO / "a"), str(outside)])
            self.assertEqual(paths.inside(outside / "x.json"), (outside / "x.json").resolve())

    def test_config_paths_are_checked_before_use(self):
        with patch.object(paths, "allowed_roots", return_value=[os.path.realpath(REPO)]):
            with self.assertRaisesRegex(ValueError, "outside"):
                data.load_benchmark({"path": str(REPO.parent / "x.jsonl")})

    def test_run_name_is_one_folder_name(self):
        self.assertEqual(paths.run_name("assamese_lora-v1.2"), "assamese_lora-v1.2")
        for name in ("..", "a/b", "a\\b", "", "/a", "a\n", None):
            with self.subTest(name), self.assertRaises(ValueError):
                paths.run_name(name)

    def test_hub_files_are_plain_and_pinned(self):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))["data"]
        for spec in (cfg["corpus"], *cfg["benchmarks"].values()):
            self.assertEqual(paths.hub_file(spec), (spec["repo"], spec["file"], spec["revision"]))
        for bad in ({"file": "../x.jsonl"}, {"repo": "../x"}, {"revision": "main"}):
            with self.subTest(bad), self.assertRaises(ValueError):
                paths.hub_file({**cfg["corpus"], **bad})

    def test_block_sizes_are_checked(self):
        for seq_len, n_blocks in ((0, 1), (-5, 1), ("8", 1), (data.MAX_SEQ_LEN + 1, 1), (8, 0), (8, 1.5)):
            with self.subTest(seq_len=seq_len, n_blocks=n_blocks), self.assertRaisesRegex(ValueError, "whole number"):
                data.pack_blocks([], None, seq_len, 0, n_blocks)

    def test_ci_lock_matches_the_pinned_requirements(self):
        lock = (REPO / "requirements-finetune-ci.txt").read_text(encoding="utf-8")
        for line in (REPO / "requirements-finetune.txt").read_text(encoding="utf-8").splitlines():
            if "==" in line:
                self.assertIn(f"\n{line} \\\n", lock)


class StatsTests(unittest.TestCase):
    def test_seed_interval(self):
        got = stats.seed_interval([1.0, 2.0, 3.0])
        half = 4.303 * 1 / math.sqrt(3)
        self.assertAlmostEqual(got["low"], 2 - half, places=3)
        self.assertAlmostEqual(got["high"], 2 + half, places=3)
        self.assertIsNone(stats.seed_interval([1.0])["low"])
        self.assertEqual(stats.t95(12), stats.t95(10))

    def test_bootstrap_weights_documents_by_length(self):
        got = stats.paired_bootstrap([10, 100], [9, 80], weights=[10, 100], n_boot=500)
        self.assertAlmostEqual(got["mean"], -21 / 110)
        self.assertLess(got["high"], 0)

    def test_verdict(self):
        down, across = {"low": -2, "high": -1}, {"low": -1, "high": 1}
        self.assertEqual(stats.verdict(down, "lower"), "better")
        self.assertEqual(stats.verdict(down, "higher"), "worse")
        self.assertEqual(stats.verdict(across, "lower"), "no clear change")
        self.assertEqual(stats.verdict({"low": None, "high": None}, "lower"), "no clear change")


def fake_summary(status="complete"):
    """A summary with invented numbers, only for testing the card renderer."""
    metrics = {m: 0.5 for m in report.COMPARISONS}
    items = {g: {"nll": [1.0, 2.0], "tokens": [2, 2], "correct": [0, 1]} for g, _, _ in report.COMPARISONS.values()}
    seeds = [{**metrics, "heldout_loss": 0.4 + i / 100, "device": "fake", "dtype": "float16", "train_tokens": 10,
              "train_time_s": 1.0, "train_tokens_per_s": 10.0, "trainable_params": 5} for i in range(3)]
    base = {**metrics, "heldout_ppl": 1.6}
    return {"status": status, "revision_status": "consistent", "code_revision": "abc", "versions": {"torch": "0"},
            "config": {"model": {"name": "org/base", "revision": "r"}}, "base": base, "seeds": seeds,
            "comparison": report.compare(base, items, seeds, [items] * 3)}


class ReportTests(unittest.TestCase):
    template = report.TEMPLATE.read_text(encoding="utf-8")

    def test_card_fills_every_field(self):
        card = report.render_card(fake_summary(), self.template)
        self.assertNotIn("{{", card)
        self.assertIn("org/base", card)

    def test_card_refuses_runs_that_are_not_complete_and_consistent(self):
        for status in ("smoke", "partial"):
            with self.subTest(status), self.assertRaisesRegex(ValueError, "complete real run"):
                report.render_card(fake_summary(status), self.template)
        with self.assertRaisesRegex(ValueError, "revision_status"):
            report.render_card({**fake_summary(), "revision_status": "mixed"}, self.template)

    def test_both_intervals_must_agree(self):
        # the seeds agree on a drop, but the test items do not move
        c = fake_summary()["comparison"]["heldout_loss"]
        self.assertLess(c["difference_over_seeds"]["high"], 0)
        self.assertEqual(c["verdict"], "no clear change")


class RunnerTests(unittest.TestCase):
    def test_time_limit_stops_new_runs_and_reports_them(self):
        started, clock = [], [0.0]

        def job(name, gpu):
            started.append(name)
            clock[0] += 3600

        with patch.object(finetune_assamese.time, "time", lambda: clock[0]):
            skipped = finetune_assamese.run_all(["0", "1", "2", "3"], [None], job, max_hours=2.5)
        self.assertEqual((started, skipped), (["0", "1"], ["2", "3"]))

    def test_failed_run_stops_the_rest(self):
        def job(name, gpu):
            raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            finetune_assamese.run_all(["0", "1"], [None], job, None)


class KaggleBundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo"
        (self.repo / "asura").mkdir(parents=True)
        (self.repo / "asura/x.py").write_text("x = 1\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        for args in (["init", "-q"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "t"]):
            subprocess.run(["git", "-C", str(self.repo), *args], check=True, env=env, capture_output=True)
        for name, value in (("REPO", self.repo), ("BUNDLED", ["asura"])):
            p = patch.object(kaggle_finetune, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_builds_a_private_t4_kernel_tied_to_the_commit(self):
        out = kaggle_finetune.build("someone", self.repo / "out", 10, ["train.steps=5"])
        meta = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
        self.assertIs(meta["is_private"], True)
        self.assertEqual(meta["machine_shape"], "NvidiaTeslaT4")
        script = (out / "run.py").read_text(encoding="utf-8")
        self.assertRegex(script, r'REVISION = "[0-9a-f]{40}"')
        self.assertIn("'--set', 'train.steps=5'", script)
        self.assertIn('os.environ["ASURA_PATH_ROOTS"]', script)

    def test_refuses_uncommitted_code(self):
        (self.repo / "asura/x.py").write_text("x = 2\n")
        with self.assertRaisesRegex(ValueError, "commit your changes"):
            kaggle_finetune.build("someone", self.repo / "out", 10, [])


@needs_libs
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from asura.finetune.tiny import write_fixture

        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {"ASURA_DEVICE": "cpu", "HF_HUB_OFFLINE": "1"})
        env.start()
        cls.addClassCleanup(env.stop)
        cls.root = Path(tmp.name)
        cls.config = write_fixture(cls.root / "fixture")
        cls.summary = finetune_assamese.main([str(cls.config), "--out-root", str(cls.root / "runs")])
        cls.run_dir = cls.root / "runs" / "assamese_lora_smoke"

    def load(self, path=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = path or self.root / "fixture/model"
        return AutoModelForCausalLM.from_pretrained(path).eval(), AutoTokenizer.from_pretrained(path)

    def test_run_is_marked_as_smoke_and_learns(self):
        self.assertEqual(self.summary["status"], "smoke")
        self.assertEqual(len(self.summary["seeds"]), 2)
        self.assertLess(self.summary["comparison"]["heldout_loss"]["tuned"]["mean"], self.summary["base"]["heldout_loss"])

    def test_outputs_and_tracking(self):
        for name in ("summary.json", "results.md", "base/items.json", "seed0/adapter/adapter_config.json",
                     "seed1/log.jsonl"):
            self.assertTrue((self.run_dir / name).exists(), name)
        self.assertEqual(len(list((self.root / "fixture/mlruns").glob("*/*/metrics/heldout_ppl"))), 3)

    def test_finished_runs_are_reused_but_not_under_another_config(self):
        with patch.object(finetune_assamese, "run_job", side_effect=AssertionError("should not run again")):
            again = finetune_assamese.main([str(self.config), "--out-root", str(self.root / "runs")])
            self.assertEqual(again["seeds"], self.summary["seeds"])
            with self.assertRaisesRegex(SystemExit, "different config"):
                finetune_assamese.main([str(self.config), "--out-root", str(self.root / "runs"), "--set", "train.lr=0.5"])

    def test_scores_match_one_text_at_a_time(self):
        """Windows, batching and padding must not change the loss."""
        import torch

        from asura.finetune.evaluate import score_texts

        model, tok = self.load()
        texts = ["অসম নদী " * 40, "পাহাৰ", "গাঁও মানুহ ভাষা " * 9]
        got = score_texts(model, tok, texts, window=32, max_batch_tokens=128)
        for text, nll, count in zip(texts, got["nll"], got["tokens"]):
            ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]])
            self.assertEqual(count, ids.shape[1] - 1)
            expected = 0.0
            for i in range(0, ids.shape[1] - 1, 31):
                window = ids[:, i:i + 32]
                logits = model(window).logits[0, :-1]
                expected += torch.nn.functional.cross_entropy(logits, window[0, 1:], reduction="sum").item()
            self.assertAlmostEqual(nll, expected, delta=1e-3 * max(1, expected))

    def test_multiple_choice_matches_full_logits(self):
        from asura.finetune.evaluate import mc_prompt, score_multiple_choice

        model, tok = self.load()
        items = data.load_benchmark({"path": str(self.root / "fixture/as.jsonl")})
        got = score_multiple_choice(model, tok, items, max_batch_tokens=2000)["pred"]
        letters = [tok(f" {c}", add_special_tokens=False)["input_ids"][-1] for c in "ABCD"]
        for item, pred in zip(items, got):
            ids = tok(mc_prompt(item), add_special_tokens=False, return_tensors="pt")["input_ids"]
            self.assertEqual(pred, int(model(ids).logits[0, -1, letters].argmax()))

    def test_text_model_loads_from_a_vision_language_checkpoint(self):
        """Qwen3.5 is published as a vision-language checkpoint; we load only its language model."""
        import torch
        from transformers import AutoModelForCausalLM, Qwen3_5Config, Qwen3_5ForConditionalGeneration

        text, _ = self.load()
        full = Qwen3_5ForConditionalGeneration(Qwen3_5Config(
            text_config=text.config.to_dict(),
            vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2,
                           "out_hidden_size": text.config.hidden_size}))
        full.save_pretrained(self.root / "vlm")
        loaded, info = AutoModelForCausalLM.from_pretrained(self.root / "vlm", output_loading_info=True)
        self.assertFalse(info["missing_keys"])
        self.assertTrue(torch.equal(loaded.model.embed_tokens.weight,
                                    full.model.language_model.embed_tokens.weight))
        self.assertTrue(torch.equal(loaded.model.layers[0].mlp.down_proj.weight,
                                    full.model.language_model.layers[0].mlp.down_proj.weight))

    def test_merge_serve_and_load_test(self):
        import torch
        from cpu_server import Generator, make_server
        from peft import PeftModel

        from asura.finetune.merge import merge

        merged_dir = merge(self.run_dir / "seed0", self.root / "merged", dtype="float32")
        base, tok = self.load()
        ids = tok("অসম নদী পাহাৰ", return_tensors="pt", add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            before = base(ids).logits
            adapter = PeftModel.from_pretrained(base, str(self.run_dir / "seed0/adapter")).eval()(ids).logits
            merged = self.load(merged_dir)[0](ids).logits
        self.assertTrue(torch.allclose(adapter, merged, atol=1e-4))
        self.assertFalse(torch.allclose(before, merged, atol=1e-4))

        server = make_server(Generator(str(merged_dir)), port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        result = load_test.run_level(url, "any", requests=6, concurrency=3, max_tokens=4)
        self.assertEqual((result["ok"], result["errors"]), (6, 0), result)
        self.assertGreater(result["output_tokens_per_s"], 0)
        bad = load_test.run_level(url, "any", requests=1, concurrency=1, max_tokens=10_000)
        self.assertEqual(bad["errors"], 1)


if __name__ == "__main__":
    unittest.main()
