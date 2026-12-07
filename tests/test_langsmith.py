"""Gates and behavior of the LangSmith integration, with a fake SDK: no network, no key.

CI installs only torch, numpy and pypdf, so every test here runs without the real
`langsmith` package. Each gate the integration promises has a test:
off by default, never from CI, a key is required, one explicit agent address,
the synthetic/public data policy, flush on every exit, and runtime env info omitted.
"""

import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
# The optimizer step imports torch._dynamo lazily. patch.dict(sys.modules) drops modules
# first imported inside it, and torch then fails a second import ("Artifact of
# type=precompile already registered"), breaking later tests such as test_wandb.
# Importing it here, outside any patch, keeps it loaded for the whole run.
import torch._dynamo  # noqa: F401

from asura.data import TOK
from asura.eval import eval_tasks, task_metrics
from asura.integrations import langsmith as ls_int
from asura.integrations import langsmith_eval

FAKE_KEY = "lsv2_pt_not_a_real_key_0000"
AGENT_ENV = {
    "ASURA_LANGSMITH_TRACE": "1",
    "LANGSMITH_API_KEY": FAKE_KEY,
    "LANGSMITH_AGENT_ID": "asura",
    "LANGSMITH_AGENT_ENVIRONMENT": "local",
}


def fake_langsmith():
    """A minimal stand-in for the parts of the SDK the integration uses."""
    calls = []
    clients = []

    class Client:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.flushed = 0
            clients.append(self)

        def flush(self, timeout=None):
            self.flushed += 1

    class _Run:
        def __init__(self):
            self.outputs = None

        def end(self, outputs=None, error=None):
            self.outputs = outputs

    class trace:
        def __init__(self, name, run_type="chain", **kwargs):
            self.name, self.run_type, self.kwargs = name, run_type, kwargs
            self.run = _Run()

        def __enter__(self):
            calls.append(("trace", self.name, self.kwargs))
            return self.run

        def __exit__(self, *exc):
            calls.append(("trace_exit", self.name, exc[0]))
            return False

    @contextmanager
    def tracing_context(**kwargs):
        calls.append(("tracing_context", kwargs))
        yield

    def traceable(**decorator_kwargs):
        def decorate(fn):
            def wrapper(*args, langsmith_extra=None, **kwargs):
                calls.append(("traceable", decorator_kwargs["name"], langsmith_extra))
                return fn(*args, **kwargs)
            return wrapper
        return decorate

    def agent_address(id, environment):
        return {"kind": "AGENT", "id": id, "environment": environment.upper()}

    module = types.ModuleType("langsmith")
    module.Client = Client
    module.trace = trace
    module.tracing_context = tracing_context
    module.traceable = traceable
    module.agent_address = agent_address
    module.calls = calls
    module.clients = clients
    return module


class StubModel:
    """Greedy 'model' that answers from a lookup table, like eval_tasks expects."""

    def __init__(self, answers):
        self.answers = answers

    def eval(self):
        return self

    def generate(self, idx, max_new_tokens, temperature=1.0, stop_token=None):
        prompt = TOK.decode(idx[0].tolist())
        out = TOK.encode(self.answers[prompt] + "\n")[:max_new_tokens]
        return torch.cat([idx, torch.tensor([out], dtype=torch.long)], dim=1)


SYNTH_CFG = {"name": "unit/ls", "data": {"type": "synthetic", "tasks": ["add"]}}


class GateTests(unittest.TestCase):
    def test_off_by_default_and_never_imports_the_sdk(self):
        with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, {"langsmith": None}):
            self.assertIsNone(ls_int.langsmith_settings())
            with ls_int.asura_trace(SYNTH_CFG, seed=0) as run:
                self.assertIsNone(run)
            self.assertEqual(ls_int.max_traced_examples(), 0)

    def test_any_value_but_1_keeps_it_off(self):
        for flag in ("0", "true", "yes", ""):
            with self.subTest(flag=flag):
                self.assertIsNone(ls_int.langsmith_settings({**AGENT_ENV, "ASURA_LANGSMITH_TRACE": flag}))

    def test_refused_in_ci(self):
        for var in ("CI", "GITHUB_ACTIONS"):
            with self.subTest(var=var), self.assertRaisesRegex(RuntimeError, "CI"):
                ls_int.langsmith_settings({**AGENT_ENV, var: "true"})

    def test_no_key_means_no_send_and_no_values_echoed(self):
        env = {k: v for k, v in AGENT_ENV.items() if k != "LANGSMITH_API_KEY"}
        fake = fake_langsmith()
        with patch.dict(sys.modules, {"langsmith": fake}):
            with self.assertRaisesRegex(RuntimeError, "LANGSMITH_API_KEY") as err:
                with ls_int.asura_trace(SYNTH_CFG, seed=0, env=env):
                    self.fail("body must not run without a key")
        self.assertEqual(fake.clients, [])
        self.assertEqual(fake.calls, [])
        self.assertNotIn("asura", str(err.exception).replace("ASURA_", ""))

    def test_errors_never_contain_the_key(self):
        bad = [
            {**AGENT_ENV, "LANGSMITH_PROJECT": "leftover"},
            {**AGENT_ENV, "LANGSMITH_AGENT_ENVIRONMENT": "production"},
            {**AGENT_ENV, "LANGSMITH_AGENT_ID": "Bad_ID"},
        ]
        for env in bad:
            with self.subTest(env=env), self.assertRaises((RuntimeError, ValueError)) as err:
                ls_int.langsmith_settings(env)
            self.assertNotIn(FAKE_KEY, str(err.exception))

    def test_one_explicit_destination(self):
        self.assertEqual(
            ls_int.langsmith_settings(AGENT_ENV),
            {"agent_id": "asura", "environment": "local", "project": None},
        )
        for legacy in ("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT", "LANGCHAIN_SESSION"):
            with self.subTest(legacy=legacy), self.assertRaisesRegex(RuntimeError, legacy):
                ls_int.langsmith_settings({**AGENT_ENV, legacy: "old"})
        no_dest = {k: v for k, v in AGENT_ENV.items() if not k.startswith("LANGSMITH_AGENT")}
        with self.assertRaisesRegex(RuntimeError, "LANGSMITH_AGENT_ID"):
            ls_int.langsmith_settings(no_dest)
        no_env = {k: v for k, v in AGENT_ENV.items() if k != "LANGSMITH_AGENT_ENVIRONMENT"}
        with self.assertRaisesRegex(RuntimeError, "LANGSMITH_AGENT_ENVIRONMENT"):
            ls_int.langsmith_settings(no_env)
        for environment in ("production", "staging", "development"):
            with self.subTest(environment=environment), self.assertRaisesRegex(RuntimeError, "local"):
                ls_int.langsmith_settings({**AGENT_ENV, "LANGSMITH_AGENT_ENVIRONMENT": environment})
        with self.assertRaises(ValueError):
            ls_int.langsmith_settings({**AGENT_ENV, "LANGSMITH_AGENT_ID": "Bad_ID"})
        project_only = {**no_dest, "LANGSMITH_PROJECT": "asura"}
        self.assertEqual(
            ls_int.langsmith_settings(project_only),
            {"agent_id": None, "environment": None, "project": "asura"},
        )

    def test_data_policy_guard(self):
        self.assertEqual(ls_int.data_policy_for({"data": {"type": "synthetic"}}), "synthetic")
        self.assertEqual(ls_int.data_policy_for({"data": {"type": "text", "policy": "public"}}), "public")
        for data in ({"type": "text"}, {"type": "text", "policy": "private"}, {"type": "text", "policy": 1}):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "public"):
                ls_int.data_policy_for({"data": data})

    def test_policy_guard_runs_before_any_client(self):
        fake = fake_langsmith()
        cfg = {"name": "unit/text", "data": {"type": "text", "path": "secret.txt"}}
        with patch.dict(sys.modules, {"langsmith": fake}), self.assertRaises(ValueError):
            with ls_int.asura_trace(cfg, seed=0, env=AGENT_ENV):
                self.fail("body must not run for undeclared text data")
        self.assertEqual(fake.clients, [])


class TraceTests(unittest.TestCase):
    def test_client_omits_runtime_info_and_runs_carry_thread_metadata(self):
        fake = fake_langsmith()
        with patch.dict(sys.modules, {"langsmith": fake}):
            with ls_int.asura_trace(SYNTH_CFG, seed=3, env=AGENT_ENV, inputs={"steps": 1}) as run:
                run.end(outputs={"acc_all": 1.0})
        (client,) = fake.clients
        self.assertIs(client.kwargs.get("omit_traced_runtime_info"), True)
        ctx = next(c[1] for c in fake.calls if c[0] == "tracing_context")
        self.assertIs(ctx["enabled"], True)
        self.assertIs(ctx["client"], client)
        self.assertEqual(ctx["address"], {"kind": "AGENT", "id": "asura", "environment": "LOCAL"})
        self.assertNotIn("project_name", ctx)
        meta = ctx["metadata"]
        self.assertEqual(meta["thread_id"], "unit/ls/seed3")
        self.assertEqual(meta["experiment"], "unit/ls")
        self.assertEqual(meta["seed"], 3)
        self.assertEqual(meta["data_policy"], "synthetic")
        root = next(c for c in fake.calls if c[0] == "trace")
        self.assertEqual(root[1], "asura.train")
        self.assertEqual(root[2]["metadata"]["thread_id"], "unit/ls/seed3")
        for value in meta.values():
            self.assertNotIn(FAKE_KEY, str(value))

    def test_flush_on_normal_exit_and_on_error(self):
        fake = fake_langsmith()
        with patch.dict(sys.modules, {"langsmith": fake}):
            with ls_int.asura_trace(SYNTH_CFG, seed=0, env=AGENT_ENV):
                pass
            with self.assertRaisesRegex(KeyError, "boom"):
                with ls_int.asura_trace(SYNTH_CFG, seed=0, env=AGENT_ENV):
                    raise KeyError("boom")
        self.assertEqual([c.flushed for c in fake.clients], [1, 1])
        self.assertEqual(ls_int.max_traced_examples(), 0, "context must be cleared after exit")

    def test_generate_runs_are_capped_and_carry_metadata(self):
        test = [("add", f"{i}+1=", str(i + 1)) for i in range(5)]
        model = StubModel({p: a for _, p, a in test})
        data = SimpleNamespace(test=test)
        cfg = {**SYNTH_CFG, "langsmith": {"max_traced_examples": 2}}
        fake = fake_langsmith()
        with patch.dict(sys.modules, {"langsmith": fake}):
            with ls_int.asura_trace(cfg, seed=1, env=AGENT_ENV):
                res = eval_tasks(model, data, None, torch.Generator())
        self.assertEqual(res["acc_all"], 1.0)
        generate = [c for c in fake.calls if c[0] == "traceable" and c[1] == "asura.generate"]
        self.assertEqual(len(generate), 2)
        for call in generate:
            self.assertEqual(call[2]["metadata"]["thread_id"], "unit/ls/seed1")
        names = {c[1] for c in fake.calls if c[0] == "traceable"}
        self.assertIn("asura.eval_tasks", names)

    def test_traced_steps_are_plain_calls_when_off(self):
        test = [("add", "1+1=", "2")]
        with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, {"langsmith": None}):
            res = eval_tasks(StubModel({"1+1=": "2"}), SimpleNamespace(test=test), None, torch.Generator())
        self.assertEqual(res, {"acc_add": 1.0, "acc_all": 1.0})

    def test_train_wraps_one_root_run_and_flushes(self):
        cfg = {
            "name": "unit/train",
            "data": {"type": "synthetic", "tasks": ["add"], "digits": 1, "n_train": 40, "n_test": 6},
            "model": {"context_len": 16, "d_model": 16, "n_layers": 1, "n_heads": 2},
            "train": {"steps": 2, "batch_size": 4, "lr": 1e-3, "warmup": 1, "eval_every": 100},
            "eval": {"task_samples": 3, "loss_batches": 1},
            "langsmith": {"max_traced_examples": 2},
        }
        from asura.train import train

        fake = fake_langsmith()
        with tempfile.TemporaryDirectory() as out, patch.dict(sys.modules, {"langsmith": fake}), \
                patch.dict(os.environ, AGENT_ENV, clear=True):
            final = train(cfg, seed=0, out_root=out, verbose=False)
        roots = [c for c in fake.calls if c[0] == "trace"]
        self.assertEqual([r[1] for r in roots], ["asura.train"])
        children = [c[1] for c in fake.calls if c[0] == "traceable"]
        self.assertIn("asura.evaluate", children)
        self.assertEqual(children.count("asura.generate"), 2 * children.count("asura.eval_tasks"))
        self.assertEqual(fake.clients[0].flushed, 1)
        self.assertIn("acc_all", final)


class EvalTests(unittest.TestCase):
    def test_task_metrics_matches_eval_tasks_definitions(self):
        rows = [
            ("add", "5", "5"), ("add", "6", "7"),
            ("add~messy~even", "11", "10"), ("add~messy~even", "10", "10"),
        ]
        self.assertEqual(task_metrics(rows), {
            "acc_add": 0.5, "acc_add~messy~even": 0.5, "plus1_add~messy~even": 0.5, "acc_all": 0.5,
        })

    def test_dataset_name_is_stable_per_data_config(self):
        a = {"type": "synthetic", "tasks": ["add"], "n_test": 600}
        self.assertEqual(langsmith_eval.dataset_name_for(a), langsmith_eval.dataset_name_for(dict(reversed(a.items()))))
        self.assertNotEqual(langsmith_eval.dataset_name_for(a), langsmith_eval.dataset_name_for({**a, "seed": 1}))
        self.assertRegex(langsmith_eval.dataset_name_for(a), r"^asura-synthetic-[0-9a-f]{12}$")

    def test_dataset_refuses_text_data(self):
        with self.assertRaisesRegex(ValueError, "synthetic"):
            langsmith_eval.build_examples({"type": "text", "path": "corpus.txt"}, limit=5)

    def test_examples_come_from_the_held_out_split(self):
        data_cfg = {"type": "synthetic", "tasks": ["add"], "digits": 2, "n_train": 200, "n_test": 20}
        examples = langsmith_eval.build_examples(data_cfg, limit=5)
        self.assertEqual(len(examples), 5)
        first = examples[0]
        self.assertEqual(set(first["inputs"]), {"task", "prompt", "max_new_tokens"})
        self.assertEqual(first["inputs"]["max_new_tokens"], len(first["outputs"]["answer"]) + 4)
        self.assertEqual(first["metadata"]["task"], first["inputs"]["task"])

    def test_evaluators_reproduce_eval_py(self):
        rows = [
            ("add", "5", "5"), ("add", "6", "7"),
            ("add~messy~even", "11", "10"), ("add~messy~even", "10", "10"),
        ]
        inputs = [{"task": t} for t, _, _ in rows]
        outputs = [{"prediction": p} for _, p, _ in rows]
        refs = [{"answer": a} for _, _, a in rows]
        self.assertEqual(
            [langsmith_eval.exact_match(o, r)["score"] for o, r in zip(outputs, refs)], [1, 0, 0, 1]
        )
        summary = langsmith_eval.summary_metrics(inputs, outputs, refs)
        self.assertEqual({r["key"]: r["score"] for r in summary["results"]}, task_metrics(rows))

    def test_checkpoint_must_be_a_pt_file_under_runs(self):
        for path in ("../outside.pt", "C:/Windows/win.ini", "runs/../asura/eval.py", "runs/x/seed0/config.json"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "runs"):
                langsmith_eval.safe_checkpoint_path(path)
        resolved = langsmith_eval.safe_checkpoint_path("runs/smoke/seed0/ckpt.pt")
        self.assertEqual(resolved.parts[-4:], ("runs", "smoke", "seed0", "ckpt.pt"))
        # Relative paths are read from the current folder: another folder's runs/ is refused,
        # never silently swapped for the repository's checkpoint of the same name.
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as other:
            os.chdir(other)
            try:
                with self.assertRaisesRegex(ValueError, "runs"):
                    langsmith_eval.safe_checkpoint_path("runs/smoke/seed0/ckpt.pt")
            finally:
                os.chdir(here)

    def test_experiment_refuses_without_opt_in(self):
        with patch.dict(sys.modules, {"langsmith": None}), self.assertRaisesRegex(RuntimeError, "ASURA_LANGSMITH_TRACE"):
            langsmith_eval.run_experiment("missing.pt", limit=1, env={})


if __name__ == "__main__":
    unittest.main()
