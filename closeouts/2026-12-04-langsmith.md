# Closeout: LangSmith traces, evals and automations (2026-12-04)

**Request:** the founder asked, "Complete full Langsmith setup; into Asura. Traces, Evals, automations" (relayed by the AXXESSTRIAXIS session). The plan was approved before any edit.
**Branch:** `feat/langsmith-traces-evals`, from `origin/main` at `5e745c3`.
**Status:** code and unit tests done. The live trace, evaluation experiment and automations are **not verified**, because they need the founder's LangSmith key and agent (see Pending).

## What changed
- `asura/integrations/langsmith.py`: a single gate, `langsmith_settings`. It is off unless `ASURA_LANGSMITH_TRACE=1`, refused in CI, needs a key, and needs exactly one destination: the agent address `LANGSMITH_AGENT_ID` with `LANGSMITH_AGENT_ENVIRONMENT=local`, or a project alone.
  - `data_policy_for` lets through synthetic data, or text data whose config says `"policy": "public"`.
  - `asura_trace` opens the root `asura.train` run.
  - `traced` makes a step a child run while a trace is active and a plain call otherwise.
  - The client uses `omit_traced_runtime_info=True` and is flushed in `finally`.
  - `log_eval_metrics` is kept and now goes through the same gate.
- `asura/eval.py`: two shared helpers, `greedy_answer` (one decode path) and `task_metrics` (one metric definition). `evaluate`, `eval_loss`, `eval_tasks` and the per-example `asura.generate` are traced steps, capped by `langsmith.max_traced_examples` (default 50).
- `asura/train.py`: `train()` wraps the run in one root trace. The training body moved unchanged into `_train()`.
- `asura/integrations/langsmith_eval.py` (new): builds a dataset from a checkpoint's held-out synthetic split and runs `langsmith.evaluate`. Its evaluators reproduce `eval_tasks`. Text data is refused.
- `scripts/langsmith-env.ps1` (new): reads the key from the clipboard, checks the `lsv2_` prefix, clears the clipboard, and runs one command with the key in that process only.
- `scripts/langsmith_automations.py` (new): a dry run by default. `--apply` creates the annotation queue and the online code evaluator, then reads them back.
- `scripts/langsmith_readback.py` (new): reads the live trace and the experiments back and checks them.
- `tests/test_langsmith.py` (new, 20 tests), the `INTEGRATIONS.md` LangSmith section, and `docs/project/changelog.md`.

## What did not change
- CI does not install `langsmith`, so the tests use a fake SDK.
- No W&B or MLflow behaviour changed. Training curves are not sent to LangSmith.
- Tracing never runs from CI, Kaggle or Colab, or in any environment other than `local`.
- No LLM-as-judge evaluators.

## Verified (raw)
Red first: the new tests were written before the code.
```
ImportError: cannot import name 'task_metrics' from 'asura.eval'
Ran 1 test in 0.002s
FAILED (errors=1)
```
Full suite after implementation, Python 3.14.7, torch 2.15.0+cpu, langsmith 0.16.6:
```
python -m unittest discover -s tests -v
Ran 41 tests in 14.605s
OK
```
After the SonarCloud fix below: `Ran 42 tests in 4.733s` / `OK`.
Baseline on `main` (`5e745c3`), for comparison: `Ran 22 tests ... OK`.

Error found and closed during the work:
- **What failed:** with the new tests in the same process, `test_wandb.TrainWiringTests` failed with `AssertionError: Artifact of type=precompile already registered in mega-cache artifact factory`.
- **Cause:** the new train test ran AdamW inside `patch.dict(sys.modules)`, which imports `torch._dynamo` lazily. On exit, `patch.dict` removed `torch._dynamo` from `sys.modules`, while torch's artifact registry kept its entry. The next import then failed.
- **Fix:** import `torch._dynamo` at the top of the test module, outside any patch. The full suite is green afterwards.

SonarCloud on the first push of PR #12 failed its quality gate with one issue: `pythonsecurity:S8707` (MAJOR), path traversal from the `--checkpoint` CLI argument into `_sha256()` (`langsmith_eval.py:62`).
- **Regression test first:** `test_checkpoint_must_be_a_pt_file_under_runs` failed with 5 errors before the fix.
- **Fix:** `safe_checkpoint_path` accepts only a `.pt` file that resolves inside the repo's `runs/`. Experiment metadata records the repo-relative path, so no local user folder name is uploaded.

Review findings (gitar-bot on PR #12), all three fixed:
- The key helper stripped every `--` argument. Now only a leading separator is stripped; a probe shows the child receives `['--', '-k', 'foo']`.
- Replacing the clipboard item does not clear Windows clipboard history (Win+V). Docs and the helper now say so, and the helper warns when history is on. It is on for this machine (`EnableClipboardHistory = 1`), so the founder should delete the key entry from Win+V after use.
- A relative `--checkpoint` was resolved against the repo root, not the current folder. It now resolves from the current folder and must still land inside the repo's `runs/`. A test covers another folder's `runs/` being refused. Suite: `Ran 42 tests` / `OK`.

`python -m pyflakes` on the changed files: clean. The repo has no linter config. Pyflakes does flag 5 unused imports in files this PR does not touch (`asura/__init__.py` re-exports, and the dependency probes in `tracking.py` and `wandb_tracking.py`); they are left as they are.

The key helper was tested with the clipboard step stubbed out, so the founder's clipboard was never read:
```
flag 1 agent asura local project None keyprefix lsv2_
exit 0; parent still has key: False
```

## Pending (founder, one batched ask)
1. Create the LangSmith agent `asura`, environment `local`, in the same workspace as `axxess-triaxis` (US endpoint). If the workspace turns out to be project-based, use project `asura` instead.
2. Copy the key, then run through `scripts/langsmith-env.ps1`:
   - a small traced training run, then `scripts/langsmith_readback.py`;
   - `python -m asura.integrations.langsmith_eval --checkpoint runs/clean_data_paradox/C0_clean_only/seed0/ckpt.pt --limit 50`, then a readback with `--dataset`;
   - `scripts/langsmith_automations.py --apply`.
3. The UI-only automations listed in `INTEGRATIONS.md`: the evaluator rule filter, the error rule, the wrong-answer dataset rule, and the alert.

Until step 2 is done and its readback passes, the live trace, the experiment and the automations stay **not verified**.

## Decision ledger
- **Decision:** LangSmith carries per-example generation traces and dataset-backed experiments. W&B keeps the training curves.
- **Why:** to avoid duplicating W&B, and because only LangSmith shows what the model generated on each prompt.
- **What changed:** see above.
- **Architecture boundary:** `langsmith` is imported only after the gate passes, so CI and torch-only installs never need it.
- **Product boundary:** synthetic data and declared-public text only; the `local` environment only.
- **Verification:** 42 of 42 unit tests pass. The live checks are pending.
- **Outcome:** Pending, review by 2026-12-18.
- **Follow-up:** the founder steps above.
