# Changelog

## 2026-12-17
- Assamese LoRA experiment, prepared but not run on a real model: `asura.finetune` (frozen document
  split, training, base-model comparison, model card), a Kaggle launcher, a serving example with a
  load test, and a CPU smoke test in CI.

## 2026-12-08
- Added an optional LinkML schema and validation workflow for Asura experiment metadata,
  plus an ODK project configuration for ontology lifecycle tooling.

## 2026-12-04
- LangSmith, opt-in and local only: `asura.train` traces with evaluation and per-example generation
  child runs, dataset-backed evaluation experiments per checkpoint (`asura.integrations.langsmith_eval`),
  and automation scripts. Refused in CI, without a key, or for undeclared text data.

## 2026-12-02
- Render Blueprint (`render.yaml`) for hosting the docs as a free Render static site.

## 2026-11-27
- Device-aware training: automatic CUDA / MPS / CPU selection, `ASURA_DEVICE` override.
- Colab/Kaggle notebook `asura_gpu.ipynb`.
- Resume support for sweeps and U3 after out-of-memory crashes on the 8 GB laptop.
- U1 (trust-optimization Goodhart curve) built.
- Documentation site (MkDocs Material) and GitHub Pages workflow.
- `INTEGRATIONS.md`: ~70 tools and APIs by category.

## 2026-11-26
- Asura v0: transformer (RMSNorm, RoPE, SwiGLU, tied embeddings), byte tokenizer, synthetic tasks,
  training loop, evals, seeds × CI sweep runner.
- Smoke test: 95% exact-match on unseen prompts after 9 CPU-minutes.
- Imported Algo lending simulation: results for 5 hypotheses.
- Clean Data Paradox messy-data knobs and sweep.
- U3 self-explanation faithfulness experiment.
