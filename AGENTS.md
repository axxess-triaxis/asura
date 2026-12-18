# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Copilot, Cursor and others) working in this repository.

## Purpose

Asura is a small decoder-only language model written from scratch in PyTorch, and a test bench for turning research claims into controlled experiments (one variable changed, several seeds, 95% CIs).

## Repository map

- `asura/`: core library: `model.py`, `tokenizer.py` (byte-level), `data.py`, `train.py`, `eval.py`, `device.py`
- `asura/integrations/`: optional, off-by-default integrations: W&B, LangSmith, Kaggle, lm-eval, Ollama, ARC-AGI
- `asura/finetune/`: optional LoRA fine-tuning of an existing model (`requirements-finetune.txt`); `serving/` serves the result
- `experiments/`: `run.py` (conditions x seeds runner), `configs/*.json`, per-paper experiments
- `papers/`: `TEMPLATE.md` and one `PLAN.md` per paper (hypothesis, setup, results, verdict)
- `docs/`: MkDocs site; research pages embed `papers/*/PLAN.md`
- `tests/`: unittest suites
- `infra/`: Terraform that manages this GitHub repo
- `asura_gpu.ipynb`: Colab/Kaggle notebook

## Commands

```bash
pip install -r requirements.txt   # torch, numpy, pypdf
python -m unittest discover -s tests -v
python -m asura.train experiments/configs/smoke.json
python experiments/run.py experiments/configs/smoke_sweep.json
pip install mkdocs-material "mkdocstrings[python]" && mkdocs build --strict
```

## CI

`tests.yml` runs the unittest suite on PRs and pushes to `main`; `codeql.yml` scans Python; `docs.yml` builds the site with `mkdocs build --strict` on `main`.

## Rules

- New behaviour goes behind a config flag that defaults off, so baselines never change silently.
- Every experiment gets a `papers/<paper>/PLAN.md`; results need several seeds and CIs, never a single run.
- Sweep results are stamped with the code revision (`experiments/run.py`); do not mix results across revisions.
- Integrations stay optional and read credentials from the environment or notebook secrets, never from configs or code.
- Do not commit `runs/`, checkpoints, `site/`, `.venv/` or `papers/source/`, `papers/text/`.
- Never commit secrets, tokens or `.env` files; document new variables by name only.
- Keep changes small and focused; match the style of the surrounding code.

## Further reading

- `docs/project/contributing.md`: layout, conventions, tests
- `docs/reference/cli.md`: CLI and `summary.json` fields
- `docs/guides/new-experiment.md`: turning a claim into an experiment
- `INTEGRATIONS.md`: optional integrations and their secrets
