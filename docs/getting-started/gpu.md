# Run on a free GPU

Asura automatically uses the best device it finds: NVIDIA GPU → Apple GPU → CPU
(`asura/device.py`). No code changes needed.

Force a device with an environment variable:

```powershell
$env:ASURA_DEVICE = "cpu"   # or cuda, mps
```

The notebook clones the code from
[github.com/axxess-triaxis/asura](https://github.com/axxess-triaxis/asura), so
there is nothing to upload. Re-running cell 2 pulls the latest code instead of
cloning again.

## Option A: Google Colab (easiest)

1. Open [colab.research.google.com](https://colab.research.google.com) → *File → Upload notebook* → `asura_gpu.ipynb`.
2. *Runtime → Change runtime type → T4 GPU → Save*.
3. Optional: add a `WANDB_API_KEY` secret (see [Weights & Biases](#weights-biases-optional)).
4. Run the cells. Cell 2 clones the repo and moves into it.
5. The last cell downloads `asura_runs.zip` with all results.

Free tier: sessions end after a few hours of inactivity, so download results promptly.

## Option B: Kaggle Notebooks (more free hours)

1. Verify your phone number in Kaggle settings. GPU and internet stay unavailable until you do.
2. *Create → New Notebook → File → Import notebook* → `asura_gpu.ipynb`.
3. Right panel: *Accelerator → GPU T4 x2*, and turn *Internet* on so cell 2 can clone the repo.
4. Optional: add a `WANDB_API_KEY` secret (see [Weights & Biases](#weights-biases-optional)).
5. *Run all*. Results appear in the *Output* tab.

Free tier: ~30 GPU-hours per week.

## Weights & Biases (optional)

Cell 3 installs `wandb` and looks for a secret named `WANDB_API_KEY`:

- **Kaggle:** *Add-ons → Secrets* → add `WANDB_API_KEY`, and tick it for this notebook.
- **Colab:** the key icon in the left sidebar → add `WANDB_API_KEY`, and turn on *Notebook access*.

If the secret exists, the cell puts it in the environment (it never prints it)
and the `asura.train` commands get `--set wandb.enabled=true`. If not, it prints
that W&B is skipped and everything else runs as normal. Never paste the key into
a cell or a config file. Asura only rejects credential fields (such as `api_key`)
inside an enabled `wandb` block, so a key placed anywhere else is not caught.

Only `asura.train` (the smoke test and the scale-up model) logs to W&B. The paper
experiment scripts do not take `--set` and are not logged.

## What a GPU unlocks

| | Laptop CPU | T4 GPU |
|---|---|---|
| Smoke test (0.36M params, 1.5k steps) | ~9 min | ~1-2 min |
| Seeds per condition (practical) | 3 | 5-10 |
| Largest practical model | ~1M params | ~10-50M params |
| Several experiments at once | ✗ (8 GB RAM OOM) | ✓ |

Scale a model from the command line:

```bash
python -m asura.train experiments/configs/smoke.json \
  --set name=smoke_10M model.d_model=384 model.n_layers=6 model.n_heads=6 train.steps=3000
```
