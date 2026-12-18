# Fine-tune a model for Assamese

How to run, check and serve the LoRA experiment. The reasons for the model, data and design, and the
results once they exist, are in the [experiment plan](../research/assamese-lora.md).

## Run it on Kaggle

You need a Kaggle account with a verified phone number, the Kaggle CLI (`pip install kaggle`) and
`kaggle auth login`. Commit your changes, then:

```bash
python scripts/kaggle_finetune.py --user YOUR_KAGGLE_NAME --push
```

This uploads the current commit as a **private** kernel and starts it on a T4 x2 machine. Without
`--push` it only builds `dist/kaggle/` and sends nothing. The kernel:

1. installs `requirements-finetune.txt`
2. runs the whole pipeline on a tiny random model, to catch a broken setup early
3. scores the base model
4. trains and scores five seeds, one per GPU at a time
5. writes `summary.json`, `results.md`, the adapters and `mlruns/`

Fetch the output when it finishes:

```bash
kaggle kernels status YOUR_KAGGLE_NAME/asura-assamese-lora
kaggle kernels output YOUR_KAGGLE_NAME/asura-assamese-lora -p kaggle_output
```

### Expected time

**About 10.5 hours for the full run on Kaggle's T4 x2, close to the 12-hour session limit.** The figures
come from a 50-step speed check of the same config on 2026-12-18 (code `e3dc811`):

| Measured on one T4 | Value |
|---|---|
| Training speed | 358 tokens per second (50 steps of 8 x 512 tokens in 572 s) |
| Peak GPU memory in training | 5.4 GB of 15 GB |
| Scoring the base model | 395 s (8.2 min with loading) |
| Scoring a fine-tuned model | 597 s; the unmerged adapter makes it slower |
| Setup, install and tiny-model smoke test | 6.4 min |

| Step | Estimate |
|---|---|
| Training, per seed | 4.1M tokens at 358 tokens per second = 3.2 h |
| One seed with loading and scoring | 3.4 h |
| Base model, then five seeds on two GPUs in 3 rounds | 0.15 + 3 x 3.4 = 10.4 h |

Two things are not measured. The speed check trained one seed at a time, so two seeds running side by
side are assumed to keep the single-GPU speed. And 50 steps include start-up time, so a 1,000-step
seed may run a little faster than this.

`--max-hours` (default 10) stops starting new seeds when the next one would end too late, and the
summary then says `partial`. At these speeds the default runs four seeds in about 7 hours. Five seeds
need `--max-hours 11.5`, which leaves about 1.5 hours before Kaggle ends the session.

To measure the speed again, for example after a library update:

```bash
python scripts/kaggle_finetune.py --user YOUR_KAGGLE_NAME --push --max-hours 3 --set name=speed_check train.steps=50 train.warmup=5 "seeds=[0]"
```

## Run it on your own GPU

```bash
pip install torch && pip install -r requirements-finetune.txt
python experiments/finetune_assamese.py experiments/configs/assamese_lora.json --max-hours 10
```

- **QLoRA:** `pip install bitsandbytes`, then add `--set name=assamese_qlora model.load_in_4bit=true`.
- **"non-finite loss":** float16 overflowed. Try `--set name=assamese_lora_bf16 model.dtype=bfloat16`.
- **"outside the allowed folders":** configs may only name files in the repository or the temporary
  folder. To use another folder, put it in the `ASURA_PATH_ROOTS` environment variable.
- **Resume:** run the same command again. Finished seeds are reused only on the same code and config.

## Check it on a CPU

This trains a tiny random model on made-up text. It proves that the code works, nothing about
Assamese.

```bash
python -m asura.finetune.tiny smoke_lora
python experiments/finetune_assamese.py smoke_lora/config.json --out-root smoke_lora/runs
```

Check that the real data still matches the frozen split (downloads 39 MB):

```bash
python -m asura.finetune.data experiments/configs/assamese_lora.json --check
```

## Read the result

`results.md` compares the fine-tuned model with the base model on five measures, with two intervals:

- **Over seeds:** would another training run agree?
- **Over items:** would other test articles or questions agree?

A result is "better" or "worse" only when both exclude zero in the same direction.

## Model card

```bash
python -m asura.finetune.report kaggle_output/runs/assamese_lora/summary.json --out MODEL_CARD.md
```

It fills `asura/finetune/model_card_template.md` and refuses smoke tests, partial runs and runs that
mix code revisions. Complete its TODO before you publish anything.

## Serve it

Merge one seed's adapter into the base model. This downloads the 4.5 GB base model:

```bash
python -m asura.finetune.merge kaggle_output/runs/assamese_lora/seed0 merged/assamese-lora
```

=== "GPU (vLLM)"

    Use a separate environment, because vLLM pins its own torch and transformers versions.

    ```bash
    pip install vllm
    vllm serve merged/assamese-lora --host 127.0.0.1 --dtype half --max-model-len 4096
    ```

=== "CPU"

    One request at a time, for trying the model only:

    ```bash
    python serving/cpu_server.py merged/assamese-lora
    ```

    It needs about 4 GB of free memory.

Both answer at `http://127.0.0.1:8000/v1/completions`. Neither command sets up authentication, so
keep them on localhost.

### Load test

```bash
python serving/load_test.py --requests 64 --concurrency 1 4 16 --max-tokens 64
```

It prints latency (p50, p95, p99), requests per second, output tokens per second and errors for each
concurrency level.

!!! note "What has been tested"
    The CPU server, the merge step and the load test have run with the tiny model only. The vLLM
    command has not been run. vLLM 0.35 lists this architecture (`Qwen3_5ForCausalLM`) as supported.
