"""LoRA (or QLoRA) fine-tuning of an open causal LM with transformers + peft + trl.

    python -m asura.finetune.train CONFIG --base          # score the untouched model
    python -m asura.finetune.train CONFIG --seed 0        # train one adapter, then score it

Writes to runs/<name>/base/ or runs/<name>/seed<k>/: config.json, items.json (per-item scores),
final.json (averages) and, for a seed, adapter/ and log.jsonl. Both go through the same
loading and scoring code, so the base model is scored at the same precision as the fine-tunes.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from ..device import get_device
from ..integrations.tracking import log_mlflow_run, mlflow_enabled, require_mlflow, validate_local_tracking_uri
from ..train import apply_overrides
from .data import load_benchmark, load_split, pack_blocks
from .evaluate import evaluate_all
from .paths import inside, run_name


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    """``auto`` is float16 on CUDA (a T4 has no native bfloat16) and float32 elsewhere."""
    if name == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def load_model(mcfg: dict):
    """(model, tokenizer, dtype) for the base model in ``mcfg``."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device()
    dtype = resolve_dtype(mcfg.get("dtype", "auto"), device)
    kwargs = {"revision": mcfg.get("revision"), "dtype": dtype}
    if mcfg.get("load_in_4bit", False):
        from transformers import BitsAndBytesConfig

        if device.type != "cuda":
            raise ValueError("load_in_4bit (QLoRA) needs a CUDA GPU")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(mcfg["name"], **kwargs)
    if "device_map" not in kwargs:
        model = model.to(device)
    tok = AutoTokenizer.from_pretrained(mcfg["name"], revision=mcfg.get("revision"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok, dtype


def fit(cfg: dict, model, tok, dtype, train_docs: list[dict], seed: int, out: Path) -> tuple[object, dict]:
    """Train the adapter; returns (model with adapter, training facts)."""
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    tc, lc = cfg["train"], cfg["lora"]
    accum = tc.get("grad_accum", 1)
    blocks = pack_blocks(train_docs, tok, tc["seq_len"], seed, tc["steps"] * tc["batch_size"] * accum)
    args = SFTConfig(
        output_dir=str(out / "trainer"), seed=seed, data_seed=seed, max_steps=tc["steps"],
        per_device_train_batch_size=tc["batch_size"], gradient_accumulation_steps=accum,
        learning_rate=tc["lr"], lr_scheduler_type="cosine", warmup_steps=tc.get("warmup", 0),
        weight_decay=tc.get("weight_decay", 0.0), max_grad_norm=tc.get("grad_clip", 1.0),
        logging_steps=tc.get("log_every", 10), logging_nan_inf_filter=False, save_strategy="no", report_to="none",
        fp16=dtype == torch.float16, bf16=dtype == torch.bfloat16, use_cpu=get_device().type == "cpu",
        gradient_checkpointing=tc.get("gradient_checkpointing", True), max_length=tc["seq_len"],
        dataloader_pin_memory=torch.cuda.is_available(),
    )
    trainer = SFTTrainer(
        model=model, args=args, processing_class=tok, train_dataset=Dataset.from_dict({"input_ids": blocks}),
        peft_config=LoraConfig(task_type="CAUSAL_LM", r=lc["r"], lora_alpha=lc["alpha"],
                               lora_dropout=lc.get("dropout", 0.0), target_modules=lc["target_modules"]),
    )
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    seconds = time.time() - start
    log = [r for r in trainer.state.log_history if "loss" in r]
    (out / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log), encoding="utf-8")
    trained = trainer.model
    if not all(torch.isfinite(p).all() for p in trained.parameters() if p.requires_grad):
        raise FloatingPointError("the adapter has non-finite weights after training")
    trained.save_pretrained(out / "adapter")
    tokens = len(blocks) * tc["seq_len"]
    facts = {"trainable_params": trainable, "train_tokens": tokens, "train_time_s": round(seconds, 1),
             "train_tokens_per_s": round(tokens / seconds, 1), "train_loss_last": log[-1]["loss"] if log else None}
    if torch.cuda.is_available():
        facts["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return trained, facts


def run_one(cfg: dict, seed: int | None, out_root="runs") -> dict:
    """Score the base model (``seed=None``) or train and score one seed. Returns the flat final metrics."""
    tracking = mlflow_enabled(cfg)
    if tracking:
        validate_local_tracking_uri(cfg["tracking"].get("uri", "file:./mlruns"))
        require_mlflow()
    out = inside(Path(out_root) / run_name(cfg["name"]) / ("base" if seed is None else f"seed{seed}"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "seed": seed}, indent=2), encoding="utf-8")

    train_docs, heldout, _ = load_split(cfg["data"])
    benchmarks = {lang: load_benchmark(spec) for lang, spec in cfg["data"]["benchmarks"].items()}
    torch.manual_seed(seed or 0)
    model, tok, dtype = load_model(cfg["model"])
    final = {"params": model.num_parameters()}
    if seed is not None:
        model, facts = fit(cfg, model, tok, dtype, train_docs, seed, out)
        final.update(facts)
    start = time.time()
    scores = evaluate_all(model, tok, heldout, benchmarks, cfg.get("eval", {}))
    device = get_device()
    final.update(scores["metrics"], eval_time_s=round(time.time() - start, 1), dtype=str(dtype).split(".")[-1],
                 device=torch.cuda.get_device_name(0) if device.type == "cuda" else device.type, seed=seed)
    (out / "items.json").write_text(json.dumps(scores["items"]), encoding="utf-8")
    (out / "final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")   # marks the run finished
    if tracking:   # after the results are on disk, so a tracking error cannot lose a GPU run
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")   # MLflow 3 refuses file: stores without it
        log_mlflow_run({**cfg, "name": f"{cfg['name']}-base"} if seed is None else cfg, final, seed or 0)
    return final


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--seed", type=int)
    which.add_argument("--base", action="store_true", help="score the base model, no training")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--set", nargs="*", help="override, e.g. train.steps=200 model.load_in_4bit=true")
    a = ap.parse_args()
    cfg = apply_overrides(json.loads(inside(a.config).read_text(encoding="utf-8")), a.set)
    print(json.dumps(run_one(cfg, None if a.base else a.seed, a.out_root), indent=2))


if __name__ == "__main__":
    main()
