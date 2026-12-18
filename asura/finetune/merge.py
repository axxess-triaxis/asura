"""Fold a trained LoRA adapter into its base model, for serving.

    python -m asura.finetune.merge runs/assamese_lora/seed0 merged/assamese-lora

Reads the base model and revision from the run's config.json and writes plain safetensors plus the
tokenizer. Needs enough memory for the whole base model (about 4 GB for the 2B model in half precision).
"""
import argparse
import json
from pathlib import Path

from .paths import inside


def merge(run_dir, out_dir, dtype: str = "bfloat16") -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    run_dir, out_dir = inside(run_dir), inside(out_dir)
    mcfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["model"]
    base = AutoModelForCausalLM.from_pretrained(mcfg["name"], revision=mcfg.get("revision"), dtype=getattr(torch, dtype))
    merged = PeftModel.from_pretrained(base, str(run_dir / "adapter")).merge_and_unload()
    merged.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(mcfg["name"], revision=mcfg.get("revision")).save_pretrained(out_dir)
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="runs/<name>/seed<k>")
    ap.add_argument("out_dir")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    a = ap.parse_args()
    print(merge(a.run_dir, a.out_dir, a.dtype))
