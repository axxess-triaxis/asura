"""A tiny random model and synthetic data, so the whole pipeline runs on a CPU in about a minute, offline.

    python -m asura.finetune.tiny DIR      # writes DIR/config.json and everything it points at

The model has the real one's architecture (Qwen3.5: gated linear attention plus full attention) with
random weights. The "Assamese" text is words shuffled at random. Scores from it mean nothing about
Assamese; it only proves that the code paths work.
"""
import argparse
import json
import random
from pathlib import Path

WORDS = ("অসম নদী পাহাৰ গাঁও মানুহ ভাষা কিতাপ ঘৰ পানী আকাশ বৰষুণ চাহ বাগিচা বিহু গান নাচ স্কুল শিক্ষক ছাত্ৰ "
         "বজাৰ মাছ ভাত ধান পথাৰ চৰাই গছ ফুল ৰাতি দিন সূৰ্য").split()
ENGLISH = "river hill village people language book house water sky rain tea garden song dance school teacher".split()


def _text(rng, vocab, n_words, stop):
    return " ".join(rng.choice(vocab) + (stop if i % 8 == 7 else "") for i in range(n_words))


def _benchmark(rng, vocab, stop, n=8):
    return [{"link": f"synthetic/{i}", "question_number": 1, "flores_passage": _text(rng, vocab, 30, stop),
             "question": _text(rng, vocab, 5, "?"), **{f"mc_answer{j}": rng.choice(vocab) for j in range(1, 5)},
             "correct_answer_num": str(i % 4 + 1)} for i in range(n)]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def write_fixture(root) -> Path:
    """Write the tiny model, tokenizer, data and config under ``root``; returns the config path."""
    import torch
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    docs = [{"id": str(i), "text": _text(rng, WORDS, 60, "।")} for i in range(60)]
    _write_jsonl(root / "corpus.jsonl", docs)
    _write_jsonl(root / "as.jsonl", _benchmark(rng, WORDS, "।"))
    _write_jsonl(root / "en.jsonl", _benchmark(rng, ENGLISH, "."))

    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator([d["text"] for d in docs] + ENGLISH, vocab_size=400, special_tokens=["<eos>"],
                            show_progress=False)
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, eos_token="<eos>", pad_token="<eos>")
    tok.save_pretrained(root / "model")
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
        linear_value_head_dim=16, max_position_embeddings=512, tie_word_embeddings=True,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 0], "mrope_interleaved": True}))
    model.save_pretrained(root / "model")

    cfg = {
        "name": "assamese_lora_smoke",
        "model": {"name": str(root / "model")},
        "lora": {"r": 4, "alpha": 8, "target_modules": ["q_proj", "v_proj", "in_proj_qkv", "out_proj", "down_proj"]},
        "data": {"corpus": {"path": str(root / "corpus.jsonl")},
                 "benchmarks": {lang: {"path": str(root / f"{lang}.jsonl")} for lang in ("as", "en")},
                 "min_chars": 10, "split_salt": "smoke", "heldout_frac": 0.2, "overlap_ngram": 13,
                 "manifest": str(root / "split.json")},
        "train": {"seq_len": 64, "batch_size": 4, "steps": 8, "warmup": 1, "lr": 0.01, "log_every": 1},
        "eval": {"window": 64, "max_batch_tokens": 512},
        "seeds": [0, 1],
        "tracking": {"enabled": True, "uri": (root / "mlruns").as_uri(), "experiment": "smoke"},
    }
    path = root / "config.json"
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    from .data import build_split

    Path(cfg["data"]["manifest"]).write_text(json.dumps(build_split(cfg["data"])[2]), encoding="utf-8")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    print(write_fixture(ap.parse_args().dir))
