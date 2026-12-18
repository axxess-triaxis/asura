"""Measure how many tokens each candidate model needs for Assamese, against the same text in English.

    python scripts/tokenizer_efficiency.py            # downloads tokenizer.json files only, no weights

Text: the unique Belebele passages, which are the same paragraphs in both languages. The English
ratio is therefore a like-for-like cost: 5.0 means Assamese takes five times the tokens, context
and compute of the same content in English.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asura.finetune.data import load_benchmark, passages  # noqa: E402

BELEBELE = {"repo": "facebook/belebele", "revision": "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"}
CANDIDATES = {
    "Qwen/Qwen3-1.7B-Base": "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
    "Qwen/Qwen3.5-2B-Base": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
    "google/gemma-4-E2B": "433813a669639fd7eaa83155828e9000ed357d53",
    "bigscience/bloom-1b7": "main",
    "HuggingFaceTB/SmolLM3-3B": "main",
    "sarvamai/sarvam-1": "e9607337286ddf496d4a2562b194e489dcf3feea",
}


def measure(tokenizer, assamese: list[str], english: list[str]) -> dict:
    def count(texts):
        return sum(len(e.ids) for e in tokenizer.encode_batch(texts, add_special_tokens=False))

    tokens = count(assamese)
    exact = sum(tokenizer.decode(tokenizer.encode(t, add_special_tokens=False).ids).strip() == t for t in assamese)
    return {"tokens_per_word": tokens / sum(len(t.split()) for t in assamese),
            "chars_per_token": sum(map(len, assamese)) / tokens,
            "bytes_per_token": sum(len(t.encode("utf-8")) for t in assamese) / tokens,
            "ratio_to_english": tokens / count(english),
            "round_trip": exact / len(assamese)}


def main() -> None:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print JSON instead of a Markdown table")
    a = ap.parse_args()
    texts = {lang: passages(load_benchmark({**BELEBELE, "file": f"data/{lang}.jsonl"}))
             for lang in ("asm_Beng", "eng_Latn")}
    rows = {}
    for repo, revision in CANDIDATES.items():
        tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=revision))
        rows[repo] = measure(tok, texts["asm_Beng"], texts["eng_Latn"])
    if a.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"{len(texts['asm_Beng'])} Assamese and {len(texts['eng_Latn'])} English passages\n")
    print("| Tokenizer | Tokens per Assamese word | Characters per token | UTF-8 bytes per token "
          "| Tokens vs the same English text | Exact round trip |\n|---|---:|---:|---:|---:|---:|")
    for repo, r in rows.items():
        print(f"| `{repo}` | {r['tokens_per_word']:.2f} | {r['chars_per_token']:.2f} | {r['bytes_per_token']:.2f} "
              f"| {r['ratio_to_english']:.2f}x | {r['round_trip']:.0%} |")


if __name__ == "__main__":
    main()
