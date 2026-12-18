"""Documents, the frozen held-out split, and the train/held-out overlap check.

The split is by whole document, decided by a salted hash of the document id, so it does not
depend on row order, seed or library version. ``python -m asura.finetune.data CONFIG`` writes a
manifest (held-out ids and content hashes) that is committed to the repo; training refuses to
start if the data it loads does not reproduce that manifest.

Overlap rule: a *training* document is dropped if it shares any ``overlap_ngram``-word sequence
with a held-out document or a benchmark text. Held-out documents are never dropped for overlap,
so the evaluation set does not change when the training filter does.
"""
import argparse
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

from .paths import hub_file, inside

MAX_SEQ_LEN = 131_072
_BENGALI = re.compile(r"[ঀ-৿]")


def normalize(text: str) -> str:
    """NFC, single spaces, no blank or padded lines."""
    lines = (re.sub(r"\s+", " ", line).strip() for line in unicodedata.normalize("NFC", text).split("\n"))
    return "\n".join(line for line in lines if line)


def script_fraction(text: str) -> float:
    """Share of non-space characters in the Bengali-Assamese Unicode block."""
    chars = [c for c in text if not c.isspace()]
    return len(_BENGALI.findall(text)) / len(chars) if chars else 0.0


def words(text: str) -> list[str]:
    """Words for overlap matching: punctuation is ignored, Assamese vowel signs stay attached."""
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in normalize(text).lower()).split()


def ngrams(text: str, n: int) -> set[int]:
    """Hashes of every n-word sequence (the whole text if it is shorter than n words)."""
    w = words(text)
    grams = (" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))) if w else ()
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") for g in grams}


def _sha(parts) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8") + b"\0")
    return h.hexdigest()


def _rows(spec: dict) -> list[dict]:
    """Rows of a local file (``path``) or a Hub dataset file at a pinned ``revision``."""
    if "path" in spec:
        path = inside(spec["path"])
    else:
        from huggingface_hub import hf_hub_download

        repo, file, revision = hub_file(spec)
        path = Path(hf_hub_download(repo, file, repo_type="dataset", revision=revision))
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def load_documents(cfg: dict) -> tuple[list[dict], dict]:
    """Normalized, filtered, exactly deduplicated ``{"id", "text"}`` rows and the filter counts."""
    rows = _rows(cfg["corpus"])
    docs, seen = [], set()
    counts = {"rows": len(rows), "too_short": 0, "wrong_script": 0, "duplicate_text": 0}
    for row in sorted(rows, key=lambda r: str(r["id"])):
        text = normalize(row["text"])
        digest = _sha([text])
        if len(text) < cfg.get("min_chars", 0):
            counts["too_short"] += 1
        elif script_fraction(text) < cfg.get("min_script_frac", 0.0):
            counts["wrong_script"] += 1
        elif digest in seen:
            counts["duplicate_text"] += 1
        else:
            seen.add(digest)
            docs.append({"id": str(row["id"]), "text": text})
    return docs, counts


def is_heldout(doc_id: str, salt: str, frac: float) -> bool:
    digest = hashlib.sha256(f"{salt}:{doc_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64 < frac


def load_benchmark(spec: dict) -> list[dict]:
    """Belebele rows as ``{"key", "passage", "question", "options", "answer"}``, answer 0-based.

    Sorted by (link, question number), so the Assamese and English files line up item by item.
    """
    items = [{
        "key": f"{r['link']}#{r['question_number']}",
        "passage": normalize(r["flores_passage"]),
        "question": normalize(r["question"]),
        "options": [normalize(r[f"mc_answer{i}"]) for i in range(1, 5)],
        "answer": int(r["correct_answer_num"]) - 1,
    } for r in _rows(spec)]
    return sorted(items, key=lambda i: i["key"])


def passages(items: list[dict]) -> list[str]:
    """Unique passages, in a stable order."""
    return sorted({i["passage"] for i in items})


def check_no_overlap(train: list[dict], blocked: set[int], heldout_ids: set[str], n: int) -> None:
    """Last check on the final training set: no held-out id and no blocked n-word sequence."""
    for d in train:
        if d["id"] in heldout_ids:
            raise ValueError(f"document {d['id']} is in both train and held-out")
        if ngrams(d["text"], n) & blocked:
            raise ValueError(f"training document {d['id']} shares a {n}-word sequence with evaluation text")


def build_split(cfg: dict) -> tuple[list[dict], list[dict], dict]:
    """(train docs, held-out docs, manifest)."""
    docs, counts = load_documents(cfg)
    n, salt, frac = cfg["overlap_ngram"], cfg["split_salt"], cfg["heldout_frac"]
    heldout = [d for d in docs if is_heldout(d["id"], salt, frac)]
    candidates = [d for d in docs if not is_heldout(d["id"], salt, frac)]
    if not heldout or not candidates:
        raise ValueError("the split left an empty train or held-out set")

    blocked = {"heldout": set(), "benchmark": set()}
    for d in heldout:
        blocked["heldout"] |= ngrams(d["text"], n)
    for spec in cfg.get("benchmarks", {}).values():
        for item in load_benchmark(spec):
            for text in (item["passage"], item["question"]):
                if len(words(text)) >= n:   # shorter questions are generic phrases, not leaks
                    blocked["benchmark"] |= ngrams(text, n)
    train, dropped = [], {"heldout": 0, "benchmark": 0}
    for d in candidates:
        grams = ngrams(d["text"], n)
        source = next((k for k, v in blocked.items() if grams & v), None)
        if source:
            dropped[source] += 1
        else:
            train.append(d)
    check_no_overlap(train, blocked["heldout"] | blocked["benchmark"], {d["id"] for d in heldout}, n)

    return train, heldout, {
        "corpus": {k: v for k, v in cfg["corpus"].items() if k != "path"},
        "rules": {k: cfg[k] for k in ("min_chars", "min_script_frac", "split_salt", "heldout_frac", "overlap_ngram")
                  if k in cfg},
        "counts": {**counts, "train": len(train), "heldout": len(heldout),
                   "train_dropped_for_heldout_overlap": dropped["heldout"],
                   "train_dropped_for_benchmark_overlap": dropped["benchmark"],
                   "train_chars": sum(len(d["text"]) for d in train),
                   "heldout_chars": sum(len(d["text"]) for d in heldout)},
        "heldout_sha256": _sha(x for d in heldout for x in (d["id"], d["text"])),
        "train_sha256": _sha(x for d in train for x in (d["id"], d["text"])),
        "heldout_ids": [d["id"] for d in heldout],
    }


def load_split(cfg: dict) -> tuple[list[dict], list[dict], dict]:
    """The split, checked against the committed manifest (``cfg["manifest"]``) when there is one."""
    train, heldout, manifest = build_split(cfg)
    if "manifest" in cfg:
        frozen = json.loads(inside(cfg["manifest"]).read_text(encoding="utf-8"))
        changed = [k for k in ("heldout_sha256", "train_sha256", "rules", "corpus") if frozen[k] != manifest[k]]
        if changed:
            raise ValueError(f"the data no longer matches the frozen manifest {cfg['manifest']}: {changed}")
    return train, heldout, manifest


def pack_blocks(docs: list[dict], tokenizer, seq_len: int, seed: int, n_blocks: int) -> list[list[int]]:
    """Shuffle documents with ``seed``, join them with EOS, and cut ``n_blocks`` blocks of ``seq_len`` tokens."""
    if not isinstance(seq_len, int) or not 2 <= seq_len <= MAX_SEQ_LEN:
        raise ValueError(f"train.seq_len must be a whole number from 2 to {MAX_SEQ_LEN}, not {seq_len!r}")
    if not isinstance(n_blocks, int) or n_blocks < 1:
        raise ValueError(f"train.steps x batch_size x grad_accum must be a positive whole number, not {n_blocks!r}")
    order = list(range(len(docs)))
    random.Random(seed).shuffle(order)
    blocks, buf = [], []
    for i in order:
        buf += tokenizer(docs[i]["text"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        while len(buf) >= seq_len:
            blocks.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(blocks) == n_blocks:
                return blocks
    raise ValueError(f"the corpus gives {len(blocks)} blocks of {seq_len} tokens, but {n_blocks} are needed")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the split and write (or check) its manifest.")
    ap.add_argument("config")
    ap.add_argument("--check", action="store_true", help="compare with the committed manifest instead of writing it")
    a = ap.parse_args()
    cfg = json.loads(inside(a.config).read_text(encoding="utf-8"))["data"]
    if a.check:
        manifest = load_split(cfg)[2]
    else:
        manifest = build_split(cfg)[2]
        inside(cfg["manifest"]).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "heldout_ids"}, indent=2))


if __name__ == "__main__":
    main()
