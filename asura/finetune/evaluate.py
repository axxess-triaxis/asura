"""Score a causal LM: held-out perplexity and Belebele reading comprehension.

Every function returns per-item numbers as well as averages, so the base and the fine-tuned model
can be compared item by item (see ``stats.paired_bootstrap``).
"""
import math

import torch

from .data import passages

LETTERS = "ABCD"


def _windows(ids: list[int], size: int) -> list[list[int]]:
    """Consecutive windows sharing one token, so every token but the document's first is scored once."""
    return [ids[i:i + size] for i in range(0, len(ids) - 1, size - 1)]


def _batches(rows: list, max_tokens: int):
    """Group ``(index, ids)`` rows, longest first, so that the padded size stays under ``max_tokens``.

    A single row longer than the budget still runs, alone."""
    batch = []
    for row in sorted(rows, key=lambda r: -len(r[1])):
        if batch and len(batch[0][1]) * (len(batch) + 1) > max_tokens:
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch


def _pad(batch: list, tok, device):
    """Right-padded ids and attention mask."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    width = len(batch[0][1])
    ids = torch.tensor([s + [pad] * (width - len(s)) for _, s in batch], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for _, s in batch], device=device)
    return ids, mask


def _encode(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def score_texts(model, tok, texts: list[str], window: int = 512, max_batch_tokens: int = 4096) -> dict:
    """Summed negative log-likelihood (nats) of each text, read in windows of ``window`` tokens."""
    model.eval()
    device = next(model.parameters()).device
    nll, count = [0.0] * len(texts), [0] * len(texts)
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    rows = [(i, w) for i, t in enumerate(texts) for w in _windows(_encode(tok, t), window)]
    for batch in _batches(rows, max_batch_tokens):
        ids, mask = _pad(batch, tok, device)
        hidden = inner.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        # The output layer and the loss run one row at a time: logits for the whole batch over a
        # 248k-token vocabulary need over 10 GB in float32, more than a T4 has left.
        for row, (i, w) in enumerate(batch):
            n = len(w) - 1
            logits = inner.lm_head(hidden[row, :n]).float()
            nll[i] += torch.nn.functional.cross_entropy(logits, ids[row, 1:n + 1], reduction="sum").item()
            count[i] += n
    if not all(map(math.isfinite, nll)):
        raise FloatingPointError("non-finite loss during evaluation (half-precision overflow?)")
    return {"nll": nll, "tokens": count, "bytes": [len(t.encode("utf-8")) for t in texts]}


def perplexity(scores: dict) -> dict:
    """Token perplexity and bits per UTF-8 byte.

    Token perplexity is only comparable between models with the same tokenizer (here: the base
    model and its fine-tunes). Bits per byte divides by a length that no tokenizer changes.
    """
    nll = sum(scores["nll"])
    loss = nll / sum(scores["tokens"])
    return {"loss": loss, "ppl": math.exp(loss), "bits_per_byte": nll / math.log(2) / sum(scores["bytes"])}


def mc_prompt(item: dict) -> str:
    """Zero-shot prompt. The frame is the same in both languages, so only the content language differs."""
    options = "\n".join(f"{letter}: {text}" for letter, text in zip(LETTERS, item["options"]))
    return f"P: {item['passage']}\nQ: {item['question']}\n{options}\nAnswer:"


@torch.no_grad()
def score_multiple_choice(model, tok, items: list[dict], max_batch_tokens: int = 4096) -> dict:
    """Which of A-D is the most likely next token after ``Answer:``? 1 if it is the right one, else 0."""
    model.eval()
    device = next(model.parameters()).device
    letters = [_encode(tok, f" {letter}")[-1] for letter in LETTERS]
    if len(set(letters)) != len(LETTERS):
        raise ValueError("the tokenizer does not give the four answer letters distinct tokens")
    pred = [0] * len(items)
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    for batch in _batches([(i, _encode(tok, mc_prompt(it))) for i, it in enumerate(items)], max_batch_tokens):
        ids, mask = _pad(batch, tok, device)
        # run the output layer on one position per row; full logits would not fit in GPU memory
        hidden = inner.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        logits = inner.lm_head(hidden[torch.arange(len(batch), device=device), mask.sum(1) - 1]).float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite logits during evaluation (half-precision overflow?)")
        for (i, _), choice in zip(batch, logits[:, letters].argmax(1).tolist()):
            pred[i] = choice
    return {"pred": pred, "correct": [int(p == it["answer"]) for p, it in zip(pred, items)]}


def evaluate_all(model, tok, heldout: list[dict], benchmarks: dict[str, list[dict]], cfg: dict) -> dict:
    """Every score for one model: ``{"metrics": flat averages, "items": per-item scores}``.

    ``benchmarks`` maps a language label ("as", "en") to Belebele items.
    """
    budget = cfg.get("max_batch_tokens", 4096)
    texts = {"heldout": [d["text"] for d in heldout]}
    texts.update({f"passages_{lang}": passages(items) for lang, items in benchmarks.items()})
    metrics, per_item = {}, {}
    for name, group in texts.items():
        per_item[name] = score_texts(model, tok, group, cfg.get("window", 512), budget)
        metrics.update({f"{name}_{k}": v for k, v in perplexity(per_item[name]).items()})
    for lang, items in benchmarks.items():
        per_item[f"belebele_{lang}"] = score_multiple_choice(model, tok, items, budget)
        metrics[f"belebele_{lang}_acc"] = sum(per_item[f"belebele_{lang}"]["correct"]) / len(items)
    return {"metrics": metrics, "items": per_item}
