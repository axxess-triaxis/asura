"""Evaluations for Asura.

  - loss / perplexity on held-out data (works for any dataset)
  - exact-match accuracy per synthetic task, via greedy generation on
    *unseen* test prompts (measures generalization, not memorization)

Add your own eval here when a paper makes a claim about a specific behavior
(e.g. length generalization: train on short inputs, eval on long ones).

When LangSmith tracing is on (see asura/integrations/langsmith.py) these steps
become child runs; otherwise ``traced`` is a plain call.
"""
import math
from collections import defaultdict
import torch
from .data import SyntheticData, TOK
from .integrations.langsmith import max_traced_examples, traced


@torch.no_grad()
@traced("asura.eval_loss", inputs=lambda n_batches, batch_size, **_: {"n_batches": n_batches, "batch_size": batch_size})
def eval_loss(model, data, n_batches, batch_size, gen):
    model.eval()
    losses = []
    for _ in range(n_batches):
        dev = model.embed.weight.device
        x, y, m = (t.to(dev) if t is not None else None for t in data.batch("val", batch_size, model.cfg.context_len, gen))
        losses.append(model(x, y, m)[1].item())
    l = sum(losses) / len(losses)
    return {"val_loss": l, "val_ppl": math.exp(min(l, 20))}


@torch.no_grad()
def greedy_answer(model, prompt: str, max_new_tokens: int) -> str:
    """The one greedy decode both eval_tasks and LangSmith experiments use."""
    idx = torch.tensor([TOK.encode(prompt)], dtype=torch.long)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0, stop_token=TOK.newline)
    return TOK.decode(out[0, idx.shape[1]:].tolist()).split("\n")[0]


def _answer(model, task, prompt, ans):
    pred = greedy_answer(model, prompt, len(ans) + 4)
    return {"prediction": pred, "expected": ans, "exact_match": int(pred == ans)}


_traced_answer = traced(
    "asura.generate", "llm", inputs=lambda task, prompt, **_: {"task": task, "prompt": prompt},
)(_answer)


def task_metrics(rows):
    """rows of (task, prediction, answer) -> acc_<task>, plus1_<task> (~messy), acc_all."""
    hits, tot, plus1 = defaultdict(int), defaultdict(int), defaultdict(int)
    for name, pred, ans in rows:
        hits[name] += int(pred == ans); tot[name] += 1
        # did the model reproduce the systematic "+1" error? (Clean Data Paradox)
        plus1[name] += int(ans.isdigit() and pred == str(int(ans) + 1))
    res = {f"acc_{k}": hits[k] / tot[k] for k in tot}
    res.update({f"plus1_{k}": plus1[k] / tot[k] for k in tot if "~messy" in k})
    res["acc_all"] = sum(hits.values()) / max(1, sum(tot.values()))
    return res


@torch.no_grad()
@traced("asura.eval_tasks", inputs=lambda n, **_: {"n": n})
def eval_tasks(model, data: SyntheticData, n, gen):
    model.eval()
    pool = data.test if n is None else data.test[:n]
    budget = max_traced_examples()
    rows = []
    for i, (name, prompt, ans) in enumerate(pool):
        step = _traced_answer if i < budget else _answer
        rows.append((name, step(model, name, prompt, ans)["prediction"], ans))
    return task_metrics(rows)


@traced("asura.evaluate", inputs=lambda ecfg, **_: {"full": bool(ecfg.get("full", False))})
def evaluate(model, data, ecfg, gen):
    full = ecfg.get("full", False)
    res = eval_loss(model, data, ecfg.get("loss_batches", 10) * (3 if full else 1), ecfg.get("batch_size", 64), gen)
    if isinstance(data, SyntheticData):
        res.update(eval_tasks(model, data, None if full else ecfg.get("task_samples", 200), gen))
    return res
