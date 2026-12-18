"""Compare fine-tuned seeds with the base model, and fill the model card from a finished run.

    python -m asura.finetune.report runs/assamese_lora/summary.json --out MODEL_CARD.md
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from .stats import paired_bootstrap, seed_interval, verdict

# metric -> (per-item group, which direction is better, label)
COMPARISONS = {
    "heldout_loss": ("heldout", "lower", "Assamese held-out articles, loss per token"),
    "passages_as_loss": ("passages_as", "lower", "Assamese Belebele passages, loss per token"),
    "belebele_as_acc": ("belebele_as", "higher", "Assamese Belebele accuracy"),
    "passages_en_loss": ("passages_en", "lower", "English Belebele passages, loss per token"),
    "belebele_en_acc": ("belebele_en", "higher", "English Belebele accuracy"),
}
TEMPLATE = Path(__file__).with_name("model_card_template.md")


def compare(base: dict, base_items: dict, seeds: list[dict], seed_items: list[dict]) -> dict:
    """Fine-tuned minus base, per metric, with the interval over seeds and the interval over test items.

    The item interval uses each item's average over seeds. The combined verdict is only 'better' or
    'worse' when both intervals say so."""
    out = {}
    for metric, (group, better, label) in COMPARISONS.items():
        key = "correct" if metric.endswith("_acc") else "nll"
        tuned = np.mean([items[group][key] for items in seed_items], axis=0)
        over_seeds = seed_interval([s[metric] - base[metric] for s in seeds])
        over_items = paired_bootstrap(base_items[group][key], tuned, base_items[group].get("tokens"))
        votes = {verdict(over_seeds, better), verdict(over_items, better)}
        out[metric] = {"label": label, "better": better, "base": base[metric],
                       "tuned": seed_interval([s[metric] for s in seeds]),
                       "difference_over_seeds": over_seeds, "difference_over_items": over_items,
                       "verdict": votes.pop() if len(votes) == 1 else "no clear change"}
    return out


def _interval(d: dict) -> str:
    if d["low"] is None:
        return f"{d['mean']:+.4f} (one seed, no interval)"
    return f"{d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]"


def results_table(summary: dict) -> str:
    rows = ["| Measure | Base | Fine-tuned (mean) | Difference, 95% CI over seeds | Difference, 95% CI over items | Result |",
            "|---|---:|---:|---:|---:|---|"]
    for c in summary["comparison"].values():
        rows.append(f"| {c['label']} ({c['better']} is better) | {c['base']:.4f} | {c['tuned']['mean']:.4f} "
                    f"| {_interval(c['difference_over_seeds'])} | {_interval(c['difference_over_items'])} | {c['verdict']} |")
    return "\n".join(rows)


def card_fields(summary: dict) -> dict:
    seeds, cfg = summary["seeds"], summary["config"]
    tuned = summary["comparison"]["heldout_loss"]["tuned"]["mean"]
    return {
        "results_table": results_table(summary),
        "base_ppl": f"{summary['base']['heldout_ppl']:.3f}",
        "tuned_ppl": f"{np.exp(tuned):.3f}",
        "n_seeds": len(seeds),
        "code_revision": summary["code_revision"] or "unknown",
        "gpu": seeds[0]["device"],
        "dtype": seeds[0]["dtype"],
        "train_tokens": f"{seeds[0]['train_tokens']:,}",
        "train_hours": f"{sum(s['train_time_s'] for s in seeds) / 3600:.2f}",
        "tokens_per_s": f"{np.mean([s['train_tokens_per_s'] for s in seeds]):.0f}",
        "trainable_params": f"{seeds[0]['trainable_params']:,}",
        "base_model": cfg["model"]["name"],
        "base_revision": cfg["model"]["revision"],
        "versions": ", ".join(f"{k} {v}" for k, v in summary["versions"].items()),
    }


def render_card(summary: dict, template: str) -> str:
    """Fill ``{{field}}`` placeholders. Refuses a partial, smoke-test or mixed-code run."""
    if summary["status"] != "complete":
        raise ValueError(f"run status is {summary['status']!r}; a model card needs a complete real run")
    if summary["revision_status"] != "consistent":
        raise ValueError(f"revision_status is {summary['revision_status']!r}; rerun every seed on one code revision")
    fields = card_fields(summary)
    unknown = set(re.findall(r"\{\{(\w+)\}\}", template)) - set(fields)
    if unknown:
        raise ValueError(f"the template has unknown fields: {sorted(unknown)}")
    return re.sub(r"\{\{(\w+)\}\}", lambda m: str(fields[m.group(1)]), template)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary")
    ap.add_argument("--out", default="MODEL_CARD.md")
    a = ap.parse_args()
    summary = json.loads(inside(a.summary).read_text(encoding="utf-8"))
    card = render_card(summary, TEMPLATE.read_text(encoding="utf-8"))
    inside(a.out).write_text(card, encoding="utf-8", newline="\n")
    print(f"wrote {a.out}; read it through and complete the limitations before publishing")


if __name__ == "__main__":
    main()
