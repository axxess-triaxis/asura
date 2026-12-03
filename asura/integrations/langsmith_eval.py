"""LangSmith evaluation experiments for Asura checkpoints (synthetic data only).

    python -m asura.integrations.langsmith_eval --checkpoint runs/smoke/seed0/ckpt.pt --limit 50

Rebuilds the checkpoint's own held-out synthetic split from its saved config, uploads
it once as a LangSmith dataset named by a hash of the data config (so every seed and
condition trained on the same split shares one dataset), and runs one experiment
per checkpoint with code evaluators that reproduce ``asura.eval.eval_tasks``:
``exact_match`` per example, and acc_<task>, plus1_<task> (messy tasks) and acc_all
as summary metrics. Same gates as tracing: opt-in, never from CI, a key, one
explicit destination. Runs sequentially on CPU.
"""

import argparse
import hashlib
import json
from pathlib import Path

from .langsmith import _git_sha, client_session, langsmith_settings

MAX_EXAMPLES = 500
RUNS_ROOT = Path(__file__).resolve().parents[2] / "runs"


def safe_checkpoint_path(checkpoint: str) -> Path:
    """Only a .pt file inside the repository's runs/ folder, as asura.train writes them.

    A relative path is read from the current folder, as a CLI user expects; anything that
    does not then resolve inside the repository's runs/ is refused rather than guessed.
    """
    root = RUNS_ROOT.resolve()
    candidate = Path(checkpoint)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    resolved = candidate.resolve()
    if resolved.suffix != ".pt" or not resolved.is_relative_to(root):
        raise ValueError(f"checkpoint must be a .pt file inside {root.name}/ (as asura.train saves it)")
    return resolved


def dataset_name_for(data_cfg: dict) -> str:
    digest = hashlib.sha256(json.dumps(data_cfg, sort_keys=True).encode()).hexdigest()[:12]
    return f"asura-synthetic-{digest}"


def build_examples(data_cfg: dict, limit: int) -> list[dict]:
    """The first ``limit`` held-out test items, exactly as eval_tasks sees them."""
    if data_cfg.get("type") != "synthetic":
        raise ValueError("LangSmith datasets are built from synthetic data only")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_EXAMPLES:
        raise ValueError(f"limit must be an integer from 1 to {MAX_EXAMPLES}")
    from ..data import make_data

    data = make_data(data_cfg)
    return [
        {
            # max_new_tokens is the same budget eval_tasks gives (len(answer) + 4).
            "inputs": {"task": task, "prompt": prompt, "max_new_tokens": len(ans) + 4},
            "outputs": {"answer": ans},
            "metadata": {"task": task},
        }
        for task, prompt, ans in data.test[:limit]
    ]


def exact_match(outputs: dict, reference_outputs: dict) -> dict:
    return {"key": "exact_match", "score": int(outputs["prediction"] == reference_outputs["answer"])}


def summary_metrics(inputs: list[dict], outputs: list[dict], reference_outputs: list[dict]) -> dict:
    from ..eval import task_metrics

    rows = [(i["task"], o["prediction"], r["answer"]) for i, o, r in zip(inputs, outputs, reference_outputs)]
    return {"results": [{"key": key, "score": score} for key, score in task_metrics(rows).items()]}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_dataset(client, name: str, data_cfg: dict, examples: list[dict]):
    if client.has_dataset(dataset_name=name):
        dataset = client.read_dataset(dataset_name=name)
        have = sum(1 for _ in client.list_examples(dataset_id=dataset.id))
        if have >= len(examples):
            return dataset
        examples = examples[have:]
    else:
        dataset = client.create_dataset(
            name, description="Asura held-out synthetic split (generated, no real data)",
            metadata={"data_config": data_cfg, "data_policy": "synthetic"},
        )
    client.create_examples(dataset_id=dataset.id, examples=examples)
    return dataset


def run_experiment(checkpoint: str, *, limit: int = 50, env=None, prefix: str | None = None):
    """Run one LangSmith experiment for a checkpoint; returns the experiment name."""
    settings = langsmith_settings(env)
    if settings is None:
        raise RuntimeError("LangSmith experiments are opt-in: set ASURA_LANGSMITH_TRACE=1")
    import torch

    from ..eval import greedy_answer
    from ..model import Asura, AsuraConfig

    path = safe_checkpoint_path(checkpoint)
    rel = path.relative_to(RUNS_ROOT.resolve().parent).as_posix()  # no local user folders in metadata
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or not {"model", "model_cfg", "cfg"} <= ckpt.keys():
        raise ValueError("checkpoint must contain model, model_cfg and cfg (as asura.train saves it)")
    cfg = ckpt["cfg"]
    data_cfg = cfg["data"]
    examples = build_examples(data_cfg, limit)
    seed = _seed_for(path)
    model = Asura(AsuraConfig(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    model.eval()

    def target(inputs: dict) -> dict:
        return {"prediction": greedy_answer(model, inputs["prompt"], inputs["max_new_tokens"])}

    metadata = {
        "experiment": cfg.get("name"), "seed": seed, "checkpoint": rel,
        "checkpoint_sha256": _sha256(path), "git_sha": _git_sha(), "data_policy": "synthetic",
        "examples": len(examples),
    }
    # Experiments live in their own LangSmith experiment project (tied to the dataset),
    # so no agent address is entered here; the settings gate above still applies.
    with client_session() as (langsmith, client):
        dataset = _ensure_dataset(client, dataset_name_for(data_cfg), data_cfg, examples)
        results = langsmith.evaluate(
            target,
            data=client.list_examples(dataset_id=dataset.id, limit=len(examples)),
            evaluators=[exact_match],
            summary_evaluators=[summary_metrics],
            experiment_prefix=prefix or f"{cfg.get('name', 'asura').replace('/', '-')}-seed{seed}",
            description=f"Asura checkpoint {rel}",
            metadata=metadata,
            max_concurrency=0,
            client=client,
        )
        return results.experiment_name


def _seed_for(path: Path):
    name = path.parent.name
    return int(name[4:]) if name.startswith("seed") and name[4:].isdigit() else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--prefix")
    args = ap.parse_args(argv)
    print(json.dumps({"experiment": run_experiment(args.checkpoint, limit=args.limit, prefix=args.prefix)}))


if __name__ == "__main__":
    main()
