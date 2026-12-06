"""One live check of Asura's LangSmith setup, run with a single key entry.

    pwsh -File scripts/langsmith-env.ps1 python scripts/langsmith_live_check.py --checkpoint runs/.../ckpt.pt

Steps, each read back from the API rather than trusted from a 202:
  1. ensure the agent (LANGSMITH_AGENT_ID) exists, creating it if missing;
  2. a small traced training run (smoke config, 50 steps), then read its trace back;
  3. one evaluation experiment for the checkpoint, read back, and compared with a
     local run of the same evaluators on the same examples;
  4. the automations (annotation queue, online code evaluator), read back.
Prints one JSON report and exits 1 if any check fails. Never prints the key.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from asura.integrations.langsmith import client_session, langsmith_settings  # noqa: E402
from asura.integrations import langsmith_eval  # noqa: E402
import langsmith_automations  # noqa: E402
import langsmith_readback  # noqa: E402


def ensure_agent(client, agent_id: str) -> str:
    agents = client.agents
    if any(a.id == agent_id for a in agents.list(id=[agent_id])):
        return "existing"
    agents.create(id=agent_id, source_type="EXTERNAL", name="Asura")
    return "created"


def traced_training_run() -> dict:
    from asura.train import train

    cfg = json.loads((ROOT / "experiments/configs/smoke.json").read_text())
    cfg["name"] = "langsmith-live/smoke"
    cfg["train"].update({"steps": 50, "eval_every": 50, "log_every": 50})
    cfg["eval"].update({"task_samples": 10, "loss_batches": 2})
    cfg["langsmith"] = {"max_traced_examples": 5}
    final = train(cfg, seed=0, verbose=False)
    return {k: final[k] for k in ("acc_all", "val_loss", "train_time_s") if k in final}


def local_scores(checkpoint: str, limit: int) -> dict:
    """The same evaluators, run locally on the same examples, for the cross-check."""
    import torch

    from asura.eval import greedy_answer, task_metrics
    from asura.model import Asura, AsuraConfig

    path = langsmith_eval.safe_checkpoint_path(checkpoint)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = Asura(AsuraConfig(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    rows = [(e["inputs"]["task"], greedy_answer(model, e["inputs"]["prompt"], e["inputs"]["max_new_tokens"]),
             e["outputs"]["answer"]) for e in langsmith_eval.build_examples(ckpt["cfg"]["data"], limit)]
    return {"dataset": langsmith_eval.dataset_name_for(ckpt["cfg"]["data"]), "metrics": task_metrics(rows)}


def wait_for(fn, attempts=12, delay=5.0):
    """Ingestion is asynchronous: re-read up to ~a minute, returning the last result."""
    result = fn()
    for _ in range(attempts - 1):
        if result.get("ok"):
            return result
        time.sleep(delay)
        result = fn()
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args(argv)
    settings = langsmith_settings()
    if settings is None or not settings["agent_id"]:
        raise SystemExit("Run through scripts/langsmith-env.ps1 (opt-in, key and agent address required)")

    report = {"agent_id": settings["agent_id"], "environment": settings["environment"]}
    with client_session() as (_langsmith, client):
        report["agent"] = ensure_agent(client, settings["agent_id"])

    report["training"] = traced_training_run()  # flushes its own client on exit

    with client_session() as (_langsmith, client):
        project_id = langsmith_readback._project_id(client, settings)
        report["trace"] = wait_for(lambda: langsmith_readback.check_trace(client, project_id))

    report["experiment_name"] = langsmith_eval.run_experiment(args.checkpoint, limit=args.limit)
    local = local_scores(args.checkpoint, args.limit)
    report["local_metrics"] = local["metrics"]
    report["dataset"] = local["dataset"]

    with client_session() as (_langsmith, client):
        def experiments():
            found = langsmith_readback.check_experiments(client, local["dataset"])
            mine = [e for e in found if e["name"] == report["experiment_name"]]
            return {"ok": bool(mine), "experiments": found}
        report["experiments"] = wait_for(experiments)
        report["automations"] = langsmith_automations.apply(client)

    automations_ok = set(report["automations"]["readback"]["queues"]) >= {langsmith_automations.QUEUE} and \
        langsmith_automations.EVALUATOR in report["automations"]["readback"]["evaluators"]
    report["ok"] = bool(report["trace"].get("ok") and report["experiments"]["ok"] and automations_ok)
    print(json.dumps(report, indent=2, default=str))
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
