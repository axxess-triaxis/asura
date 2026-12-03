"""Read Asura's latest LangSmith trace and experiments back from the API and check them.

    pwsh -File scripts/langsmith-env.ps1 -- python scripts/langsmith_readback.py [--dataset asura-synthetic-...]

A 202 from the ingest endpoint does not prove where a run landed, so this resolves the
agent's local environment to its project, reads the newest ``asura.train`` trace and
every run in it, and checks: the tree shape, thread_id/experiment/seed on every run,
and that no LANGSMITH_*/LANGCHAIN_* names or the key appear in run metadata. With
--dataset it also lists the experiments on that dataset with their feedback stats.
Prints JSON; exits 1 if a check fails. Never prints the key.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asura.integrations.langsmith import client_session, langsmith_settings  # noqa: E402

REQUIRED_META = ("thread_id", "experiment", "seed", "data_policy")


def _project_id(client, settings):
    if settings["agent_id"]:
        sessions = client._get_langsmith_api_sync().sessions
        resolved = sessions.resolve(kind="AGENT", id=settings["agent_id"], environment="LOCAL")
        return str(getattr(resolved, "id", None) or resolved.session_id)
    return str(client.read_project(project_name=settings["project"]).id)


def check_trace(client, project_id):
    roots = list(client.list_runs(project_id=project_id, is_root=True, filter='eq(name, "asura.train")', limit=1))
    if not roots:
        return {"ok": False, "error": "no asura.train trace in the agent's local environment"}
    root = roots[0]
    runs = list(client.list_runs(project_id=project_id, trace_id=root.trace_id))
    key = os.environ.get("LANGSMITH_API_KEY", "")
    by_id = {r.id: r for r in runs}
    problems, counts = [], {}
    for run in runs:
        counts[run.name] = counts.get(run.name, 0) + 1
        meta = (run.extra or {}).get("metadata", {})
        missing = [k for k in REQUIRED_META if k not in meta]
        if missing:
            problems.append(f"{run.name} {run.id} lacks {missing}")
        if meta.get("thread_id") != (root.extra or {}).get("metadata", {}).get("thread_id"):
            problems.append(f"{run.name} {run.id} has a different thread_id")
        dumped = json.dumps(run.extra or {}, default=str)
        if "LANGSMITH_" in dumped or "LANGCHAIN_" in dumped or (key and key in dumped):
            problems.append(f"{run.name} {run.id} carries LangSmith env names or the key in extra")
        if run.parent_run_id and run.parent_run_id not in by_id:
            problems.append(f"{run.name} {run.id} is orphaned")
    for name, parent in (("asura.evaluate", "asura.train"), ("asura.eval_tasks", "asura.evaluate"),
                         ("asura.generate", "asura.eval_tasks")):
        for run in (r for r in runs if r.name == name):
            if by_id.get(run.parent_run_id) is None or by_id[run.parent_run_id].name != parent:
                problems.append(f"{name} {run.id} is not under {parent}")
    if not counts.get("asura.generate"):
        problems.append("no asura.generate runs")
    sample = next((r for r in runs if r.name == "asura.generate"), None)
    return {
        "ok": not problems, "problems": problems, "trace_id": str(root.trace_id),
        "root_start": str(root.start_time), "root_status": root.status, "run_counts": counts,
        "root_metadata": (root.extra or {}).get("metadata", {}),
        "sample_generate": None if sample is None else {
            "inputs": sample.inputs, "outputs": sample.outputs,
            "metadata_keys": sorted((sample.extra or {}).get("metadata", {}))},
    }


def check_experiments(client, dataset):
    projects = list(client.list_projects(reference_dataset_name=dataset))
    return [{"name": p.name, "id": str(p.id), "start": str(p.start_time),
             "feedback": getattr(p, "feedback_stats", None), "run_count": getattr(p, "run_count", None)}
            for p in projects]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset")
    ap.add_argument("--skip-trace", action="store_true")
    args = ap.parse_args(argv)
    settings = langsmith_settings()
    if settings is None:
        raise SystemExit("LangSmith is opt-in: set ASURA_LANGSMITH_TRACE=1 (and the key, agent id, environment)")
    out, ok = {}, True
    with client_session() as (_langsmith, client):
        if not args.skip_trace:
            out["trace"] = check_trace(client, _project_id(client, settings))
            ok = out["trace"]["ok"]
        if args.dataset:
            out["experiments"] = check_experiments(client, args.dataset)
            ok = ok and bool(out["experiments"])
    print(json.dumps(out, indent=2, default=str))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
