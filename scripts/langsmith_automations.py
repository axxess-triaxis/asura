"""Create Asura's LangSmith automations that the SDK can create. Dry run by default.

    python scripts/langsmith_automations.py            # print what would be created
    python scripts/langsmith_automations.py --apply    # create what is missing, then read it back

Creates, if missing:
  - annotation queue ``asura-errors`` (errored or wrong generations go here for review);
  - online code evaluator ``asura-exact-match``: turns the ``exact_match`` output of each
    ``asura.generate`` run into feedback, so dashboards and alerts can use it.

Binding the evaluator to the agent environment with a run filter, the rule that sends
errored runs to the queue, and the alert are UI steps (INTEGRATIONS.md lists them):
this SDK version exposes no API for rule filters or alerts. Same gates as tracing.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asura.integrations.langsmith import client_session, langsmith_settings  # noqa: E402

QUEUE = "asura-errors"
EVALUATOR = "asura-exact-match"
EVALUATOR_CODE = '''def perform_eval(run, example):
    outputs = run.get("outputs") or {}
    return {"exact_match": int(outputs.get("exact_match", 0))}
'''


def plan() -> list[dict]:
    return [
        {"kind": "annotation_queue", "name": QUEUE,
         "description": "Asura runs that errored or answered wrong (synthetic data only)"},
        {"kind": "online_code_evaluator", "name": EVALUATOR, "feedback_key": "exact_match",
         "code": EVALUATOR_CODE},
    ]


def apply(client) -> dict:
    created, existing = [], []
    if any(q.name == QUEUE for q in client.list_annotation_queues(name=QUEUE)):
        existing.append(QUEUE)
    else:
        client.create_annotation_queue(name=QUEUE, description=plan()[0]["description"])
        created.append(QUEUE)

    api = client._get_langsmith_api_sync().online_evaluators
    if any(e.name == EVALUATOR for e in api.list(name_contains=EVALUATOR)):
        existing.append(EVALUATOR)
    else:
        api.create(name=EVALUATOR, type="code",
                   code_evaluator={"code": EVALUATOR_CODE, "language": "python"},
                   metadata={"app": "asura", "feedback_key": "exact_match"})
        created.append(EVALUATOR)

    readback = {
        "queues": [q.name for q in client.list_annotation_queues(name=QUEUE)],
        "evaluators": [e.name for e in api.list(name_contains=EVALUATOR)],
    }
    return {"created": created, "existing": existing, "readback": readback}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    if not args.apply:
        print(json.dumps({"dry_run": True, "would_create": plan()}, indent=2))
        return
    if langsmith_settings() is None:
        raise SystemExit("LangSmith is opt-in: set ASURA_LANGSMITH_TRACE=1 (and the key, agent id, environment)")
    with client_session() as (_langsmith, client):
        print(json.dumps(apply(client), indent=2))


if __name__ == "__main__":
    main()
