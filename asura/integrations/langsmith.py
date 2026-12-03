"""Opt-in LangSmith tracing for Asura evaluations (local machine only).

Off unless ``ASURA_LANGSMITH_TRACE=1``. When on, every gate below must pass before
anything is sent, and the ``langsmith`` package is imported only then, so CI and
torch-only installs never need it:

- never from CI (``CI`` or ``GITHUB_ACTIONS`` set);
- ``LANGSMITH_API_KEY`` must be set in the process (never in a config or the repo);
- exactly one destination: an agent address (``LANGSMITH_AGENT_ID`` plus
  ``LANGSMITH_AGENT_ENVIRONMENT=local``) with no leftover project variables, or,
  for a project-based workspace, ``LANGSMITH_PROJECT`` alone;
- data must be synthetic, or text explicitly declared ``"policy": "public"``.

What is traced: one ``asura.train`` root run per training run, its evaluations, and
up to ``langsmith.max_traced_examples`` greedy generations per evaluation (prompt,
prediction, expected answer). Training-step curves stay with W&B and log.jsonl.
The client is built with ``omit_traced_runtime_info=True`` so LANGSMITH_* environment
values are not uploaded as run metadata, and it is flushed on every exit.
"""

import contextvars
import functools
import math
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

ENV_FLAG = "ASURA_LANGSMITH_TRACE"
ALLOWED_POLICIES = ("synthetic", "public")
ALLOWED_ENVIRONMENTS = ("local",)
DEFAULT_MAX_TRACED_EXAMPLES = 50
_CI_VARS = ("CI", "GITHUB_ACTIONS")
_LEGACY_DESTINATIONS = ("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT", "LANGCHAIN_SESSION")
_AGENT_ID = re.compile(r"[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?")
_METRIC_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.~-]{0,99}$")

# The active Asura trace (None when tracing is off). Traced steps read it at call time.
_ACTIVE = contextvars.ContextVar("asura_langsmith_active", default=None)


def langsmith_settings(env=None) -> dict | None:
    """The single gate. None when off; raises when on but misconfigured."""
    env = os.environ if env is None else env
    if env.get(ENV_FLAG) != "1":
        return None
    ci = [name for name in _CI_VARS if env.get(name)]
    if ci:
        raise RuntimeError(f"LangSmith tracing is local only and is refused in CI ({', '.join(ci)} is set)")
    if not env.get("LANGSMITH_API_KEY"):
        raise RuntimeError("Set LANGSMITH_API_KEY in the process environment; never in a config or source control")

    agent_id = env.get("LANGSMITH_AGENT_ID")
    if agent_id:
        legacy = [name for name in _LEGACY_DESTINATIONS if env.get(name)]
        if legacy:
            raise RuntimeError(
                f"Unset {', '.join(legacy)}: a project and LANGSMITH_AGENT_ID would compete as destinations"
            )
        if not _AGENT_ID.fullmatch(agent_id):
            raise ValueError("LANGSMITH_AGENT_ID must be an agent id: lowercase letters, digits and hyphens")
        environment = env.get("LANGSMITH_AGENT_ENVIRONMENT")
        if not environment:
            raise RuntimeError("Set LANGSMITH_AGENT_ENVIRONMENT=local alongside LANGSMITH_AGENT_ID")
        if environment.lower() not in ALLOWED_ENVIRONMENTS:
            raise RuntimeError("Asura traces only to the local agent environment; set LANGSMITH_AGENT_ENVIRONMENT=local")
        return {"agent_id": agent_id, "environment": "local", "project": None}

    if env.get("LANGSMITH_AGENT_ENVIRONMENT"):
        raise RuntimeError("LANGSMITH_AGENT_ENVIRONMENT is set without LANGSMITH_AGENT_ID")
    project = env.get("LANGSMITH_PROJECT")
    if project and not any(env.get(name) for name in _LEGACY_DESTINATIONS[1:]):
        return {"agent_id": None, "environment": None, "project": project}
    raise RuntimeError(
        "Set LANGSMITH_AGENT_ID and LANGSMITH_AGENT_ENVIRONMENT=local (agent-based workspace), "
        "or LANGSMITH_PROJECT alone (project-based workspace)"
    )


def data_policy_for(cfg: dict) -> str:
    """synthetic data is 'synthetic'; text data must be declared public in its config."""
    data = cfg.get("data", {})
    if data.get("type") == "synthetic":
        return "synthetic"
    policy = data.get("policy")
    if policy != "public":
        raise ValueError(
            "LangSmith tracing sends evaluation prompts; text data must declare \"policy\": \"public\" "
            "in its data config (private data is never traced)"
        )
    return "public"


def max_traced_examples() -> int:
    active = _ACTIVE.get()
    return active["max_examples"] if active else 0


def _git_sha() -> str:
    git = shutil.which("git")
    if not git:
        return "unknown"
    try:
        out = subprocess.run(
            [git, "rev-parse", "--short=12", "HEAD"], cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _max_examples(cfg: dict) -> int:
    value = cfg.get("langsmith", {}).get("max_traced_examples", DEFAULT_MAX_TRACED_EXAMPLES)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("langsmith.max_traced_examples must be a non-negative integer")
    return value


def run_metadata(cfg: dict, seed: int, data_policy: str) -> dict:
    """Stable metadata on every run: one thread per experiment run (config name + seed)."""
    name = cfg.get("name", "asura")
    return {
        "thread_id": f"{name}/seed{seed}",
        "experiment": name,
        "seed": seed,
        "data_policy": data_policy,
        "git_sha": _git_sha(),
        "data_type": cfg.get("data", {}).get("type"),
        "tasks": ",".join(cfg.get("data", {}).get("tasks", [])),
    }


@contextmanager
def client_session():
    """One LangSmith client that omits runtime env info; flushed on every exit."""
    try:
        import langsmith
    except ImportError as exc:
        raise RuntimeError(
            "LangSmith tracing requires the optional dependencies in requirements-integrations.txt"
        ) from exc
    client = langsmith.Client(omit_traced_runtime_info=True)
    try:
        yield langsmith, client
    finally:
        client.flush()


@contextmanager
def tracing_session(settings: dict, metadata: dict, tags: list[str], max_examples: int):
    """Enter a LangSmith tracing context at the configured destination."""
    with client_session() as (langsmith, client):
        context = {"enabled": True, "client": client, "metadata": metadata, "tags": tags}
        if settings["agent_id"]:
            context["address"] = langsmith.agent_address(settings["agent_id"], settings["environment"])
        else:
            context["project_name"] = settings["project"]
        token = _ACTIVE.set({"metadata": metadata, "tags": tags, "max_examples": max_examples})
        try:
            with langsmith.tracing_context(**context):
                yield langsmith, client
        finally:
            _ACTIVE.reset(token)


@contextmanager
def asura_trace(cfg: dict, seed: int, *, env=None, inputs: dict | None = None, name: str = "asura.train"):
    """Root run for one training run. Yields the run (call ``run.end(outputs=...)``) or None when off."""
    settings = langsmith_settings(env)
    if settings is None:
        yield None
        return
    policy = data_policy_for(cfg)
    max_examples = _max_examples(cfg)
    metadata = run_metadata(cfg, seed, policy)
    tags = ["asura", policy]
    with tracing_session(settings, metadata, tags, max_examples) as (langsmith, _client_):
        with langsmith.trace(name, "chain", inputs=inputs or {}, metadata=metadata, tags=tags) as run:
            yield run


def traced(name: str, run_type: str = "chain", inputs=None):
    """Decorator: a LangSmith child run while an Asura trace is active, else a plain call.

    ``inputs(*args, **kwargs) -> dict`` chooses what is recorded, so models, tensors
    and generators are never serialized. Metadata is attached to every child run
    explicitly, because LangSmith does not copy it from parents.
    """

    process = (lambda recorded: inputs(**recorded)) if inputs else None

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            active = _ACTIVE.get()
            if active is None:
                return fn(*args, **kwargs)
            import langsmith

            wrapped = langsmith.traceable(name=name, run_type=run_type, process_inputs=process)(fn)
            extra = {"metadata": dict(active["metadata"]), "tags": list(active["tags"])}
            return wrapped(*args, langsmith_extra=extra, **kwargs)

        return wrapper

    return decorate


# ---------- metrics-only logging (kept for existing callers) ----------

def validate_eval_metrics(metrics: dict, data_policy: str) -> dict[str, float]:
    if not isinstance(data_policy, str) or data_policy not in ALLOWED_POLICIES:
        raise ValueError("LangSmith logging requires data_policy='synthetic' or 'public'")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("metrics must be a non-empty mapping of numeric evaluation metrics")

    safe_metrics = {}
    for name, value in metrics.items():
        if not isinstance(name, str) or not _METRIC_NAME.fullmatch(name):
            raise ValueError("metric names must be short identifiers, not arbitrary text")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"metric {name!r} must be a finite number")
        safe_metrics[name] = float(value)
    return safe_metrics


def log_eval_metrics(metrics: dict, *, data_policy: str, env=None) -> bool:
    """Send only numeric metrics when explicitly enabled; never prompts or samples."""
    safe_metrics = validate_eval_metrics(metrics, data_policy)
    settings = langsmith_settings(env)
    if settings is None:
        return False
    metadata = {"data_policy": data_policy}
    with tracing_session(settings, metadata, ["asura", data_policy], 0) as (langsmith, _client_):
        with langsmith.trace(
            "asura-evaluation-metrics", "chain",
            inputs={"data_policy": data_policy, "metrics": safe_metrics}, metadata=metadata,
        ) as run:
            run.end(outputs={"metrics": safe_metrics})
    return True
