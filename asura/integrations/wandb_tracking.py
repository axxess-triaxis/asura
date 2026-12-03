"""Opt-in Weights & Biases tracking (CoreWeave's W&B / wandb.ai).

Off unless the training config has ``"wandb": {"enabled": true}``. Credentials
never go in the config: log in once with ``wandb login`` or set the
``WANDB_API_KEY`` environment variable. ``mode: "offline"`` writes runs to
``./wandb`` for a later ``wandb sync``; ``"online"`` (the default) streams them.
Only hyperparameters and scalar metrics are sent, never datasets or checkpoints.
"""

MODES = ("online", "offline", "disabled")
_SECRET_KEYS = {"api_key", "key", "token", "password", "secret"}


def wandb_settings(config: dict) -> dict | None:
    """Validated W&B settings, or None when tracking is off."""
    if "wandb" not in config:
        return None
    settings = config["wandb"]
    if not isinstance(settings, dict):
        raise ValueError("training config 'wandb' must be an object")
    enabled = settings.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("training config wandb.enabled must be a boolean")
    if not enabled:
        return None
    leaked = _SECRET_KEYS & {k.lower() for k in settings}
    if leaked:
        raise ValueError("do not put W&B credentials in the config; use `wandb login` or WANDB_API_KEY")
    mode = settings.get("mode", "online")
    if mode not in MODES:
        raise ValueError(f"wandb.mode must be one of {MODES}")
    for key in ("project", "entity", "group"):
        if key in settings and not isinstance(settings[key], str):
            raise ValueError(f"wandb.{key} must be a string")
    tags = settings.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError("wandb.tags must be a list of strings")
    return {"mode": mode, "project": settings.get("project", "asura"),
            "entity": settings.get("entity"), "group": settings.get("group"), "tags": tags}


def require_wandb() -> None:
    try:
        import wandb  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "W&B tracking requires the optional dependencies in requirements-integrations.txt"
        ) from exc


def _clean_config(value):
    """Nested config for W&B with numbers kept as numbers; paths and secrets dropped."""
    if isinstance(value, dict):
        return {k: _clean_config(v) for k, v in value.items()
                if k.lower() not in _SECRET_KEYS | {"path"}}
    if isinstance(value, (list, tuple)):
        return [_clean_config(v) for v in value]
    return value if isinstance(value, (str, int, float, bool)) or value is None else str(value)


def _scalars(record: dict) -> dict:
    return {k: v for k, v in record.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "step"}


class WandbRun:
    """Thin wrapper so train() logs the same records to W&B as to log.jsonl."""

    def __init__(self, config: dict, settings: dict, seed: int):
        require_wandb()
        import wandb

        params = _clean_config(
            {key: config[key] for key in ("model", "train", "eval", "data") if key in config}
        )
        params["seed"] = seed
        self._run = wandb.init(
            project=settings["project"], entity=settings["entity"], mode=settings["mode"],
            group=settings["group"] or config["name"], tags=settings["tags"],
            name=f"{config['name']}-seed{seed}", config=params, reinit=True,
        )

    def log(self, record: dict) -> None:
        metrics = _scalars(record)
        if metrics:
            self._run.log(metrics, step=record.get("step"))

    def finish(self, final: dict | None, exit_code: int = 0) -> None:
        """Close the run; a failed training run passes final=None, exit_code=1."""
        for key, value in _scalars(final or {}).items():
            self._run.summary[f"final/{key}"] = value
        self._run.finish(exit_code=exit_code)
