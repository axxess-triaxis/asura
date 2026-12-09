"""Validate an ontology metadata instance with the installed LinkML package."""
import argparse
from pathlib import Path

import yaml


def validate_file(schema: Path, instance: Path, target_class: str) -> None:
    try:
        from linkml.validator import validate
    except ImportError as exc:
        raise RuntimeError(
            "LinkML is not installed. Run `python -m pip install -r requirements-ontology.txt`."
        ) from exc

    report = validate(
        instance=yaml.safe_load(instance.read_text(encoding="utf-8")),
        schema=str(schema),
        target_class=target_class,
        strict=True,
    )
    if report.results:
        messages = "\n".join(str(result) for result in report.results)
        raise ValueError(f"{instance} failed LinkML validation:\n{messages}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--schema", type=Path, default=Path("ontology/schema/asura_experiment.yaml"))
    parser.add_argument("--target-class", default="Experiment")
    parser.add_argument("instance", type=Path)
    args = parser.parse_args()
    validate_file(args.schema, args.instance, args.target_class)
    print(f"{args.instance}: valid")


if __name__ == "__main__":
    main()
