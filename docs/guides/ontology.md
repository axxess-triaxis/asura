# Ontology tooling

Asura keeps ontology tooling separate from model training. The LinkML schema
at `ontology/schema/asura_experiment.yaml` describes experiment metadata
(conditions, seeds, model/data/training settings, and evaluation settings).
The example is checked in the `ontology` GitHub Actions workflow whenever
ontology files change.

Install the optional tools with:

```powershell
python -m pip install -r requirements-ontology.txt
python scripts/validate_ontology.py ontology/examples/smoke_experiment.yaml
```

The project configuration at `ontology/asura-odk.yaml` is the handoff to the
[Asura ODK fork](https://github.com/axxess-triaxis/ontology-development-kit).
ODK is a Docker-based ontology lifecycle toolkit, not a Python library. Use
the ODK Runner (`odkrun`) or the fork's documented Docker seeding workflow to
initialize an ODK-managed ontology workspace from this configuration. Once
seeded, use the generated ODK `run.sh`/`run.bat` or `odkrun` workflows for
ontology quality control, documentation, and releases. Keep generated ODK
artifacts and ontology build outputs out of the model training runtime.

See the [LinkML project](https://linkml.io/) and the
[Ontology Development Kit](https://github.com/axxess-triaxis/ontology-development-kit)
for their schemas and workflow documentation.
