import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.validate_ontology import validate_file


REPO = Path(__file__).resolve().parents[1]


class OntologyIntegrationTests(unittest.TestCase):
    def test_smoke_example_matches_linkml_schema(self):
        validate_file(
            REPO / "ontology/schema/asura_experiment.yaml",
            REPO / "ontology/examples/smoke_experiment.yaml",
            "Experiment",
        )

    def test_invalid_example_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            instance = Path(directory) / "invalid.yaml"
            instance.write_text(
                "name: broken\nhypothesis: missing required configuration\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                validate_file(
                    REPO / "ontology/schema/asura_experiment.yaml",
                    instance,
                    "Experiment",
                )

    def test_linkml_dependency_is_reported_when_missing(self):
        with patch.dict("sys.modules", {"linkml.validator": None}):
            with self.assertRaisesRegex(RuntimeError, "requirements-ontology.txt"):
                validate_file(
                    REPO / "ontology/schema/asura_experiment.yaml",
                    REPO / "ontology/examples/smoke_experiment.yaml",
                    "Experiment",
                )

    def test_odk_submodule_is_linked(self):
        submodule = REPO / "tools/ontology-development-kit"
        self.assertTrue((submodule / "scripts/wrappers/odk.sh").is_file())
        self.assertTrue((submodule / "docs/project-schema.md").is_file())


if __name__ == "__main__":
    unittest.main()
