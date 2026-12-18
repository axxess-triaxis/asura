"""Live test: Kaggle through the integration's own download_public_dataset.

Skipped unless the kaggle package is installed and Kaggle credentials exist (KAGGLE_USERNAME and KAGGLE_KEY,
KAGGLE_API_TOKEN, or a saved `kaggle auth login` in ~/.kaggle), so the offline suite never calls the network.

It downloads a small public text dataset (about 0.4 MB), which runs the real public check, download and safe
extraction, and checks that a private-or-missing dataset is refused before any download.
"""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

PUBLIC_TEXT_DATASET = "adarshpathak/shakespeare-text"


def _has_kaggle_credentials() -> bool:
    if os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return True
    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    return any((config_dir / name).is_file() for name in ("kaggle.json", "credentials.json", "access_token"))


@unittest.skipUnless(
    importlib.util.find_spec("kaggle") and _has_kaggle_credentials(),
    "kaggle not installed or no Kaggle credentials; live Kaggle test skipped",
)
class LiveKaggleTest(unittest.TestCase):
    def test_public_text_dataset_downloads_and_extracts(self):
        from asura.integrations.kaggle import download_public_dataset

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            extracted = download_public_dataset(PUBLIC_TEXT_DATASET, tmp)
            texts = list(extracted.rglob("*.txt"))
            self.assertTrue(texts, "no .txt files extracted")
            self.assertGreater(sum(path.stat().st_size for path in texts), 100_000)

    def test_unknown_dataset_is_refused_before_download(self):
        from asura.integrations.kaggle import download_public_dataset

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with self.assertRaises(ValueError):
                download_public_dataset("axxess-triaxis/no-such-dataset-asura-live-test", tmp)
            self.assertFalse(any(Path(tmp).rglob("*.zip")))


if __name__ == "__main__":
    unittest.main()
