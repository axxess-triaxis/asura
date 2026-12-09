"""Live test: Ollama's hosted API (https://ollama.com/v1) through the integration's own client.

Skipped unless OLLAMA_API_KEY is set, so the offline suite never calls the network. CI runs it with the
repository secret in .github/workflows/live-ollama.yml.

It lists the models the key can see and checks that DEFAULT_MODEL is among them. It does not request a
completion: on 2026-12-09 a completion with DEFAULT_MODEL answered 402 (the account has no usage credits),
and listing models costs nothing. Add a completion check here once the account has credits.
"""

import os
import unittest

from asura.integrations.ollama import DEFAULT_MODEL, _create_client


@unittest.skipUnless(os.environ.get("OLLAMA_API_KEY"), "OLLAMA_API_KEY not set; live Ollama test skipped")
class LiveOllamaTest(unittest.TestCase):
    def test_hosted_api_accepts_key_and_offers_default_model(self):
        model_ids = {model.id for model in _create_client().models.list()}
        self.assertTrue(model_ids, "Ollama listed no models")
        self.assertIn(DEFAULT_MODEL, model_ids)


if __name__ == "__main__":
    unittest.main()
