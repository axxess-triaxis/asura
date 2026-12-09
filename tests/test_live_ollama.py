"""Live test: a real chat completion through Ollama's hosted API (https://ollama.com/v1).

Skipped unless OLLAMA_API_KEY is set, so the offline suite never calls the network. CI runs it with the
repository secret in .github/workflows/live-ollama.yml. The prompt is synthetic, as the integration requires.
"""

import os
import unittest

from asura.integrations.ollama import chat_completion


@unittest.skipUnless(os.environ.get("OLLAMA_API_KEY"), "OLLAMA_API_KEY not set; live Ollama test skipped")
class LiveOllamaTest(unittest.TestCase):
    def test_hosted_chat_completion_returns_text(self):
        reply = chat_completion(
            [{"role": "user", "content": "Reply with the single word: ready"}],
            data_policy="synthetic",
            max_tokens=16,
            temperature=0,
        )
        self.assertIsInstance(reply, str)
        self.assertTrue(reply.strip(), "Ollama returned an empty completion")


if __name__ == "__main__":
    unittest.main()
