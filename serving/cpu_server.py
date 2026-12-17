"""Serve a merged model on a CPU, with the same /v1/completions shape as vLLM.

    python serving/cpu_server.py merged/assamese-lora --port 8000

For trying the model on a machine without a GPU, not for production: one request runs at a time,
there is no batching, no streaming and no authentication, and it listens on localhost only.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY, MAX_NEW_TOKENS = 1_000_000, 512


def _field(body: dict, name: str, kind, default, low, high):
    value = body.get(name, default)
    if isinstance(value, bool) or not isinstance(value, kind) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}")
    return value


class Generator:
    def __init__(self, path: str, dtype: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.lock, self.name = torch, threading.Lock(), path
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).eval()
        self.max_context = self.model.config.get_text_config().max_position_embeddings

    def complete(self, body: dict) -> dict:
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        if body.get("stream"):
            raise ValueError("streaming is not supported")
        max_tokens = _field(body, "max_tokens", int, 16, 1, MAX_NEW_TOKENS)
        temperature = _field(body, "temperature", (int, float), 1.0, 0, 2)
        ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
        if ids.shape[1] + max_tokens > self.max_context:
            raise ValueError(f"prompt plus max_tokens is over the model's {self.max_context}-token context")
        sampling = {"do_sample": True, "temperature": float(temperature)} if temperature > 0 else {"do_sample": False}
        with self.lock, self.torch.inference_mode():
            out = self.model.generate(ids, attention_mask=self.torch.ones_like(ids), max_new_tokens=max_tokens,
                                      pad_token_id=self.tok.pad_token_id, **sampling)
        new = out[0, ids.shape[1]:]
        stopped = len(new) < max_tokens or int(new[-1]) == self.tok.eos_token_id
        return {
            "object": "text_completion", "created": int(time.time()), "model": self.name,
            "choices": [{"index": 0, "text": self.tok.decode(new, skip_special_tokens=True),
                         "finish_reason": "stop" if stopped else "length"}],
            "usage": {"prompt_tokens": ids.shape[1], "completion_tokens": len(new),
                      "total_tokens": ids.shape[1] + len(new)},
        }


def make_server(generator, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": generator.name, "object": "model"}]})
            else:
                self._send(404, {"error": {"message": "not found"}})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if self.path != "/v1/completions":
                self.close_connection = True
                return self._send(404, {"error": {"message": "not found"}})
            if not 0 < length <= MAX_BODY:
                self.close_connection = True
                return self._send(413 if length else 400, {"error": {"message": "bad request size"}})
            try:
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("the request must be a JSON object")
                result = generator.complete(body)
            except ValueError as e:   # includes malformed JSON
                return self._send(400, {"error": {"message": str(e)}})
            self._send(200, result)

        def log_message(self, *args):   # prompts and paths stay out of the console
            pass

    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="folder written by asura.finetune.merge, or a Hub model id")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="auto", help="auto keeps the saved precision; float32 needs twice the memory")
    a = ap.parse_args()
    server = make_server(Generator(a.model, a.dtype), port=a.port)
    print(f"serving {a.model} on http://127.0.0.1:{a.port}/v1/completions (Ctrl+C to stop)", flush=True)
    server.serve_forever()
