"""Small load test for any server with /v1/completions (vLLM or serving/cpu_server.py).

    python serving/load_test.py --url http://127.0.0.1:8000 --requests 64 --concurrency 1 4 16

Closed loop: ``concurrency`` clients each send their next request when the last one returns. Prints
one JSON object per level. Latency covers the whole response (no streaming, so no time to first
token). Throughput is only comparable at the same prompt length, ``--max-tokens`` and hardware.
"""
import argparse
import json
import math
import threading
import time
import urllib.request

PROMPTS = ("অসম ভাৰতৰ উত্তৰ-পূৰ্বাঞ্চলৰ এখন ৰাজ্য।", "ব্ৰহ্মপুত্ৰ নদী", "চাহ অসমৰ", "গুৱাহাটী চহৰ", "ৰঙালী বিহু")


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile: always a latency that really happened."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def post(url: str, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(f"{url.rstrip('/')}/v1/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def run_level(url: str, model: str, requests: int, concurrency: int, max_tokens: int, timeout: float = 300) -> dict:
    lock, counter = threading.Lock(), iter(range(requests))
    latencies, tokens, errors = [], [], []

    def client():
        while True:
            with lock:
                i = next(counter, None)
            if i is None:
                return
            body = {"model": model, "prompt": PROMPTS[i % len(PROMPTS)], "max_tokens": max_tokens, "temperature": 0}
            began = time.perf_counter()
            try:
                used = post(url, body, timeout)["usage"]["completion_tokens"]
            except (OSError, ValueError, KeyError) as e:   # OSError covers HTTP errors and timeouts
                with lock:
                    errors.append(f"{type(e).__name__}: {e}")
                continue
            with lock:
                latencies.append(time.perf_counter() - began)
                tokens.append(used)

    threads = [threading.Thread(target=client) for _ in range(concurrency)]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - start
    result = {"concurrency": concurrency, "requests": requests, "ok": len(latencies), "errors": len(errors),
              "wall_s": round(wall, 3), "max_tokens": max_tokens}
    if latencies:
        result.update({f"latency_p{q}_s": round(percentile(latencies, q), 4) for q in (50, 95, 99)},
                      requests_per_s=round(len(latencies) / wall, 3), output_tokens_per_s=round(sum(tokens) / wall, 2))
    if errors:
        result["first_error"] = errors[0]
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", help="default: the first model the server lists")
    ap.add_argument("--requests", type=int, default=64, help="per concurrency level")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args()
    if a.requests < 1 or min(a.concurrency) < 1:
        ap.error("--requests and --concurrency must be at least 1")
    model = a.model
    if model is None:
        with urllib.request.urlopen(f"{a.url.rstrip('/')}/v1/models", timeout=a.timeout) as response:
            model = json.load(response)["data"][0]["id"]
    post(a.url, {"model": model, "prompt": PROMPTS[0], "max_tokens": 1, "temperature": 0}, a.timeout)   # warm-up
    failed = 0
    for level in a.concurrency:
        result = run_level(a.url, model, a.requests, level, a.max_tokens, a.timeout)
        failed += result["errors"]
        print(json.dumps(result), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
