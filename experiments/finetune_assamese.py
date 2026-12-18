"""Score the base model, train and score every seed, and compare them.

    python experiments/finetune_assamese.py experiments/configs/assamese_lora.json --max-hours 10

Each run is its own process. With several GPUs, one run goes on each. Finished runs are reused only
if they used the same code revision and the same config. ``--max-hours`` stops *starting* new runs
once the next one, at the pace of the slowest so far, would end too late; the summary then says
"partial" instead of passing off fewer seeds as the plan.

Writes runs/<name>/summary.json and results.md.
"""
import argparse
import importlib.metadata
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from asura.finetune.paths import inside, run_name  # noqa: E402
from asura.finetune.report import compare, results_table  # noqa: E402
from asura.train import apply_overrides  # noqa: E402
from run import REPO, code_revision, reuse_finished, revision_status, seed_revision  # noqa: E402

LIBRARIES = ("torch", "transformers", "peft", "trl", "datasets")


def current_revision() -> str | None:
    """The git revision, or the one recorded by the Kaggle bundle (which has no .git folder)."""
    bundled = REPO / "BUNDLE_REVISION"
    return bundled.read_text().strip() if bundled.exists() else code_revision()


def reusable(run_dir: Path, cfg: dict, revision: str | None) -> bool:
    if reuse_finished(run_dir, revision) is None:
        return False
    recorded = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    recorded.pop("seed")
    # more seeds may be added later; everything else must match
    if {k: v for k, v in recorded.items() if k != "seeds"} != {k: v for k, v in cfg.items() if k != "seeds"}:
        sys.exit(f"{run_dir} was run with a different config. Use a new \"name\" or delete the old runs.")
    return True


def run_job(config: Path, job: str, run_dir: Path, out_root: str, gpu: str | None, revision: str | None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "revision.txt").unlink(missing_ok=True)
    if revision is not None:
        (run_dir / "revision.txt").write_text(revision + "\n")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TOKENIZERS_PARALLELISM": "false"}
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    which = ["--base"] if job == "base" else ["--seed", job]
    with open(run_dir / "output.txt", "w", encoding="utf-8") as log:
        code = subprocess.run([sys.executable, "-m", "asura.finetune.train", str(config), *which, "--out-root", out_root],
                              cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        tail = (run_dir / "output.txt").read_text(encoding="utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"run {job!r} failed (exit {code}); see {run_dir / 'output.txt'}\n{tail}")


def run_all(jobs: list[str], gpus: list[str | None], start_job, max_hours: float | None) -> list[str]:
    """Run jobs, one per GPU at a time. Returns the jobs not started because of the time limit."""
    start, slowest, errors, skipped = time.time(), [0.0], [], []
    pending = queue.Queue()
    for job in jobs:
        pending.put(job)

    def worker(gpu):
        while not errors:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            if max_hours is not None and time.time() - start + slowest[0] > max_hours * 3600:
                skipped.append(job)
                continue
            began = time.time()
            print(f"[{time.strftime('%H:%M:%S')}] start {job}" + (f" on GPU {gpu}" if gpu else ""), flush=True)
            try:
                start_job(job, gpu)
            except Exception as e:  # noqa: BLE001 - reported by the main thread
                errors.append(e)
                return
            slowest[0] = max(slowest[0], time.time() - began)
            print(f"[{time.strftime('%H:%M:%S')}] done  {job} in {(time.time() - began) / 60:.1f} min", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return skipped


def visible_gpus() -> list[str | None]:
    import torch

    if os.environ.get("ASURA_DEVICE") == "cpu" or not torch.cuda.is_available():
        return [None]
    listed = os.environ.get("CUDA_VISIBLE_DEVICES")
    return listed.split(",") if listed else [str(i) for i in range(torch.cuda.device_count())]


def load(run_dir: Path, name: str) -> dict:
    return json.loads((run_dir / name).read_text(encoding="utf-8"))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--set", nargs="*", help="override config keys, e.g. train.steps=200 'seeds=[0,1,2]'")
    a = ap.parse_args(argv)
    cfg = apply_overrides(json.loads(inside(a.config).read_text(encoding="utf-8")), a.set)
    out_root = str(inside(a.out_root))
    root = inside(Path(out_root) / run_name(cfg["name"]))
    root.mkdir(parents=True, exist_ok=True)
    resolved = root / "config.json"
    resolved.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    revision = current_revision()

    def folder(job):
        return root / ("base" if job == "base" else f"seed{job}")

    jobs = [j for j in ["base", *map(str, cfg["seeds"])] if not reusable(folder(j), cfg, revision)]
    gpus = visible_gpus()
    # The base model goes first and alone: it fails in minutes if the data, download or precision is wrong.
    skipped, began = [], time.time()
    if "base" in jobs:
        run_all(["base"], gpus[:1], lambda j, g: run_job(resolved, j, folder(j), out_root, g, revision), None)
        jobs.remove("base")
    left = None if a.max_hours is None else a.max_hours - (time.time() - began) / 3600
    skipped = run_all(jobs, gpus, lambda j, g: run_job(resolved, j, folder(j), out_root, g, revision), left)

    done = [s for s in cfg["seeds"] if str(s) not in skipped]
    if not done:
        sys.exit("no seed finished inside --max-hours")
    folders = [folder(s) for s in done]
    base, seeds = load(folder("base"), "final.json"), [load(f, "final.json") for f in folders]
    summary = {
        "status": "smoke" if "path" in cfg["data"]["corpus"] else "partial" if skipped else "complete",
        "skipped_seeds": sorted(map(int, skipped)),
        "code_revision": revision,
        "revision_status": revision_status(revision, [seed_revision(f) for f in [folder("base"), *folders]]),
        "versions": {lib: importlib.metadata.version(lib) for lib in LIBRARIES},
        "config": cfg, "base": base, "seeds": seeds,
        "comparison": compare(base, load(folder("base"), "items.json"), seeds, [load(f, "items.json") for f in folders]),
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    note = {"smoke": "Smoke test with a random model: these numbers mean nothing.\n\n",
            "partial": f"PARTIAL: seeds {summary['skipped_seeds']} were not run (time limit).\n\n"}.get(summary["status"], "")
    table = note + results_table(summary)
    (root / "results.md").write_text(table + "\n", encoding="utf-8")
    print(f"\n{table}\n\nsummary -> {root / 'summary.json'}")
    return summary


if __name__ == "__main__":
    main()
