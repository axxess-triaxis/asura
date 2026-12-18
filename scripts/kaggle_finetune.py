"""Package the Assamese LoRA run as one private Kaggle script kernel, and optionally start it.

    python scripts/kaggle_finetune.py --user YOUR_KAGGLE_NAME           # build only, nothing is sent
    python scripts/kaggle_finetune.py --user YOUR_KAGGLE_NAME --push    # upload and START the GPU run

The committed code is embedded in the script, so the run does not need the branch on GitHub and
always matches one commit. Uncommitted changes are refused. ``--push`` uses the Kaggle CLI and your
own Kaggle login (``kaggle auth login`` or KAGGLE_API_TOKEN); this script never reads the credentials.
"""
import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUNDLED = ["asura", "experiments", "requirements-finetune.txt"]
SLUG = "asura-assamese-lora"

RUNNER = '''"""Asura Assamese LoRA run, built by scripts/kaggle_finetune.py from commit {revision}."""
import base64, io, os, shutil, subprocess, sys, zipfile
from pathlib import Path

REVISION = "{revision}"
CODE = "{code}"
WORK, OUT = Path("/kaggle/temp/asura"), Path("/kaggle/working")
os.environ["ASURA_PATH_ROOTS"] = os.pathsep.join(["/kaggle/temp", str(OUT)])   # folders the run may use
WORK.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(WORK)
(WORK / "BUNDLE_REVISION").write_text(REVISION + "\\n")


def run(*args, **env):
    subprocess.run([sys.executable, *args], cwd=WORK, check=True, env={{**os.environ, **env}})


# Kaggle's own torch stays; only the Hugging Face libraries are pinned.
run("-m", "pip", "install", "-q", "-r", "requirements-finetune.txt")
if "load_in_4bit=true" in " ".join({overrides}):
    run("-m", "pip", "install", "-q", "bitsandbytes")
run("-c", "import torch; assert torch.cuda.is_available(), 'no GPU: pick GPU T4 x2'; "
          "print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])")
# The same pipeline on a tiny random model: finds a broken library or GPU setup in a few minutes.
run("-m", "asura.finetune.tiny", "/kaggle/temp/smoke")
run("experiments/finetune_assamese.py", "/kaggle/temp/smoke/config.json", "--out-root", "/kaggle/temp/smoke_runs")
try:
    run("experiments/finetune_assamese.py", "experiments/configs/assamese_lora.json",
        "--out-root", str(OUT / "runs"), "--max-hours", "{max_hours}", *{overrides})
finally:
    if (WORK / "mlruns").exists():
        shutil.copytree(WORK / "mlruns", OUT / "mlruns", dirs_exist_ok=True)
'''


def git(*args) -> bytes:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True).stdout


def build(user: str, out: Path, max_hours: float, overrides: list[str]) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", user):
        raise ValueError("--user must be a Kaggle username")
    if git("status", "--porcelain", "--", *BUNDLED).strip():
        raise ValueError(f"commit your changes to {', '.join(BUNDLED)} first: the run is tied to a commit")
    revision = git("rev-parse", "HEAD").decode().strip()
    code = base64.b64encode(git("archive", "--format=zip", "HEAD", *BUNDLED)).decode()
    script = RUNNER.format(revision=revision, code=code, max_hours=max_hours,
                           overrides=repr(["--set", *overrides] if overrides else []))
    compile(script, "run.py", "exec")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    (out / "run.py").write_text(script, encoding="utf-8", newline="\n")
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{SLUG}", "title": SLUG, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, help="your Kaggle username")
    ap.add_argument("--max-hours", type=float, default=10, help="stop starting new seeds after this (default 10)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides for the run")
    ap.add_argument("--push", action="store_true", help="upload and start the run (uses your GPU quota)")
    a = ap.parse_args()
    try:
        folder = build(a.user, REPO / "dist" / "kaggle", a.max_hours, a.set)
    except ValueError as e:
        sys.exit(str(e))
    size = (folder / "run.py").stat().st_size / 1e3
    print(f"built {folder} ({size:.0f} kB)")
    command = ["kaggle", "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4"]
    if not a.push:
        print("nothing was sent. Add --push to upload it and start the GPU run.")
        return
    subprocess.run(command, check=True)
    print(f"status:  kaggle kernels status {a.user}/{SLUG}\nresults: kaggle kernels output {a.user}/{SLUG} -p kaggle_output")


if __name__ == "__main__":
    main()
