"""Run a controlled experiment: a grid of conditions x several seeds.

    python experiments/run.py experiments/configs/smoke_sweep.json

Sweep file format:
{
  "base": "experiments/configs/smoke.json",   # base training config
  "name": "depth_vs_width",
  "seeds": [0, 1, 2],
  "grid": {                                    # every combination is a condition
    "model.n_layers": [2, 4],
    "model.d_model": [64, 128]
  },
  "metric": "acc_all"                          # primary metric for the summary
}

Output: runs/<name>/summary.json and a printed table with mean +- std and a
95% CI per condition. Rule of thumb: if CIs overlap heavily, you have NOT shown
a difference; add seeds before claiming anything.

Resuming: seeds whose final.json already exists are reused. Each finished seed
records the code revision it ran on (runs/.../seed<k>/revision.txt, written before
training starts). If that
differs from the current checkout (for example after a `git pull`), the sweep
stops instead of mixing results from different code. Use a new sweep "name",
delete runs/<name>, or pass --allow-mixed-revisions to reuse them anyway.

summary.json records "code_revision" (the checkout that wrote it), the revision of
every seed per condition ("seed_revisions", null when unknown) and "revision_status":
"consistent" (every seed ran on code_revision), "mixed" (some seed ran on other code)
or "unknown" (some seed, or the checkout, has no recorded revision).
"""
import argparse, hashlib, itertools, json, os, statistics, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asura.train import train, apply_overrides  # noqa: E402


def ci95(xs):
    if len(xs) < 2:
        return float("nan")
    # t critical values for small n (df = n-1)
    t = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}.get(len(xs) - 1, 1.96)
    return t * statistics.stdev(xs) / len(xs) ** 0.5


REPO = Path(__file__).resolve().parents[1]


# Variables that would point git at another repository than the one asked for with -C.
_GIT_LOCATION_VARS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                      "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_NAMESPACE", "GIT_CEILING_DIRECTORIES")


def git_env():
    return {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_VARS}


def code_revision(repo=REPO):
    """Commit of the checkout, plus a hash of uncommitted changes: edits to tracked files and the
    contents of untracked .py files (untracked configs, data and runs are ignored).

    None only when there is no git checkout (or no git). Once HEAD is known, any later failure
    stops the run: carrying on without a revision would silently turn off the mixed-code check."""
    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              check=True, env=git_env()).stdout
    try:
        rev = git("rev-parse", "HEAD").strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    name = None  # the untracked file being read, for the error message
    try:
        h = hashlib.sha256(git("diff", "HEAD").encode())
        untracked = [n for n in git("ls-files", "-z", "--others", "--exclude-standard", "--", "*.py").split("\0") if n]
        for name in sorted(untracked):
            path = Path(repo) / name
            h.update(b"\0untracked:" + name.encode() + b"\0")
            if path.is_symlink():  # where the link points, and what it points to: Python imports the target
                h.update(b"symlink:" + os.readlink(path).encode() + b"\0")
                if not path.is_file():
                    continue  # broken link or a folder: no file to read, the target path alone is enough
            h.update(path.read_bytes())
        name = None
        dirty = bool(git("status", "--porcelain", "--untracked-files=no").strip()) or bool(untracked)
    except OSError as e:
        if name is None:
            sys.exit(f"could not work out the code revision of {repo}: could not run git ({e}).")
        sys.exit(f"could not work out the code revision of {repo}: cannot read untracked file {name} ({e}). "
                 "Fix, remove or commit that file, then run again.")
    except subprocess.CalledProcessError as e:
        sys.exit(f"could not work out the code revision of {repo}: `{' '.join(e.cmd)}` failed "
                 f"(exit {e.returncode}): {(e.stderr or '').strip()}")
    return f"{rev}+dirty-{h.hexdigest()[:12]}" if dirty else rev


def run_path(*parts):
    """A path under ./runs; refuses names from the sweep file that would escape it ("..", absolute paths)."""
    root = Path("runs").resolve()
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"sweep or condition name leaves the runs/ folder: {'/'.join(map(str, parts))}")
    return path


def reuse_finished(seed_dir, current, allow_mixed=False):
    """final.json of a finished seed, or None if it must be (re)trained. Stops on a revision mismatch."""
    done = seed_dir / "final.json"
    if not done.exists():
        return None
    stamp = seed_dir / "revision.txt"
    recorded = stamp.read_text().strip() if stamp.exists() else None
    if recorded is None:
        print(f"warning: {seed_dir} has no recorded code revision; reusing it", file=sys.stderr)
    elif current is not None and recorded != current and not allow_mixed:
        sys.exit(f"{seed_dir} was run on code revision {recorded}, but the checkout is now {current}.\n"
                 "Resuming would mix results from different code. Use a new sweep name, delete the old "
                 "runs, or pass --allow-mixed-revisions.")
    return json.loads(done.read_text())


def seed_revision(seed_dir):
    stamp = seed_dir / "revision.txt"
    return (stamp.read_text().strip() or None) if stamp.exists() else None


def revision_status(current, revisions):
    """'mixed' if any seed ran on other known code, else 'unknown' if any revision is missing, else 'consistent'."""
    if current is not None and any(r is not None and r != current for r in revisions):
        return "mixed"
    if current is None or any(r is None for r in revisions):
        return "unknown"
    return "consistent"


def main(path, allow_mixed=False):
    current = code_revision()
    sweep = json.loads(Path(path).read_text())
    base = json.loads(Path(sweep["base"]).read_text())
    # Either a full grid ("grid") or a list of hand-named conditions ("conditions": {label: {key: val}})
    if "conditions" in sweep:
        conds = [(label, [f"{k}={json.dumps(v)}" for k, v in ov.items()]) for label, ov in sweep["conditions"].items()]
    else:
        keys = list(sweep.get("grid", {}))
        combos = list(itertools.product(*sweep["grid"].values())) if keys else [()]
        conds = [(",".join(f"{k.split('.')[-1]}={v}" for k, v in zip(keys, c)) or "base",
                  [f"{k}={json.dumps(v)}" for k, v in zip(keys, c)]) for c in combos]
    metric = sweep.get("metric", "val_loss")
    rows = []
    for label, sets in conds:
        cfg = apply_overrides(json.loads(json.dumps(base)), sets)
        cfg["name"] = f"{sweep['name']}/{label}"
        results, seed_revs = [], {}
        for s in sweep["seeds"]:   # resume: reuse seeds that already finished on this code revision
            seed_dir = run_path(cfg["name"], f"seed{s}")
            r = reuse_finished(seed_dir, current, allow_mixed)
            if r is None:
                # Record the revision first: train() writes final.json before it finishes, so a crash
                # after that must not leave a finished seed without a revision. A seed with a stamp but
                # no final.json is simply trained again.
                seed_dir.mkdir(parents=True, exist_ok=True)
                stamp = seed_dir / "revision.txt"
                stamp.unlink(missing_ok=True)
                if current is not None:
                    stamp.write_text(current + "\n")
                r = train(cfg, seed=s, verbose=sweep.get("verbose", False))
            results.append(r)
            seed_revs[str(s)] = seed_revision(seed_dir)
        vals = [r[metric] for r in results]
        allm = {k: {"mean": statistics.mean([r[k] for r in results]), "ci95": ci95([r[k] for r in results])}
                for k in results[0] if isinstance(results[0][k], float)}
        row = {"condition": label, "n": len(vals), "mean": statistics.mean(vals),
               "std": statistics.stdev(vals) if len(vals) > 1 else 0.0, "ci95": ci95(vals),
               "values": vals, "params": results[0]["params"], "all_metrics": allm,
               "seed_revisions": seed_revs}
        rows.append(row)
        print(f"{label:40s} {metric}={row['mean']:.4f} +- {row['ci95']:.4f}  (n={row['n']}, params={row['params']/1e6:.2f}M)")
        for k in sweep.get("report", []):
            if k in allm:
                print(f"    {k:28s} {allm[k]['mean']:.4f} +- {allm[k]['ci95']:.4f}")
        sys.stdout.flush()
    out = run_path(sweep["name"], "summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    status = revision_status(current, [rev for row in rows for rev in row["seed_revisions"].values()])
    out.write_text(json.dumps({"sweep": sweep, "metric": metric, "code_revision": current,
                               "revision_status": status, "rows": rows}, indent=2))
    if status != "consistent":
        print(f"note: revision_status is {status!r}: not every seed is known to have run on this code",
              file=sys.stderr)
    print(f"\nsummary -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run a sweep of conditions x seeds.")
    ap.add_argument("sweep", help="sweep config JSON")
    ap.add_argument("--allow-mixed-revisions", action="store_true",
                    help="reuse finished seeds even if they ran on a different code revision")
    a = ap.parse_args()
    main(a.sweep, allow_mixed=a.allow_mixed_revisions)
