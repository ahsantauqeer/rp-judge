"""Step 10: train on a free Kaggle GPU from the command line.

  push     upload judge-data-v1 as a PRIVATE Kaggle dataset (new version if it exists) and start the
           training notebook on a GPU with the chosen RUN_NAME
  status   show the run's status
  fetch    download the run's outputs and put them where the rest of the pipeline expects them:
             predictions/*.jsonl  -> results/predictions/
             run_summary.json, loss.png -> results/training/<run>/
             *Q4_K_M*.gguf / *Q8_0*.gguf -> serving/judge-q4_k_m.gguf / judge-q8_0.gguf (final run only)

Needs a Kaggle API token (kaggle.com > Settings > API) saved as ~/.kaggle/access_token, or the older
C:\\Users\\<you>\\.kaggle\\kaggle.json, on a phone-verified account (GPU and internet in notebooks).

Usage:
  python scripts/s10_kaggle_train.py push --run full
  python scripts/s10_kaggle_train.py status --run full
  python scripts/s10_kaggle_train.py fetch --run full
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rpjudge.config import ROOT, get_config  # noqa: E402

KAGGLE = Path(sys.executable).parent / ("kaggle.exe" if sys.platform == "win32" else "kaggle")


def kaggle(*args: str, check: bool = True) -> str:
    r = subprocess.run([str(KAGGLE), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def username() -> str:
    cred = Path.home() / ".kaggle" / "kaggle.json"
    if cred.exists():
        return json.loads(cred.read_text())["username"]
    # newer access tokens (~/.kaggle/access_token or KAGGLE_API_TOKEN): ask the CLI who we are
    m = re.search(r"username:\s*(\S+)", kaggle("config", "view", check=False))
    if m and m.group(1) != "None":
        return m.group(1)
    sys.exit("No Kaggle credentials. Create a token at kaggle.com > Settings > API and save it as "
             f"{Path.home() / '.kaggle' / 'access_token'} (or kaggle.json)")


def slug(run: str) -> str:
    return f"rp-judge-train-{run}".replace("_", "-")


def cmd_push(cfg, args) -> None:
    user = username()
    work = cfg.data / "kaggle"
    ds = work / "dataset"
    if ds.exists():
        shutil.rmtree(ds)
    ds.mkdir(parents=True)
    for f in ("train.jsonl", "val.jsonl", "test.jsonl", "DATASET_CARD.md"):
        src = cfg.splits_dir / f
        if not src.exists():
            sys.exit(f"{src} missing: run scripts/s09_build_splits.py first")
        shutil.copy(src, ds / f)
    (ds / "dataset-metadata.json").write_text(json.dumps({
        "title": cfg.dataset_name, "id": f"{user}/{cfg.dataset_name}", "licenses": [{"name": "other"}]}))
    exists = "403" not in kaggle("datasets", "status", f"{user}/{cfg.dataset_name}", check=False) and \
        "not found" not in kaggle("datasets", "status", f"{user}/{cfg.dataset_name}", check=False).lower()
    if exists:
        print(kaggle("datasets", "version", "-p", str(ds), "-m", f"update {time.strftime('%Y-%m-%d %H:%M')}"))
    else:
        print(kaggle("datasets", "create", "-p", str(ds)))  # private unless --public is passed
    for _ in range(40):  # wait until the new version is processed, or the notebook sees the old one
        st = kaggle("datasets", "status", f"{user}/{cfg.dataset_name}", check=False).lower()
        if "ready" in st:
            break
        time.sleep(15)

    kern = work / f"kernel-{args.run}"
    if kern.exists():
        shutil.rmtree(kern)
    kern.mkdir(parents=True)
    nb = json.loads((ROOT / "notebooks" / "train_kaggle.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if 'RUN_NAME = "full"' in src:
            src = src.replace('RUN_NAME = "full"', f'RUN_NAME = "{args.run}"')
            src = re.sub(r'DATA_DIR = "[^"]*"',
                         'DATA_DIR = next(str(p.parent) for p in Path("/kaggle/input").rglob("train.jsonl"))', src)
            cell["source"] = src.splitlines(keepends=True)
    (kern / "train_kaggle.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{slug(args.run)}", "title": slug(args.run), "code_file": "train_kaggle.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",  # newer Kaggle API: enable_gpu alone runs on CPU
        "enable_internet": True, "dataset_sources": [f"{user}/{cfg.dataset_name}"], "competition_sources": [],
        "kernel_sources": []}))
    print(kaggle("kernels", "push", "-p", str(kern)))
    print(f"Started. Check with: python scripts/s10_kaggle_train.py status --run {args.run}")


def cmd_status(cfg, args) -> None:
    print(kaggle("kernels", "status", f"{username()}/{slug(args.run)}"))


def cmd_fetch(cfg, args) -> None:
    user = username()
    out = cfg.data / "kaggle" / f"output-{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    # Only what the pipeline uses: the working dir also holds checkpoints and the HF cache (GBs).
    wanted = r"(predictions/[^/]+\.jsonl|run_summary\.json|loss\.png|[^/]+\.gguf|Modelfile)$"
    for attempt in range(6):  # large GGUF downloads can time out; resume with --force skipped files
        res = kaggle("kernels", "output", f"{user}/{slug(args.run)}", "-p", str(out), "--file-pattern", wanted,
                     check=False)
        print(res[-600:])
        if not any(e in res.lower() for e in ("max retries", "timed out", "connection aborted", "remotedisconnected")):
            break
    moved = []
    for f in out.rglob("*"):
        if not f.is_file():
            continue
        if f.parent.name == "predictions" and f.suffix == ".jsonl":
            dst = cfg.results / "predictions" / f.name
        elif f.name in ("run_summary.json", "loss.png"):
            dst = cfg.results / "training" / args.run / f.name
        elif f.suffix == ".gguf" and "q4_k_m" in f.name.lower():
            dst = ROOT / "serving" / "judge-q4_k_m.gguf"
        elif f.suffix == ".gguf" and "q8_0" in f.name.lower():
            dst = ROOT / "serving" / "judge-q8_0.gguf"
        elif f.name == "Modelfile":
            dst = ROOT / "serving" / "Modelfile.unsloth"
        else:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), dst)
        moved.append(str(dst.relative_to(ROOT)))
    print("Placed:", *moved, sep="\n  ")
    gguf = [m for m in moved if m.endswith(".gguf")]
    if gguf:
        shutil.rmtree(out, ignore_errors=True)  # don't keep a second copy of multi-GB files
        print("Next: powershell -ExecutionPolicy Bypass -File serving\\create_models.ps1")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["push", "status", "fetch"])
    ap.add_argument("--run", default="full", help="full | n500 | n1000 | no_perturb | qwen05b | pilot")
    args = ap.parse_args()
    {"push": cmd_push, "status": cmd_status, "fetch": cmd_fetch}[args.cmd](get_config(), args)


if __name__ == "__main__":
    main()
