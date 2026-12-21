"""Hugging Face Space entry point: fetch release v0.5.0 from GitHub, then run its app and API on port 7860.

The trained networks are binary files in the GitHub repository, so the Space downloads the release at start-up
instead of keeping a second copy here.
"""

import io
import os
import runpy
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = "https://github.com/KanuTomer/neural-3l-sdvrp"
COMMIT = "18be525dabff4c10278d6de6e6f917cd8570d6b3"  # the commit the v0.5.0 tag points at
HERE = Path(__file__).resolve().parent
SRC = HERE / "release"
PARTS = ["app", "routing3l", "LICENSE"]
RESULTS = ["route_R20.pt", "route_R50.pt", "route_L20_split_1h.pt", "route_L20_whole_1h.pt", "fit_mlp.npz",
           "test_split.jsonl"]


def fetch() -> None:
    """Download the release once and keep only what the app needs."""
    if (SRC / "COMMIT").exists() and (SRC / "COMMIT").read_text().strip() == COMMIT:
        return
    print(f"Downloading {REPO} at {COMMIT[:7]}", flush=True)
    data = urllib.request.urlopen(f"{REPO}/archive/{COMMIT}.tar.gz", timeout=120).read()
    temp = HERE / "release-download"
    shutil.rmtree(temp, ignore_errors=True)
    tarfile.open(fileobj=io.BytesIO(data)).extractall(temp, filter="data")
    top = temp / f"neural-3l-sdvrp-{COMMIT}"
    shutil.rmtree(SRC, ignore_errors=True)
    (SRC / "results").mkdir(parents=True)
    for part in PARTS:
        (shutil.copytree if (top / part).is_dir() else shutil.copy)(top / part, SRC / part)
    for name in RESULTS:
        shutil.copy(top / "results" / name, SRC / "results" / name)
    shutil.rmtree(temp)
    (SRC / "COMMIT").write_text(COMMIT)


if __name__ == "__main__":
    fetch()
    os.environ.setdefault("NUMBA_CACHE_DIR", str(SRC / "numba-cache"))
    # Spaces turn on Gradio's server-side rendering, which puts a Node server on port 7860 in front of the app and
    # hides the API. Render in the browser instead, and serve the app and the API on 7860 directly.
    os.environ["GRADIO_SSR_MODE"] = "false"
    sys.path.insert(0, str(SRC))  # before this folder, so "app" is the release's package, not this file
    os.chdir(SRC)
    sys.argv = ["app.api", "--host", "0.0.0.0", "--port", "7860"]
    runpy.run_module("app.api", run_name="__main__", alter_sys=True)
