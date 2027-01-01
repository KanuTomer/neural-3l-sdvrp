"""Hugging Face Space entry point: two demos on one server.

  /       Neural routing with 3D loading (github.com/KanuTomer/neural-3l-sdvrp), with its API under /api
  /ga     GA-based truck loading, the dissertation's demo (github.com/KanuTomer/GA-based-Truck-Loading)

Both are downloaded from GitHub when the Space starts, the neural demo at its release tag and the GA demo at a
fixed commit, so the Space keeps no second copy of the code or the trained networks. Each demo keeps its own
packer: their numbers are not comparable, and the page does not compare them.

To try it on a computer with local copies of both repositories:

    NEURAL_SRC=path/to/neural-3l-sdvrp GA_SRC=path/to/GA-based-Truck-Loading python app.py
"""

import importlib.util
import io
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEURAL = ("https://github.com/KanuTomer/neural-3l-sdvrp", "v0.13.0",
          ["app", "routing3l", "LICENSE"],
          ["results/" + name for name in ("route_R20.pt", "route_R50.pt", "route_L20_split_1h.pt",
                                          "route_L20_whole_1h.pt", "fit_mlp.npz", "test_demo.jsonl",
                                          "test_demo_rules.jsonl")])
GA = ("https://github.com/KanuTomer/GA-based-Truck-Loading", "0d8cfa504c40cf31fa53011e3318cca300bd6d3c",
      ["app.py", "truck_loading", "assets", "samples"], [])


def fetch(repo: str, commit: str, parts: list[str], files: list[str]) -> Path:
    """Download one repository at one tag or commit, once, and keep only what its demo needs."""
    name = repo.rsplit("/", 1)[1]
    target = HERE / "release" / name
    if (target / "COMMIT").exists() and (target / "COMMIT").read_text().strip() == commit:
        return target
    print(f"Downloading {repo} at {commit[:7]}", flush=True)
    data = urllib.request.urlopen(f"{repo}/archive/{commit}.tar.gz", timeout=120).read()
    temp = HERE / "release" / "download"
    shutil.rmtree(temp, ignore_errors=True)
    tarfile.open(fileobj=io.BytesIO(data)).extractall(temp, filter="data")
    (top,) = temp.iterdir()  # GitHub puts everything in one folder
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    for part in parts + files:
        (target / part).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (top / part).is_dir() else shutil.copy)(top / part, target / part)
    shutil.rmtree(temp)
    (target / "COMMIT").write_text(commit)
    return target


def nav(current: str) -> str:
    """The bar of links at the top of both demos."""
    pages = [("/", "Neural routing"), ("/ga/", "GA truck loading")]
    links = "".join(f'<a href="{href}"{" aria-current=page" if href == current else ""}>{text}</a>' for href, text in pages)
    return (f'<nav class="site-nav" aria-label="Demos"><div><span>Two demos</span>{links}</div><div><span>Code</span>'
            f'<a href="{NEURAL[0]}">neural-3l-sdvrp</a><a href="{GA[0]}">GA-based-Truck-Loading</a></div></nav>')


def build():
    # Spaces turn on Gradio's server-side rendering, which puts a Node server on port 7860 in front of the app and
    # hides the API. Render in the browser instead, and serve both demos and the API on 7860 directly.
    os.environ["GRADIO_SSR_MODE"] = "false"
    neural_dir = Path(os.environ.get("NEURAL_SRC") or fetch(*NEURAL))
    ga_dir = Path(os.environ.get("GA_SRC") or fetch(*GA))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / "release" / "numba-cache"))
    # Before this folder, so that "app" is the neural demo's package and not this file.
    sys.path[:0] = [str(neural_dir), str(ga_dir)]

    import gradio as gr
    from app import ui
    ui.HEADER = nav("/")
    from app import api as neural  # puts the neural demo, with the links above it, at /
    from app.pictures import SITE_NAV_CSS

    # The GA demo's file is also called app.py, so it is loaded under another name.
    spec = importlib.util.spec_from_file_location("ga_demo", ga_dir / "app.py")
    ga = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ga)
    with gr.Blocks(title="GA-based truck loading", analytics_enabled=False) as page:
        gr.HTML(nav("/ga/"))
        ga.build_app()  # built inside this page, so it appears under the links
    server = neural.app
    gr.mount_gradio_app(server, page, path="/ga", css=ga.CUSTOM_CSS + SITE_NAV_CSS, allowed_paths=[str(ga.ASSET_ROOT)],
                        theme=gr.themes.Soft(primary_hue="cyan", secondary_hue="amber"))
    # Starlette tries routes in order, and the neural demo's mount at / would catch /ga as well.
    server.router.routes.insert(0, server.router.routes.pop())
    return server


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(build(), host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
