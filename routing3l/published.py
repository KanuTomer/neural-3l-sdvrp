"""Read the published 3L-SDVRP instances of Bortfeldt and Yi (stage 5c).

Source: Bortfeldt & Yi, "The split delivery vehicle routing problem with three-dimensional loading
constraints", EJOR 282(2), 2020; data on Mendeley (doi 10.17632/9sv2pjw47g.1), licence CC BY-NC 3.0.
The data is not part of this repository. Download supplementary-material-for-ejor.zip yourself and
put it in data/published/ (or pass another path).

File layout (all numbers; lines starting with // are comments):
  instance number line         e.g. "1 3"
  n vehicles box_types items   customers (depot not counted), a vehicle count, box types, boxes
  maxkg H W L                  the truck: weight limit (kg), height, width, length (cm)
  per node 0..n:  "node k", then k lines "h w l count fragile weight" (cm, 0/1, kg per box)
  then "i j distance" for every pair of sites i < j. There are no coordinates.

The reader returns a problem dict in this project's layout: sizes in mm, one entry per box, the
distance table under "distances", the Gendreau loading rules and the goal "trucks then distance".
Sites get x, y positions recovered from the table by classical MDS ("coords": "mds"), only so that
code which needs positions can run; every distance the solvers use comes from the table.
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from routing3l.packer import GENDREAU, Rules

DEFAULT_ZIP = Path(__file__).resolve().parent.parent / "data" / "published" / "supplementary-material-for-ejor.zip"
ZIP_SHA256 = "2bf7a83afd6f92f73bbb29a9a71570593ac973c5fa94daf6bc25d131617f6321"
LICENCE = "Bortfeldt & Yi (2020), Mendeley 10.17632/9sv2pjw47g.1, CC BY-NC 3.0"
FOLDERS = {"Sha": "Shanghai-instance-set", "by_": "B-Y-instance-set"}
CM = 10.0  # mm per cm


def list_published() -> list[str]:
    """The 35 instance names: Sha01-Sha15, then by_01-by_20."""
    return [f"Sha{i:02d}" for i in range(1, 16)] + [f"by_{i:02d}" for i in range(1, 21)]


def _text(name: str, source: Path) -> str:
    folder = FOLDERS.get(name[:3])
    if folder is None:
        raise ValueError(f"Unknown instance {name!r}; names are Sha01-Sha15 and by_01-by_20")
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found. Download supplementary-material-for-ejor.zip from Mendeley "
            f"(doi 10.17632/9sv2pjw47g.1) and put it in {DEFAULT_ZIP.parent}, or pass its path.")
    if source.is_dir():  # an unpacked copy, or a folder of instance files
        hits = sorted(source.rglob(f"{name}.txt"))
        if not hits:
            raise FileNotFoundError(f"{name}.txt not found under {source}")
        return hits[0].read_text(encoding="latin-1")
    with zipfile.ZipFile(source) as z:
        member = f"supplementary-material-for-ejor/3L-SDVRP-instance-sets/{folder}/{name}.txt"
        return z.read(member).decode("latin-1")


def check_zip(source: Path = DEFAULT_ZIP) -> bool:
    """True if the zip is byte for byte the one checked in stage 5a."""
    return hashlib.sha256(Path(source).read_bytes()).hexdigest() == ZIP_SHA256


def parse_published(text: str, name: str, rules: Rules = GENDREAU) -> dict[str, Any]:
    """Turn the text of one instance file into a problem dict (see the module notes)."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("//"):
            rows.append([float(x) for x in line.split()])
    if len(rows) < 3 or len(rows[1]) != 4 or len(rows[2]) != 4:
        raise ValueError(f"{name}: the header or truck line is missing")
    n, vehicles, box_types, items = (int(v) for v in rows[1])
    maxkg, height, width, length = rows[2]
    i = 3
    customers: list[dict[str, Any]] = []
    boxes: list[dict[str, Any]] = []
    types = 0
    for node in range(n + 1):
        if i >= len(rows) or len(rows[i]) != 2 or int(rows[i][0]) != node:
            raise ValueError(f"{name}: expected the line for node {node}")
        k = int(rows[i][1])
        lines, i = rows[i + 1:i + 1 + k], i + 1 + k
        if len(lines) != k or any(len(r) != 6 for r in lines):
            raise ValueError(f"{name}: node {node} should have {k} box lines of 6 numbers")
        own = []
        for t, (h, w, l, count, fragile, weight) in enumerate(lines):
            for c in range(int(count)):
                own.append({"box_id": f"c{node}_t{t}_{c}", "length": l * CM, "width": w * CM, "height": h * CM,
                            "weight": weight, "fragile": bool(fragile)})
        types += k
        if (node == 0) != (not own):
            raise ValueError(f"{name}: the depot must have no boxes and every customer some")
        boxes.extend(own)
        customers.append({"customer_id": node, "is_depot": node == 0, "assigned_boxes": [b["box_id"] for b in own]})
    # "Box types" means distinct sizes in the Shanghai files and box lines in the B-Y files.
    sizes = len({(b["length"], b["width"], b["height"]) for b in boxes})
    if len(boxes) != items or box_types not in (types, sizes):
        raise ValueError(f"{name}: read {len(boxes)} boxes ({types} lines, {sizes} sizes), "
                         f"the header says {items} boxes of {box_types} types")

    table = np.full((n + 1, n + 1), np.nan)
    np.fill_diagonal(table, 0.0)
    for r in rows[i:]:
        if len(r) != 3:
            raise ValueError(f"{name}: a distance line should be 'i j distance'")
        a, b, d = int(r[0]), int(r[1]), r[2]
        if a == b or not (0 <= a <= n and 0 <= b <= n) or not np.isnan(table[a, b]):
            raise ValueError(f"{name}: bad or repeated pair {a} {b}")
        table[a, b] = table[b, a] = d
    if np.isnan(table).any():
        raise ValueError(f"{name}: {int(np.isnan(table).sum()) // 2} pairs of sites have no distance")

    xy = mds(table)
    for c, (x, y) in zip(customers, xy):
        c["x"], c["y"] = float(x), float(y)
    return {
        "name": name,
        "num_customers": n,
        "header_vehicles": vehicles,
        "source": f"{name}.txt; {LICENCE}",
        "container": {"L": length * CM, "W": width * CM, "H": height * CM, "max_weight": maxkg},
        "customers": customers,
        "boxes": boxes,
        "distances": table.tolist(),
        "coords": "mds",
        "rules": asdict(rules),
        "goal": "trucks_then_distance",
    }


def load_published(name: str, source: Path = DEFAULT_ZIP, rules: Rules = GENDREAU) -> dict[str, Any]:
    """One published instance as a problem dict, from the zip (default) or an unpacked folder."""
    return parse_published(_text(name, source), name, rules)


def _sheets(xlsx: bytes) -> dict[str, list[dict[str, str]]]:
    """Every sheet of an .xlsx as rows of {column letter: text}, using only the standard library."""
    import io
    import re
    import xml.etree.ElementTree as ET

    m = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    r = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    z = zipfile.ZipFile(io.BytesIO(xlsx))
    strings = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{m}si"):
            strings.append("".join(t.text or "" for t in si.iter(f"{m}t")))
    target = {e.get("Id"): e.get("Target") for e in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    sheets = {}
    for sheet in ET.fromstring(z.read("xl/workbook.xml")).find(f"{m}sheets"):
        path = "xl/" + target[sheet.get(f"{r}id")].lstrip("/").removeprefix("xl/")
        rows = []
        for row in ET.fromstring(z.read(path)).iter(f"{m}row"):
            cells = {}
            for c in row.findall(f"{m}c"):
                v = c.find(f"{m}v")
                text = "" if v is None else v.text
                if c.get("t") == "s" and text:
                    text = strings[int(text)]
                cells[re.match(r"[A-Z]+", c.get("r"))[0]] = text
            rows.append(cells)
        sheets[sheet.get("name")] = rows
    return sheets


def published_results(source: Path = DEFAULT_ZIP, forced: bool = False) -> dict[str, dict[str, Any]]:
    """Bortfeldt and Yi's results with optional splitting (sheets Sha-o and BY-o), or with forced splitting
    only (Sha-f and BY-f: an order is split only when it can't fit one truck), per instance: the best run (fewest trucks, then distance), its direct ("shuttle") trips, and the means over seeds."""
    with zipfile.ZipFile(source) as z:
        sheets = _sheets(z.read("supplementary-material-for-ejor/3L-SDVRP-results.xlsx"))
    runs: dict[str, list[tuple[int, float, int]]] = {}
    for sheet, prefix in ((f"Sha-{'f' if forced else 'o'}", "Sha"), (f"BY-{'f' if forced else 'o'}", "by_")):
        for row in sheets[sheet]:
            if row.get("C") == "BEST VALUES":  # a summary table follows the runs
                break
            if row.get("C", "").isdigit() and row.get("B", "").isdigit():
                runs.setdefault(f"{prefix}{int(row['B']):02d}", []).append(
                    (int(row["D"]), float(row["E"]), int(row["G"])))
    out = {}
    for name, rs in runs.items():
        best = min(rs)
        out[name] = {"trucks": best[0], "distance": best[1], "shuttles": best[2], "runs": len(rs),
                     "mean_trucks": sum(r[0] for r in rs) / len(rs), "mean_distance": sum(r[1] for r in rs) / len(rs)}
    return out


def mds(table: np.ndarray) -> np.ndarray:
    """Classical (Torgerson) multidimensional scaling: 2D positions whose straight-line distances
    are as close as possible to the table. Exact when the table comes from points in a plane."""
    d2 = np.asarray(table, dtype=float) ** 2
    m = len(d2)
    j = np.eye(m) - 1.0 / m
    b = -0.5 * j @ d2 @ j
    values, vectors = np.linalg.eigh(b)
    top = np.argsort(values)[::-1][:2]
    return vectors[:, top] * np.sqrt(np.maximum(values[top], 0.0))
