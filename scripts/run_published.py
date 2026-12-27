"""Stage 6: our methods on the 35 published problems, against Bortfeldt and Yi's published results.

Two versions of the problem, as in the paper:
  optional  any order may be split between trucks
  forced    an order is split only when it can't fit one truck (full trucks go out first, the rest travels whole)

Every run is a fresh process that solves one problem with one method, one run at a time, so that the times can be
compared. Compiling is done on Sha01 first and is not counted. Each answer is saved in data/published/answers/ and
checked twice: by solve() and by scripts/independent_check.py. Rows go to results/published.jsonl. Runs that are
already there are skipped, so the script can be stopped and started again; one that hit --limit is tried again.
The clean-up stops after --search seconds and keeps the best routes so far ("*" in the tables). The GA ("proposed")
searches for at most half of that time. The tables show its first seed; more seeds are run with --seeds.

    python scripts/run_published.py --names Sha01 by_02
    python scripts/run_published.py                      # everything that is missing
    python scripts/run_published.py --report-only
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import independent_check  # noqa: E402
from routing3l.published import DEFAULT_ZIP, list_published, published_results  # noqa: E402

ROWS, ANSWERS = ROOT / "results" / "published.jsonl", ROOT / "data" / "published" / "answers"
METHODS, VARIANTS = ("network", "savings", "proposed"), ("optional", "forced")
SEED, GENS = 42, 1000  # only for the GA ("proposed"), which normally stops at its time limit, not at GENS


def answer_file(name: str, method: str, variant: str, seed: int) -> Path:
    return ANSWERS / f"{name}_{method}_{variant}{'' if seed == SEED else f'_s{seed}'}.json"


def solve_one(name: str, method: str, variant: str, device: str, search: float, seed: int) -> None:
    from routing3l.published import load_published
    from routing3l.solve import solve

    split = variant == "optional"
    solve(load_published("Sha01"), method, split=split, device=device, gens=1)
    answer = solve(load_published(name), method, split=split, device=device, limit=search, gens=GENS, seed=seed)
    answer_file(name, method, variant, seed).write_text(json.dumps(answer), encoding="utf-8")


def run(name: str, method: str, variant: str, device: str, search: float, limit: float, seed: int) -> dict:
    row = {"instance": name, "method": method, "variant": variant, "device": device if method == "network" else "cpu",
           "search_limit": search, **({"seed": seed} if method == "proposed" else {})}
    command = [sys.executable, __file__, "--one", "--names", name, "--methods", method, "--variants", variant, "--device", row["device"],
               "--search", str(search), "--seeds", str(seed)]
    start = time.perf_counter()
    try:
        done = subprocess.run(command, stderr=subprocess.PIPE, timeout=limit, text=True, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {**row, "finished": False, "limit": limit}
    if done.returncode:
        return {**row, "finished": False, "error": done.stderr.strip().splitlines()[-1]}
    row["total_s"] = round(time.perf_counter() - start, 1)
    answer = json.loads(answer_file(name, method, variant, seed).read_text(encoding="utf-8"))
    with zipfile.ZipFile(DEFAULT_ZIP) as z:
        file = next(f for f in z.namelist() if Path(f).name == f"{name}.txt")
        checked = independent_check.check_answer(independent_check.read_problem(z.read(file).decode("latin1")), answer)
    return {**row, "finished": True, "trucks": answer["trucks"], "distance": round(answer["total_distance"], 1),
            "seconds": round(answer["seconds"], 2), "stopped_early": answer["seconds"] >= search,
            "direct_trips": answer["direct_trips"], "network": answer["network"],
            **({"gens": answer["gens"]} if method == "proposed" else {}),
            "mean_fill": round(answer["mean_fill"], 4), "customers_by_visits": checked["customers_by_visits"],
            "independent_errors": len(checked["errors"])}


def read_rows() -> dict[tuple[str, str, str, int], dict]:
    """The last row of every run."""
    lines = ROWS.read_text(encoding="utf-8").splitlines() if ROWS.exists() else []
    return {(r["instance"], r["method"], r["variant"], r.get("seed", SEED)): r for r in map(json.loads, lines)}


def report() -> None:
    rows = read_rows()
    for variant in VARIANTS:
        theirs = published_results(forced=variant == "forced")
        if variant == "optional":  # their optional run is sometimes worse than their forced one, which is also allowed here
            forced = published_results(forced=True)
            theirs = {n: min(theirs[n], forced[n], key=lambda r: (r["trucks"], r["distance"])) for n in theirs}
        print(f"\n## {variant} splitting: trucks / distance / seconds. Theirs: best of 10 runs (mean trucks)\n")
        print("| Problem | Theirs | " + " | ".join(METHODS) + " |\n|---|---|" + "---|" * len(METHODS))
        score = {m: [0, 0, 0] for m in METHODS}
        total = {m: [0, 0.0, 0, 0.0] for m in METHODS}
        for name in list_published():
            best, cells = theirs[name], []
            for m in METHODS:
                r = rows.get((name, m, variant, SEED))
                if not r or not r["finished"]:
                    cells.append("not finished" if r else "")
                    continue
                cells.append(f"{r['trucks']} / {r['distance']:,.1f} / {r['seconds']:.0f}{'*' * r['stopped_early']}{' WRONG' * bool(r['independent_errors'])}")
                ours, them = (r["trucks"], round(r["distance"], 1)), (best["trucks"], round(best["distance"], 1))
                score[m][0 if ours < them else 1 if ours == them else 2] += 1
                for i, v in enumerate((*ours, *them)):
                    total[m][i] += v
            print(f"| {name} | {best['trucks']} / {best['distance']:,.1f} ({best['mean_trucks']:.1f}) | " + " | ".join(cells) + " |")
        for m in METHODS:
            t, d, bt, bd = total[m]
            if bt:
                print(f"\n{m}: better / same / worse than their best {score[m][0]} / {score[m][1]} / {score[m][2]}; "
                      f"in total {t} trucks against {bt} ({t / bt - 1:+.1%}), distance {d:,.0f} against {bd:,.0f} ({d / bd - 1:+.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--names", nargs="+", default=list_published(), choices=list_published(), metavar="NAME")
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"], help="for the network")
    parser.add_argument("--search", type=float, default=600, help="after this many seconds the clean-up stops where it is")
    parser.add_argument("--seeds", nargs="+", type=int, default=[SEED], help="for the GA")
    parser.add_argument("--limit", type=float, default=3600, help="stop the whole process, answer or not")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        return solve_one(args.names[0], args.methods[0], args.variants[0], args.device, args.search, args.seeds[0])
    if not args.report_only:
        ANSWERS.mkdir(parents=True, exist_ok=True)
        have = read_rows()
        for name in args.names:
            for method in args.methods:
                for variant in args.variants:
                    for seed in args.seeds if method == "proposed" else [SEED]:
                        if have.get((name, method, variant, seed), {}).get("finished"):
                            continue
                        row = run(name, method, variant, args.device, args.search, args.limit, seed)
                        with ROWS.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(row) + "\n")
                        print(row, flush=True)
    report()


if __name__ == "__main__":
    main()
