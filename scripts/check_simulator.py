"""Stage 2, step 2: how fast is the route simulator, and how often do its loading guesses disagree with the packer?

Routes come from a simple random rule (usually drive to a nearby customer), run on new
instances that no predictor was trained on and that are not in the test sets.

Loading, per truck, checked by the packer:
    overloaded    the predictor filled it, but the packer can't load it
    closed early  the packer could also have loaded the next customer
Training signal: every solution is replayed in the same customer order with packer-decided
trucks. "distance bias" is the simulator's distance minus the replayed one. "correlation" is
between the two distances over the rollouts of one instance (mean over instances): training
only needs to know which rollouts are better, so this matters most.

Example:
    python scripts/check_simulator.py
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.ga_baseline_c import PackingDecoder  # noqa: E402
from routing3l.instances import Instance, generate_instance  # noqa: E402
from routing3l.simulator import FitNetCheck, InstanceBatch, MLPCheck, PackerCheck, RouteSimulator  # noqa: E402
from routing3l.solution import route_distance  # noqa: E402

FIRST_SEED = 2_000_000  # stage 2 development instances; test sets use 1,000,000-1,000,099
CHECKS = {"tiny network": MLPCheck, "attention": FitNetCheck}


def nearby_customers(sim: RouteSimulator, spread: float = 60.0) -> None:
    """Finish every rollout: pick customers at random, favouring close ones (P ~ exp(-distance / spread))."""
    xy = sim.batch.xy
    for _ in range(sim.batch.N):
        here = xy[sim._b, sim.position][:, :, None]
        score = -(xy[:, None] - here).norm(dim=-1) / spread
        score = score.masked_fill(sim.served, -torch.inf)
        sim.step(torch.distributions.Categorical(logits=score).sample())


def judge(instance: dict, solutions: list[list[list[int]]]) -> tuple[list[float], list[int], list[int]]:
    """Packer's view of one instance: replayed distances, replayed truck counts, [trucks, overloaded, closed early]."""
    inst = Instance(instance)
    decoder = PackingDecoder(inst)
    dist, trucks, count = [], [], [0, 0, 0]
    for routes in solutions:
        replay = decoder.decode([c for r in routes for c in r])
        dist.append(sum(route_distance(inst, r) for r in replay))
        trucks.append(len(replay))
        for i, r in enumerate(routes):
            count[0] += 1
            if not decoder.fits(r):
                count[1] += 1
            elif i + 1 < len(routes) and decoder.fits(r + routes[i + 1][:1]):
                count[2] += 1
    return dist, trucks, count


def timed(batch: InstanceBatch, rollouts: int, check) -> float:
    sync = torch.cuda.synchronize if batch.device.type == "cuda" else (lambda: None)
    sync()
    t = time.perf_counter()
    nearby_customers(RouteSimulator(batch, rollouts, check))
    sync()
    return time.perf_counter() - t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", type=int, default=64)
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    sets = {n: [generate_instance(n, FIRST_SEED + i) for i in range(a.instances)] for n in (20, 50)}

    print(f"speed on {device}: {a.instances} instances at once, customers = rollouts")
    for n, data in sets.items():
        batch = InstanceBatch(data, device)
        for name, make in CHECKS.items():
            check = make(device=device)
            timed(batch, n, check)  # warm up
            sec = float(np.median([timed(batch, n, check) for _ in range(5)]))
            print(f"  {n} customers, {name:<13} {sec:6.3f}s per batch = {a.instances * n / sec:>7.0f} solutions/s")
        few = InstanceBatch(data[:8])
        sec = timed(few, 10, PackerCheck())
        print(f"  {n} customers, {'packer, 1 CPU':<13} {' ':>19}{80 / sec:>7.0f} solutions/s")

    print(f"\nloading guesses: {a.instances} instances x {a.rollouts} rollouts")
    print(f"{'':>3}{'check':<14}{'tau':>4}{'overloaded':>12}{'closed early':>14}{'trucks: sim':>13}{'packer':>8}"
          f"{'distance bias':>15}{'correlation':>13}")
    with ProcessPoolExecutor(a.workers) as pool:
        for n, data in sets.items():
            batch = InstanceBatch(data, device)
            for name, make in CHECKS.items():
                for tau in a.taus:
                    sim = RouteSimulator(batch, a.rollouts, make(tau=tau, device=device))
                    nearby_customers(sim)
                    results = list(pool.map(judge, data, sim.routes()))
                    sd = sim.distance.cpu().numpy()
                    pd = np.array([r[0] for r in results])
                    total, over, early = np.array([r[2] for r in results]).sum(0)
                    corr = np.mean([np.corrcoef(s, p)[0, 1] for s, p in zip(sd, pd)])
                    print(f"{n:>3} {name:<13}{tau:>4}{over / total:>12.1%}{early / total:>14.1%}"
                          f"{sim.trucks.double().mean().item():>13.2f}{np.mean([r[1] for r in results]):>8.2f}"
                          f"{(sd / pd - 1).mean():>+15.1%}{corr:>13.2f}")


if __name__ == "__main__":
    main()
