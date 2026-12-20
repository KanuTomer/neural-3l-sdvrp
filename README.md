# Neural vehicle routing with 3D truck loading

Plan delivery routes for a fleet of trucks when every truck's boxes must physically fit inside it. This project solves the problem with PyTorch neural networks and compares them with a genetic algorithm (GA) and classical routing methods, all using the same 3D packer.

It continues my dissertation on the 3D loading split delivery vehicle routing problem (3L-SDVRP). **Split delivery is not implemented yet:** each customer is served by one truck.

## The problem
- One depot, 20 or 50 customers, and 3D boxes for each customer. The goal is the shortest total distance.
- Trucks are 4000 × 1800 × 1800 mm. The boxes are sized so that loading, not a box count, decides when a truck is full.
- The packer keeps boxes inside the truck and stops them overlapping, with all 6 rotations allowed. It does **not** check weight, support from below or unloading order.

## What's here
1. **Fit predictors.** Packing is the slow part of the GA. A small network guesses where each truck fills up, and the packer confirms every truck.
2. **Neural route builder.** An attention model picks the next customer one at a time. It learns by reinforcement learning, with no example solutions. It solves each problem once from every starting customer and keeps the shortest result.
3. **Methods to compare with.** The dissertation's baseline GA (baseline C) and its improved proposed model, nearest customer, and Clarke-Wright savings with 2-opt.

## Results
Every truck in these results was confirmed by the real packer. Times are medians from one laptop (RTX 4050 GPU). Only the route builder uses the GPU.

**Fit predictor inside the GA**, on 100 test problems with 50 customers:

| | Median time | Distance | Trucks |
|---|---|---|---|
| GA, packer only | 186 s | 10,881 | 4.19 |
| GA + attention network | 60 s | 1.1% longer (±0.9) | 4.46 |
| Savings + 2-opt (classical) | 0.4 s | **23% shorter** | 4.30 |

Here ± is one standard error. The network makes the GA about 3 times faster, but this GA is a weak reference: a classical method beats it easily. [reports/stage1.md](reports/stage1.md) has the full story.

**Every method**, on 100 test problems per size:

| | 20 customers: distance | Trucks | Time | 50 customers: distance | Trucks | Time |
|---|---|---|---|---|---|---|
| **Neural route builder + 2-opt** | **4,691** | 2.18 | 0.15 s | **8,327** | 4.60 | 0.72 s |
| Savings + 2-opt (classical) | 4,753 | 2.10 | 0.03 s | 8,366 | 4.30 | 0.28 s |
| Dissertation's proposed model (GA) | 4,877 | **2.00** | 36 s | 9,582 | **4.03** | 250 s |
| Dissertation's baseline C (GA) | 5,039 | 2.01 | 20 s | 10,881 | 4.19 | 233 s |

- **Against the GAs,** the network finds shorter routes in under a second, but it uses more trucks. With 50 customers it is 13% shorter than the proposed model (±1.2).
- **Against savings + 2-opt,** it is 1.2% shorter (±0.8) with 20 customers and tied with 50 (0.5% shorter, ±0.8). It uses more trucks and is slower, so it is not a clear improvement on this classical method.
- **The proposed model** beats baseline C at both sizes and uses the fewest trucks.

Here ± is a 95% margin. The network also needed 1.5 hours of training for 20 customers and 2 more for 50. [reports/stage2.md](reports/stage2.md) has the full story.

## Setup
Tested with Python 3.11 on Windows 11.

```
git clone https://github.com/KanuTomer/neural-3l-sdvrp.git
cd neural-3l-sdvrp
python -m venv .venv
```

Activate it with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on Linux and macOS.

With an NVIDIA GPU, install the CUDA build of PyTorch first. Without one, skip this line; everything still runs on the CPU, but training is much slower.

```
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Then:

```
pip install -r requirements.txt
python -m pytest
```

## Try it
Run these from the project folder. The trained models are included.

```
# Score the trained route builder on 20 new problems (use --customers 50 with route_R50.pt)
python scripts/score_route_model.py --model results/route_R20.pt --customers 20 --problems 20

# Run the classical methods on a test set and compare them with the saved GA runs
python scripts/run_heuristics.py --test-set data/test_R20.json --ga-runs results/test_R20_baseline_c.jsonl --out results/my_heuristics.jsonl

# Run the baseline GA on 8 problems
python scripts/run_baseline_c.py --test-set data/test_R20.json --limit 8 --workers 8 --out results/my_ga.jsonl

# Recompute the statistics in the stage 1 report
python scripts/analyze_test_comparison.py

# Print the final test's results from the saved runs
python scripts/run_final_test.py --report-only

# Train a route builder for 5 minutes
python scripts/train_route_model.py --minutes 5 --out results/my_model.pt
```

Keep the `--out` options: without them, the two baseline scripts save over the published results. Each script's header explains what it does and how to run it.

The dataset for training the fit predictors is not included; `scripts/build_fit_dataset.py` rebuilds it.

## Layout
| Folder | Contents |
|---|---|
| `routing3l/` | Packer, problem generator, GAs, classical methods, fit predictors, GPU simulator, route model |
| `scripts/` | Training, scoring and analysis |
| `data/` | Two fixed test sets of 100 problems each |
| `results/` | Trained models and saved results |
| `reports/` | Written reports |
| `tests/` | Automated tests |

Training, development and test problems use separate random seeds, so no model is tested on a problem it trained on.

## Next
- Split delivery
- A demo app

## Licence
[MIT](LICENSE)
