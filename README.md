# Neural vehicle routing with 3D truck loading

Plan delivery routes for a fleet of trucks when every truck's boxes must physically fit inside it. This project solves the problem with PyTorch neural networks and compares them with a genetic algorithm (GA) and classical routing methods, all using the same 3D packer.

It continues my dissertation on the 3D loading split delivery vehicle routing problem (3L-SDVRP). In the split delivery part, a customer's boxes may travel on more than one truck.

## The problem
- One depot, 20 or 50 customers, and 3D boxes for each customer. The goal is the shortest total distance.
- Trucks are 4000 × 1800 × 1800 mm. The boxes are sized so that loading, not a box count, decides when a truck is full.
- The packer keeps boxes inside the truck and stops them overlapping, with all 6 rotations allowed. Stages 1–4 do **not** check weight, support from below or unloading order. Stage 5 adds those rules as an option (below), and the demo has a switch for them.

## What's here
1. **Fit predictors.** Packing is the slow part of the GA. A small network guesses where each truck fills up, and the packer confirms every truck. (A compiled packer has since made this step unnecessary.)
2. **Neural route builder.** An attention model picks the next customer one at a time. It learns by reinforcement learning, with no example solutions. It solves each problem once from every starting customer and keeps the shortest result.
3. **Methods to compare with.** The dissertation's baseline GA (baseline C) and its improved proposed model, nearest customer, and Clarke-Wright savings with 2-opt.
4. **Demo.** A web app and an API: pick or upload a problem, let the network, savings and the proposed model solve it, follow each truck's route on a map, and watch its boxes load in 3D. A switch turns on the realistic loading rules.
5. **Realistic loading (stage 5).**
   - **The rules:** an optional setting with the five rules of the published problem (Bortfeldt and Yi, 2020): weight limit, unloading order, boxes kept upright, 75% support from below, and fragile boxes.
   - **A stronger packer** for them: extreme points, where a box may rest across several boxes.
   - **Big orders:** orders too big for one truck go out in full trucks first.
   - **Cost:** with the rules, every method needs 45–65% more trucks.
   - **Who wins (rules on, orders may be split):** the proposed GA, which aims for fewest trucks, uses the fewest on normal orders and ties with the network on large ones. The network now uses fewer trucks than savings on average in all three test sets. On large orders its routes are shorter too; on normal orders they are 2–3% longer, and savings still wins slightly more problems.
   - **The published problems:** a reader for Bortfeldt and Yi's 35 instances (download the data yourself; its licence doesn't allow it here). Problems may now give distances as a table, such as real road distances. Every instance is checked to have a solution under the rules.
   - With the rules off, every earlier result is unchanged. [reports/stage5.md](reports/stage5.md) has the details.
6. **The published benchmark (stage 6).** All three methods on those 35 published problems, checked by a second, independent checker (results below).
7. **A hybrid test (stage 7).** Does the GA do better when it starts from the network's plans? No (results below).

## Demo
Try it online: **[adeadkid-3l-sdvrp-demo.hf.space](https://adeadkid-3l-sdvrp-demo.hf.space)** (a free Hugging Face Space; after a quiet spell it sleeps, and the first visit takes about a minute to wake it). The API is at [/api/docs](https://adeadkid-3l-sdvrp-demo.hf.space/api/docs) there too.

The same Space also runs the dissertation's own demo, [GA-based truck loading](https://adeadkid-3l-sdvrp-demo.hf.space/ga/) ([code](https://github.com/KanuTomer/GA-based-Truck-Loading)), on its own datasets and trucks. The two demos use different packers, so their numbers are not comparable; every comparison in this repository uses this repository's packer.

To run it yourself with [Docker](https://www.docker.com/):

```
docker build -t neural-3l-sdvrp .
docker run --rm -p 7860:7860 neural-3l-sdvrp
```

Or, after the setup below, `python -m app.api`. Then open http://localhost:7860 for the app, or http://localhost:7860/api/docs for the API:

| | |
|---|---|
| `GET /api/problems/{kind}/{number}` | A sample problem: `L20` (20 customers, large orders), `R20` or `R50` (20 or 50 customers, normal orders). `?rules=true` adds weights, fragile boxes and the loading rules |
| `POST /api/solve` | Solve a problem: `{"problem": ..., "method": "network", "split": true, "rules": false, "seconds": 5}`. `seconds` is the search time, at most 10. With `"rules": true` the trucks follow the loading rules, and the goal is fewest trucks, then distance. The answer has every route and where each box sits in its truck |
| `GET /api/methods`, `GET /api/health` | The methods, and whether the server is up |

The demo needs no GPU. Baseline C is left out of it. [reports/stage4.md](reports/stage4.md) describes how it was built and checked.

## Results
**Split delivery**, on 100 new test problems with 20 customers and large orders (10–18 boxes each). Every method gets the same clean-up at the end:

| | Whole orders: distance | Trucks | With splitting: distance | Trucks | Time with splitting |
|---|---|---|---|---|---|
| **Neural route builder** | 11,633 | 9.38 | **10,503** | 7.96 | 0.20 s |
| Dissertation's baseline C (GA) | **11,477** | 9.04 | 10,839 | 8.12 | 9.3 s |
| Dissertation's proposed model (GA) | 11,565 | **8.64** | 10,905 | **7.85** | 4.3 s |
| Savings (classical) | 11,803 | 9.59 | 11,095 | 8.27 | 0.02 s |

- **With splitting,** the network finds the shortest routes: 2.9% shorter than baseline C (±0.7), 3.5% shorter than the proposed model (±0.7) and 5.0% shorter than savings (±0.7).
- **With whole orders,** it is no better than the GAs on these problems.
- **With normal orders** (1–4 boxes), splitting makes almost no difference. The large orders were chosen because splitting can matter there.

[reports/stage3.md](reports/stage3.md) has the full story.

Every truck in these results was confirmed by the real packer. Times are medians from one laptop (RTX 4050 GPU). Only the route builder uses the GPU, and it doesn't need one: on the processor alone it gives the same routes, in 0.18 s with splitting.

**The demo's setting**, on the 300 test problems: 5 seconds per method to clean up many plans and keep the best, no loading rules, shortest distance, and any order may be split. Each cell is average distance / trucks:

| | 20 customers, large orders | 20 customers, normal orders | 50 customers, normal orders |
|---|---|---|---|
| **Neural route builder** | **10,244** / 7.75 | 4,600 / 2.03 | 7,929 / 4.17 |
| Savings (classical) | 10,535 / 7.90 | **4,582** / 2.00 | **7,915** / 4.05 |
| Dissertation's proposed model (GA) | 10,616 / 8.06 | 4,616 / 2.05 | 8,563 / 4.28 |

- **On large orders** the network is still clearly best: 2.6% shorter than savings (±0.5).
- **On normal orders** it isn't better than savings: 0.4% longer (±0.4) with 20 customers and level with 50 (0.2% longer, ±0.4).
- **Every method gains from the extra time,** 1–5% on average, and savings gains more than the network. [reports/stage4.md](reports/stage4.md) has the details.

**The demo with the loading rules on:** the same problems and the same 5 seconds, but now fewest trucks come first, then distance. Each cell is average trucks / distance:

| | 20 customers, large orders | 20 customers, normal orders | 50 customers, normal orders |
|---|---|---|---|
| **Neural route builder** | **11.12** / 14,760 | 2.84 / 5,461 | 6.29 / 10,835 |
| Savings (classical) | 11.29 / 14,956 | **2.71** / 5,437 | **6.17** / 10,946 |
| Dissertation's proposed model (GA) | 11.60 / 15,786 | 2.83 / 5,765 | 6.32 / 12,341 |

- **The rules are expensive:** 36–52% more trucks and 19–49% more distance than without them.
- **On large orders** the network uses the fewest trucks: 0.17 fewer per problem than savings (±0.10) and 0.48 fewer than the GA (±0.11).
- **On normal orders** savings uses the fewest. The network needs 0.13 more trucks per problem with 20 customers (±0.07) and 0.12 more with 50 (±0.10).

**Published benchmark**, all 35 of Bortfeldt and Yi's problems (5–199 customers, up to 14,230 boxes) with the five loading rules. The goal is fewest trucks, then distance:

| | Any order may be split: trucks | Distance | Split only when needed: trucks | Distance |
|---|---|---|---|---|
| **Neural route builder** | **1,502** | **93,633** | 1,834 | 104,688 |
| Savings (classical) | 1,547 | 94,282 | 1,820 | **102,841** |
| Dissertation's proposed model (GA) | 1,545 | 103,560 | **1,802** | 107,759 |
| Published best | 1,514 | 96,075 | 1,811 | 102,914 |

- **When any order may be split,** the network does best of the three. Against the published results it is better on 18 problems and worse on 16, so the two are close. Part of its lead comes from splitting orders more freely than the published method does.
- **When orders are split only if they must be,** the network uses the most trucks. The GA uses the fewest, but drives the furthest.
- **Not an even contest:** ours is one run each, theirs is the best of ten, on different computers and time limits. On the biggest problems, the clean-up that every method gets does much of the work.

[reports/stage6.md](reports/stage6.md) has every problem, the times and the limits of the comparison.

**Network and GA together**, on the 300 test problems with the five loading rules. Every version gets 30 seconds on one processor thread. Each cell is average trucks / distance:

| | 20 customers, large orders | 20 customers, normal orders | 50 customers, normal orders |
|---|---|---|---|
| GA from random plans | 10.96 / 14,563 | 2.73 / 5,531 | 6.01 / 11,543 |
| GA from savings plans | 10.94 / 14,708 | 2.67 / 5,384 | 6.01 / 10,838 |
| GA from the network's plans (hybrid) | 10.92 / 14,497 | 2.69 / 5,418 | 6.06 / 10,652 |
| Savings only, many plans | 11.03 / 14,681 | **2.57 / 5,381** | **5.96** / 10,738 |
| **Network only, many plans** | **10.89** / 14,529 | 2.72 / 5,420 | 6.02 / 10,536 |

- **The hybrid isn't worth it.** It failed a success rule fixed before the test: it clearly beats the GA with savings plans on only one of the three sets, and never clearly beats the network without the GA.
- **Cleaning up many plans is what helps.** Compared with cleaning up one plan, it saves the network 0.4–0.9 trucks per problem, and its routes are 4–8% shorter. Savings gains about as much. The demo now does this too, for 1 to 10 seconds per method. By default it runs without the loading rules and looks for the shortest distance, so these savings don't carry over to it.

[reports/stage7.md](reports/stage7.md) has the full story.

**Fit predictor inside the GA**, on 100 test problems with 50 customers:

| | Median time | Distance | Trucks |
|---|---|---|---|
| GA, original packer | 186 s | 10,881 | 4.19 |
| GA + attention network | 60 s | 1.1% longer (±0.9) | 4.46 |
| Savings + 2-opt (classical) | 0.4 s | **23% shorter** | 4.30 |

Here ± is one standard error. The network made the GA about 3 times faster, but compiling the packer later brought the same GA down to 4.1 s without changing its routes. This GA is also a weak reference: a classical method beats it easily. [reports/stage1.md](reports/stage1.md) has the full story.

**Whole orders**, on 100 test problems per size with normal orders. Times are with the compiled packer:

| | 20 customers: distance | Trucks | Time | 50 customers: distance | Trucks | Time |
|---|---|---|---|---|---|---|
| **Neural route builder + 2-opt** | **4,691** | 2.18 | 0.07 s | **8,327** | 4.60 | 0.18 s |
| Savings + 2-opt (classical) | 4,753 | 2.10 | 0.001 s | 8,366 | 4.30 | 0.004 s |
| Dissertation's proposed model (GA) | 4,877 | **2.00** | 1.3 s | 9,582 | **4.03** | 5.8 s |
| Dissertation's baseline C (GA) | 5,039 | 2.01 | 1.5 s | 10,881 | 4.19 | 4.1 s |

- **Against the GAs,** the network finds shorter routes in under a second, but it uses more trucks. With 50 customers it is 13% shorter than the proposed model (±1.2).
- **Against savings + 2-opt,** it is 1.2% shorter (±0.8) with 20 customers and tied with 50 (0.5% shorter, ±0.8). It uses more trucks and is slower, so it is not a clear improvement on this classical method.
- **The proposed model** beats baseline C at both sizes and uses the fewest trucks. With a stronger clean-up for every method, its lead at 20 customers becomes a tie.

Here ± is a 95% margin. The network also needed 1.5 hours of training for 20 customers and 2 more for 50. [reports/stage2.md](reports/stage2.md) has the full story, with the older, slower times.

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

# Print the results of the final tests from the saved runs: whole orders, then split delivery
python scripts/run_final_test.py --report-only
python scripts/run_split_test.py --report-only

# Print the published benchmark (needs the authors' data; reports/stage6.md says where to get it)
python scripts/run_published.py --report-only

# Print the hybrid test (reports/stage7.md)
python scripts/run_hybrid.py --test --report-only

# Print the demo's test averages, against one plan per method
python scripts/run_demo_test.py --report-only

# Score the network that splits orders on 20 new problems
python scripts/score_route_model.py --model results/route_L20_split_1h.pt --orders large --problems 20

# Train a route builder for 5 minutes
python scripts/train_route_model.py --minutes 5 --out results/my_model.pt
```

Keep the `--out` options: without them, the two baseline scripts save over the published results. Each script's header explains what it does and how to run it.

The dataset for training the fit predictors is not included; `scripts/build_fit_dataset.py` rebuilds it.

## Layout
| Folder | Contents |
|---|---|
| `app/` | The demo app and the API (`Dockerfile` builds both) |
| `deploy/huggingface/` | The Hugging Face Space: it downloads this release and the GA demo from GitHub and runs both |
| `routing3l/` | Packer (original and compiled), problem generator, splitting, GAs, classical methods, fit predictors, GPU simulator, route model |
| `scripts/` | Training, scoring and analysis |
| `data/` | Three fixed test sets of 100 problems each |
| `results/` | Trained models and saved results |
| `reports/` | Written reports |
| `tests/` | Automated tests |

Training, development and test problems use separate random seeds, so no model is tested on a problem it trained on.

## Licence
[MIT](LICENSE)
