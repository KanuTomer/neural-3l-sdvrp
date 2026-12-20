# Stage 1 report: can a fit predictor speed up the genetic algorithm?

> **Correction, added in stage 3:** the packer has since been compiled, and the packer-only GA now finds the same routes in a median 4.1 s instead of 186 s (timed one problem at a time). So the predictors below are no longer a useful way to speed it up. The distances and truck counts still hold. See [stage3.md](stage3.md), section 4.

**Short answer: yes, at a cost.** With a small neural network guessing where each truck fills up, the genetic algorithm (GA) ran a median 2.9× faster on 100 test instances. There was no clear change in distance, but 27 of the 100 solutions needed one extra truck, and none needed fewer. Most of the speed-up comes from the guess-then-check method: a simple 14-feature rule gives a similar one. The network's own contribution is modest, at about 1.9% shorter routes than the rule.

**The GA itself is a weak reference, though.** A classical method from 1964, plus a simple clean-up step, finds routes 23% shorter than the packer-only GA in about half a second (section 7). So stage 1 shows that a fit predictor speeds up *this* GA. It does not show a good way to plan routes.

| 50 customers, 1000 generations, 100 test instances | Packer only | 14-feature rule | Attention network |
|---|---|---|---|
| Median time | 186 s | 53 s | 60 s |
| Median speed-up on the same instance | – | 3.2× | 2.9× |
| Mean distance | 10,881 | 11,217 | 10,972 |
| Mean distance change on the same instance | – | +3.4% ± 0.9 | +1.1% ± 0.9 |
| Mean trucks | 4.19 | 4.51 | 4.46 |
| Mean truck fill | 53.6% | 49.7% | 50.2% |
| Infeasible routes | 0 | 0 | 0 |

± is one standard error. A difference smaller than about two standard errors could be chance.

## 1. The problem

A depot sends trucks to customers. Each customer is waiting for 1–4 boxes. We want the shortest total distance, and every truck's boxes must physically fit inside it.

- **Truck:** 4.0 × 1.8 × 1.8 m. There is no limit on the number of trucks, and the score is distance only.
- **Instances:** customers are placed at random on a 1000 × 1000 grid. Box sizes use the dissertation's ranges multiplied by 2.3, so that loading really does limit each truck.
- **Whole deliveries only:** one customer's boxes always travel together. The solution checker rejects any solution that serves a customer twice. **Split delivery is not done yet**; it is stage 3.

### The packer
The packer answers one question: do these boxes fit in one truck? It places boxes one at a time into the free space that is left, tries four box orderings, and may turn a box any of 6 ways.

"Doesn't fit" means that *this packer* found no way to load the boxes, not that no way exists. It doesn't check weight, support from below, unloading order or fragility. Every method in this project uses the same packer.

### The GA (baseline C)
A solution is one long ordering of all the customers. The GA keeps 80 orderings, repeatedly combines good ones, makes small random swaps, and keeps the best.

A **decoder** turns an ordering into trucks: add customers in order until the packer says no, then start a new truck. The original baseline C started a new truck every 48 boxes. I replaced that rule so the packer sets the limit, and left the GA's search steps unchanged.

## 2. Where the time goes

| Baseline, 3 GA seeds × 100 instances | 20 customers, 200 gens | 50 customers, 200 gens | 50 customers, 1000 gens |
|---|---|---|---|
| Mean distance | 5,189 | 11,909 | 10,893 |
| Mean trucks | 2.03 | 4.26 | 4.18 |
| Median time | 17 s | 99 s | 221 s |
| Median packer calls | 19,980 | 84,584 | 132,659 |

With 50 customers, 200 generations was too few: 1000 generations gave 8.5% shorter routes on average. The comparisons below therefore use 1000.

In a profile of four 50-customer instances, **the packer took 96–98% of the running time**. A "fits" answer took about 0.65 ms and a "doesn't fit" answer about 2.4 ms, because the packer tries all four orderings before giving up. So the way to speed up the GA is to ask the packer less often.

## 3. Teaching a model to predict the answer

**Data.** I shuffled customers into random orders, filled trucks as the decoder does, and recorded the packer's answers. Each instance belongs to only one split, so no model is tested on an instance it learned from.

| Split | Instances | Examples |
|---|---|---|
| Train | 800 | 599,503 |
| Validation (choosing when to stop training) | 100 | 74,086 |
| Test | 100 | 75,049 |

About 61% of examples fit, so always answering "fits" would score 61%.

**Models, simplest first:**
1. **Volume rule:** looks only at how full the truck is.
2. **14-feature rule:** a weighted sum of 14 hand-made numbers, such as total volume, box count, largest sides and number of wide boxes.
3. **Tiny network (MLP):** 5,185 parameters. It uses 14 running totals, similar to the rule's numbers, but can learn curved relationships and combinations.
4. **Attention network (FitNet):** a small Transformer that looks at the individual boxes and how they relate. Each box sees only the boxes before it, so one pass answers the question for "first customer", "first two customers" and so on. I trained a small version (39,553 parameters) and a large one (820,481).

**Accuracy on the test split.** "Near the limit" means within two customers of the point where the truck first fails. That is the hard part, and the part that decides where a truck ends.

| Model | All examples | Near the limit | CPU time per truck |
|---|---|---|---|
| Volume rule | 87.9% | 66.4% | not timed |
| 14-feature rule | 89.8% | 70.0% | not timed |
| Tiny network | 91.0% | 73.9% | about 0.06 ms |
| **Attention, small** | 94.1% | 80.5% | 0.7–1.0 ms |
| Attention, large | 94.8% | 82.0% | 1.6–2.7 ms |

The attention network is clearly the best predictor. The small version is nearly as accurate as the large one and costs less than half as much to run, so the GA uses the small one. It runs on the CPU, inside each GA process.

## 4. Using the prediction inside the GA

For each truck:
1. The model estimates the chance that the first 1, 2, 3… customers fit.
2. The guess is the longest load before that chance first drops below a threshold, **τ** (tau).
3. The packer checks the guess. If it says no, the last customer is dropped and it checks again.

**Every truck is still confirmed by the packer**, so a wrong prediction can't produce a load the packer would reject. The possible harm is different: if the model wrongly says "won't fit", the truck leaves with space unused.

A higher τ means more caution and fewer packer calls, but emptier trucks.

## 5. Choosing the settings

I tried settings on 10 separate 50-customer development instances, then fixed τ = 0.5 before running the test set. Each row compares with packer-only on the same instances. One GA seed was used.

| Setting | Median speed-up | Distance change | Mean trucks (packer-only: 4.10) |
|---|---|---|---|
| Volume rule, τ 0.3 | 1.9× | +2.7% ± 2.3 | 4.10 |
| Volume rule, τ 0.5 | 3.0× | +3.4% ± 2.3 | 4.60 |
| 14-feature rule, τ 0.3 | 1.6× | +0.9% ± 1.6 | 4.30 |
| 14-feature rule, τ 0.5 | 3.0× | +1.9% ± 3.5 | 4.50 |
| Tiny network, τ 0.5 | 3.4× | +0.7% ± 1.3 | 4.50 |
| Attention network, τ 0.3 | 2.0× | −0.4% ± 2.2 | 4.20 |
| Attention network, τ 0.5 | 2.7× | +2.0% ± 2.4 | 4.20 |

Attention at τ 0.3 was timed in a separate session from the others. An earlier 70-run trial also covered lower thresholds (τ 0.15), but the laptop was running slowly and unevenly, so I don't use its timings.

Ten instances are too few to separate these on distance. They did suggest that the attention network needs fewer extra trucks than the other models, which the test set was then used to check.

## 6. Test-set results

There were 100 new instances and three settings, with the same GA seed for each, so 300 runs. The three settings for an instance ran at about the same time, so a slow spell on the laptop would affect them equally. The four questions below were fixed before any results were seen.

### Is it faster? Yes.
The attention network was 2.9× faster at the median (middle 80% of instances: 1.9–4.3×). It was never slower than packer-only. Packer calls fell by about 82%. Time fell less than that because the calls that remain are slower (about 1.9 ms each instead of 1.3 ms), as they are mostly for nearly full trucks, and because the network itself took about 9 s per run.

### Are the routes longer? Not clearly.
The network's routes averaged 1.1% longer, with a 95% interval from 0.7% shorter to 2.9% longer. They were shorter on 50 instances and longer on 50. The 14-feature rule did make routes longer, by 3.4% (1.7% to 5.2%).

### Does it need more trucks? Yes, and this is the main cost.

| Compared with packer-only | More trucks | Same | Fewer |
|---|---|---|---|
| 14-feature rule | 33 | 66 | 1 |
| Attention network | 27 | 73 | 0 |

That is 0.27 extra trucks per solution for the network, more than the 0.10 seen in development. The GA minimises distance only, so it has no reason to avoid an extra truck unless the truck adds distance. A business that pays per truck would care about this more than the distance figure suggests.

### Does the network beat the simple rule? Modestly, on distance only.

| Attention network compared with the 14-feature rule | Result | Verdict |
|---|---|---|
| Distance | 1.9% shorter on average (95% interval 0.3% to 3.5%); shorter on 55 instances, longer on 45 | Modest evidence for the network |
| Trucks | Fewer on 12, more on 7 | Could be chance; the development result did not hold up |
| Speed | About 10% slower on average (geometric mean) | The rule is slightly faster |

The network's much better accuracy (80.5% against 70.0% near the limit) therefore turns into only a small gain in the final routes.

### What if both get the same amount of time?
This compares the best distance found so far when both are stopped at the same moment.

| Stopped at | 14-feature rule vs packer-only | Attention network vs packer-only |
|---|---|---|
| 15 s | 22% shorter | 25% shorter |
| 30 s | 31% shorter | 34% shorter |
| 60 s | 21% shorter | 23% shorter |
| 90 s | 9% shorter | 11% shorter |
| 120 s | 3% shorter | 5% shorter |
| 180 s | 2% longer | about equal |
| 240 s | 3% longer | 1% longer (within the margin of error) |

**The predictor reaches the GA's level sooner; it doesn't find better routes in the end.** A run that finished early keeps its final result in this table. I didn't test whether the saved time could be spent on more generations to get better final routes.

## 7. How good is the GA? A check against classical methods

*Added after the first version of this report.* Everything above compares the GA with itself. To see how good its routes are, I ran two well-known methods that don't learn, each with and without a clean-up step. They use the same 100 test instances and the same packer.

- **Nearest customer:** always drive to the closest unserved customer; when its boxes don't fit, send the truck home and start a new one.
- **Savings** (Clarke and Wright, 1964): start with one truck per customer, then keep joining the trips that save the most distance, as long as the boxes fit.
- **2-opt** (the clean-up step): reverse any section of a route if that makes it shorter. Customers never change truck.

| 50 customers | Mean distance | Change vs packer-only GA | Shorter than the GA on | Mean trucks | Median time |
|---|---|---|---|---|---|
| GA, packer only, 1000 generations | 10,881 | – | – | 4.19 | 186 s |
| GA with attention network | 10,972 | +1.1% ± 0.9 | 50 of 100 | 4.46 | 60 s |
| Nearest customer | 10,463 | −3.7% ± 1.0 | 63 of 100 | 4.84 | 0.03 s |
| Nearest customer + 2-opt | 9,960 | −8.4% ± 0.9 | 83 of 100 | 4.84 | 0.05 s |
| Savings | 8,459 | −22.2% ± 0.6 | 100 of 100 | 4.30 | 0.43 s |
| **Savings + 2-opt** | **8,366** | **−23.0% ± 0.6** | **100 of 100** | 4.30 | 0.43 s |

No method produced an infeasible route. Savings + 2-opt is also 18.5% shorter than the best of three GA seeds. The GA's one advantage is trucks: it uses slightly fewer (4.19 against 4.30).

With 20 customers and 200 generations the GA does better. It beats nearest customer (5,103 against 5,792), but savings + 2-opt is still 6.6% ± 0.7 shorter (4,753).

**A likely reason** is that the GA starts from random orderings and changes them by random mixing and swapping, without looking at where customers are. The classical methods use the distances directly. I haven't tested this explanation, or whether a better-designed GA would close the gap.

## 8. Limits of these results

- **One GA seed on the test set.** In the baseline, changing only the seed typically moved distance by about 10.6% between the best and worst of three seeds. Averaging over 100 instances reduces this effect but doesn't remove it.
- **One instance type.** The predictor was trained and tested on 50-customer instances with the same box sizes and the same truck. It hasn't been tested on others.
- **One threshold on the test set.** Only τ = 0.5 was tested. The volume rule and tiny network were not run there.
- **Development overlap.** The 10 development instances come from the validation split, which was also used to choose when to stop training. The 100 test instances were not used for any training or choice.
- **One laptop.** Times were measured with 8 runs in parallel, so treat the speed-ups as more reliable than the seconds.
- **The dissertation's proposed model isn't compared yet.** The brief asks for it as well as baseline C. It also scores routes on fill and balance, not only distance, and limits trucks by box count, so it needs adapting first.

**Check on the runs:** the packer-only runs reproduced the earlier baseline exactly, generation by generation, on all 100 instances.

## 9. Conclusion

The predictor passes the stage 1 test as it was set: it makes the GA about three times faster, and every load is still confirmed by the packer.

Two things limit what that is worth:
- **The network adds little here.** It predicts loading much better than simple rules, but inside this GA that gives only slightly shorter routes than a 14-feature rule.
- **The GA is not the method to use.** Savings + 2-opt gives much shorter routes in under a second. An earlier version of this report suggested the faster GA for a demo; that advice was wrong.

Stage 2 will therefore be judged against savings + 2-opt as well as baseline C. The fit predictor may be more useful there, because training a route builder needs millions of loading checks.

## 10. Reproducing this

Run these from the project folder with the project's Python environment. Training needs the dataset, which isn't in the repository because of its size, so build it first.

| Step | Command |
|---|---|
| Build the dataset | `python scripts/build_fit_dataset.py --workers 10` |
| Fit the two simple rules | `python scripts/fit_baselines.py` |
| Train the tiny network | `python scripts/train_fit_mlp.py` |
| Train the small attention network | `python scripts/train_fit_model.py --d-model 32 --layers 2 --out results/fit_model_small.pt` |
| Run the test comparison (about 65 minutes) | `python scripts/compare_predictors_in_ga.py --test-set data/test_R50.json --instances 100 --gens 1000 --workers 8 --settings packer logistic:0.5 fitnet:0.5 --out results/test_R50_predictors_in_ga.jsonl` |
| Recompute the test-set statistics (a few seconds) | `python scripts/analyze_test_comparison.py` |
| Run the classical methods, 50 customers (a few seconds) | `python scripts/run_heuristics.py --test-set data/test_R50.json --ga-runs results/test_R50_baseline_c_1000gen.jsonl` |
| Run the classical methods, 20 customers (a few seconds) | `python scripts/run_heuristics.py --test-set data/test_R20.json --ga-runs results/test_R20_baseline_c.jsonl` |

Saved runs are in `results/`:
- **Baseline:** `test_R20_baseline_c.jsonl`, `test_R50_baseline_c.jsonl`, `test_R50_baseline_c_1000gen.jsonl`
- **Profile:** `profile_R50.jsonl`
- **Development:** `simple_rules_in_ga_dev.jsonl`, and `predictors_in_ga_dev_timing.jsonl` for attention at τ 0.3
- **Test:** `test_R50_predictors_in_ga.jsonl`
- **Classical methods:** `test_R20_heuristics.jsonl`, `test_R50_heuristics.jsonl`
