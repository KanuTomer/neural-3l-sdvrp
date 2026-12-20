# Stage 2 report: can a neural network build the routes itself?

> **Correction, added in stage 3:** the packer has since been compiled, and the solving times below no longer hold. With 50 customers the GAs now take 4–6 s, the network 0.18 s and savings + 2-opt 0.004 s, all with the same routes as before. With a stronger clean-up for every method, two findings also change. See [stage3.md](stage3.md), sections 4 and 7.

**Short answer: yes, but it only roughly matches a simple classical method.** On 200 new test problems, the network with a clean-up step (2-opt) found shorter routes than both genetic algorithms (GAs). It took under a second per problem; the GAs took 20 seconds to 4 minutes. Against savings + 2-opt, a classical method from 1964, it was 1.2% shorter with 20 customers and tied with 50. **It used more trucks than savings and both GAs**, at both sizes.

**The dissertation's proposed model keeps its advantage with real 3D loading.** It beat baseline C on distance at both sizes, and it used the fewest trucks of all the methods.

| 100 test problems per size | 20 customers: distance | Trucks | Median time | 50 customers: distance | Trucks | Median time |
|---|---|---|---|---|---|---|
| Nearest customer + 2-opt | 5,441 | 2.24 | 0.01 s | 9,960 | 4.84 | 0.03 s |
| Savings + 2-opt | 4,753 | 2.10 | 0.03 s | 8,366 | 4.30 | 0.28 s |
| Network | 4,730 | 2.18 | 0.15 s | 8,448 | 4.60 | 0.71 s |
| **Network + 2-opt** | **4,691** | 2.18 | 0.15 s | **8,327** | 4.60 | 0.72 s |
| Baseline C (GA) | 5,039 | 2.01 | 20 s | 10,881 | 4.19 | 233 s |
| Proposed model (GA) | 4,877 | **2.00** | 36 s | 9,582 | **4.03** | 250 s |

In this report, ± is a 95% margin: if it is bigger than the difference, the result could be chance. (The stage 1 report uses ± for one standard error, which is about half as wide.)

## 1. The problem

It is the same problem as in stage 1. A depot sends trucks to 20 or 50 customers placed at random on a 1000 × 1000 grid. Each customer is waiting for 1–4 boxes, every truck's boxes must fit inside it, and the score is total distance. The same packer decides what fits for every method.

**Whole deliveries only:** one truck serves each customer. **Split delivery is not done yet**; it is stage 3.

In stage 1, a network only guessed where trucks fill up, and the GA still did the searching. Here the network builds the whole solution.

## 2. How the network builds a solution

It works like a driver deciding where to go next. From the current stop it gives every unserved customer a score, turns the scores into probabilities, and goes to one of them. If that customer's boxes don't fit, the truck goes home and the customer starts a new truck. The network may also choose to go home early.

1. **Encoder (once per problem).** Each customer starts as a few numbers: position, distance from the depot and box totals. Attention layers let every customer "look at" all the others, so its description also covers who is nearby and how big their boxes are.
2. **Decoder (once per stop).** It combines where the truck is, what it carries and how many customers are left, then scores each possible next stop. It is also told the distance to each stop, the distance from there to home, and the stage 1 tiny network's estimate that the boxes will fit.
3. **Several tries.** It solves each problem once from every possible first customer, so 20 or 50 times, and keeps the shortest solution. This idea comes from POMO (Kwon et al., 2020), which builds on the attention model of Kool et al. (2019).

The network has 698,593 parameters.

**2-opt** then reverses any section of a route if that makes it shorter and the boxes still fit. It never moves a customer to another truck, so it can't change the number of trucks.

## 3. How it learned

**No example solutions were used.** It learned by trial and error (reinforcement learning):
1. Make 64 new random problems.
2. Solve each one from every starting customer, choosing stops at random according to the network's own probabilities.
3. For each problem, compare every try with the average of that problem's tries. Make the choices in shorter tries more likely and those in longer tries less likely.

Comparing with the average matters because some problems are longer than others. A distance of 5,000 may be good on one problem and poor on another.

**A stand-in for the packer.** Training asks "does this fit?" millions of times, and the packer is too slow for that. So a stage 1 fit predictor answered during training. The packer still checked every solution used to choose or score a model.

| | 20 customers | 50 customers |
|---|---|---|
| Started from | Random weights | The 20-customer network |
| Training time (RTX 4050 laptop GPU) | 90 minutes | 2 hours |
| Training problems | about 1,070,000 | about 907,000 |
| Stand-in for the packer | Attention network | Tiny network |
| Best version found after | 55 minutes | 70 minutes |

Most of the learning happened early. After the first 30 minutes, neither network improved by more than 1%.

### A mistake worth knowing about
For 50 customers I used the tiny network as the stand-in because it is much faster. In a 10-minute trial the two stand-ins gave similar results. Over the longer run, **the route builder learned to exploit the tiny network's mistakes**: it found loads that the tiny network accepts but the packer rejects. The gap between the two scores for an average try grew from 84 to 241.

I then trained for one more hour with the more accurate attention network. The gap stayed small (22 to 48), **but the routes did not improve**: on 200 new problems the two versions were level (a difference of 0.01% ± 0.35). So I kept the earlier version, and this mistake was probably not the main thing holding the network back.

## 4. Results during development

These problems were new to the network, but they are not the test set. Each row compares with savings + 2-opt on the same problems.

| Network + 2-opt against savings + 2-opt | Distance | Trucks |
|---|---|---|
| 20 customers, 500 problems | −1.7% ± 0.35 | 2.10 against 2.05 |
| 50 customers, before its own training, 100 problems | +1.1% ± 0.8 | 4.53 against 4.24 |
| 50 customers, after training, 200 problems | −0.4% ± 0.5 (a tie) | 4.47 against 4.23 |

The second row is the 20-customer network used directly on 50 customers. Training on 50 customers helped, but only enough to reach a tie.

## 5. A fair test against the dissertation's proposed model

Stage 1 compared only with baseline C. The proposed model is the dissertation's improved GA. It tries several ways to cut an ordering into trucks, merges tiny routes, moves customers between neighbouring trucks, and **scores more than distance**: full and evenly loaded trucks earn a better score.

It normally allows up to 48 boxes per truck. Our boxes are bigger, and a full truck holds about 35, so that limit would rarely matter and would let trucks be overfilled. (In the final test, only 44 of 5,275 trucks carried more than 48.) I made the packer set the limit instead and left the search steps, weights and thresholds alone. One option, loading slightly more than the limit, can't exist when nothing more fits, so it falls back to the packer's limit.

**Check on the copy:** with the original 48-box limit, my version gave exactly the same scores and routes as the original code in all 24 trial runs (20, 50 and 100 customers).

### Rules fixed before the test
- Both GAs: 1000 generations, 80 orderings, random seed 42.
- The network: the two published models, one solution from each starting customer.
- The test set is run once, and three questions are asked of both distance and trucks.

The network and the proposed model had never been run on the test sets before this. Baseline C and the classical methods had, in stage 1.

## 6. Test results

Each comparison is made problem by problem, then averaged.

| | 20 customers: distance | Shorter / same / longer | Trucks | 50 customers: distance | Shorter / same / longer | Trucks |
|---|---|---|---|---|---|---|
| **1.** Network + 2-opt against savings + 2-opt | −1.2% ± 0.8 | 56 / 14 / 30 | +0.08 ± 0.07 | −0.5% ± 0.8 | 52 / 0 / 48 | +0.30 ± 0.11 |
| **2.** Network + 2-opt against the proposed model | −3.7% ± 1.0 | 78 / 5 / 17 | +0.18 ± 0.08 | −13.0% ± 1.2 | 99 / 0 / 1 | +0.57 ± 0.12 |
| **3.** Proposed model against baseline C | −2.9% ± 1.3 | 72 / 1 / 27 | −0.01 ± 0.02 | −11.7% ± 1.5 | 92 / 0 / 8 | −0.16 ± 0.08 |

### 1. Does the network beat the classical method? Barely, and it needs more trucks.
With 20 customers it is slightly shorter; with 50 it is a tie. It needed an extra truck on 10 of 100 problems with 20 customers and 31 of 100 with 50, and fewer trucks on only 2 and 3. It is also slower, even though it uses a GPU and savings doesn't.

**Without 2-opt the network loses its lead.** It ties with savings + 2-opt at 20 customers (−0.3% ± 0.8) and is 1.0% ± 0.8 longer at 50.

### 2. Does it beat the proposed model? On distance and time, yes. On trucks, no.
The gap grows from 3.7% with 20 customers to 13.0% with 50. But the network never used fewer trucks than the proposed model on any of the 200 problems. With 50 customers it used more on 51 of 100.

### 3. Does the proposed model beat baseline C? Yes.
It is shorter at both sizes, and with 50 customers it also used fewer trucks on 17 problems and more on 1. So the dissertation's improvement holds when real 3D loading limits each truck.

Savings + 2-opt is still shorter than the proposed model. The proposed model is 2.9% ± 1.3 longer than savings + 2-opt at 20 customers and 14.9% ± 1.6 longer at 50, though it uses fewer trucks (by 0.10 and 0.27).

## 7. Distance or trucks?

The network was trained on distance alone, so an extra truck costs it nothing beyond the extra driving. The proposed model's score also rewards full trucks, which probably explains why it uses the fewest.

Which method is best therefore depends on what a truck costs. *I worked this table out after seeing the results, from the averages alone, so treat the limits as rough.* It adds a fixed cost per truck, measured in distance units, and shows which method has the lowest total.

| | Network + 2-opt | Savings + 2-opt | Proposed model |
|---|---|---|---|
| 20 customers | below about 800 | about 800 to 1,200 | above about 1,200 |
| 50 customers | below about 130 | about 130 to 4,500 | above about 4,500 |

For scale, one truck's round trip with savings + 2-opt averages about 1,950 units at 50 customers. So there, the network wins only if an extra truck costs less than about 7% of a round trip, and the proposed model only if it costs more than two round trips.

## 8. Limits of these results

- **Times are not a fair hardware race.** The network used the GPU, with packing in one CPU process. The GAs ran eight at a time on the CPU. "Seconds against minutes" is safe to say; an exact ratio is not.
- **GA times vary between runs.** Baseline C's 50-customer runs were reused from stage 1. Another set of runs that found identical routes had a median of 186 s instead of 233 s.
- **Training time is extra.** The network needed 1.5 hours of training for 20 customers and 2 more for 50. The other methods need none.
- **One training run per size and one GA seed.** Different seeds could change the averages a little. The ± margins cover differences between problems, not between seeds.
- **The proposed model was adapted, not retuned.** Its weights were chosen for the original 48-box limit. Retuning might improve it.
- **One type of problem.** Random customer positions, one truck type, one range of box sizes, and only 20 or 50 customers.
- **The packer's limits apply.** It doesn't check weight, support from below or unloading order.

**Checks on the final test:** I rebuilt all 1,600 solutions from their saved routes. Every customer is served exactly once, the packer accepts every truck, and every distance and truck count matches. The classical results match stage 1 exactly.

## 9. Conclusion

The network works: it learned to plan routes with 3D loading from trial and error alone, and it beats both GAs on distance in under a second.

It is not a clear improvement on existing methods. A simple classical rule does about as well on distance, with fewer trucks and no training. For a demo, showing the network, savings + 2-opt and the proposed model side by side would be the honest choice.

**The clearest next idea** is to add a cost per truck to the network's training, because extra trucks are its main weakness. I haven't tested this. The next planned stage is split delivery, where one customer's boxes may travel on different trucks.

## 10. Reproducing this

Run these from the project folder with the project's Python environment. Training results will differ slightly from run to run.

| Step | Command |
|---|---|
| Train on 20 customers (90 minutes) | `python scripts/train_route_model.py --minutes 90 --eval-minutes 5 --out results/my_R20.pt` |
| Train on 50 customers (2 hours) | `python scripts/train_route_model.py --customers 50 --minutes 120 --eval-minutes 10 --lr 1e-4 --check mlp --dev 128 --init results/route_R20.pt --out results/my_R50.pt` |
| Score a model on development problems | `python scripts/score_route_model.py --model results/route_R20.pt --customers 20 --problems 500` |
| Check the proposed model's copy (needs the dissertation's code) | `python scripts/check_proposed_port.py --dissertation <folder>` |
| Print the final test's results from the saved runs (a few seconds) | `python scripts/run_final_test.py --report-only` |
| Run the final test again (about 70 minutes) | Move `results/test_final.jsonl` away, then `python scripts/run_final_test.py` |

Saved runs are in `results/`:
- **Final test:** `test_final.jsonl`
- **Models:** `route_R20.pt`, `route_R50.pt`, with training histories in `route_R20.json`, `route_R50.json`
- **Extra hour of training:** `route_R50_ft.pt`, `route_R50_ft.json`
- **Development scores:** `dev_R20_route.json`, `dev_R50_route.json`, `dev_R50_route_ft.json`, `dev_R50_route_R20model.json`
