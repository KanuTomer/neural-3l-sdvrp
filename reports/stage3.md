# Stage 3 report: what if a customer's order can travel on more than one truck?

**Short answer: when orders are large, splitting helps every method, and the network trained to split finds the shortest routes of all.** On 100 new test problems its routes were 2.9% shorter than baseline C's, 3.5% shorter than the proposed model's and 5.0% shorter than savings', with every method allowed to split. With normal orders, splitting makes almost no difference.

**Three things weaken that good news:**
- I chose the large orders because splitting can matter there. They are not typical problems.
- With whole orders, the network is no better than the genetic algorithms (GAs) on these problems.
- The old GA times were far too slow. A faster packer makes the GAs take seconds instead of minutes, and savings is now about 8 times faster than the network.

| 100 test problems, 20 customers, large orders | Whole orders: distance | Trucks | With splitting: distance | Trucks | Median time with splitting |
|---|---|---|---|---|---|
| Nearest customer | 11,983 | 9.40 | 11,234 | 8.28 | 0.02 s |
| Savings | 11,803 | 9.59 | 11,095 | 8.27 | 0.02 s |
| Baseline C (GA) | **11,477** | 9.04 | 10,839 | 8.12 | 9.3 s |
| Proposed model (GA) | 11,565 | **8.64** | 10,905 | **7.85** | 4.3 s |
| Network | 11,633 | 9.38 | **10,503** | 7.96 | 0.20 s |

Every method here gets the same clean-up at the end (section 5). ± is a 95% margin: if it is bigger than the difference, the result could be chance.

## 1. The problem

A depot sends trucks to customers, every truck's boxes must physically fit inside it, and the score is total distance. Until now, one truck had to bring a customer's whole order.

**The new rule:** a truck may take some of a customer's boxes and leave the rest for another truck. Each box still travels exactly once, and the same packer still checks every truck.

**Why this can help:** suppose each order fills 55% of a truck. Two whole orders never fit together, so every truck drives almost half empty. If orders can be split, trucks can be filled up and fewer are needed.

**Why it often doesn't:** visiting a customer twice costs extra driving. Splitting only pays when the saved truck space is worth more than the extra stop. With small orders there is nearly always another whole order that fills the gap.

So I made a second kind of problem:

| | Boxes per customer | Customers per truck, about |
|---|---|---|
| Normal orders (stages 1 and 2) | 1–4 | 10 |
| Large orders (new) | 10–18 | 2 |

## 2. Splitting without a network

I first checked whether splitting helps methods that don't learn. If it hadn't, I would have stopped there.

- **In the GAs.** A GA searches for a good order of customers, and a "decoder" cuts that order into trucks. The new decoder cuts it twice, once with whole orders and once where a truck with room left takes part of the next order if the detour is worth it. It keeps the shorter result.
- **In the clean-up, for any method.** The *split move* takes one customer off its truck and divides its boxes over up to three other trucks, whenever the total distance drops.

To decide which boxes go on a truck, it tries them from largest to smallest and keeps each one that still fits.

On 24 large-order development problems this shortened routes by 2–5%. For normal orders with 50 customers it gave nothing measurable.

## 3. How the network splits

The network builds routes one stop at a time, like a driver choosing where to go next. Splitting didn't need a new kind of choice, only a new meaning for an old one:

- **Choose a customer whose order doesn't fully fit:** the truck takes the boxes that fit, and the rest keep waiting.
- **Go home first, then choose that customer:** an empty truck takes the whole order, so there is no split.

The network also sees three more numbers for each possible stop: how much of the order is still waiting, what share of it that is, and how full the truck is. It has 698,689 parameters.

### Training
It learned by trial and error, as in stage 2: solve random problems many ways, then make the choices from the shorter solutions more likely. I trained two networks, so the comparison with and without splitting is fair. Both started from the stage 2 network.

| | With splitting | Whole orders |
|---|---|---|
| Training time (RTX 4050 laptop GPU) | 1 hour | 1 hour |
| Training problems | about 513,000 | about 1,011,000 |
| Best version found after | 55 minutes | 40 minutes |

The splitting network was still improving slowly at the end. The other had levelled off.

### The packer, made fast enough for training
In stage 2 a small network stood in for the packer during training, because the packer was too slow. For large orders that stand-in was poor: it barely predicted which of the network's tries was really the best (correlation 0.1–0.3), and training learns from exactly that ranking.

So I turned the packer into compiled code with `numba`. It gives the same answers, and training no longer needs a stand-in.

## 4. Correction: the GA times in the earlier reports

The compiled packer speeds up every method, not just the network. It would be unfair to give it only to the network, so here **every method searches with it**. The original packer still checks every final solution.

| Median time, whole orders, normal problems | Stage 2 report | Now |
|---|---|---|
| Baseline C, 20 customers | 20 s | 1.5 s |
| Proposed model, 20 customers | 36 s | 1.3 s |
| Baseline C, 50 customers | 233 s | 4.1 s |
| Proposed model, 50 customers | 250 s | 5.8 s |
| Savings + 2-opt, 50 customers | 0.28 s | 0.004 s |
| Network + 2-opt, 50 customers | 0.72 s | 0.18 s |

Two things changed: the packer is compiled, and the GAs were timed one at a time instead of eight at once. The routes are the same: all 1,000 stage 2 solutions that I ran again came out identical.

**What this means for the earlier stages:**
- **Stage 1:** the fit predictors made the GA about 3 times faster (186 s down to 53–60 s). With the compiled packer, the same GA takes 4.1 s and its routes are unchanged. I haven't retested the predictors with it, but they no longer look like a useful way to speed up this GA.
- **Stage 2:** the network is still faster than the GAs, but by about 20 to 30 times, not hundreds. Savings + 2-opt is much faster than the network.

## 5. The final test

**Fixed before the test:** the two 1-hour networks; both GAs with 1000 generations, 80 orderings and seed 42; and three questions, all about the large orders.

| Test set | Used before? |
|---|---|
| 20 customers, large orders | No, new to every method |
| 20 customers, normal orders | In the earlier final tests; nothing was tuned on it since |
| 50 customers, normal orders | Same |

**The same clean-up for everyone.** Every method ends with 2-opt (untangle each truck's route) and the move from section 2. With splitting allowed, the move may divide an order. Without it, the move may only take whole orders to another truck. This matters because moving whole orders helps by itself, and that gain shouldn't be credited to splitting.

With normal orders, no network was trained to split, so there the stage 2 networks only split in the clean-up.

## 6. Results with large orders

Each comparison is made problem by problem, then averaged.

### 1. Does the network beat the GAs when all may split? Yes.

| Network compared with | Distance | Shorter / longer | Trucks |
|---|---|---|---|
| Baseline C | −2.9% ± 0.7 | 86 / 14 | −0.16 ± 0.11 |
| Proposed model | −3.5% ± 0.7 | 81 / 19 | +0.11 ± 0.08 |

The proposed model still uses the fewest trucks. The clean-up isn't what wins this: without it, the network is 3.1% and 3.8% shorter.

### 2. Does it beat savings with splitting? Yes, but it is slower.
It is 5.0% ± 0.7 shorter, on 94 of 100 problems, with 0.31 ± 0.12 fewer trucks. Savings takes 0.02 s and the network 0.20 s, and the network also needs training. It does not need a GPU to solve a problem: on the processor alone it gives the same 100 answers, in 0.18 s each (corrected in stage 4; this report first said it needs a GPU).

### 3. How much does splitting help each method?

| With splitting against whole orders | Distance | Trucks |
|---|---|---|
| Nearest customer | −5.9% ± 0.9 | −1.12 ± 0.14 |
| Savings | −5.7% ± 0.6 | −1.32 ± 0.15 |
| Baseline C | −5.3% ± 0.7 | −0.92 ± 0.13 |
| Proposed model | −5.5% ± 0.9 | −0.79 ± 0.12 |
| Network | −9.2% ± 0.8 | −1.42 ± 0.13 |

Every method gains 5% or more and saves about one truck. **The network's 9.2% overstates splitting**, because its whole-order version is weak: with whole orders it is 1.3% ± 0.6 longer than baseline C. Compared with the best whole-order method (baseline C), the splitting network is 8.1% ± 0.8 shorter.

### Is it enough to split at the end?
*I added this question after seeing the results.* Each method can plan with whole orders and split only in the clean-up, or plan with splitting from the start. Planning with splitting is better for all three that can do it: by 4.6% ± 0.8 for the network, 1.9% ± 0.7 for baseline C and 2.7% ± 0.9 for the proposed model.

## 7. Results with normal orders

| Distance | 20 customers: whole | With splitting | 50 customers: whole | With splitting |
|---|---|---|---|---|
| Nearest customer | 4,948 | 4,948 | 8,862 | 8,885 |
| Savings | 4,712 | 4,712 | 8,242 | 8,228 |
| Baseline C | 4,752 | 4,753 | 9,208 | 9,221 |
| Proposed model | 4,782 | 4,815 | 8,956 | 8,878 |
| Network | **4,654** | **4,654** | **8,165** | **8,152** |

**Splitting is not worth having here.** The only distance change bigger than its margin is 0.16% ± 0.12 for savings with 50 customers. The GAs also take up to 2.4 times as long when they may split.

**The stronger clean-up changes two stage 2 findings:**
- **Network against savings, 50 customers:** this was a tie. Now the network is 0.9% ± 0.7 shorter, but with 0.15 ± 0.10 more trucks.
- **Proposed model against baseline C, 20 customers:** the proposed model was 2.9% shorter. With the clean-up this becomes a tie (+0.8% ± 1.1), so part of its advantage was something a simple clean-up can also provide. With 50 customers it still wins, by 2.6% ± 1.4.

## 8. Limits of these results

- **The large orders were picked to make splitting matter.** The gains say what splitting can do there, not what it does on average.
- **Extra visits are free in the score.** The network splits more than the others: 6.4 of 20 customers get more than one delivery, against 3 to 4 for the GAs and savings. A customer who dislikes that, or unloading time at each stop, would reduce its lead.
- **Equal time was not tested.** Savings finishes 8 times sooner than the network. A method that used that time to keep improving savings' routes might close some of the gap.
- **Times:** one problem at a time, with one processor core for the loading checks. In this test the network also used the GPU. GA times come from 10 problems per set, the others from all 100.
- **Training time is extra:** 1 hour, on top of the 90 minutes for the stage 2 network it started from.
- **One training run per network and one GA seed.** The margins cover differences between problems, not between seeds.
- **Large orders with 50 customers were not tested.** No network was trained for them.
- **The GAs were adapted, not retuned,** and the rules for splitting are simple. Better ones may exist.
- **The packer's limits apply.** It doesn't check weight, support from below or unloading order.

**Checks on the final test:** a separate script rebuilt all 7,400 solutions from their saved routes. Every box is delivered exactly once, the original packer accepts all 38,645 trucks, and every distance and truck count matches.

## 9. Conclusion

Split delivery works, and here the network is a real improvement on distance: the best of five methods, with every method allowed to split. Learning to plan around splitting gave more than adding it at the end.

Its use is narrow. With whole orders or normal orders, savings with a good clean-up is close behind, finishes in a fraction of the time and needs no training.

## 10. Reproducing this

Run these from the project folder with the project's Python environment. Training results will differ slightly from run to run.

| Step | Command |
|---|---|
| Make the large-order test set | `python scripts/make_test_sets.py --orders large --sizes 20` |
| Compare splitting without a network | `python scripts/compare_split.py --orders large` |
| Train with splitting (1 hour) | `python scripts/train_route_model.py --minutes 60 --eval-minutes 5 --orders large --split --check compiled --batch 128 --workers 3 --init results/route_R20.pt --out results/my_split.pt` |
| Train with whole orders (1 hour) | The same without `--split`, and another `--out` |
| Score a model on development problems | `python scripts/score_route_model.py --model results/route_L20_split_1h.pt --orders large --problems 200` |
| Print the final test's results from the saved runs | `python scripts/run_split_test.py --report-only` |
| Run the final test again (about 30 minutes) | Move `results/test_split.jsonl` away, then `python scripts/run_split_test.py` |

Saved runs are in `results/`:
- **Final test:** `test_split.jsonl`
- **Models:** `route_L20_split_1h.pt`, `route_L20_whole_1h.pt`, with training histories in the `.json` files of the same name
- **Development scores:** `dev_split_L20.jsonl`, `dev_split_R50.jsonl`, `dev_L20_route_split_1h.json`, `dev_L20_route_whole_1h.json`
