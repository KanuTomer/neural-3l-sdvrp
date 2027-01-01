# Stage 7 report: can the network help the genetic algorithm?

**Short answer:** no. Starting the genetic algorithm (GA) from the network's plans was no better overall than starting it from plans made by a classical method. It was also no better than using the network without the GA. It failed the success rule I fixed before the test, on the development problems and again on 300 test problems.

**The test did find something useful.** Making many plans, cleaning up each one and keeping the best is much better than cleaning up a single plan. With 30 seconds per problem, the network needed 0.4 to 0.9 fewer trucks on average, and its routes were 4 to 8% shorter. Savings gained about as much, so this is not a win for the network in particular.

## The basics

**The idea.** A GA keeps a group of plans, mixes and changes them, and keeps the good ones. It normally starts from random plans, which are poor, and spends much of its time getting to reasonable ones. The network makes reasonable plans quickly. So a natural idea is a **hybrid**: let the network make the starting plans and let the GA improve them.

**The trap.** If the hybrid beats the plain GA, that doesn't show the *network* helped. Any reasonable starting plans might do the same. A fair test therefore needs two more comparisons:
1. **The GA started from another method's plans.** If that does as well, the network isn't what helped.
2. **The network with the same time but no GA.** If that does as well, the GA isn't needed.

**The clean-up.** Every plan gets the same final step as in earlier stages. It reorders the stops, then moves orders, or parts of orders, between trucks when that shortens the routes.

## The five versions

| Version | Starts from | Then |
|---|---|---|
| GA | random plans | the GA |
| GA + savings | 8 savings plans, the rest random | the GA |
| **GA + network (the hybrid)** | 8 network plans, the rest random | the GA |
| Savings only | savings plans | cleans up as many plans as time allows |
| Network only | network plans | cleans up as many plans as time allows |

- **Equal conditions:** the same time limit, including the time to make the starting plans, one processor thread each (the network too), the same packer and the same clean-up.
- **The problems** use the five loading rules from [stage 5](stage5.md), and any order may be split. The goal is **fewest trucks first, then the shortest distance.**
- **Many different plans:** the network makes one plan per starting customer, and later rounds pick stops at random according to its probabilities. Savings always gives the same plan, so I vary it by randomly changing the savings values it sorts by.

### Two changes to make the GA a fair rival
- **It now scores only the goal.** The dissertation's score also adds penalties for unevenly filled trucks. On the published problems those are about as large as the distance itself ([stage 6](stage6.md) has the numbers).
- **It restarts when it is stuck.** After 50 generations without a better score, it starts again with new plans. Without this it stopped finding new plans early and wasted the rest of its time.

Starting plans also keep their own trucks. The GA stores a plan only as an order of customers and works out the trucks again from that, which loses much of a good plan. On 12 spare problems with large orders, the network's best plan went from 11.17 to 12.67 trucks that way.

These are options. With them off, the GA gives the same answers as before (36 of 36 runs compared).

### The success rule, fixed before the test
"Clearly better" means one of these:
- fewer trucks, with the whole 95% interval below zero
- no more trucks on average, and a shorter distance with the whole interval below zero

At 30 seconds, the hybrid had to be clearly better than **GA + savings** on at least two of the three problem sets, and also clearly better than **network only**. If it failed, I would drop the next idea too, which was to let the network repair routes inside a search.

## Results on the test problems

100 problems per set, 30 seconds each, one random seed. Each cell is average trucks / distance, and bold marks the best average in each column:

| | 20 customers, large orders | 20 customers, normal orders | 50 customers, normal orders |
|---|---|---|---|
| GA | 10.96 / 14,563 | 2.73 / 5,531 | 6.01 / 11,543 |
| GA + savings | 10.94 / 14,708 | 2.67 / 5,384 | 6.01 / 10,838 |
| GA + network (hybrid) | 10.92 / 14,497 | 2.69 / 5,418 | 6.06 / 10,652 |
| Savings only | 11.03 / 14,681 | **2.57 / 5,381** | **5.96** / 10,738 |
| Network only | **10.89** / 14,529 | 2.72 / 5,420 | 6.02 / 10,536 |

The differences that matter, with 95% intervals over the problems. A minus sign means the first version is better:

| Compared | Set | Trucks | Distance | Clearly better |
|---|---|---|---|---|
| Hybrid against GA + savings | 20, large | −0.02 ± 0.09 | −1.4 ± 0.9% | hybrid |
| | 20, normal | +0.02 ± 0.07 | +0.7 ± 0.9% | neither |
| | 50, normal | +0.05 ± 0.08 | −1.4 ± 1.1% | neither |
| Hybrid against network only | 20, large | +0.03 ± 0.07 | −0.2 ± 0.7% | neither |
| | 20, normal | −0.03 ± 0.07 | 0.0 ± 0.8% | neither |
| | 50, normal | +0.04 ± 0.06 | +1.2 ± 0.7% | network only |
| Network only against savings only | 20, large | −0.14 ± 0.10 | −0.9 ± 0.9% | network |
| | 20, normal | +0.15 ± 0.08 | +0.8 ± 1.0% | savings |
| | 50, normal | +0.06 ± 0.07 | −1.7 ± 0.8% | neither |

### The hybrid fails both parts of the rule
- **Against GA + savings,** it is clearly better on one set of three. It needed two.
- **Against network only,** it is never clearly better, and with 50 customers it is clearly worse.
- **Against the plain GA,** its routes with 50 customers are 7.6% shorter for about the same number of trucks. Reported alone, that would have looked like a success. But network only does the same without the GA (8.6% shorter).

### Network or savings?
Without the GA, it depends on the problem:
- **Large orders:** the network is clearly better, winning 72 problems and losing 28.
- **20 customers, normal orders:** savings is clearly better. The network wins 13, ties 25 and loses 62.
- **50 customers:** neither is clearly better. The network's routes are 1.7% shorter, but it uses slightly more trucks on average.

Over all 300 problems the two are almost level: 6.54 trucks for the network and 6.52 for savings.

### Why doesn't the GA help?
I didn't test the reason directly. The likely one is that the clean-up does most of the work, and time spent on the GA is time not spent cleaning up more plans:

| Average number of plans cleaned up in 30 s | 20, large | 20, normal | 50, normal |
|---|---|---|---|
| Hybrid | 67 | 921 | 131 |
| Network only | 86 | 1,179 | 253 |

## What does help: many plans instead of one

`solve()` makes the network's plans, keeps the best one and cleans up only that. Savings makes a single plan. Here are those saved answers from stage 5 against 30 seconds of many plans, on the same 300 test problems:

| | Set | One plan | Many plans, 30 s | Trucks | Distance |
|---|---|---|---|---|---|
| **Network** | 20, large | 11.47 / 15,085 | 10.89 / 14,529 | −0.58 ± 0.11 | −3.6 ± 0.8% |
| | 20, normal | 3.10 / 5,905 | 2.72 / 5,420 | −0.38 ± 0.10 | −7.7 ± 1.4% |
| | 50, normal | 6.87 / 11,364 | 6.02 / 10,536 | −0.85 ± 0.09 | −7.1 ± 0.9% |
| **Savings** | 20, large | 11.85 / 15,325 | 11.03 / 14,681 | −0.82 ± 0.12 | −4.0 ± 0.7% |
| | 20, normal | 3.19 / 5,790 | 2.57 / 5,381 | −0.62 ± 0.10 | −6.5 ± 1.2% |
| | 50, normal | 7.00 / 11,048 | 5.96 / 10,738 | −1.04 ± 0.10 | −2.7 ± 0.9% |

- **It was never worse.** In every row it gave a better answer on at least 95 of the 100 problems and the same answer on the rest.
- **The price is time:** 30 seconds instead of about 0.01 to 6 seconds.
- **Five seconds already gives part of the gain.** On the 60 development problems, the network needed 0.2 to 0.7 fewer trucks than with one plan, and savings 0.4 to 0.6 fewer.

**This is not what the demo would gain.** After this stage, `solve()` and the demo got a search time, so they can clean up many plans too. But unless its loading rules switch (version 0.13.0) is on, the demo runs without the rules and looks for the shortest distance. These problems have the rules on and count trucks first.

## The development run

Before the final test I ran the same five versions on 20 other problems per set, with three random seeds. The decision to drop the hybrid was made there. Trucks / distance at 30 seconds:

| | 20, large | 20, normal | 50, normal |
|---|---|---|---|
| GA | 10.95 / 15,081 | 2.78 / 5,578 | 6.20 / 11,875 |
| GA + savings | 11.00 / 15,442 | 2.75 / 5,484 | 6.13 / 10,951 |
| GA + network (hybrid) | 10.92 / 15,030 | 2.85 / 5,455 | 6.15 / 10,988 |
| Savings only | 11.08 / 15,456 | 2.70 / 5,468 | 6.17 / 10,897 |
| Network only | 10.88 / 15,272 | 2.80 / 5,459 | 6.17 / 10,791 |

The verdict was the same: clearly better than GA + savings only on large orders, and never clearly better than network only. This run also tried a 5-second limit, where the hybrid failed the rule in the same way.

## A timing problem worth knowing about

The first attempt at the development run was invalid. Windows 11 can move background programs to a processor's slower efficiency cores, and each run got only about half of a processor thread. The same piece of work took 7.1 seconds instead of 3.0.

The script now asks Windows not to do this, for its own processes only. It also records how much of a thread each run really got. In both runs reported here the lowest value was at least 96%.

**This may also explain an older puzzle.** In stages 5 and 6 the same work sometimes took up to three times as long, and I didn't know why. I haven't proved that this was the cause. If it was, some time-limited runs in stage 6 had less computing time than their limit suggests.

## Limits of this test

- **One network, one GA, one way to combine them.** The network was trained on 20-customer problems without the loading rules. A better network, or a GA that keeps more of a plan's structure, could give another result.
- **Two time limits,** 5 and 30 seconds. With much more time the GA might catch up.
- **One random seed on the test problems.** The intervals cover differences between problems, but they don't show separately how much a second seed would change.
- **"Neither" doesn't mean "equal".** It means the test couldn't show a clear difference.
- **Generated problems only.** I didn't run the hybrid on the published problems, because it hadn't earned the hours that takes.
- **Not tried:** mixing network and savings plans in one run. They win on different kinds of problem, so it could help.

## Checks

- All 3,300 runs finished, and the reference packer confirmed every truck of every answer.
- The test problems are exactly the ones in `data/test_*.json` (300 of 300 compared). None of them was used to choose a setting in this stage.
- All 308 automated tests pass.

## Repeat it

```
python scripts/run_hybrid.py --test --report-only   # the test tables, from the saved results
python scripts/run_hybrid.py --report-only          # the development tables
python scripts/run_hybrid.py --trial                # a short trial on spare problems
```

The rows are in `results/hybrid_test.jsonl` and `results/hybrid_dev.jsonl`. To repeat the runs themselves, add `--out` with a new file name: `--test` takes about 2.2 hours and the development run about 1.5 hours, with 6 workers.
