# Stage 6 report: the published benchmark

**Short answer:** on Bortfeldt and Yi's 35 published problems, the network does best of our three methods when any order may be split. It uses 1,502 trucks in total against their 1,514, and its routes are 2.5% shorter in total. When orders may be split only if they have to be, it does worst of the three on trucks: 1,834 against their 1,811. The genetic algorithm (GA) uses the fewest there (1,802), but it drives the furthest in both versions.

These are one run of ours against the best of ten of theirs, on different computers and with different time limits. The lead over the published results is small and not certain, and part of it comes from splitting orders more freely than their method does.

## The basics

**What a benchmark is for.** Until now, every comparison used problems I generated myself. A method can look good on its author's own problems. Published problems, with published results from other researchers, are a harder and fairer test.

**The problems.** Bortfeldt and Yi's data has two sets:
- **Shanghai (15 problems):** 5–200 customers, with real road distances.
- **B-Y (20 problems):** 50–199 customers and up to 14,230 boxes, with near straight-line distances.

[stage5.md](stage5.md) explains the rules: weight, unloading order, boxes kept upright, 75% support and fragile boxes. The goal is **fewest trucks first, then the shortest distance.** So a plan with one truck fewer wins even if it drives further.

**Two versions of each problem,** as in their paper:
- **Optional splitting:** any order may be shared between trucks.
- **Forced splitting:** an order is split only when it can't fit in one truck. Full trucks take most of it first, and the rest travels in one piece.

**The three methods:**
- **Network:** the neural route builder from stage 3. It was trained on 20-customer problems without these rules, and was never trained on a published problem.
- **Savings:** a classical method that starts with one truck per customer and merges routes.
- **Proposed GA:** the dissertation's improved genetic algorithm.

All three use the same packer. All three also get the same **clean-up** at the end, which reorders stops and moves orders, or parts of orders, to other trucks when that shortens the total distance.

## First check: were the good results real?

Stage 5 ended with a warning. On four problems the network used fewer trucks than the best published result, which looked too good. There were three possible reasons: a mistake in our checker, looser rules, or something we allow that they don't.

### A second checker
Our normal checker was written together with the packer, so both could share the same mistake. `scripts/independent_check.py` is a separate one:
- It uses none of the project's code and reads the published files itself.
- It models each truck as 1 cm cubes, then drives the route and unloads the boxes stop by stop.
- Its tests break each rule on purpose and confirm that it notices.

**It found no broken rule in any answer:** 31 from this first check and all 210 in the results below. Their paper's wording of the five rules also matches ours. Distances match too: on eight B-Y problems, adding up one round trip per customer gives their published forced-splitting distance to within 0.2.

### The real difference: freer splitting
Their *problem* lets an order be split any number of ways, but their *method* searches a narrower set of plans:

| | Their method | Ours |
|---|---|---|
| Trucks per order, besides full direct trips | at most 2 | clean-up: up to 3; the network has no limit |
| What can be split off | whole layers of boxes | single boxes |
| Packing | decided before the routes | redone for every truck tried |
| Customers side by side in one slice of the truck | at most 2 | any number |

To test the first row, I solved the four suspicious problems again with at most 2 trucks per order:

| Problem | Published best | Network, free | Network, at most 2 trucks per order |
|---|---|---|---|
| Sha08 | 8 / 352.7 | **7** / 338.8 | 8 / 353.2 |
| by_01 | 37 / 2,081.6 | **36** / 1,995.3 | 38 / 2,034.5 |
| by_10 | 34 / 2,077.3 | **33** / 2,124.0 | 34 / 2,164.2 |
| by_18 | 64 / 3,665.6 | **61** / 3,665.4 | **62** / 3,677.7 |

(Each cell is trucks / distance.)

- **On three of the four, the lead disappears.** It came from splitting orders over three or more trucks, which the published problem allows but their method doesn't try.
- **On by_18 it stays.** The likely reason is the last row of the first table: 34 of those 62 trucks have three or more customers side by side somewhere. I didn't test that directly.

So the answers are valid for the published problem. But a lead over their results shows the effect of a wider search as well as of a better method.

## How the benchmark was run

- **One run per problem, version and method:** 35 × 2 × 3 = 210 runs, in 8 hours in total. Each was a fresh program, one at a time, so runs didn't slow each other down. All 210 finished.
- **Time limit: 600 s per problem.** The network and savings always finish building their routes, and the clean-up then uses the time that is left. The GA would use all of it, so it stops at 300 s and leaves the rest for the clean-up. It also stops after 1,000 generations.
- **Their limits** were 240 s below 50 customers, 1,800 s below 200, and 3,600 s above that, for each of ten runs, on an older desktop (AMD A10, 3.4 GHz). Our laptop is newer. **So the times can't be compared.**
- **Their best of ten:** the tables use their best run, as the paper does. Their average run is slightly worse: 1,522 trucks with optional splitting and 1,818 with forced.
- **A detail in their favour:** on by_18 their forced result is better than their optional one. A forced plan is also allowed in the optional version, so I compare with the better of the two.

## Results: totals

Trucks / total distance over all 35 problems. Bold is the lowest in each row.

| Version | Network | Savings | Proposed GA | Published best |
|---|---|---|---|---|
| Optional splitting | **1,502 / 93,633** | 1,547 / 94,282 | 1,545 / 103,560 | 1,514 / 96,075 |
| Forced splitting | 1,834 / 104,688 | 1,820 / **102,841** | **1,802** / 107,759 | 1,811 / 102,914 |

The largest problems dominate those totals, so this table counts problems instead. "Better" means fewer trucks, or the same trucks and a shorter distance.

| Better / same / worse | Optional | Forced |
|---|---|---|
| Network against published | 18 / 1 / 16 | 9 / 5 / 21 |
| Savings against published | 20 / 1 / 14 | 12 / 5 / 18 |
| GA against published | 15 / 0 / 20 | 13 / 5 / 17 |
| Network against savings | 21 / 2 / 12 | 8 / 10 / 17 |
| Network against GA | 27 / 2 / 6 | 5 / 11 / 19 |
| Savings against GA | 23 / 1 / 11 | 10 / 11 / 14 |

Two notes on the forced column:
- **by_05 and by_07 count as ties.** Both sides send one truck to each customer, so the routes are the same, and the published distance differs from ours by 0.1 through rounding. `run_published.py` compares exactly and counts them as losses.
- **by_11, by_15 and by_19 are real losses, but tiny ones** (0.5 to 1.5 in distance, with the same number of trucks). Their packer fits every order there into one truck. Ours can't for 2, 3 and 5 of the orders, so part of each one rides with another customer.

The average difference per problem, where every problem counts equally. "±" is a 95% interval:

| | Optional: trucks | Optional: distance | Forced: trucks | Forced: distance |
|---|---|---|---|---|
| Network against published | −1.7 ± 1.8% | −1.7 ± 1.7% | +1.9 ± 2.2% | +2.1 ± 2.4% |
| Savings against published | +0.3 ± 2.3% | −1.3 ± 1.8% | +1.2 ± 2.0% | +0.3 ± 1.6% |
| GA against published | −0.4 ± 2.1% | +8.5 ± 3.8% | −1.0 ± 1.7% | +5.8 ± 3.6% |
| Network against savings | −1.8 ± 1.3% | −0.3 ± 1.0% | +0.7 ± 1.3% | +1.7 ± 1.6% |
| Network against GA | −1.1 ± 1.3% | −8.7 ± 2.4% | +2.9 ± 1.2% | −3.2 ± 1.5% |

## What this shows

### Optional splitting: the network does best of ours
- **Against savings,** it uses 1.8% fewer trucks per problem for about the same distance. It wins 21 problems and loses 12. That count alone could still be luck (p = 0.16), so I call this a likely lead, not a certain one.
- **Against the GA,** it is clearly better: 27 wins to 6, mostly because its routes are 8.7% shorter per problem.
- **Against the published results,** the two are close. The interval on trucks includes zero. The network's total is lower because it does well on the Shanghai problems (255 trucks against 266). On B-Y they are level (1,247 against 1,248).
- **Where the network needs more trucks than they do:** eight problems. The largest gaps are by_11 (80 against 76), by_03 (40 against 37) and by_07 (60 against 57). On by_11 the time limit cut the clean-up short. On the other two it didn't, so time is not the whole reason. I didn't find the cause.

### Forced splitting: the network does worst of ours on trucks
- It uses more trucks than the published best on 15 problems and fewer on 7. On the nine problems with 50 to 75 customers it never uses fewer.
- **The GA uses the fewest trucks here,** 32 fewer than the network and 9 fewer than the published total. The network beats it on 5 problems, all Shanghai ones, and on none of the B-Y ones.
- **Savings is closest to the published results** on distance (102,841 against 102,914) while using 9 more trucks.
- The network's strength in this project has been splitting orders (stage 3). When orders travel whole, its lead over savings has been small or absent.

### The GA drives the furthest
- Its total distance is 7.8% above the published best with optional splitting and 4.7% above with forced.
- **With optional splitting, time is part of the reason.** It reached all 1,000 generations on only 11 problems. On 15 it got through fewer than 20, and on by_13, by_15, by_17 and by_19 it stopped inside the first. There its answer is little more than the best of some random starts, plus the clean-up.
- **Time is not the whole reason.** On the 11 small problems where it did finish, the network still wins 8, ties 2 and loses 1.
- **With forced splitting it always finished** its 1,000 generations, and its routes were still the longest in total.
- **Added after 0.10.0: its score is a large part of the reason.** The GA puts trucks first, as the problem asks. But between plans with the same number of trucks it doesn't simply prefer the shorter one. It adds penalties for unevenly filled trucks, with weights set for the dissertation's distances. Here the distances are shorter and the boxes more numerous, so those penalties are typically as large as the distance itself. In 13 of the 15 forced problems where the network or savings had a shorter answer with the same number of trucks, the GA's own score still preferred its longer one.

To see how much this matters, I ran the GA on 8 of the forced problems again, scoring only trucks and then distance. The seed, the 1,000 generations and the clean-up stayed the same:

| Problem | GA as in this report | GA scoring only the goal | Published best |
|---|---|---|---|
| Sha06 | 7 / 433.1 | 7 / 433.1 | 8 / 481.3 |
| Sha07 | 11 / 1,734.4 | 11 / 1,609.0 | 12 / 1,694.8 |
| Sha08 | 8 / 356.9 | 8 / 356.7 | 8 / 360.9 |
| Sha10 | 15 / 1,860.7 | 15 / 1,707.0 | 14 / 1,590.1 |
| Sha12 | 15 / 2,693.2 | 15 / 2,621.5 | 17 / 2,942.1 |
| by_02 | 15 / 1,143.6 | 16 / 1,057.4 | 16 / 1,019.4 |
| by_04 | 20 / 1,333.1 | 20 / 1,201.0 | 19 / 1,163.9 |
| by_06 | 27 / 1,935.4 | 26 / 1,711.0 | 25 / 1,573.5 |
| Total | 118 / 11,490 | 118 / 10,697 | 119 / 10,826 |

The total distance falls by 6.9% with the same number of trucks. One problem got worse (by_02, one truck more). **So the GA results in this report are for the dissertation's own GA. They understate what a GA that aims at the published goal can do.** The other 27 forced problems and the optional ones haven't been run again.

### On big problems the clean-up does much of the work
In a trial before the long run, I recorded the GA's plan before and after the clean-up (optional splitting, 600 s):

| Problem | Generations | GA alone | After the clean-up |
|---|---|---|---|
| by_18 | 7 | 68 / 7,026.7 | 61 / 4,855.4 |
| by_17 | 2 | 161 / 9,555.2 | 144 / 8,970.1 |

The clean-up saved 7 and 17 trucks. **So on the largest problems, a low truck count says more about the clean-up than about the method before it.** I only measured this for the GA. All three methods get the same clean-up, so the comparison between them is still fair on that point, with one exception: on slow problems the GA uses half the time first, so its clean-up has less.

## Time

Seconds per problem for the search and clean-up, without starting the program, compiling or the final check:

| | Optional: middle problem | Optional: slowest | Forced: middle problem | Forced: slowest |
|---|---|---|---|---|
| Network (graphics card) | 31 | 606 | 1.8 | 41 |
| Savings (processor) | 17 | 600 | 3.0 | 200 |
| Proposed GA (processor) | 364 | 600 | 58 | 270 |

- **The 600 s limit cut the clean-up short** on 5 problems for the network (by_11, 15, 17, 19, 20), 4 for savings (by_11, 15, 17, 19) and 10 for the GA (by_07, 09, 11, 13 and 15 to 20), all with optional splitting. More time could improve those answers.
- **The network's quick answers from stage 3 don't carry over to this size.** Packing thousands of boxes under the rules takes most of the time, for every method.
- The same work on this laptop has varied by up to 3 times between runs (stage 5), so read these as rough.

## All 35 problems

Trucks / distance. "Generations" is how far the GA got with optional splitting; with forced splitting it always did 1,000. An asterisk marks a clean-up stopped by the time limit.

### Optional splitting

| Problem | Customers | Published best | Network | Savings | Proposed GA | Generations |
|---|---|---|---|---|---|---|
| Sha01 | 5 | 3 / 562.6 | 3 / 562.6 | 3 / 562.6 | 3 / 570.2 | 1,000 |
| Sha02 | 8 | 9 / 2,786.6 | 9 / 2,798.3 | 9 / 2,785.1 | 9 / 2,786.9 | 1,000 |
| Sha03 | 10 | 4 / 393.0 | 4 / 401.6 | 4 / 401.5 | 4 / 415.2 | 1,000 |
| Sha04 | 12 | 4 / 349.7 | 4 / 352.5 | 4 / 347.6 | 4 / 352.5 | 1,000 |
| Sha05 | 12 | 6 / 1,447.6 | 5 / 1,200.6 | 5 / 1,200.6 | 5 / 1,200.6 | 1,000 |
| Sha06 | 15 | 8 / 479.6 | 7 / 416.2 | 7 / 437.0 | 7 / 466.4 | 1,000 |
| Sha07 | 16 | 12 / 1,694.8 | 11 / 1,606.8 | 11 / 1,680.1 | 11 / 1,777.5 | 1,000 |
| Sha08 | 18 | 8 / 352.7 | 7 / 338.8 | 8 / 339.4 | 8 / 375.3 | 1,000 |
| Sha09 | 27 | 13 / 928.7 | 13 / 914.8 | 14 / 928.2 | 13 / 947.1 | 1,000 |
| Sha10 | 31 | 14 / 1,590.1 | 15 / 1,721.5 | 15 / 1,734.6 | 15 / 1,800.3 | 1,000 |
| Sha11 | 46 | 26 / 521.5 | 26 / 500.7 | 26 / 505.7 | 26 / 507.9 | 137 |
| Sha12 | 35 | 17 / 2,942.1 | 15 / 2,673.9 | 15 / 2,655.6 | 15 / 2,977.0 | 1,000 |
| Sha13 | 64 | 27 / 3,097.3 | 27 / 3,126.3 | 28 / 3,016.1 | 27 / 3,136.0 | 90 |
| Sha14 | 101 | 44 / 1,522.5 | 42 / 1,526.8 | 42 / 1,447.7 | 43 / 1,577.1 | 13 |
| Sha15 | 200 | 71 / 4,795.4 | 67 / 4,507.3 | 68 / 4,260.2 | 69 / 4,634.1 | 4 |
| by_01 | 50 | 37 / 2,081.6 | 36 / 1,995.3 | 37 / 2,110.9 | 36 / 2,264.8 | 760 |
| by_02 | 50 | 15 / 1,044.2 | 16 / 1,016.5 | 15 / 1,024.0 | 15 / 1,114.8 | 544 |
| by_03 | 50 | 37 / 2,071.0 | 40 / 2,119.8 | 41 / 2,206.2 | 39 / 2,261.6 | 43 |
| by_04 | 50 | 18 / 1,149.6 | 18 / 1,164.5 | 19 / 1,170.0 | 18 / 1,414.0 | 101 |
| by_05 | 75 | 54 / 2,961.2 | 53 / 2,961.0 | 53 / 3,025.0 | 52 / 3,217.1 | 144 |
| by_06 | 75 | 25 / 1,541.4 | 25 / 1,602.5 | 26 / 1,575.0 | 25 / 1,997.9 | 237 |
| by_07 | 75 | 57 / 3,215.8 | 60 / 3,288.7 | 63 / 3,399.9 | 62 / 3,442.7* | 8 |
| by_08 | 75 | 26 / 1,606.8 | 26 / 1,631.6 | 26 / 1,657.9 | 27 / 1,931.5 | 4 |
| by_09 | 100 | 71 / 4,014.9 | 70 / 4,012.8 | 69 / 4,007.1 | 69 / 4,399.2* | 7 |
| by_10 | 100 | 34 / 2,077.3 | 33 / 2,124.0 | 33 / 2,085.4 | 33 / 2,523.3 | 111 |
| by_11 | 100 | 76 / 4,386.6 | 80 / 4,406.0* | 86 / 4,605.8* | 87 / 4,633.4* | 2 |
| by_12 | 100 | 34 / 2,151.3 | 34 / 2,240.4 | 34 / 2,150.4 | 34 / 2,547.1 | 6 |
| by_13 | 150 | 109 / 6,022.4 | 106 / 5,920.3 | 106 / 5,970.3 | 107 / 5,992.8* | 1 |
| by_14 | 150 | 48 / 2,888.3 | 49 / 2,994.3 | 47 / 2,880.1 | 46 / 3,602.5 | 15 |
| by_15 | 150 | 117 / 6,451.1 | 119 / 6,419.0* | 134 / 6,864.2* | 131 / 6,857.7* | 1 |
| by_16 | 150 | 51 / 3,177.8 | 50 / 3,083.7 | 51 / 3,024.4 | 51 / 4,128.9* | 6 |
| by_17 | 199 | 148 / 8,456.4 | 145 / 7,769.9* | 142 / 7,794.0* | 146 / 8,351.4* | 1 |
| by_18 | 199 | 64 / 3,665.6 | 61 / 3,665.4 | 61 / 3,513.9 | 61 / 4,644.9* | 2 |
| by_19 | 199 | 154 / 9,296.4 | 155 / 8,333.6* | 171 / 8,705.1* | 174 / 8,957.0* | 1 |
| by_20 | 199 | 73 / 4,351.4 | 71 / 4,234.7* | 74 / 4,210.1 | 73 / 5,753.1* | 3 |

### Forced splitting

| Problem | Customers | Published best | Network | Savings | Proposed GA |
|---|---|---|---|---|---|
| Sha01 | 5 | 3 / 562.6 | 3 / 562.6 | 3 / 562.6 | 3 / 562.6 |
| Sha02 | 8 | 9 / 2,813.2 | 9 / 2,797.6 | 9 / 2,785.1 | 9 / 2,785.1 |
| Sha03 | 10 | 4 / 393.0 | 4 / 393.1 | 4 / 401.5 | 4 / 403.3 |
| Sha04 | 12 | 4 / 349.7 | 4 / 352.5 | 4 / 347.6 | 4 / 355.6 |
| Sha05 | 12 | 6 / 1,447.6 | 5 / 1,200.6 | 5 / 1,200.6 | 5 / 1,200.6 |
| Sha06 | 15 | 8 / 481.3 | 7 / 405.5 | 8 / 476.7 | 7 / 433.1 |
| Sha07 | 16 | 12 / 1,694.8 | 11 / 1,609.5 | 12 / 1,713.2 | 11 / 1,734.4 |
| Sha08 | 18 | 8 / 360.9 | 9 / 383.5 | 9 / 376.6 | 8 / 356.9 |
| Sha09 | 27 | 13 / 942.6 | 13 / 933.5 | 14 / 935.7 | 13 / 957.8 |
| Sha10 | 31 | 14 / 1,590.1 | 16 / 1,769.1 | 16 / 1,809.0 | 15 / 1,860.7 |
| Sha11 | 46 | 27 / 512.6 | 27 / 512.8 | 26 / 506.9 | 26 / 522.8 |
| Sha12 | 35 | 17 / 2,942.1 | 16 / 2,692.8 | 15 / 2,658.3 | 15 / 2,693.2 |
| Sha13 | 64 | 28 / 3,128.2 | 30 / 3,316.6 | 29 / 3,257.1 | 28 / 3,330.1 |
| Sha14 | 101 | 45 / 1,481.8 | 46 / 1,531.1 | 43 / 1,513.9 | 43 / 1,652.8 |
| Sha15 | 200 | 71 / 4,867.8 | 72 / 4,452.0 | 69 / 4,486.6 | 69 / 4,739.1 |
| by_01 | 50 | 50 / 2,402.2 | 50 / 2,402.2 | 50 / 2,402.2 | 50 / 2,402.2 |
| by_02 | 50 | 16 / 1,019.4 | 17 / 1,104.7 | 16 / 1,040.4 | 15 / 1,143.6 |
| by_03 | 50 | 50 / 2,402.2 | 50 / 2,402.2 | 50 / 2,402.2 | 50 / 2,402.2 |
| by_04 | 50 | 19 / 1,163.9 | 21 / 1,261.5 | 20 / 1,204.0 | 20 / 1,333.1 |
| by_05 | 75 | 75 / 3,630.5 | 75 / 3,630.6 | 75 / 3,630.6 | 75 / 3,630.6 |
| by_06 | 75 | 25 / 1,573.5 | 28 / 1,731.2 | 28 / 1,620.3 | 27 / 1,935.4 |
| by_07 | 75 | 75 / 3,630.5 | 75 / 3,630.6 | 75 / 3,630.6 | 75 / 3,630.6 |
| by_08 | 75 | 27 / 1,643.6 | 29 / 1,794.9 | 28 / 1,694.3 | 27 / 2,013.5 |
| by_09 | 100 | 100 / 4,989.8 | 98 / 4,951.7 | 98 / 4,951.7 | 98 / 4,951.7 |
| by_10 | 100 | 34 / 2,077.3 | 36 / 2,299.6 | 36 / 2,135.2 | 35 / 2,504.5 |
| by_11 | 100 | 100 / 4,989.8 | 100 / 4,991.3 | 100 / 4,991.3 | 100 / 4,991.3 |
| by_12 | 100 | 35 / 2,167.8 | 39 / 2,373.2 | 37 / 2,213.7 | 37 / 2,641.7 |
| by_13 | 150 | 149 / 7,341.9 | 146 / 7,329.2 | 147 / 7,319.1 | 146 / 7,329.2 |
| by_14 | 150 | 49 / 2,915.4 | 52 / 3,237.4 | 50 / 2,954.1 | 49 / 3,383.8 |
| by_15 | 150 | 150 / 7,360.5 | 150 / 7,361.0 | 150 / 7,361.0 | 150 / 7,361.0 |
| by_16 | 150 | 53 / 3,049.4 | 57 / 3,435.2 | 55 / 3,102.8 | 55 / 3,630.7 |
| by_17 | 199 | 198 / 9,558.3 | 194 / 9,560.8 | 195 / 9,537.1 | 193 / 9,551.1 |
| by_18 | 199 | 64 / 3,665.6 | 66 / 4,040.8 | 64 / 3,617.6 | 64 / 4,617.9 |
| by_19 | 199 | 199 / 9,607.8 | 199 / 9,608.3 | 199 / 9,608.3 | 199 / 9,608.3 |
| by_20 | 199 | 74 / 4,156.4 | 80 / 4,629.2 | 81 / 4,393.4 | 77 / 5,108.4 |

## Limits of this comparison

- **One run each.** The GA is random, and I ran one seed (42). I don't know how much its results vary from seed to seed. Our single run is also compared with their best of ten, which favours them.
- **Different computers and time limits,** as described above.
- **A wider search.** Our plans may split an order over three or more trucks and mix customers more freely. That is within the published problem, but it is not the same search as theirs.
- **Their packing plans aren't published,** so I could check our answers but not theirs.
- **Their method is no longer the best known.** Zhang (2025) reports improvements on it. I haven't compared with those results.
- **The network wasn't trained for this.** Training on problems this large was too slow, and two short trials in stage 5 didn't help. So these results don't show what a network trained for these problems could do.

## Checks

- All 210 answers pass both checkers: the project's own and the independent one.
- All 290 automated tests pass.
- Without a time limit, the changed GA gives the same answers as before (36 of 36 runs compared).

## Repeat it

The data's licence (CC BY-NC 3.0) doesn't allow it in this repository. Download `supplementary-material-for-ejor.zip` from doi:10.17632/9sv2pjw47g.1 and put it in `data/published/`. Then:

```
python scripts/run_published.py --report-only          # the tables, from the saved results
python scripts/run_published.py --names Sha01 by_02    # solve some problems (saved ones are skipped)
python scripts/independent_check.py data/published/answers/*.json
```

Every run is one row in `results/published.jsonl`. To solve a problem again, delete its row first.
