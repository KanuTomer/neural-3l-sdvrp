# Stage 5 report: realistic loading and the published benchmark (in progress: 5a to 5d)

**Short answer so far: the published problem is much harder than ours in five ways, and our network could not take its problems without changes.** Those changes are in 5b to 5d. The rules below come from Bortfeldt and Yi's working paper, which appeared in EJOR 282(2), 2020. Part 5a changed no code.

## 5a. The published problem

### Sources
- Bortfeldt, A. and Yi, J. *The split delivery vehicle routing problem with three-dimensional loading constraints.* Otto-von-Guericke University Magdeburg, FEMM Working Paper 12/2018 (open). Published in EJOR 282(2), 545–558, 2020.
- Their data: Yi, J. and Bortfeldt, A. (2021), Mendeley Data, V1, doi:10.17632/9sv2pjw47g.1. One zip (1,032,635 bytes) with the Shanghai and B-Y instance sets and their results.
  - **Licence: CC BY-NC 3.0,** so use is allowed for research with credit, but not commercially.
  - The files therefore stay out of this MIT-licensed repository. A script will fetch them.
- Zhang, H. *Advanced optimization algorithms for split delivery vehicle routing problem with three-dimensional loading constraints.* PhD thesis, Hong Kong Polytechnic University, 2025.
  - Five papers, 2024–2025: IEEE TETCI, GECCO twice, PPSN and Memetic Computing.
  - All the methods are evolutionary or local search, and they improve on Bortfeldt and Yi's method, SDVRLH2.
  - None uses a learned model.

### The rules: the "Gendreau formulation" (C1–C5)

| Rule | What it says | Here so far |
|---|---|---|
| Inside, no overlap, sides parallel (FP1–FP3) | as usual | checked |
| C1 Weight | each box has a weight; a truck's load may not exceed its limit D | not modelled |
| C2 Unloading order | the truck is loaded from the rear door. If customer c is visited before c', no box of c' may lie between a box of c and the door, or on top of it. So each customer's boxes come out by sliding them toward the door, without moving anyone else's | not checked |
| C3 Fixed upright | a box keeps its height; it may only turn 90° on the floor, **2 orientations, not 6** | all 6 allowed |
| C4 Support | a box not on the floor must have **75%** of its base resting on boxes below | not checked |
| C5 Fragility | a fragile box may carry only fragile boxes on top | not modelled |

**Further differences:**
- **Goal:** fewest trucks first, then the shortest total distance. Our methods and the network's training minimise distance only, so the network often uses more trucks than the GAs did.
- **Splitting:** two variants.
  - *Forced:* split only when a customer's boxes can't fit in one truck.
  - *Optional:* split freely. Ours so far is the optional variant.
- **Fleet:** one truck type per instance, as many trucks as needed.

### The instance sets
- **Shanghai (15 instances):**
  - **Origin:** real pickups from 200 supplier sites of an automotive logistics company.
  - **Size:** 5 to 200 nodes and 73 to 4,776 boxes. The box sizes are real, from 6×9×12 cm to 190×155×225 cm.
  - **Distances:** real road distances from a map service, not straight lines.
  - **Trucks:** four types by instance, from 175×180×415 cm and 2.5 t up to 270×235×1202 cm and 26.46 t.
  - Some customers' freight is larger than a whole truck.
- **B-Y (20 instances):**
  - **Origin:** built from the CVRP instances C1–C5 of Christofides et al. (50 to 199 customers), with Bischoff and Ratcliff container-loading box sets: 3 or 20 box types.
  - **Size:** 1,295 to 14,230 boxes per instance.
  - **Trucks:** a 20-foot container.
  - Every fifth box of a customer is fragile.
  - In half the instances, each customer's order is about 50% of a truck. In the other half it's about 20%.
- The Ceschia set used in the paper is not in the public data.

### Published results: SDVRLH2, ten runs per instance
- **Hardware:** a 3.4 GHz AMD A10 PC, in C++.
- **Time limits:** 240 s below 50 customers, 1,800 s below 200, and 3,600 s above.
- **Examples:**
  - The largest Shanghai instance, Sha15 (200 nodes), takes 71 trucks with optional splitting, at distance 4,795.4.
  - B-Y1 drops from 50 trucks to 37 with optional splitting.
- With optional splitting, the B-Y totals improve by 19% in trucks and 8.5% in distance, compared with forced splitting.

### The files
The zip's SHA-256 matches the one Mendeley publishes. It holds 15 Shanghai and 20 B-Y instance files, a readme, and a spreadsheet with every published run. Each instance file has:
- a header: customers, a vehicle number, box types and boxes;
- the truck: weight limit in kg, then height, width and length in cm;
- per customer: its box types, as height, width, length, count, fragility (0 or 1) and weight in kg;
- **a list of distances between every pair of sites. There are no coordinates.**

Two cross-checks pass:
- **Instances:** all 35 files have exactly the customer and box counts in the paper's Tables 4 and 7, and every pair of sites has a distance.
- **Results:** the best of the ten published runs per instance matches the paper's Tables 5 and 8 exactly (for example Sha15: 71 trucks and 4,795.4; B-Y1: 37 trucks and 2,081.6).

Further details:
- **Weights:** Shanghai boxes all weigh 1 kg, so weight never binds there. (5a said it can bind in the B-Y set; 5c measured that it doesn't, see below.)
- **Fragile boxes:** 2% to 18% of boxes per B-Y instance, and up to 7% in the Shanghai set.

### What this means for the plan
1. **The packer needs all five rules,** plus the 2-orientation limit, before any comparison is fair.
2. **The goal changes to trucks first, then distance,** for the GA, the clean-up and the network's reward.
3. **Problems are 10 to 100 times larger in boxes:** 25 to 70 boxes per customer on average, and up to 270. The network was built for at most 30 boxes per customer and 50 customers. It needs a new way to describe a customer's boxes, and training at larger sizes, before it can try these instances.
4. **Real road distances are already part of the Shanghai set,** so the "road distances" rule is partly met by the benchmark itself.
5. **The files give distances, not coordinates.** Every method here must read distances from a table. The network, which reads coordinates, needs either positions recovered from the distances or a different way to describe the sites.

## 5b. A packer that follows the rules

**Short answer: the rules cost every method 45 to 65% more trucks. The proposed GA, the only method aiming for fewest trucks, uses the fewest; the network beats savings on large orders but not on normal ones.** Every method now loads trucks under the five rules, with the goal of fewest trucks first. With the rules switched off, every earlier result is unchanged: the 1,200 network and savings answers on the three test sets came out the same to the last digit.

### What was built
- **The rules,** as a setting carried by each problem (`Rules` in `routing3l/packer.py`):
  - **C1 weight:** a truck's limit;
  - **C2 unloading order:** each stop's boxes slide out of the rear door without moving anyone else's;
  - **C3 upright:** 2 orientations, not 6;
  - **C4 support:** at least 75% of the base;
  - **C5 fragility.**
- **An independent checker** (`validate_rules`) tests all five on every final truck.
- **Stop-by-stop packing.** The last stop is loaded first. Every method checks routes the same way (`solution.loads`): savings, 2-opt, splitting, both GAs and the network's loading check.
- **Weights and fragile boxes for our problems** (`instances.make_realistic`):
  - each customer's goods weigh 125–375 kg per m³;
  - about one box in five is fragile;
  - a truck may carry 3,500 kg.

  The same 300 test problems are reused.
- **Direct trips** (`solution.direct_trips`). An order the packer can't load into one empty truck first goes out in full trucks, until the rest fits. This is Bortfeldt and Yi's own way of handling big orders.
- **The goal "fewest trucks, then distance"** in the proposed GA. Savings and the network don't use a goal; they are compared by trucks first, then distance.

### The first packer was too weak
- **First attempt:** the existing "guillotine" packer with the rules added. It splits free space into boxes, so a box can only stand on one box at least as large as itself.
- **What upright did to it:** keeping boxes upright doubled the trucks. Savings on 10 problems of each kind, rules switched on one at a time:

  | Rules | 20 customers, normal orders | 20 customers, large orders |
  |---|---|---|
  | None | 2.2 trucks, 41% full | 8.0 trucks, 61% full |
  | Upright only | 4.0 trucks, 23% full | 15.4 trucks, 32% full |
  | Unloading order only | 2.3 trucks, 39% full | 8.6 trucks, 57% full |
  | All five | 4.7 trucks, 19% full | 17.4 trucks, 28% full |

- **The second packer:** extreme points with deepest-bottom-left fill (Crainic, Perboli and Tadei, 2008), the usual packer in this literature.
  - Candidate spots are the corners of placed boxes, slid back against walls and boxes.
  - A box may rest across **several** boxes, as long as 75% of its base is supported.

| Measure | Guillotine | Extreme points |
|---|---|---|
| Large orders that fit an empty truck alone (of 600) | 455 | 581 |
| All rules, 20 customers, normal orders (savings, 10 problems) | 4.7 trucks, 19% full | 3.2 trucks, 28% full |
| All rules, 20 customers, large orders | 17.4 trucks, 28% full | 11.8 trucks, 41% full |
| Time per truck of 62–112 boxes, compiled | 0.3 ms | 2.5 ms |

On the published B-Y boxes, packing only (customers in file order, no routing), the extreme-point packer needs 18, 24, 32 and 32 trucks on B-Y2, 4, 6 and 8. The published best is 15, 18, 25 and 26: still 20 to 33% more, down from 33 to 65% with the guillotine packer.

On two Shanghai instances the same check needs fewer trucks than the published best. That check ignores the pickup sites and the routes, so it is not a fair comparison, and it is left for the benchmark (stage 6).

### Results on the test sets
These use the extreme-point packer and the same pipeline as the demo: the method, then 2-opt, moving or splitting orders, then 2-opt again. Each figure is the mean over 100 problems, with splitting allowed.

| Problems | Method | Rules off: trucks | Distance | Rules on: trucks | Distance |
|---|---|---|---|---|---|
| 20 customers, large orders | Network | 7.96 | 10,503 | 11.57 | 14,942 |
| | Savings | 8.27 | 11,095 | 11.85 | 15,325 |
| 20 customers, normal orders | Network | 2.12 | 4,654 | 3.30 | 5,790 |
| | Savings | 2.10 | 4,712 | 3.19 | 5,790 |
| 50 customers, normal orders | Network | 4.44 | 8,152 | 7.33 | 11,241 |
| | Savings | 4.26 | 8,228 | 7.00 | 11,048 |

- **The cost:** the rules add 45 to 65% more trucks, and trucks are 28 to 43% full.
- **Direct trips:** large orders need 0.35 per problem.
- **Network against savings with the rules,** problem by problem, trucks first:
  - **Large orders:** the network uses fewer trucks in 35 problems and more in 9, with 2.3% less distance (sd 4.4%).
  - **Normal orders, 20 customers:** fewer trucks in 9, more in 20.
  - **Normal orders, 50 customers:** fewer trucks in 8, more in 39, with 1.7% more distance (sd 3.6%).
- **Why the network loses on normal orders:** it was trained without the rules; only its loading check knows them. Stage 5d looks at this again.
- **The proposed GA** (200 generations, as in the demo) is the only method that aims for fewest trucks first. With the rules and splitting, it has the fewest trucks in every set:

  | Problems | GA trucks | Distance |
  |---|---|---|
  | 20 customers, large orders | 11.43 | 14,843 |
  | 20 customers, normal orders | 2.91 | 6,037 |
  | 50 customers, normal orders | 6.64 | 12,400 |

  Problem by problem, fewest trucks first and then distance:

  | Problems | GA against the network | GA against savings |
  |---|---|---|
  | 20 customers, large orders | better in 57, worse in 43 | better in 82, worse in 18 |
  | 20 customers, normal orders | better in 49, worse in 50 | better in 48, worse in 51 |
  | 50 customers, normal orders | better in 67, worse in 33 | better in 37, worse in 63 |

  - Where the trucks tie on normal orders, the GA's routes are 4 to 13% longer. It finds fewer trucks but weaker routes, and on 50 customers savings wins overall.
  - With the rules off, the same GA gives 7.87 trucks and 10,947 on large orders. That is close to stage 3, which ran 1,000 generations: 7.85 and 10,905.
  - The GA ran 8 problems at a time; with the rules it took about 9 to 23 s per problem.

### Limits
- Our generator's boxes are random and very mixed, unlike the published sets, which use few box sizes. This makes upright packing harder here than there.
- The extreme-point packer is a heuristic. Bortfeldt and Yi's layer patterns may still pack the published boxes better, as the 20–33% gap suggests.

## 5c. Reading the published instances

### What was built
- **A reader,** `routing3l/published.py`. `load_published("Sha01")` turns one file into a problem in this project's layout:
  - sizes go from cm to mm;
  - each box line ("72 boxes of this size") becomes 72 separate boxes, each with its weight and fragile flag;
  - the distances become a full table;
  - the problem carries the loading rules and the goal "fewest trucks, then distance".
- **The data stays out of the repository.** The licence (CC BY-NC 3.0) doesn't fit this repository's MIT licence. The reader reads the zip you download yourself, from `data/published/` (ignored by git), and checks its fingerprint.
- **Built-in checks:** the reader refuses a file whose box count differs from its header, which lacks a distance for some pair of sites, or which repeats a pair.
- **Published results:** `published_results()` reads the authors' result sheet from the same zip, giving the best and mean of the ten runs per instance.
- **Distances from a table.** Until now every distance was a straight line between two positions. A problem may now carry a table instead, and the two places that measure distance (the route length, and the savings and nearest-customer heuristics) read it from there. Generated problems still use straight lines, computed exactly as before.
- **Positions for code that needs them.** The network reads x, y positions, and the files have none. The reader recovers positions from the table with classical multidimensional scaling (MDS): it finds the 2D points whose straight-line distances come closest to the table. No solver uses them for distance; they only let position-based code run. How the network should see these problems is a question for 5d.
- **A check script,** `scripts/check_published.py`, gives the table below.

Two things the files do differently than expected:
- **One truck type per file.** The Shanghai set uses four trucks (2.5 t at 415×180×175 cm up to 26.46 t at 1202×235×270 cm), but each file uses only one. So the code needs no support for mixed fleets.
- **"Box types" in the header means different things:** distinct sizes in the Shanghai files, and box lines in the B-Y files. The reader accepts either; the box count must match exactly.

### Checks on all 35 instances
Measured with our packer and the Gendreau rules. Here "direct trips" are full trucks sent to one customer whose order doesn't fit one truck (their "shuttle tours"). The truck bounds are the total box volume (or weight) divided by one truck's, rounded up. No solution can use fewer trucks, so a bound above the published best would mean the file was misread.

| Instance | Customers | Boxes | Direct trips: ours (theirs) | Trucks by volume | by weight | Published best | Triangle breaks | MDS error, mean / max |
|---|---|---|---|---|---|---|---|---|
| Sha01 | 5 | 261 | 0 (0) | 2 | 1 | 3 / 562.6 | 3.3% | 11.5% / 52% |
| Sha02 | 8 | 167 | 6 (6) | 6 | 1 | 9 / 2,786.6 | 2.4% | 7.0% / 53% |
| Sha03 | 10 | 73 | 1 (1) | 3 | 1 | 4 / 393.0 | 3.8% | 12.7% / 92% |
| Sha04 | 12 | 204 | 1 (1) | 3 | 1 | 4 / 349.7 | 3.3% | 10.6% / 179% |
| Sha05 | 12 | 228 | 2 (3) | 4 | 1 | 6 / 1,447.6 | 4.9% | 17.7% / 137% |
| Sha06 | 15 | 228 | 4 (4) | 4 | 1 | 8 / 479.6 | 7.7% | 17.8% / 339% |
| Sha07 | 16 | 439 | 7 (8) | 7 | 1 | 12 / 1,694.8 | 4.9% | 27.0% / 371% |
| Sha08 | 18 | 303 | 1 (1) | 6 | 1 | 8 / 352.7 | 4.3% | 30.0% / 351% |
| Sha09 | 27 | 734 | 6 (6) | 8 | 1 | 13 / 928.7 | 5.1% | 23.1% / 1254% |
| Sha10 | 31 | 590 | 7 (4) | 9 | 1 | 14 / 1,590.1 | 5.8% | 24.4% / 488% |
| Sha11 | 46 | 1,549 | 14 (15) | 16 | 1 | 26 / 521.5 | 7.7% | 125.7% / 9626% |
| Sha12 | 35 | 623 | 6 (8) | 10 | 1 | 17 / 2,942.1 | 3.5% | 13.7% / 459% |
| Sha13 | 64 | 1,494 | 11 (9) | 18 | 1 | 27 / 3,097.3 | 12.6% | 78.5% / 4348% |
| Sha14 | 101 | 2,659 | 20 (21) | 26 | 1 | 44 / 1,522.5 | 13.3% | 84.3% / 10342% |
| Sha15 | 200 | 4,776 | 30 (29) | 42 | 1 | 71 / 4,795.4 | 12.5% | 78.7% / 34472% |
| by_01 | 50 | 3,535 | 0 (0) | 26 | 5 | 37 / 2,081.6 | 0.07% | 0.1% / 2% |
| by_02 | 50 | 1,295 | 0 (0) | 10 | 5 | 15 / 1,044.2 | 0.07% | 0.1% / 2% |
| by_03 | 50 | 3,377 | 1 (0) | 26 | 5 | 37 / 2,071.0 | 0.07% | 0.1% / 2% |
| by_04 | 50 | 1,442 | 0 (0) | 11 | 5 | 18 / 1,149.6 | 0.07% | 0.1% / 2% |
| by_05 | 75 | 5,218 | 0 (0) | 38 | 10 | 54 / 2,961.2 | 0.07% | 0.1% / 2% |
| by_06 | 75 | 2,135 | 0 (0) | 17 | 10 | 25 / 1,541.4 | 0.07% | 0.1% / 2% |
| by_07 | 75 | 5,116 | 0 (0) | 40 | 10 | 57 / 3,215.8 | 0.07% | 0.1% / 2% |
| by_08 | 75 | 2,054 | 0 (0) | 16 | 10 | 26 / 1,606.8 | 0.07% | 0.1% / 2% |
| by_09 | 100 | 6,861 | 0 (0) | 51 | 8 | 71 / 4,014.9 | 0.07% | 0.1% / 2% |
| by_10 | 100 | 2,854 | 0 (0) | 22 | 8 | 34 / 2,077.3 | 0.07% | 0.1% / 2% |
| by_11 | 100 | 6,866 | 2 (0) | 53 | 8 | 76 / 4,386.6 | 0.07% | 0.1% / 2% |
| by_12 | 100 | 2,680 | 0 (0) | 21 | 8 | 34 / 2,151.3 | 0.07% | 0.1% / 2% |
| by_13 | 150 | 10,356 | 1 (0) | 77 | 12 | 109 / 6,022.4 | 0.08% | 0.1% / 2% |
| by_14 | 150 | 4,508 | 0 (0) | 32 | 12 | 48 / 2,888.3 | 0.08% | 0.1% / 2% |
| by_15 | 150 | 10,082 | 3 (0) | 79 | 12 | 117 / 6,451.1 | 0.08% | 0.1% / 2% |
| by_16 | 150 | 3,904 | 0 (0) | 31 | 12 | 51 / 3,177.8 | 0.08% | 0.1% / 2% |
| by_17 | 199 | 14,230 | 1 (0) | 103 | 16 | 148 / 8,456.4 | 0.08% | 0.1% / 13% |
| by_18 | 199 | 5,790 | 0 (0) | 41 | 16 | 65 / 3,647.1 | 0.08% | 0.1% / 13% |
| by_19 | 199 | 13,058 | 5 (0) | 102 | 16 | 154 / 9,296.4 | 0.08% | 0.1% / 13% |
| by_20 | 199 | 5,797 | 0 (0) | 45 | 16 | 73 / 4,351.4 | 0.08% | 0.1% / 13% |

What this shows:
- **Every problem has a solution under our rules:** every single box fits an empty truck. Reading all 35 files and checking them takes 4.5 s.
- **The bounds are below the published best everywhere,** so sizes and units are read correctly.
- **Weight never binds, in either set.** The B-Y trucks may carry 140–200 t, and the weight bound (5–16 trucks) is far below the volume bound (26–103 trucks). Only volume and the loading rules decide the trucks.
- **Direct trips:**
  - On Shanghai, our count is close to the authors' (for example 30 against 29 on Sha15).
  - On B-Y, their solutions use none, but our packer needs 1–5 in six instances. So their packer fits some whole orders into one truck that ours can't, another sign of the packing gap found in 5b.
- **Distances:**
  - The B-Y distances behave like straight lines. MDS reproduces them to 0.1% on average; the small breaks come from rounding.
  - The Shanghai road distances often break the triangle inequality: in 2–13% of triples (i, j, k), going from i to k directly is longer than going through j, sometimes by far. So no flat map fits them, and the MDS positions are poor there (mean error 7–126%).
  - The solvers use the table exactly as published, so this doesn't affect their distances. It does mean a network that reads positions would see a distorted Shanghai map.

### Two bugs found and fixed
**Direct trips kept the wrong box order.** The smoke test failed on Sha02: the final check rejected a direct trip. `direct_trips` checked each trip with its boxes sorted largest first, but recorded them in their original order, and our packer's answer can depend on that order. Trips now keep the order that was checked.
- This came from 5b. The 5b runs never hit it: `solve()` would have stopped with an error.
- It changes only the order of boxes inside a trip, not which boxes go, so the 5b numbers stand.
- A test now checks that every direct trip of Sha02 and Sha07 loads in its own recorded order.

**The splitting clean-up could loop forever.** On Sha03, `split_move` (the clean-up that moves part of an order to another truck) kept moving customer 5 back and forth, with no change in distance.
- The cause: it estimates a move as the sum of the insertion costs into the 2 or 3 trucks it plans to use. If the first truck can take the whole order, the move really uses only one. Shanghai's road distances break the triangle inequality, so an insertion can cost *less than nothing* (a detour through a customer that is shorter than the direct road). The estimate then counts a gain from a truck the move never uses.
- The fix: a move is accepted only if the real total distance goes down.
- With straight-line distances no insertion can cost less than nothing, so generated problems never hit this case. The 1,200-answer recheck confirms nothing changed for them.
- A test solves Sha03 with savings.

### Smoke test
Savings with splitting, through `solve()`, on the three smallest Shanghai instances and one 50-customer B-Y instance. These numbers come from one run each, at very different time budgets from the authors' (they ran up to 240 s per instance), so they are a check that the pipeline works, not a result.

| Instance | Savings: trucks / distance | Direct trips | Fill | Time | Published best |
|---|---|---|---|---|---|
| Sha01 | 3 / 562.6 | 0 | 55% | 1.4 s (includes compiling) | 3 / 562.6 |
| Sha02 | 9 / 2,785.1 | 6 | 59% | 0.06 s | 9 / 2,786.6 |
| Sha03 | 4 / 401.5 | 1 | 54% | 0.02 s | 4 / 393.0 |
| by_02 | 15 / 1,029.6 | 0 | 63% | 9.4 s | 15 / 1,044.2 |

- Every truck passes the independent check of all five rules.
- **Two results look too good, so they need checking before anything is claimed.** On Sha02 and by_02, plain savings matches the published trucks with a slightly *shorter* distance than the best published run. In 5b, packing by_02 without any routing needed 18 trucks against their 15. A simple method beating a tuned published one more likely means our rules are looser than theirs somewhere (for example how LIFO or support is defined), or that distances are counted differently. Stage 6 must check this against the paper before any comparison.
- **Time:** at 50 customers and 1,295 boxes, savings takes about 9 s: 1.4 s to build the routes, 5.7 s for the splitting clean-up, 2.2 s for the final check. The largest instances (199 customers, up to 14,230 boxes) will take much longer; stage 6 will measure that first.

### Checks
- All tests pass, 259 in total: 17 are new, for the reader, the distance table and both fixes. The 8 that need the real data are skipped without it.
- Generated problems are unchanged: re-solving the 1,200 saved network and savings answers, after both fixes, gives the same results (1,200 of 1,200, largest difference 0).

## 5d. The network under the rules

**Short answer: with the rules on and splitting allowed, the network now uses fewer trucks than savings on average in all three test sets. The proposed GA still uses fewer on normal orders. The gain came from choosing among the network's plans more sensibly, not from training: two 30-minute training runs did not beat the old network.**

### What was built
- **Any truck and any distance table.** The network used to assume one truck size and straight-line distances. Box sizes are now measured against each problem's own truck, and distances come from the problem's table when it has one. Problems without a table give exactly the same answers as before.
- **Fewest trucks first.** The network makes one plan from every starting customer. It used to keep the shortest. When a problem asks for fewest trucks, it now keeps the plan with the fewest trucks, then the shortest of those.
- **Always the network that can split.** Of the saved networks used here, only `route_L20_split_1h` can split an order between trucks. With the rules on, trucks are only 29 to 43% full, and part of an order can use some of that space. So with trucks first and splitting allowed, every problem uses that network, even though it was trained on large orders. This was chosen on new problems, not on the test sets.
- **A faster packer.** Two changes make the loading check about 4 times faster on training problems:
  - it remembers where a kind of box can never go, and skips repeated loading orders. This never changes a placement;
  - when splitting an order, once a box is refused, its identical copies are not tried again. This *can* change an answer. It changed none of the test-set answers re-run (1,200 with the rules off, 1,200 from the network and savings with them on, and a sample of 36 from the GA), but on by_02 savings went from 1,029.6 to 1,024.0 with the same 15 trucks. The table in 5c shows the older number.
- **Training options:** the rules, orders shaped like the published ones (a few box sizes, many copies), the trucks-first goal, a weight for distance, and a limit on boxes per problem.
- **A bug from 5b, fixed.** The packer could slide a fragile box into a gap *under* a sturdy box already in place, which breaks rule C5. A test now covers it. Re-solving the 1,200 network and savings answers with the rules on gave the same results.

### Results on the test sets
Rules on, 100 problems per set, the same pipeline as 5b. The savings and GA rows are the 5b ones. "±" is a 95% interval of the difference, problem by problem.

**With splitting** (mean trucks / distance):

| Problems | Network in 5b | Network now | Savings | Proposed GA |
|---|---|---|---|---|
| 20 customers, large orders | 11.57 / 14,942 | 11.47 / 15,085 | 11.85 / 15,325 | 11.43 / 14,843 |
| 20 customers, normal orders | 3.30 / 5,790 | 3.10 / 5,905 | 3.19 / 5,790 | 2.91 / 6,037 |
| 50 customers, normal orders | 7.33 / 11,241 | 6.87 / 11,364 | 7.00 / 11,048 | 6.64 / 12,400 |

| Problems | Against savings: trucks | Distance | Better / worse | Against the GA: trucks | Distance | Better / worse |
|---|---|---|---|---|---|---|
| 20 customers, large orders | −0.38 ± 0.12 | −1.3 ± 1.0% | 67 / 33 | +0.04 ± 0.11 | +1.8 ± 1.0% | 44 / 56 |
| 20 customers, normal orders | −0.09 ± 0.08 | +2.3 ± 1.4% | 45 / 54 | +0.19 ± 0.08 | −1.8 ± 1.6% | 43 / 54 |
| 50 customers, normal orders | −0.13 ± 0.11 | +3.0 ± 1.1% | 44 / 56 | +0.23 ± 0.11 | −8.2 ± 1.3% | 64 / 36 |

"Better / worse" compares each problem by trucks first, then distance; the rest are the same answer.

- **Large orders:** the network beats savings on both trucks and distance. Against the GA, trucks are level and its routes are 1.8% longer.
- **Normal orders against savings: a mixed result.** At 50 customers the network uses fewer trucks in 24 problems and more in 11, so its average is lower. But the trucks tie in the other 65, and there savings has the shorter route in 45. At 20 customers it is the same story: 14 fewer, 5 more, 81 ties, and savings is shorter in 49 of them. That is why savings wins slightly more problems.
- **Normal orders against the GA:** the GA uses fewer trucks. At 50 customers it uses fewer in 31 problems and more in 8, but its routes are much longer: the network drives 8.2% less overall, and where trucks tie it is shorter in 56 of 61. That is how it wins 64 problems while using more trucks on average.

**Without splitting,** only the choice of plan changed, and it barely helps:

| Problems | Network in 5b | Network now | Savings | Proposed GA |
|---|---|---|---|---|
| 20 customers, large orders | 14.45 / 16,429 | 14.45 / 16,425 | 14.52 / 16,514 | 13.42 / 16,072 |
| 20 customers, normal orders | 3.35 / 5,806 | 3.28 / 5,822 | 3.23 / 5,817 | 2.91 / 6,029 |
| 50 customers, normal orders | 7.53 / 11,414 | 7.51 / 11,471 | 7.16 / 11,147 | 6.67 / 13,080 |

Here the GA clearly uses the fewest trucks, and at 50 customers the network needs 0.35 ± 0.13 more than savings.

### Training that did not help
**The limit is the packer, not the network.** One 50-customer problem with published-like orders can hold thousands of boxes, and training packs trucks for 50 plans of it at every step. A full-size step was estimated at over 8 minutes before the speed-up. So the trials used problems of at most 400 boxes, 16 at a time.

Both runs started from `route_L20_split_1h` and trained for 30 minutes with the rules, splitting and trucks first. In the second, distance counted 10 times as much. This table uses 64 new problems of each kind and shows results after the clean-up:

| Problems | Savings | Old network, fewest-trucks plan | Trained | Trained, distance × 10 |
|---|---|---|---|---|
| 50 customers, published-like orders | 9.08 / 13,061 | 8.94 / 13,440 | 8.98 / 13,955 | 9.11 / 13,603 |
| 50 customers, normal orders | 6.91 / 10,946 | 6.72 / 11,439 | 6.80 / 11,623 | 6.75 / 11,312 |
| 20 customers, large orders | 11.22 / 14,742 | 10.98 / 14,512 | 10.72 / 15,448 | 10.70 / 15,441 |

- On its own, the first trained network did use fewer trucks on the published-like problems (−0.31 ± 0.13), but its routes were longer. After the clean-up, which every method gets, that gain was gone.
- Only on large orders do the trained networks save trucks (about 0.3), for 7% more distance. Neither is used.
- **These runs were short:** 262 and 145 steps, against 8,257 for the original 50-customer network. They show that a short run doesn't help, not that training can't.
- The second run was also slower per step, for a reason I didn't find, so the two aren't a clean comparison.
- **The fit helper** (a tiny network that guesses whether boxes fit) was retrained on loads that follow the rules. On normal orders its accuracy rose from 55.8% to 91.9%. On the published loads it is about as good as the old one (81.8% against 81.4% on Shanghai, 96.3% against 97.3% on B-Y). Only training uses it.

### Time on the published problems
This is a cost check for stage 6, not a benchmark: 11 of the 35 problems, the network with splitting on the processor (`scripts/time_published.py`; rows in `results/published_time.jsonl`). Compiling is not counted.

| Instance | Customers | Boxes | Network | Clean-up | Final check | Total |
|---|---|---|---|---|---|---|
| Sha01, Sha04, Sha08 | 5–18 | 204–303 | up to 0.4 s | up to 0.2 s | up to 0.9 s | 0.3–1.2 s |
| Sha10 | 31 | 590 | 2.1 s | 0.2 s | 1.2 s | 3.5 s |
| Sha11 | 46 | 1,549 | 4.7 s | 34.6 s | 3.4 s | 43 s |
| Sha13 | 64 | 1,494 | 8.7 s | 4.2 s | 5.0 s | 18 s |
| by_02 (range of 4 runs) | 50 | 1,295 | 3.0–5.4 s | 2.2–5.4 s | 2.9–7.7 s | 8–17 s |
| by_01 | 50 | 3,535 | 21.6 s | 44.4 s | 5.7 s | 72 s |
| by_06 | 75 | 2,135 | 6.9 s | 4.6 s | 4.8 s | 16 s |
| by_10 | 100 | 2,854 | 44.2 s | 25.9 s | 11.8 s | 82 s |
| by_18 | 199 | 5,790 | 132.7 s | 72.3 s | 14.8 s | 220 s |

- **It works at every size tried,** up to 199 customers, with no truck breaking a rule in our checker. The largest problem, by_17 with 14,230 boxes, was not run.
- **These times are rough.** The same work on this laptop varied by up to 3 times between runs, for a reason I didn't find. For by_10, the clean-up took 25.9 s in one run and 9.1 s in another, and an earlier run did not finish in 2 minutes.
- **A graphics card doesn't clearly help.** In three alternating runs on by_02, the network took 3.0–5.4 s on the processor and 3.0–4.6 s on the graphics card. Most of the work is packing, which runs on the processor either way.
- **Memory** is not a limit for solving (0.03 GB on the graphics card at 100 customers). For *training* it is: the 6 GB card holds 8 problems of 100 customers at a time, or 2 of 200.

### Results that look too good
On four of these 11 problems the network uses **fewer trucks than the best published result**:

| Instance | Network: trucks / distance | Published best |
|---|---|---|
| Sha08 | 7 / 338.8 | 8 / 352.7 |
| by_01 | 36 / 1,995.3 | 37 / 2,081.6 |
| by_10 | 33 / 2,124.0 | 34 / 2,077.3 |
| by_18 | 61 / 3,665.4 | 65 / 3,647.1 |

**This is not a claim that the network beats the published method.** It was never trained on such problems, and plain savings also looked too good on two instances in 5c. The likelier explanation is that our problem is easier than theirs somewhere: a looser reading of a rule, or freer splitting. Our checker can't show this, because it tests the rules as *we* read them. Settling it is the first job of stage 6, before any comparison. (Settled there: the answers are valid, and most of the lead comes from freer splitting. See [stage6.md](stage6.md).) On the other seven, the network ties on trucks in five (Sha01, Sha04, Sha11, Sha13, by_06) and needs one more in two (Sha10, by_02).

### Checks
- All 277 tests pass.
- With the rules off, all 1,200 saved network and savings answers come out the same.
- With the rules on, the 600 savings answers and a sample of 36 GA answers (12 per set) come out the same, so the 5b rows are still a fair comparison. The network's 600 new answers are in `results/test_rules_5d.jsonl`.
