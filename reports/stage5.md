# Stage 5 report: realistic loading and the published benchmark (in progress: 5a and 5b)

**Short answer so far: the published problem is much harder than ours in five ways, and our network cannot take its problems without changes.** The rules below come from Bortfeldt and Yi's working paper, which appeared in EJOR 282(2), 2020. This part changed no code.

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
- **Weights:** Shanghai boxes all weigh 1 kg, so weight never binds there. In the B-Y set it can.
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
- **Why the network loses on normal orders:** it was trained without the rules; only its loading check knows them. Retraining it under the rules is stage 5d.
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
