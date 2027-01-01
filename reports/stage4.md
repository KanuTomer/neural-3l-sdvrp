# Stage 4 report: a demo app, an API and Docker

**Short answer: anyone can now try the methods on a problem of their own choosing, in a browser or through an API, from one Docker image that needs no GPU.** The demo gives exactly the routes reported in stage 3: all 600 network answers on the test sets were the same on Windows and in the Linux container.

No network was trained and no result was re-tuned in this stage.

## 1. What a visitor can do
- **Pick a problem:** 20 customers with large orders, 20 or 50 with normal orders, by number or at random. Or upload a file with 2 to 50 customers for this project's truck. Sample problems come from a range of seeds that no training, development or test run used.
- **Compare methods:** the neural network, savings and the proposed model (GA), with or without splitting, and 10 to 1,000 GA generations (after stage 7, a search time of 1 to 10 seconds per method took their place, in the API too). Baseline C is left out of the demo at my request; the reports still include it.
- **See the results:** a scoreboard with each method's distance, trucks, split orders and time, beside its average over the 100 test problems of that kind. One problem proves little, so the averages are always shown, including where the network does worse. Each answer can then be followed on the route map.
- **Look inside the trucks:** a 3D view of every truck, with each customer's boxes picked out and the loading order shown box by box.

The network trained on the most similar problems is chosen automatically. When a problem differs from its training (another number of customers, or orders of an unusual size), the page says so.

## 2. The API
| Endpoint | What it does |
|---|---|
| `GET /api/health` | Whether the server is up, and its version |
| `GET /api/methods` | The three methods |
| `GET /api/problems/{kind}/{number}` | A sample problem, in the layout `/api/solve` accepts |
| `POST /api/solve` | Solve a problem with one method; the answer has every route and where each box sits |

Limits: at most 2 MB per request, 1 to 1,000 generations, and two solves at a time; others wait up to 30 seconds, then get "busy". A problem that breaks a rule gets an error that says which rule. The app and the API run on one server, and FastAPI publishes the API's description at `/api/docs`.

## 3. How it was checked
- **Same answers as the reports.** The demo calls one shared function, `routing3l/solve.py`. On Windows, without the GPU, it gave the stage 3 routes for all 1,200 network and savings answers on the three test sets (with and without splitting) and for 28 of 28 GA runs at 1,000 generations. In the Linux container, all 600 network answers matched as well.
- **Every truck is loaded by the original packer** before an answer is shown. An answer with a truck that can't be loaded is an error, never a result.
- **Tests:** 130 pass on Windows and in the container (62 for the demo, the API and the shared function).
- **By eye:** the app was checked in a browser in light and dark mode and at phone width, including an uploaded file.
- **Uploaded files can't add code to the page:** names in a file are only ever shown as text, which a test checks.

## 4. Speed without a GPU
Medians on the same laptop, solving and clean-up, with splitting allowed:

| | Windows, 20 customers, large orders | Windows, 50 customers, normal orders | Linux container, the same two |
|---|---|---|---|
| Network | 0.18 s | 0.27 s | 0.11 s, 0.15 s |
| Savings | 0.04 s | 0.03 s | not measured |

The proposed model took 3 to 5 seconds at 200 generations on single problems on Windows, and 5.1 s on one problem in the container.

The stage 3 report said the network "also needs a GPU" to solve problems. That was wrong: only training used the GPU. It is corrected there.

## 5. Limits
- **The 3D view loads Three.js and the fonts from the internet,** so it doesn't work offline. The routes, the scoreboard and the API do.
- **The image is 2.1 GB,** mostly PyTorch, even without its GPU parts.
- **The app and the API queue separately,** two solves each, so at worst four run together.
- **Its behaviour under many visitors is untested.** It runs online on one free CPU of a Hugging Face Space (see below).

## 6. Version 0.6.0: online, and easier to read
- **Online.** The demo runs on a free [Hugging Face Space](https://adeadkid-3l-sdvrp-demo.hf.space), beside the dissertation's own [GA demo](https://adeadkid-3l-sdvrp-demo.hf.space/ga/). The two use different packers and are not compared with each other.
- **Sample problems keep the depot near the middle of the map** (300 to 700 on both axes). They come from the same generator as before; only seeds whose depot lands there are used. With the depot at an edge, every route was a long spoke from that edge, which made the maps hard to read. Uploaded problems are unchanged, and the test averages beside each answer still come from the 100 test problems.
- **The route explorer replaces the three small maps.** It shows one method's answer at a time on a large map. Picking a truck numbers its stops and fades the other routes, and the 3D view then loads that truck: the boxes fly in one by one, in the order the packer placed them, as in the GA demo.
- **The look follows the GA demo:** a dark hero and stage, teal, amber and coral, and its fonts.
- No network was trained and no result changed.

## 7. Version 0.12.0: many plans in a fixed time
[Stage 7](stage7.md) found that cleaning up many plans and keeping the best beats cleaning up one. The demo and the API now do that. Every method gets the same time, 5 seconds unless you choose another (at most 10). In the demo this replaces the GA's number of generations, and in the API `seconds` replaces `generations`.

- **Network:** its usual plans first, then rounds in which it picks stops at random by its own probabilities.
- **Savings:** its usual plan first, then plans made with randomly changed savings values.
- **GA:** 75% of the time for the search, which restarts when it gets stuck, and the rest to clean up its best plans. Here it scores plans by distance alone. The dissertation's own score also rewards evenly filled trucks, which gave longer routes on two of three sets of 10 development problems, and about the same on the third.
- **The page opens with a 1-second search per method,** so that nobody waits 15 seconds for the first picture.
- **Searches take turns.** In a first version three requests at once slowed each other down: the network's 5 seconds became 10, and its answer got worse. Now each search gets its full time, and the others wait.

**The test.** The same 300 test problems as in stages 2 and 3, the same call as the demo, 5 seconds per method, and one processor thread per run (each run got at least 97% of it). "One plan" is the earlier final test, which the demo showed as its test average until now; there the GA ran for 1,000 generations. Each cell is average distance / trucks, and ± is a 95% interval:

| Orders may be split | | One plan | 5 seconds | Change in distance | Shorter / same / longer |
|---|---|---|---|---|---|
| 20 customers, large orders | Network | 10,503 / 7.96 | **10,244** / 7.75 | −2.4 ± 0.4% | 93 / 7 / 0 |
| | Savings | 11,095 / 8.27 | 10,535 / 7.90 | −4.9 ± 0.6% | 99 / 1 / 0 |
| | GA | 10,905 / 7.85 | 10,616 / 8.06 | −2.6 ± 0.7% | 79 / 1 / 20 |
| 20 customers, normal orders | Network | 4,654 / 2.12 | 4,600 / 2.03 | −1.1 ± 0.4% | 53 / 47 / 0 |
| | Savings | 4,712 / 2.10 | **4,582** / 2.00 | −2.6 ± 0.6% | 69 / 31 / 0 |
| | GA | 4,815 / 1.99 | 4,616 / 2.05 | −3.9 ± 0.9% | 76 / 19 / 5 |
| 50 customers, normal orders | Network | 8,152 / 4.44 | 7,929 / 4.17 | −2.6 ± 0.5% | 87 / 13 / 0 |
| | Savings | 8,228 / 4.26 | **7,915** / 4.05 | −3.7 ± 0.6% | 90 / 10 / 0 |
| | GA | 8,878 / 4.02 | 8,563 / 4.28 | −3.3 ± 1.1% | 71 / 0 / 29 |

| Whole orders | | One plan | 5 seconds | Change in distance | Shorter / same / longer |
|---|---|---|---|---|---|
| 20 customers, large orders | Network | 11,633 / 9.38 | 11,327 / 9.07 | −2.5 ± 0.4% | 89 / 11 / 0 |
| | Savings | 11,803 / 9.59 | **11,236** / 8.90 | −4.6 ± 0.6% | 98 / 2 / 0 |
| | GA | 11,565 / 8.64 | 11,252 / 8.92 | −2.7 ± 0.5% | 83 / 15 / 2 |
| 20 customers, normal orders | Network | 4,654 / 2.12 | 4,600 / 2.02 | −1.1 ± 0.3% | 53 / 47 / 0 |
| | Savings | 4,712 / 2.10 | **4,582** / 2.00 | −2.6 ± 0.6% | 69 / 31 / 0 |
| | GA | 4,782 / 2.00 | 4,604 / 2.01 | −3.6 ± 0.8% | 71 / 24 / 5 |
| 50 customers, normal orders | Network | 8,165 / 4.44 | 7,951 / 4.18 | −2.5 ± 0.5% | 84 / 16 / 0 |
| | Savings | 8,242 / 4.29 | **7,926** / 4.10 | −3.7 ± 0.6% | 88 / 12 / 0 |
| | GA | 8,956 / 4.03 | 8,700 / 4.31 | −2.7 ± 1.2% | 71 / 0 / 29 |

- **The network wins one case of six:** large orders that may be split, where it is 2.6 ± 0.5% shorter than savings and 3.4 ± 0.5% shorter than the GA.
- **Elsewhere savings has the shortest average.** With splitting, the network is 0.4 ± 0.4% longer on 20 normal orders, and level on 50 (0.2 ± 0.4% longer). On large whole orders it is last of the three, 0.8 ± 0.2% longer than savings. With one plan each it was ahead of savings in all six cases.
- **The network and savings never got worse,** because their first plan is the old one. The GA did get worse on 2 to 29 of the 100 problems per case: it works differently here, and on the larger problems its search is shorter than 1,000 generations took.
- **The GA now uses more trucks than before** in all six cases, because it aims only for distance. It used to have the fewest trucks in all six; now savings does in five.
- **The online demo will gain less.** Its server is roughly 2 to 4 times slower than this laptop, so fewer plans fit in the same time.

`python scripts/run_demo_test.py --report-only` prints these numbers from the saved runs.

## 8. Version 0.13.0: a switch for the loading rules
The page has a checkbox, "Realistic loading rules", and the API a field, `rules`. Both are off unless you turn them on. They add the five rules of [stage 5](stage5.md): at most 3,500 kg per truck, unloading order, upright boxes, 75% support from below, and only fragile boxes on fragile ones. With the rules, the best answer is the one with the fewest trucks, and distance decides between equals. Without them, every answer is the same as before.

- **Sample problems** keep their customers and boxes and get weights and fragile boxes.
- **Your own files** may give each box a `weight` in kg and `fragile`. Without them a box counts as 0 kg and not fragile, and the page says so. An order may be too big for one truck; full trucks then go to that customer first.
- **The 3D view** stripes fragile boxes and shows each truck's weight.
- **Limits with the rules:** at most 500 boxes, and at most 200 that could share one truck by volume. Under the rules the time grows steeply with the boxes in one truck: a file with 1,500 tiny boxes took 2 minutes for one method. Near the limits the slowest run took 19 seconds instead of 5. All 9,000 sample problems tried are within the limits.

**The test.** The same 300 problems and 5 seconds per method as in section 7, one processor thread per run (each run got at least 95% of it). The longest search took 5.63 s. 360 of the 1,800 answers, 20 from each case, were loaded again by the original packer and checked against every rule; all passed. Each cell is average trucks / distance. "Against the network" counts the problems on which the method was better / the same / worse than the network, by trucks and then distance:

| Orders may be split | | Without rules | With rules | Against the network |
|---|---|---|---|---|
| 20 customers, large orders | Network | 7.75 / 10,244 | **11.12** / 14,760 | |
| | Savings | 7.90 / 10,535 | 11.29 / 14,956 | 30 / 0 / 70 |
| | GA | 8.06 / 10,616 | 11.60 / 15,786 | 8 / 0 / 92 |
| 20 customers, normal orders | Network | 2.03 / 4,600 | 2.84 / 5,461 | |
| | Savings | 2.00 / 4,582 | **2.71** / 5,437 | 58 / 19 / 23 |
| | GA | 2.05 / 4,616 | 2.83 / 5,765 | 14 / 8 / 78 |
| 50 customers, normal orders | Network | 4.17 / 7,929 | 6.29 / 10,835 | |
| | Savings | 4.05 / 7,915 | **6.17** / 10,946 | 48 / 0 / 52 |
| | GA | 4.28 / 8,563 | 6.32 / 12,341 | 14 / 0 / 86 |

| Whole orders | | Without rules | With rules | Against the network |
|---|---|---|---|---|
| 20 customers, large orders | Network | 9.07 / 11,327 | 13.87 / 16,055 | |
| | Savings | 8.90 / 11,236 | 13.74 / 16,165 | 41 / 18 / 41 |
| | GA | 8.92 / 11,252 | **13.30** / 15,989 | 82 / 14 / 4 |
| 20 customers, normal orders | Network | 2.02 / 4,600 | 2.95 / 5,487 | |
| | Savings | 2.00 / 4,582 | **2.72** / 5,466 | 66 / 25 / 9 |
| | GA | 2.01 / 4,604 | 2.86 / 5,747 | 23 / 10 / 67 |
| 50 customers, normal orders | Network | 4.18 / 7,951 | 6.83 / 10,894 | |
| | Savings | 4.10 / 7,926 | **6.37** / 11,098 | 68 / 0 / 32 |
| | GA | 4.31 / 8,700 | 6.48 / 12,272 | 39 / 0 / 61 |

- **The rules are expensive.** The averages rise by 36–63% in trucks and 19–49% in distance.
- **The network wins one case of six,** the same one as without the rules: large orders that may be split. It uses 0.17 ± 0.10 fewer trucks per problem than savings, and 0.48 ± 0.11 fewer than the GA.
- **Savings uses the fewest trucks in all four cases with normal orders.** With splitting, the network needs 0.13 ± 0.07 more trucks with 20 customers and 0.12 ± 0.10 more with 50. With 50 it is still better on 52 problems of 100, 45 of them with the same number of trucks and a shorter distance.
- **The GA wins on large whole orders,** with 0.57 ± 0.11 fewer trucks than the network and 0.44 ± 0.12 fewer than savings. Elsewhere its routes are the longest.
- **The network is weakest on whole orders with 50 customers:** 0.46 ± 0.11 more trucks than savings, though its routes are 1.6 ± 0.9% shorter.
- **The network used is not trained on normal orders.** With the rules and splitting, the demo always uses the one trained on large orders, because it can fill a truck with part of an order, and the page says that the problem differs from its training.

`python scripts/run_demo_test.py --rules --report-only` prints these numbers from the saved runs.
