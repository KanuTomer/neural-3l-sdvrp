# Stage 4 report: a demo app, an API and Docker

**Short answer: anyone can now try the methods on a problem of their own choosing, in a browser or through an API, from one Docker image that needs no GPU.** The demo gives exactly the routes reported in stage 3: all 600 network answers on the test sets were the same on Windows and in the Linux container.

No network was trained and no result was re-tuned in this stage.

## 1. What a visitor can do
- **Pick a problem:** 20 customers with large orders, 20 or 50 with normal orders, by number or at random. Or upload a file with 2 to 50 customers for this project's truck. Sample problems come from a range of seeds that no training, development or test run used.
- **Compare methods:** the neural network, savings and the proposed model (GA), with or without splitting, and 10 to 1,000 GA generations. Baseline C is left out of the demo at my request; the reports still include it.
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
