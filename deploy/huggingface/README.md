---
title: Neural routing with 3D loading
emoji: 🚚
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.19.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Delivery routes where every truck's boxes must really fit
---

# Neural routing with 3D loading

Trucks leave one depot to deliver boxes. Every truck's boxes must fit inside it, and the trucks together should drive as little as possible. A neural network plans the routes; a classical method (savings) and a genetic algorithm try the same problem. One packer loads every truck.

Two demos run here:

- **Neural routing** (`/`): pick or upload a problem, compare the methods, follow each truck's route on the map, and watch its boxes load in 3D. The API is described at `/api/docs`. Code, training and reports: [neural-3l-sdvrp](https://github.com/KanuTomer/neural-3l-sdvrp), release [v0.13.0](https://github.com/KanuTomer/neural-3l-sdvrp/releases/tag/v0.13.0).
- **GA truck loading** (`/ga/`): the dissertation's demo of the proposed genetic algorithm on its own datasets and trucks. Code: [GA-based-Truck-Loading](https://github.com/KanuTomer/GA-based-Truck-Loading).

The two demos use different packers, so their numbers are not compared with each other. The Space downloads both from GitHub at fixed commits when it starts.
