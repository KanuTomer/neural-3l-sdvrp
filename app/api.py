"""The API, with the demo app on the same server (stage 4).

    python -m app.api                    then open http://127.0.0.1:7860 (app) or /api/docs (API)
    python -m app.api --host 0.0.0.0     to accept connections from other computers, as in Docker

  GET  /api/health                     the server is up, and its version
  GET  /api/methods                    the methods and how they are run
  GET  /api/problems/{kind}/{number}   a sample problem, in the layout /api/solve accepts
  POST /api/solve                      solve a problem with one method

All solving is done by routing3l/solve.py, the same as in the app.
"""
from __future__ import annotations

import argparse
import threading
from contextlib import asynccontextmanager
from typing import Any, Literal

import gradio as gr
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app import ui
from app.pictures import CSS, FONTS, THEME
from routing3l import __version__
from routing3l.solve import (KINDS, MAX_BOXES, MAX_CUSTOMERS, MAX_SEARCH, METHODS, SAMPLES, SEARCH, check_problem,
                             sample_problem, solve, warm_up)

MAX_BODY = ui.MAX_FILE  # bytes in one request
SOLVING_AT_ONCE, WAIT = 2, 30.0  # requests handled together (their searches take turns); seconds a request waits to be one of them
_turns = threading.BoundedSemaphore(SOLVING_AT_ONCE)


class SolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt or old field ("generations") gets an error, not silence
    problem: dict[str, Any] = Field(description=f"A depot and 2 to {MAX_CUSTOMERS} customers with up to {MAX_BOXES} boxes each, "
                                                "in the layout GET /api/problems/{kind}/{number} returns.")
    method: Literal[tuple(METHODS)] = "network"
    split: bool = Field(True, description="May an order be divided between trucks?")
    rules: bool = Field(False, description='Use the realistic loading rules: at most 3,500 kg per truck, unloading order, '
                                           'upright boxes, 75% support from below, and only fragile boxes on fragile ones. The '
                                           'goal is then fewest trucks, then distance. A box may have a "weight" in kg and '
                                           '"fragile" (true or false); without them it counts as 0 kg and not fragile.')
    seconds: float = Field(SEARCH, gt=0, le=MAX_SEARCH, description="How long to search. Every method makes many plans in "
                                                                    "this time and returns the best one.")


class Stop(BaseModel):
    customer: int
    boxes: list[str]
    whole_order: bool


class Box(BaseModel):
    box_id: str
    customer: int
    x: float = Field(description="mm from the front of the truck")
    y: float = Field(description="mm from the left side")
    z: float = Field(description="mm from the floor")
    l: float
    w: float
    h: float


class Truck(BaseModel):
    distance: float
    fill: float = Field(description="Share of the truck's volume taken by boxes")
    stops: list[Stop]
    boxes: list[Box] = Field(description="Where the packer put each box, in the order it placed them")


class Answer(BaseModel):
    problem: str
    method: str
    split: bool
    gens: int | None = Field(description="Generations the genetic algorithm started")
    network: str | None = Field(description="The trained network that was used, if any")
    notes: list[str] = Field(description="Missing weights, unused rules, and ways in which this problem "
                                         "differs from the network's training problems")
    seconds: float = Field(description="Time to solve, without the final check")
    total_distance: float
    trucks: int
    mean_fill: float
    split_customers: int = Field(description="Customers whose order is divided between trucks")
    extra_stops: int
    routes: list[Truck]


@asynccontextmanager
async def lifespan(_: FastAPI):
    warm_up()  # so that the first request isn't slow
    yield


api = FastAPI(title="Neural routing with 3D loading", version=__version__, lifespan=lifespan,
              description="Delivery routes where every truck's boxes must fit, from a neural network, a classical "
                          "method or a genetic algorithm. Code and reports: https://github.com/KanuTomer/neural-3l-sdvrp",
              docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")


@api.middleware("http")
async def limit_size(request: Request, call_next):
    """Refuse large requests before reading them. A request that doesn't say its size is refused too."""
    if request.url.path.startswith("/api/") and request.method == "POST":
        size = request.headers.get("content-length")
        if size is None or not size.isdigit() or int(size) > MAX_BODY:
            return JSONResponse({"detail": f"Send at most {MAX_BODY:,} bytes, with a Content-Length header"}, status_code=413)
    return await call_next(request)


@api.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@api.get("/api/methods")
def methods() -> list[dict[str, Any]]:
    return [{"method": m, "name": name} for m, name in METHODS.items()]


@api.get("/api/problems/{kind}/{number}")
def problem(kind: Literal[tuple(KINDS)], number: int, rules: bool = False) -> dict[str, Any]:
    """L20: 20 customers with large orders. R20 and R50: 20 or 50 customers with normal orders.
    rules=true adds weights, fragile boxes and the loading rules; solve it with "rules": true as well."""
    if not 0 <= number < SAMPLES:
        raise HTTPException(422, f"The problem number must be between 0 and {SAMPLES - 1}")
    return sample_problem(kind, number, rules)


@api.post("/api/solve", response_model=Answer)
def solve_problem(request: SolveRequest) -> dict[str, Any]:
    """Every truck in the answer has been loaded by the packer. A problem that breaks a rule gets a 422 that says why."""
    try:
        data = check_problem(request.problem, request.rules)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    if not _turns.acquire(timeout=WAIT):
        raise HTTPException(503, "The server is busy; try again in a minute")
    try:
        answer = solve(data, request.method, request.split, search=request.seconds)
        return {**answer, "notes": data.get("notes", []) + answer["notes"]}
    finally:
        _turns.release()


app = gr.mount_gradio_app(api, ui.build(), path="/", theme=THEME, css=CSS, head=f'<link rel="stylesheet" href="{FONTS}">',
                          max_file_size=ui.MAX_FILE, footer_links=["gradio", "settings"])


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the API and the demo app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
