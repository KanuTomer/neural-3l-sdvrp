"""The demo app: pick a delivery problem, let several methods solve it, and look inside the trucks.

    python -m app.ui        then open http://127.0.0.1:7860

All solving is done by routing3l/solve.py.
"""
from __future__ import annotations

import base64
from html import escape
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import gradio as gr

from app.pictures import CSS, FONTS, THEME, WAITING, rank, result_table
from app.viewer import viewer
from routing3l.solve import KINDS, MAX_SEARCH, METHODS, RESULTS, SAMPLES, SEARCH, check_problem, sample_problem, solve, warm_up

UPLOAD = "upload"
CHOICES = [("20 customers, large orders", "L20"), ("20 customers, normal orders", "R20"),
           ("50 customers, normal orders", "R50"), ("My own file", UPLOAD)]
ABOUT = {
    "L20": "Each order fills about a quarter of a truck, so splitting orders makes a real difference.",
    "R20": "Each order fills about a twentieth of a truck. Splitting hardly ever helps here.",
    "R50": "Each order fills about a twentieth of a truck. Splitting hardly ever helps here.",
    UPLOAD: "A JSON file with 2 to 50 customers and this project's truck (4.0 × 1.8 × 1.8 m). To see the layout, "
            "solve a sample problem and download it. For the loading rules, a box may have a \"weight\" in kg and "
            "\"fragile\": true.",
}
OPENING = 1  # seconds per method for the example that is solved when the page opens, so that nobody waits long
MAX_FILE = 2_000_000  # bytes; 50 customers with large orders take about 0.1 MB

REPO = "https://github.com/KanuTomer/neural-3l-sdvrp"
HEADER = ""  # HTML above the masthead; the Hugging Face Space puts its links to both of its demos here
MASTHEAD = f"""<header class="hero"><p class="kicker">Neural network against genetic algorithm, with real 3D loading</p>
<h1>Neural routing with 3D loading</h1>
<p class="copy">Trucks leave one depot to deliver boxes. Every truck's boxes must <b>really fit inside it</b>, and the trucks
together should drive as little as possible. A neural network plans the routes; a classical method and a genetic algorithm
try the same problem. One packer loads every truck, so each answer is real.</p>
<nav><a href="{REPO}">Code and reports on GitHub</a></nav></header>"""
LIMITS = """<p class="limits">Truck inside: 4.0 × 1.8 × 1.8 m. The packer keeps boxes inside the truck and apart from each
other. Only with the realistic loading rules does it check more: a truck carries at most 3,500 kg, a later customer's boxes
never block the way out, boxes stay upright, at least 75% of a box's base rests on the floor or other boxes, and only fragile
boxes stand on fragile ones. Then the best answer is the one with the fewest trucks, and the distance decides between equals;
without the rules, the shortest distance is best. Distances are in map units: the map is 1,000 by
1,000. Sample problems come from the same generator as the training and test problems, picked so that the depot sits
near the middle of the map, which makes the routes easier to see. Every method gets the same time to make many plans, and
shows its best one, so an answer can change a little from one try to the next. Test average: the mean over 100 test
problems of this kind, solved with the same choice of rules and splitting, and with 5 seconds per method on a laptop.</p>"""


@lru_cache(maxsize=2)
def published(rules: bool = False) -> dict[tuple[str, str, bool], tuple[float, float]]:
    """Average distance and trucks in the demo's test, by problem kind, method and splitting (scripts/run_demo_test.py)."""
    found: dict[tuple[str, str, bool], list[tuple[float, int]]] = {}
    with (RESULTS / f"test_demo{'_rules' * rules}.jsonl").open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            found.setdefault((r["set"], r["method"], r["split"]), []).append((r["total_distance"], r["trucks"]))
    return {key: tuple(sum(r[i] for r in rows) / len(rows) for i in (0, 1)) for key, rows in found.items()}


def usual(kind: str, split: bool, rules: bool) -> dict[str, tuple[float, float]] | None:
    """One problem proves little, so the averages on the test problems (distance, trucks) stand beside it."""
    return {m: published(rules)[kind, m, split] for m in METHODS} if kind in KINDS else None


def read_file(path: str | None, rules: bool) -> dict[str, Any]:
    if not path:
        raise ValueError("Choose a JSON file first")
    if Path(path).stat().st_size > MAX_FILE:
        raise ValueError("The file is too large")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (ValueError, RecursionError):
        raise ValueError("This is not a JSON file") from None
    return check_problem(data, rules)


def download_link(problem: dict[str, Any]) -> str:
    text = base64.b64encode(json.dumps(problem).encode()).decode()
    return (f'<p class="note">Problem {escape(problem["name"])}. <a download="problem.json" '
            f'href="data:application/json;base64,{text}">Download it as JSON</a> to see the file layout.</p>')


def run(kind: str, number: float | None, file: str | None, methods: list[str], split: bool, rules: bool,
        seconds: float) -> Iterator[tuple]:
    """Solve with each chosen method for the same time, and show every answer as soon as it is there."""
    try:
        if not methods:
            raise ValueError("Choose at least one method")
        problem = (read_file(file, rules) if kind == UPLOAD
                   else sample_problem(kind, int(number if number is not None else -1), rules))
    except ValueError as error:
        raise gr.Error(str(error)) from None
    answers: dict[str, dict[str, Any]] = {}
    waiting = [m for m in METHODS if m in methods]
    average = usual(kind, split, rules)
    notes = "".join(f'<p class="warning">{escape(n)}</p>' for n in problem.get("notes", []))
    while waiting:
        yield result_table(answers, waiting, average, rules) + notes, gr.Radio(visible=False), WAITING, None
        method = waiting.pop(0)
        answers[method] = solve(problem, method, split, search=min(max(seconds, 0.1), MAX_SEARCH))
    first = min(answers, key=lambda m: rank(answers[m], rules))
    yield (result_table(answers, [], average, rules) + notes + download_link(problem),
           gr.Radio(choices=[(METHODS[m], m) for m in answers], value=first, visible=True),
           viewer(problem, answers[first]), (problem, answers))


def opening(*choices: Any) -> Iterator[tuple]:
    """The example on the page when it opens: a quick search, whatever the slider says."""
    note = (f'<p class="note">A quick first look, with {OPENING} second per method. Press Solve to search for as long '
            'as you chose above.</p>')
    for table, *rest in run(*choices, OPENING):
        yield table + note, *rest


def open_viewer(method: str | None, state: tuple | None) -> Any:
    return viewer(state[0], state[1][method]) if state and method in state[1] else gr.skip()


def build() -> gr.Blocks:
    with gr.Blocks(title="Neural routing with 3D loading", analytics_enabled=False) as demo:
        state = gr.State()
        if HEADER:
            gr.HTML(HEADER)
        gr.HTML(MASTHEAD)
        with gr.Row(elem_classes="panel"):
            kind = gr.Dropdown(CHOICES, value="L20", label="Problem", info=ABOUT["L20"], scale=3, min_width=260)
            number = gr.Number(1, label="Problem number", precision=0, minimum=0, maximum=SAMPLES - 1, scale=1, min_width=130)
            dice = gr.Button("Random problem", scale=1, min_width=130, elem_classes="dice")
            file = gr.File(label="Problem file", file_types=[".json"], type="filepath", visible=False, scale=2, min_width=260, height=110)
        with gr.Row(elem_classes="panel"):
            methods = gr.CheckboxGroup([(name, m) for m, name in METHODS.items()], value=list(METHODS), label="Methods",
                                       scale=3, min_width=260)
            with gr.Column(scale=2, min_width=220):
                split = gr.Checkbox(True, label="Orders may be split between trucks")
                rules = gr.Checkbox(False, label="Realistic loading rules", info="Weight limit, unloading order, upright boxes, "
                                    "support from below and fragile boxes. Fewest trucks first.")
            seconds = gr.Slider(1, MAX_SEARCH, SEARCH, step=1, label="Seconds per method", scale=2, min_width=220,
                                info="Every method gets the same time. More time often finds shorter routes.")
            go = gr.Button("Solve", variant="primary", scale=1, min_width=120, elem_classes="solve")
        gr.HTML('<h2 class="heading">Results</h2>')
        table = gr.HTML(result_table({}))
        gr.HTML('<h2 class="heading">Routes and trucks</h2>')
        which = gr.Radio([], label="Show the answer of", visible=False)
        view = gr.HTML(WAITING)
        gr.HTML(LIMITS)

        kind.change(lambda k: (gr.Dropdown(info=ABOUT[k]), gr.Number(visible=k != UPLOAD), gr.Button(visible=k != UPLOAD, elem_classes="dice"),
                               gr.File(visible=k == UPLOAD)), kind, [kind, number, dice, file], api_visibility="private")
        dice.click(lambda: random.randrange(SAMPLES), None, number, api_visibility="private")
        inputs, outputs = [kind, number, file, methods, split, rules, seconds], [table, which, view, state]
        # One queue for both. Two visitors' searches take turns, method by method (see solve.py).
        go.click(run, inputs, outputs, concurrency_limit=2, concurrency_id="solve", api_visibility="private")
        demo.load(opening, inputs[:-1], outputs, concurrency_limit=2, concurrency_id="solve", api_visibility="private")
        which.input(open_viewer, [which, state], view, api_visibility="private")
    return demo


if __name__ == "__main__":
    warm_up()
    build().launch(theme=THEME, css=CSS, head=f'<link rel="stylesheet" href="{FONTS}">', max_file_size=MAX_FILE,
                   footer_links=["gradio", "settings"])
