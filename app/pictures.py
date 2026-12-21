"""The look of the app: its theme, the scoreboard and the route maps, as HTML and SVG text.
Nothing here solves anything.

Colour on a map means a truck. With more than ten trucks colours repeat, so every truck also has its
number on the map, and pointing at a route fades the others.
"""
from __future__ import annotations

from html import escape
from math import hypot
from typing import Any

import gradio as gr

from routing3l.instances import GRID
from routing3l.solve import METHODS

INK, YELLOW = "#1b2a33", "#f2b90f"
TRUCK_COLOURS = ("#3b78b8", "#d9702a", "#3a9255", "#c8414a", "#8462bd", "#8f6448", "#cc5c9c", "#6f7a82", "#9a9221", "#1f97a6")
EDGE = 60  # empty border around the map, in grid units
FONTS = "https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Barlow:wght@400;500;600&display=swap"

THEME = gr.themes.Base(font=[gr.themes.GoogleFont("Barlow"), "system-ui", "sans-serif"], radius_size="sm").set(
    body_background_fill="#e9ebe8", body_background_fill_dark="#1f2427",
    body_text_color=INK, body_text_color_dark="#e4e8ea",
    body_text_color_subdued="#56636b", body_text_color_subdued_dark="#9aa6ad",
    background_fill_primary="#f7f8f6", background_fill_primary_dark="#2a3034",
    background_fill_secondary="#e9ebe8", background_fill_secondary_dark="#1f2427",
    block_background_fill="#f7f8f6", block_background_fill_dark="#2a3034",
    border_color_primary="#c9cec9", border_color_primary_dark="#3a4247",
    block_border_color="#c9cec9", block_border_color_dark="#3a4247",
    block_label_text_color="#56636b", block_label_text_color_dark="#9aa6ad",
    block_title_text_color=INK, block_title_text_color_dark="#e4e8ea",
    input_background_fill="#ffffff", input_background_fill_dark="#1f2427",
    input_border_color_focus=INK, input_border_color_focus_dark=YELLOW,
    color_accent=INK, color_accent_soft="#dfe3df", color_accent_soft_dark="#3a4247",
    slider_color=INK, slider_color_dark=YELLOW,
    checkbox_background_color_selected=INK, checkbox_background_color_selected_dark=YELLOW,
    checkbox_border_color_selected=INK, checkbox_border_color_selected_dark=YELLOW,
    checkbox_label_background_fill_selected="#dfe3df", checkbox_label_background_fill_selected_dark="#3a4247",
    checkbox_label_border_color_selected=INK, checkbox_label_border_color_selected_dark=YELLOW,
    button_primary_background_fill=YELLOW, button_primary_background_fill_dark=YELLOW,
    button_primary_background_fill_hover="#e0a800", button_primary_background_fill_hover_dark="#ffcd38",
    button_primary_text_color=INK, button_primary_text_color_dark=INK,
    button_primary_border_color=YELLOW, button_primary_border_color_dark=YELLOW,
    button_secondary_background_fill="#e9ebe8", button_secondary_background_fill_dark="#1f2427",
    link_text_color=INK, link_text_color_dark="#e4e8ea",
)

CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto; }
.condensed, .masthead h1, .heading { font-family: 'Barlow Condensed', 'Barlow', sans-serif; }
.masthead { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: end; gap: 6px 24px;
            padding: 18px 0 16px; border-bottom: 6px solid #f2b90f; }
.masthead h1 { margin: 0; font-size: clamp(34px, 5vw, 56px); line-height: 1; font-weight: 700; letter-spacing: -0.01em; }
.masthead p { margin: 8px 0 0; max-width: 68ch; color: var(--body-text-color-subdued); font-size: 17px; line-height: 1.45; }
.masthead a { color: var(--body-text-color); font-weight: 600; text-underline-offset: 3px; }
.heading { margin: 28px 0 6px; font-size: 28px; font-weight: 600; }
.controls { gap: 12px !important; align-items: stretch; }
button.solve { align-self: end; min-height: 64px; font-family: 'Barlow Condensed', sans-serif; font-size: 24px !important; font-weight: 700; }
button.dice { align-self: end; min-height: 48px; border: 1px solid var(--border-color-primary) !important; background: var(--background-fill-primary) !important; }
button.dice:hover { border-color: var(--body-text-color) !important; }

.board { display: grid; grid-template-columns: minmax(150px, 1.2fr) minmax(100px, 2.4fr) repeat(5, minmax(56px, auto));
         column-gap: 18px; align-items: center; font-variant-numeric: tabular-nums; }
.board.averages { grid-template-columns: minmax(150px, 1.2fr) minmax(100px, 2.4fr) repeat(6, minmax(56px, auto)); }
.board > div { display: contents; }
.board span { padding: 10px 0; border-bottom: 1px solid var(--border-color-primary); }
.board .head span { padding: 0 0 6px; color: var(--body-text-color-subdued); font-size: 13px; border-bottom-width: 2px; }
.board .num { text-align: right; }
.board .name { font-weight: 600; }
.board .distance { font-family: 'Barlow Condensed', sans-serif; font-size: 30px; font-weight: 600; line-height: 1; text-align: right; }
.board .bar { position: relative; height: 100%; display: flex; align-items: center; }
.board .bar i { display: block; height: 14px; border-radius: 2px; background: var(--body-text-color-subdued); opacity: .45; }
.board .best .bar i { background: #f2b90f; opacity: 1; }
.board .waiting span { color: var(--body-text-color-subdued); }
.board .waiting .bar i { width: 100%; height: 2px; opacity: .4; }
.board .usual { color: var(--body-text-color-subdued); }
@media (max-width: 760px) {
  .board { grid-template-columns: 1fr auto auto auto !important; }
  .board .bar, .board .usual, .board .time, .board .split { display: none; }
  .board .distance { font-size: 24px; }
  .controls, .controls .form { flex-direction: column !important; }
  .controls > *, .controls .form > * { width: 100% !important; min-width: 0 !important; }
  iframe.trucks { height: 780px !important; }
}
.note { color: var(--body-text-color-subdued); font-size: 14px; margin: 10px 0 0; max-width: 90ch; }
.note a { color: inherit; }
.warning { margin: 10px 0 0; padding: 8px 12px; border-left: 4px solid #f2b90f; background: var(--background-fill-primary); font-size: 14px; }

.maps { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr)); gap: 14px; margin-top: 6px; }
.map { margin: 0; border: 1px solid var(--border-color-primary); border-radius: 4px; padding: 12px; background: var(--background-fill-primary); }
.map figcaption { display: flex; flex-direction: column; gap: 2px; }
.map figcaption strong { font-family: 'Barlow Condensed', sans-serif; font-size: 21px; font-weight: 600; }
.map figcaption span { color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }
.map svg { display: block; width: 100%; height: auto; margin-top: 4px; }
.map .line { fill: none; stroke-width: 7; stroke-linejoin: round; stroke-linecap: round; }
.map .home { stroke-width: 4; stroke-dasharray: 2 12; opacity: .8; }
.map .wide { fill: none; stroke: transparent; stroke-width: 34; pointer-events: stroke; }
.map .route { transition: opacity .15s; }
.map svg:has(.route:hover) .route:not(:hover) { opacity: .1; }
.map .customer { fill: var(--body-text-color); }
.map .split { fill: var(--background-fill-primary); stroke: var(--body-text-color); stroke-width: 6; }
.map .depot { fill: var(--body-text-color); }
.map .badge { font: 700 40px 'Barlow Condensed', sans-serif; fill: #fff; text-anchor: middle; dominant-baseline: central; pointer-events: none; }
.key { display: flex; flex-wrap: wrap; gap: 4px 18px; color: var(--body-text-color-subdued); font-size: 14px; margin: 0; }
.key svg { display: inline-block !important; width: 13px; height: 13px; vertical-align: -1px; margin-right: 5px; }
.empty { padding: 28px 0; color: var(--body-text-color-subdued); }
.limits { margin-top: 28px; padding-top: 12px; border-top: 1px solid var(--border-color-primary); color: var(--body-text-color-subdued); font-size: 14px; }
@media (prefers-reduced-motion: reduce) { .map .route { transition: none; } }
"""


def _point(x: float, y: float) -> tuple[float, float]:
    return round(x + EDGE, 1), round(GRID - y + EDGE, 1)  # on screen y goes down, on a map up


def route_map(problem: dict[str, Any], answer: dict[str, Any]) -> str:
    customers = problem["customers"]
    at = {c["customer_id"]: _point(c["x"], c["y"]) for c in customers}
    visits: dict[int, list[int]] = {}
    for number, truck in enumerate(answer["routes"], 1):
        for stop in truck["stops"]:
            visits.setdefault(stop["customer"], []).append(number)

    lines, dots = [], []
    for number, truck in enumerate(answer["routes"], 1):
        ids = [s["customer"] for s in truck["stops"]]
        colour = TRUCK_COLOURS[(number - 1) % len(TRUCK_COLOURS)]
        path = " ".join(f"{x},{y}" for x, y in (at[c] for c in ids))
        (dx, dy), (ax, ay), (bx, by) = at[0], at[ids[0]], at[ids[-1]]
        title = (f"Truck {number}: {len(ids)} stops, distance {truck['distance']:,.0f}, {truck['fill']:.0%} full. "
                 f"Customers {', '.join(map(str, ids))}")
        # The number goes next to the stop furthest from the depot, if possible one no other truck visits.
        far = max(ids, key=lambda c: (len(visits[c]) == 1, hypot(at[c][0] - dx, at[c][1] - dy)))
        x, y = at[far]
        length = hypot(x - dx, y - dy) or 1
        x, y = x + 46 * (x - dx) / length, y + 46 * (y - dy) / length
        lines.append(f'<g class="route"><title>{title}</title>'
                     f'<polyline class="wide" points="{dx},{dy} {path} {dx},{dy}"/>'
                     f'<polyline class="line home" stroke="{colour}" points="{dx},{dy} {ax},{ay}"/>'
                     f'<polyline class="line home" stroke="{colour}" points="{bx},{by} {dx},{dy}"/>'
                     f'<polyline class="line" stroke="{colour}" points="{path}"/>'
                     f'<circle cx="{x:.1f}" cy="{y:.1f}" r="29" fill="{colour}"/>'
                     f'<text class="badge" x="{x:.1f}" y="{y:.1f}">{number}</text></g>')
    for c in customers[1:]:
        cid, trucks = c["customer_id"], visits[c["customer_id"]]
        x, y = at[cid]
        split = len(trucks) > 1
        dots.append(f'<circle class="{"split" if split else "customer"}" cx="{x}" cy="{y}" r="{15 if split else 10}">'
                    f'<title>Customer {cid}: {len(c["assigned_boxes"])} boxes, '
                    f'{"split over trucks" if split else "truck"} {", ".join(map(str, trucks))}</title></circle>')
    x, y = at[0]
    size = GRID + 2 * EDGE
    name = METHODS[answer["method"]]
    return (f'<figure class="map"><figcaption><strong>{name}</strong><span>{answer["trucks"]} trucks, '
            f'distance {answer["total_distance"]:,.0f}</span></figcaption>'
            f'<svg viewBox="0 0 {size} {size}" role="img" aria-label="Route map: {name}, {answer["trucks"]} trucks">'
            f'{"".join(lines)}{"".join(dots)}'
            f'<rect class="depot" x="{x - 18}" y="{y - 18}" width="36" height="36"><title>Depot</title></rect></svg></figure>')


KEY = ('<p class="key"><span><svg viewBox="0 0 10 10"><rect width="10" height="10" fill="currentColor"/></svg>Depot</span>'
       '<span><svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="3.5" fill="currentColor"/></svg>Customer</span>'
       '<span><svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="3.6" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>'
       'Order split between trucks</span><span>Dotted: the drive from and back to the depot</span>'
       '<span>Point at a route or a customer for details</span></p>')


def maps(problem: dict[str, Any], answers: dict[str, dict[str, Any]]) -> str:
    if not answers:
        return ""
    return f'{KEY}<div class="maps">{"".join(route_map(problem, a) for a in answers.values())}</div>'


def result_table(answers: dict[str, dict[str, Any]], waiting: list[str] = (),
                 usual: dict[str, float] | None = None) -> str:
    """One row per method: this problem's distance, a bar from zero, and the test average beside it."""
    if not answers and not waiting:
        return '<p class="empty">Choose a problem and press Solve.</p>'
    best = min((a["total_distance"] for a in answers.values()), default=0)
    top = max((a["total_distance"] for a in answers.values()), default=1)
    head = ["Method", "", "Distance", "Against shortest", "Trucks", "Split orders", "Time"]
    if usual:
        head.insert(3, "Test average")
    classes = ["", "bar", "num", "num", "num", "num split", "num time"]
    if usual:
        classes.insert(3, "num usual")
    rows = ['<div class="head">' + "".join(f'<span class="{c}">{h}</span>' for c, h in zip(classes, head)) + "</div>"]
    for m in METHODS:
        if m in answers:
            a = answers[m]
            longer = a["total_distance"] / best - 1
            cells = [f'<span class="name">{METHODS[m]}</span>',
                     f'<span class="bar"><i style="width:{100 * a["total_distance"] / top:.1f}%"></i></span>',
                     f'<span class="distance">{a["total_distance"]:,.0f}</span>',
                     f'<span class="num">{("shortest so far" if waiting else "shortest") if longer < 1e-9 else f"+{longer:.1%}"}</span>',
                     f'<span class="num">{a["trucks"]}</span>', f'<span class="num split">{a["split_customers"]}</span>',
                     f'<span class="num time">{a["seconds"]:.2f} s</span>']
            kind = "best" if longer < 1e-9 and not waiting else ""
        elif m in waiting:
            cells = [f'<span class="name">{METHODS[m]}</span>', '<span class="bar"><i></i></span>',
                     f'<span class="num">{"solving…" if m == waiting[0] else "waiting"}</span>', *['<span></span>'] * 4]
            kind = "waiting"
        else:
            continue
        if usual:
            cells.insert(3, f'<span class="num usual">{usual[m]:,.0f}</span>')
        rows.append(f'<div class="{kind}">{"".join(cells)}</div>')
    notes = [f"{METHODS[a['method']]}: {escape(n)}" for a in answers.values() for n in a["notes"]]
    return f'<div class="board{" averages" if usual else ""}">{"".join(rows)}</div>' + "".join(f'<p class="warning">{n}</p>' for n in notes)
