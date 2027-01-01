"""The look of the app: its theme and the scoreboard, as HTML text. Nothing here solves anything.

The look follows the dissertation demo (GA-based-Truck-Loading@0d8cfa5): a dark hero and dark stage on a light
page, teal, amber and coral, a pixel font for the title, VT323 for headings and M PLUS Code Latin for the rest.
The routes and the trucks are drawn by app/viewer.py.
"""
from __future__ import annotations

from html import escape
from typing import Any

import gradio as gr

from routing3l.solve import METHODS

INK, TEAL, AMBER, CORAL = "#111417", "#22d3c5", "#f7c948", "#ff6b5f"
FONTS = ("https://fonts.googleapis.com/css2?family=M+PLUS+Code+Latin:wght@400;500;600;700"
         "&family=Press+Start+2P&family=VT323&display=swap")

THEME = gr.themes.Base(font=[gr.themes.GoogleFont("M PLUS Code Latin"), "ui-monospace", "monospace"], radius_size="md").set(
    body_background_fill="#e9edf0", body_background_fill_dark="#0b0f12",
    body_text_color="#1c252c", body_text_color_dark="#f4f7f9",
    body_text_color_subdued="#5d6b76", body_text_color_subdued_dark="#9da8b2",
    background_fill_primary="#ffffff", background_fill_primary_dark="#171b20",
    background_fill_secondary="#f4f6f7", background_fill_secondary_dark="#111417",
    block_background_fill="#ffffff", block_background_fill_dark="#171b20",
    border_color_primary="#d9e0e4", border_color_primary_dark="#2a323a",
    block_border_color="#d9e0e4", block_border_color_dark="#2a323a",
    block_label_text_color="#5d6b76", block_label_text_color_dark="#9da8b2",
    block_title_text_color="#1c252c", block_title_text_color_dark="#f4f7f9",
    input_background_fill="#f9fbfb", input_background_fill_dark="#111417",
    input_border_color_focus="#0fa99e", input_border_color_focus_dark=TEAL,
    color_accent="#0fa99e", color_accent_soft="#d8f6f3", color_accent_soft_dark="#173a3a",
    slider_color="#0fa99e", slider_color_dark=TEAL,
    checkbox_background_color_selected="#0fa99e", checkbox_background_color_selected_dark=TEAL,
    checkbox_border_color_selected="#0fa99e", checkbox_border_color_selected_dark=TEAL,
    checkbox_label_background_fill_selected="#d8f6f3", checkbox_label_background_fill_selected_dark="#173a3a",
    checkbox_label_border_color_selected="#0fa99e", checkbox_label_border_color_selected_dark=TEAL,
    button_primary_background_fill=TEAL, button_primary_background_fill_dark=TEAL,
    button_primary_background_fill_hover="#4fe3d8", button_primary_background_fill_hover_dark="#4fe3d8",
    button_primary_text_color=INK, button_primary_text_color_dark=INK,
    button_primary_border_color=TEAL, button_primary_border_color_dark=TEAL,
    button_secondary_background_fill="#f4f6f7", button_secondary_background_fill_dark="#111417",
    link_text_color="#0b7f77", link_text_color_dark=TEAL,
)

# The bar of links at the top of the Hugging Face Space, which shows this demo and the dissertation's GA demo.
SITE_NAV_CSS = """
.site-nav { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 16px; margin: 4px 0 2px;
            padding: 8px 10px; border-radius: 999px; background: #111417; border: 1px solid rgba(255,255,255,.12); font-size: 13px; }
.site-nav div { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.site-nav span { color: #9da8b2; padding: 0 4px 0 6px; }
.site-nav a { padding: 6px 12px; border-radius: 999px; border: 1px solid transparent; color: #e7f1f4 !important; font-weight: 600;
              text-decoration: none !important; }
.site-nav a:hover { border-color: rgba(34,211,197,.5); background: rgba(34,211,197,.12); }
.site-nav a[aria-current=page] { background: #22d3c5; color: #111417 !important; }
.site-nav a:focus-visible { outline: 2px solid #f7c948; outline-offset: 2px; }
@media (max-width: 760px) { .site-nav { border-radius: 14px; } }
"""

CSS = SITE_NAV_CSS + """
.gradio-container { max-width: 1280px !important; margin: 0 auto;
  background: linear-gradient(135deg, rgba(34,211,197,.08), transparent 36%), linear-gradient(180deg, #f6f7f2 0%, #e9edf0 48%, #dde4e8 100%) !important; }
.dark .gradio-container { background: radial-gradient(circle at 12% 0%, rgba(34,211,197,.10), transparent 30%), linear-gradient(180deg, #0e1418, #080b0e) !important; }
.hero { margin-top: 8px; padding: 26px 28px 24px; border-radius: 14px; background: #111417; color: #f4f7f9;
        border: 1px solid rgba(255,255,255,.12); box-shadow: 0 24px 60px rgba(17,20,23,.22);
        background-image: radial-gradient(circle at 92% 10%, rgba(247,201,72,.12), transparent 30%), radial-gradient(circle at 8% 0%, rgba(34,211,197,.14), transparent 34%); }
.hero .kicker { margin: 0; color: #22d3c5; font-size: 13px; font-weight: 700; }
.hero h1 { margin: 12px 0 10px; font: 400 clamp(20px, 3.2vw, 38px)/1.25 'Press Start 2P', monospace; color: #f4f7f9; }
.hero .copy { margin: 0; max-width: 78ch; color: #d6dde3; font-size: 15px; line-height: 1.6; }
.hero .copy b { color: #f7c948; font-weight: 600; }
.hero nav { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.hero nav a { padding: 7px 12px; border: 1px solid rgba(178,246,242,.2); border-radius: 999px; background: rgba(255,255,255,.04);
              color: #e7f1f4 !important; font-size: 13px; font-weight: 600; text-decoration: none !important; }
.hero nav a:hover { border-color: rgba(34,211,197,.55); background: rgba(34,211,197,.12); }
.heading { margin: 26px 0 4px; font: 400 32px/1 VT323, monospace; }
.panel { gap: 12px !important; align-items: stretch; padding: 14px; border-radius: 14px; border: 1px solid rgba(17,20,23,.08);
         background: rgba(255,255,255,.7); box-shadow: 0 18px 50px rgba(35,47,58,.10); }
.dark .panel { background: rgba(23,27,32,.8); border-color: rgba(255,255,255,.08); box-shadow: none; }
button.solve { align-self: end; min-height: 64px; font: 400 15px 'Press Start 2P', monospace !important; letter-spacing: .02em; }
button.dice { align-self: end; min-height: 48px; border: 1px solid var(--border-color-primary) !important; background: var(--background-fill-primary) !important; }
button.dice:hover { border-color: #0fa99e !important; }

.board { display: grid; grid-template-columns: minmax(150px, 1.2fr) minmax(100px, 2.4fr) repeat(5, minmax(56px, auto));
         column-gap: 18px; align-items: center; font-variant-numeric: tabular-nums; padding: 6px 16px 4px; border-radius: 14px;
         background: var(--background-fill-primary); border: 1px solid var(--border-color-primary); }
.board.averages { grid-template-columns: minmax(150px, 1.2fr) minmax(100px, 2.4fr) repeat(6, minmax(56px, auto)); }
.board > div { display: contents; }
.board span { padding: 10px 0; border-bottom: 1px solid var(--border-color-primary); }
.board > div:last-child span { border-bottom: 0; }
.board .head span { padding: 8px 0 6px; color: var(--body-text-color-subdued); font-size: 12px; border-bottom-width: 2px; }
.board .num { text-align: right; }
.board .name { font-weight: 700; }
.board .distance { font: 400 34px/1 VT323, monospace; text-align: right; }
.board .bar { position: relative; height: 100%; display: flex; align-items: center; }
.board .bar i { display: block; height: 12px; border-radius: 3px; background: var(--body-text-color-subdued); opacity: .35; }
.board .best .bar i { background: #22d3c5; opacity: 1; box-shadow: 0 0 12px rgba(34,211,197,.5); }
.board .best .distance { color: #0b8f86; }
.dark .board .best .distance { color: #22d3c5; }
.board .waiting span { color: var(--body-text-color-subdued); }
.board .waiting .bar i { width: 100%; height: 2px; opacity: .4; }
.board .usual { color: var(--body-text-color-subdued); }
@media (max-width: 760px) {
  .board { grid-template-columns: 1fr auto auto auto !important; padding: 4px 12px; }
  .board .bar, .board .usual, .board .time, .board .split { display: none; }
  .board .distance { font-size: 28px; }
  .panel, .panel .form { flex-direction: column !important; }
  .panel > *, .panel .form > * { width: 100% !important; min-width: 0 !important; }
  .hero { padding: 20px 18px; }
  iframe.trucks { height: 1180px !important; }
}
.note { color: var(--body-text-color-subdued); font-size: 13px; margin: 10px 0 0; max-width: 90ch; }
.note a { color: inherit; }
.warning { margin: 10px 0 0; padding: 8px 12px; border-left: 4px solid #f7c948; border-radius: 4px; background: var(--background-fill-primary); font-size: 13px; }
.empty { padding: 28px 0; color: var(--body-text-color-subdued); }
.limits { margin-top: 28px; padding-top: 12px; border-top: 1px solid var(--border-color-primary); color: var(--body-text-color-subdued); font-size: 13px; }

.stage { display: grid; place-items: center; gap: 18px; min-height: 260px; padding: 32px 16px; border-radius: 14px; text-align: center;
         background: radial-gradient(circle at 20% 15%, rgba(34,211,197,.15), transparent 30%), linear-gradient(180deg, #0e1418, #080b0e); color: #9da8b2; }
.stage p { margin: 0; }
.loader { position: relative; width: 132px; height: 70px; border: 2px solid rgba(127,246,239,.8); border-radius: 4px; }
.loader i { position: absolute; bottom: 4px; width: 28px; height: 22px; border-radius: 3px; animation: load 2.4s cubic-bezier(.2,.8,.3,1) infinite both; }
.loader i:nth-child(1) { left: 6px; background: #22d3c5; }
.loader i:nth-child(2) { left: 38px; background: #f7c948; animation-delay: .25s; }
.loader i:nth-child(3) { left: 70px; background: #ff6b5f; animation-delay: .5s; }
.loader i:nth-child(4) { left: 6px; bottom: 28px; background: #8ab4ff; animation-delay: .75s; }
@keyframes load { 0% { transform: translate(110px, -60px); opacity: 0; } 30%, 80% { transform: none; opacity: 1; } 100% { transform: none; opacity: 0; } }
@media (prefers-reduced-motion: reduce) { .loader i { animation: none; } }
"""

WAITING = ('<div class="stage"><div class="loader" aria-hidden="true"><i></i><i></i><i></i><i></i></div>'
           '<p>The routes and the loaded trucks appear here when every method has finished.</p></div>')


def rank(answer: dict[str, Any], trucks_first: bool) -> tuple[int, float]:
    """Smaller is better."""
    return (answer["trucks"] if trucks_first else 0), answer["total_distance"]


def result_table(answers: dict[str, dict[str, Any]], waiting: list[str] = (),
                 usual: dict[str, tuple[float, float]] | None = None, trucks_first: bool = False) -> str:
    """One row per method: this problem's distance, a bar from zero, and the test averages (distance, trucks) beside it.
    trucks_first: the best answer has the fewest trucks, and the distance only decides between equals."""
    if not answers and not waiting:
        return '<p class="empty">Choose a problem and press Solve.</p>'
    fewest, best = min((rank(a, trucks_first) for a in answers.values()), default=(0, 0))
    word = "best" if trucks_first else "shortest"
    top = max((a["total_distance"] for a in answers.values()), default=1)
    head = ["Method", "", "Distance", f"Against {word}", "Trucks", "Split orders", "Time"]
    if usual:
        head.insert(3, "Test average")
    classes = ["", "bar", "num", "num", "num", "num split", "num time"]
    if usual:
        classes.insert(3, "num usual")
    rows = ['<div class="head">' + "".join(f'<span class="{c}">{h}</span>' for c, h in zip(classes, head)) + "</div>"]
    for m in METHODS:
        if m in answers:
            a = answers[m]
            more, longer = rank(a, trucks_first)[0] - fewest, a["total_distance"] / best - 1
            first = not more and longer < 1e-9
            behind = f"+{more} truck{'s' if more > 1 else ''}" if more else f"+{longer:.1%}"
            cells = [f'<span class="name">{METHODS[m]}</span>',
                     f'<span class="bar"><i style="width:{100 * a["total_distance"] / top:.1f}%"></i></span>',
                     f'<span class="distance">{a["total_distance"]:,.0f}</span>',
                     f'<span class="num">{word + " so far" * bool(waiting) if first else behind}</span>',
                     f'<span class="num">{a["trucks"]}</span>', f'<span class="num split">{a["split_customers"]}</span>',
                     f'<span class="num time">{a["seconds"]:.2f} s</span>']
            kind = "best" if first and not waiting else ""
        elif m in waiting:
            cells = [f'<span class="name">{METHODS[m]}</span>', '<span class="bar"><i></i></span>',
                     f'<span class="num">{"solving…" if m == waiting[0] else "waiting"}</span>', *['<span></span>'] * 4]
            kind = "waiting"
        else:
            continue
        if usual:
            distance, trucks = usual[m]
            cells.insert(3, f'<span class="num usual">{distance:,.0f}{f"<br>{trucks:.2f} trucks" if trucks_first else ""}</span>')
        rows.append(f'<div class="{kind}">{"".join(cells)}</div>')
    notes = [f"{METHODS[a['method']]}: {escape(n)}" for a in answers.values() for n in a["notes"]]
    return f'<div class="board{" averages" if usual else ""}">{"".join(rows)}</div>' + "".join(f'<p class="warning">{n}</p>' for n in notes)
