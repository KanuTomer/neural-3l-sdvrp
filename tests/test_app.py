"""The demo app's functions, without a browser. How it looks has to be checked by eye."""

import json
import re
from html import unescape

import pytest

gr = pytest.importorskip("gradio")

from app import ui  # noqa: E402
from app.pictures import WAITING, result_table  # noqa: E402
from app.viewer import viewer  # noqa: E402
from routing3l.instances import generate_instance  # noqa: E402
from routing3l.solve import METHODS, check_problem, sample_problem, solve  # noqa: E402


def last(*args):
    return list(ui.run(*args))[-1]


def test_a_run_shows_every_method_and_then_the_trucks():
    steps = list(ui.run("L20", 3, None, ["proposed", "network", "savings"], True, False, 0.5))
    assert len(steps) == 4  # one before each method, and the final one
    assert "solving…" in steps[0][0] and steps[0][0].count(">waiting<") == 2 and steps[0][2] == WAITING
    assert "shortest so far" in steps[2][0] and 'class="best"' not in steps[2][0]
    table, which, view, (problem, answers) = steps[-1]
    assert list(answers) == ["network", "savings", "proposed"]
    assert table.count('class="best"') == 1 and "Test average" in table and "problem.json" in table
    assert answers[which.value]["total_distance"] == min(a["total_distance"] for a in answers.values())
    assert "<iframe" in view and all(0.3 < a["seconds"] < 3 for a in answers.values())
    assert ui.open_viewer("savings", (problem, answers)) == viewer(problem, answers["savings"])


def test_the_page_opens_with_a_quick_example(monkeypatch):
    monkeypatch.setattr(ui, "solve", lambda *args, search: times.append(search) or solve(*args))
    times = []
    steps = list(ui.opening("L20", 1, None, ["network", "savings"], True, False))
    assert times == [ui.OPENING] * 2 and all("quick first look" in s[0] for s in steps)


def test_the_time_has_a_limit(monkeypatch):
    monkeypatch.setattr(ui, "solve", lambda *args, search: times.append(search) or solve(*args))
    times = []
    for seconds in (1000, 3, -1):
        last("L20", 1, None, ["savings"], True, False, seconds)
    assert times == [10, 3, 0.1]


def sent(html):
    """The data the explorer page receives."""
    page = unescape(re.search(r'srcdoc="([^"]*)"', html)[1])
    return page, json.loads(re.search(r"^const data = (.*);$", page, re.M)[1])


def test_the_explorer_gets_every_route_customer_and_split_order():
    problem = sample_problem("L20", 3)
    answer = solve(problem, "network")
    assert answer["split_customers"] > 0
    data = sent(viewer(problem, answer))[1]
    assert len(data["routes"]) == answer["trucks"] and data["method"] == "Neural network"
    assert [(c["id"], c["x"], c["y"]) for c in data["customers"]] == [(c["customer_id"], c["x"], c["y"]) for c in problem["customers"]]
    visits = [s["customer"] for r in data["routes"] for s in r["stops"]]
    assert sum(visits.count(c) > 1 for c in set(visits)) == answer["split_customers"]
    assert set(visits) == set(range(1, 21))


def test_with_rules_the_trucks_show_weights_and_fragile_boxes():
    table, which, view, (problem, answers) = last("L20", 3, None, ["network", "savings"], True, True, 0.5)
    assert problem == sample_problem("L20", 3, rules=True)
    assert "Against best" in table and "14,760<br>11.12 trucks" in table  # the averages of the test with the rules
    assert which.value == min(answers, key=lambda m: (answers[m]["trucks"], answers[m]["total_distance"]))
    data, goods = sent(view)[1], {b["box_id"]: b for b in problem["boxes"]}
    assert data["maxWeight"] == 3500
    boxes = [b for r in data["routes"] for b in r["boxes"]]
    assert sorted(b["box_id"] for b in boxes) == sorted(goods) and any(b["fragile"] for b in boxes)
    assert all((b["weight"], b["fragile"]) == (goods[b["box_id"]]["weight"], goods[b["box_id"]]["fragile"]) for b in boxes)
    for r in data["routes"]:
        assert 0 < r["weight"] <= 3500.01 and r["weight"] == pytest.approx(sum(b["weight"] for b in r["boxes"]))


def test_with_rules_fewer_trucks_win_even_over_a_longer_way():
    def answer(method, trucks, distance):
        return {"method": method, "trucks": trucks, "total_distance": distance, "split_customers": 0, "seconds": 1.0, "notes": []}
    answers = {m: answer(m, *x) for m, x in zip(METHODS, ((3, 1000), (2, 1200), (2, 1260)))}

    def best(html):
        return re.search(r'class="best"><span class="name">([^<]*)', html)[1]
    table = result_table(answers, trucks_first=True)
    assert best(table) == METHODS["savings"] and all(f">{x}<" in table for x in ("best", "+1 truck", "+5.0%"))
    assert best(result_table(answers)) == METHODS["network"]


def test_the_page_says_when_a_file_lacks_weights_or_its_rules_are_off(tmp_path):
    file = tmp_path / "problem.json"
    file.write_text(json.dumps(generate_instance(5, 5_500_001)), encoding="utf-8")
    tables = [step[0] for step in ui.run(ui.UPLOAD, None, str(file), ["savings"], True, True, 0.5)]
    assert len(tables) == 2 and all("count as 0 kg" in t and "count as not fragile" in t for t in tables)
    file.write_text(json.dumps(sample_problem("R20", 3, rules=True)), encoding="utf-8")
    assert "switched off" in last(ui.UPLOAD, None, str(file), ["savings"], True, False, 0.5)[0]
    assert 'class="warning"' not in last(ui.UPLOAD, None, str(file), ["savings"], True, True, 0.5)[0]


@pytest.mark.parametrize("rules", [False, True])
def test_names_in_a_file_cannot_add_code_to_the_page(rules):
    evil = '</script><script>alert(1)</script>"><img src=x>'
    data = json.loads(json.dumps(generate_instance(4, 5_500_000)).replace("c1_b0", "c1" + evil.replace('"', '\\"')))
    problem = check_problem({**data, "name": evil}, rules)
    answer = solve(problem, "savings")
    for html in (viewer(problem, answer), result_table({"savings": answer}), ui.download_link(problem)):
        assert "<script>alert" not in html and "<img" not in html
    page, data = sent(viewer(problem, answer))
    assert page.count("</script>") == 1 and "<img" not in page
    names = [[b["box_id"] for b in r["boxes"]] for r in data["routes"]]
    assert names == [[b["box_id"] for b in r["boxes"]] for r in answer["routes"]]  # the box names still arrive unchanged


def test_uploaded_files(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(generate_instance(5, 5_500_001)), encoding="utf-8")
    table = last(ui.UPLOAD, None, str(good), ["network"], True, False, 0.5)[0]
    assert "trained on problems with 20 customers, not 5" in table and "Test average" not in table
    for text, message in (("{", "not a JSON file"), ("[" * 100_000, "not a JSON file"), ("[]", "needs"), (" " * (ui.MAX_FILE + 1), "too large")):
        bad = tmp_path / "bad.json"
        bad.write_text(text, encoding="utf-8")
        with pytest.raises(gr.Error, match=message):
            last(ui.UPLOAD, None, str(bad), ["network"], True, False, 10)


@pytest.mark.parametrize("args", [(ui.UPLOAD, 1, None, ["network"]), ("L20", None, None, ["network"]), ("L20", 1, None, [])])
def test_missing_choices_give_a_message(args):
    with pytest.raises(gr.Error):
        last(*args, True, False, 10)


def test_the_averages_are_the_published_ones():
    found = {m: tuple(round(x, n) for x, n in zip(ui.published()["L20", m, True], (0, 2))) for m in METHODS}
    assert found == {"network": (10244, 7.75), "savings": (10535, 7.9), "proposed": (10616, 8.06)}
    with_rules = {m: tuple(round(x, n) for x, n in zip(ui.published(True)["R50", m, True], (0, 2))) for m in METHODS}
    assert with_rules == {"network": (10835, 6.29), "savings": (10946, 6.17), "proposed": (12341, 6.32)}
    assert len(ui.published()) == len(ui.published(True)) == 18  # 3 kinds, 3 methods, split or not


def test_the_page_can_be_built():
    assert ui.build().get_config_file()["components"]
