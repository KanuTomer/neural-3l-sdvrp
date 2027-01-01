"""Stage 4: the API, through FastAPI's test client (no real server)."""

import json

import pytest

pytest.importorskip("gradio")
from fastapi.testclient import TestClient  # noqa: E402

from app import api  # noqa: E402
from routing3l import __version__  # noqa: E402
from routing3l.instances import generate_instance  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:  # starts the server's warm-up as well
        yield c


def test_health_methods_and_docs(client):
    assert client.get("/api/health").json() == {"status": "ok", "version": __version__}
    assert [m["method"] for m in client.get("/api/methods").json()] == ["network", "savings", "proposed"]
    paths = client.get("/api/openapi.json").json()["paths"]
    assert set(paths) == {"/api/health", "/api/methods", "/api/problems/{kind}/{number}", "/api/solve"}
    assert client.get("/api/docs").status_code == 200
    assert "Neural routing with 3D loading" in client.get("/").text  # the app is on the same server


@pytest.mark.parametrize("method", ["network", "savings", "proposed"])
def test_a_sample_problem_is_solved(client, method):
    problem = client.get("/api/problems/L20/7").json()
    assert problem["name"] == "L20 #7" and problem["num_customers"] == 20
    r = client.post("/api/solve", json={"problem": problem, "method": method, "seconds": 0.5})
    assert r.status_code == 200, r.text
    answer = r.json()
    assert answer["seconds"] < 3 and (answer["gens"] is None) == (method != "proposed")
    assert answer["method"] == method and answer["trucks"] == len(answer["routes"])
    assert sum(len(t["boxes"]) for t in answer["routes"]) == len(problem["boxes"])
    assert answer["network"] == ("route_L20_split_1h" if method == "network" else None)


def test_loading_rules(client):
    plain, ruled = (client.get("/api/problems/L20/7", params=p).json() for p in ({}, {"rules": True}))
    assert "rules" not in plain and ruled["container"]["max_weight"] == 3500

    def post(problem, rules):
        r = client.post("/api/solve", json={"problem": problem, "method": "savings", "rules": rules, "seconds": 0.5})
        assert r.status_code == 200, r.text
        return r.json()
    answer, weight = post(ruled, True), {b["box_id"]: b["weight"] for b in ruled["boxes"]}
    assert answer["notes"] == [] and all(sum(weight[b["box_id"]] for b in t["boxes"]) <= 3500.01 for t in answer["routes"])
    assert answer["trucks"] > post(plain, False)["trucks"]  # the rules cost trucks
    assert "switched off" in post(ruled, False)["notes"][0]
    assert "count as 0 kg" in post(plain, True)["notes"][0]


def test_whole_orders_only(client):
    problem = generate_instance(8, 5_700_000, orders="large")
    answer = client.post("/api/solve", json={"problem": problem, "split": False, "seconds": 0.5}).json()
    assert answer["split_customers"] == 0 and all(s["whole_order"] for t in answer["routes"] for s in t["stops"])
    assert "trained on problems with 20 customers, not 8" in answer["notes"][0]


@pytest.mark.parametrize("body, message", [
    ({"problem": {"customers": []}}, "needs"),
    ({"problem": {}, "method": "baseline_c"}, "method"),
    ({"problem": {}, "seconds": 10.1}, "seconds"),
    ({"problem": {}, "seconds": 0}, "seconds"),
    ({"problem": {}, "generations": 200}, "generations"),
    ({"problem": {}, "rules": "maybe"}, "rules"),
    ({"method": "network"}, "problem"),
])
def test_bad_requests_say_what_is_wrong(client, body, message):
    r = client.post("/api/solve", json=body)
    assert r.status_code == 422 and message in r.text


def test_bad_sample_requests(client):
    assert client.get("/api/problems/X20/1").status_code == 422
    assert client.get(f"/api/problems/R20/{api.SAMPLES}").status_code == 422


def test_large_requests_are_refused_unread(client):
    big = json.dumps({"problem": {"pad": "x" * api.MAX_BODY}})
    r = client.post("/api/solve", content=big, headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_a_full_server_says_so(client, monkeypatch):
    monkeypatch.setattr(api, "WAIT", 0.01)
    taken = [api._turns.acquire() for _ in range(api.SOLVING_AT_ONCE)]
    try:
        r = client.post("/api/solve", json={"problem": generate_instance(4, 5_700_001)})
        assert r.status_code == 503
    finally:
        for _ in taken:
            api._turns.release()
