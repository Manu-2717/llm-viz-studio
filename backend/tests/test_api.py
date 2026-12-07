import json
import pathlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app import main
from app.engine.render.block import render_model
from app.engine.spec import parse_config
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app, raise_server_exceptions=False)
FIX = pathlib.Path(__file__).resolve().parent / "fixtures"
SHARED_FIX = pathlib.Path(__file__).resolve().parents[2] / "tests" / "fixtures"

def test_health():
    r = client.get("/api/v1/health"); assert r.status_code == 200 and r.json()["status"] == "ok"

def test_invalid_id():
    r = client.get("/api/v1/models/architecture", params={"model": "../../etc/passwd"}); assert r.status_code == 422
    r = client.get("/api/v1/models/architecture", params={"model": "notamodel"}); assert r.status_code == 422

def test_qwen4_moe_projector_dimensions():
    cfg = json.loads((SHARED_FIX / "qwen4_config.json").read_text(encoding="utf-8"))
    spec = parse_config(cfg, name="Qwen/Qwen4-35B-A3B")
    assert spec.modality == "vlm"
    assert spec.vision is not None
    assert spec.vision.hidden_size == 1152
    assert spec.projector is not None
    assert spec.projector.kind == "qwen_spatial_merger"
    assert spec.projector.in_dim == 4608
    assert spec.projector.out_dim == 2048
    assert spec.projector.spatial_merge_size == 2

def test_fixture_dense_and_moe_render():
    for name in ["qwen3_06b.json", "qwen3_moe.json", "llama3_8b.json"]:
        cfg = json.loads((FIX / name).read_text())
        spec = parse_config(cfg, name=name)
        svg = render_model(spec)
        assert "<svg" in svg and len(svg) > 1000
    moe = parse_config(json.loads((FIX/"qwen3_moe.json").read_text()), name="moe")
    assert moe.moe is not None and moe.total_params > moe.active_params

def test_search_shape():
    r = client.get("/api/v1/models/search", params={"q": "Qwen"})
    assert r.status_code in (200, 502)
    if r.status_code == 200:
        assert isinstance(r.json(), list)

def test_live_model():
    r = client.get("/api/v1/models/architecture", params={"model": "Qwen/Qwen2.5-1.5B-Instruct"})
    assert r.status_code == 200, r.text
    d = r.json(); assert d["hidden_size"] > 0 and d["num_layers"] > 0
    r2 = client.get("/api/v1/models/diagram", params={"model": "Qwen/Qwen2.5-1.5B-Instruct"})
    assert r2.status_code == 200 and "<svg" in r2.text
    r3 = client.get("/api/v1/models/download", params={"model": "Qwen/Qwen2.5-1.5B-Instruct", "format": "png", "scale": 1})
    assert r3.status_code == 200 and r3.content[:4] == b"\x89PNG"

def _tiny_graph():
    spec = parse_config(json.loads((FIX / "qwen3_06b.json").read_text()), name="t")
    from app.graph.topology import build_graph
    return build_graph("org/test", spec, [], False, "no safetensors")

def test_diagram_enforces_max_svg(monkeypatch):
    monkeypatch.setattr(main, "MAX_SVG", 10)
    monkeypatch.setattr(main, "load_spec_cached", lambda m: object())
    from app.engine.render import block
    monkeypatch.setattr(block, "render_model", lambda spec: "<svg>" + "x" * 100 + "</svg>")
    r = client.get("/api/v1/models/diagram", params={"model": "org/test"})
    assert r.status_code == 413 and r.json()["detail"] == "Diagram too large"

def test_graph_download_enforces_max_svg(monkeypatch):
    g = _tiny_graph()
    monkeypatch.setattr(main, "MAX_SVG", 10)
    monkeypatch.setattr(main, "_graph_cached", lambda m, rep_layer=None: g)
    r = client.get("/api/v1/models/graph/download", params={"model": "org/test", "format": "svg"})
    assert r.status_code == 413 and r.json()["detail"] == "Diagram too large"

def test_graph_download_under_limit_ok(monkeypatch):
    g = _tiny_graph()
    monkeypatch.setattr(main, "_graph_cached", lambda m, rep_layer=None: g)
    r = client.get("/api/v1/models/graph/download", params={"model": "org/test", "format": "svg"})
    assert r.status_code == 200 and "<svg" in r.text

def test_rate_limit_returns_429_and_cleans_stale_clients(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(main, "monotonic", lambda: now[0])
    monkeypatch.setattr(main, "RATE_LIMIT", 2)
    monkeypatch.setattr(main, "_rate", {})
    monkeypatch.setattr(main, "_rate_lock", threading.Lock())
    monkeypatch.setattr(main, "_rate_last_cleanup", 0.0)

    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/health").status_code == 200
    limited = client.get("/api/v1/health")
    assert limited.status_code == 429
    assert limited.headers["x-content-type-options"] == "nosniff"

    main._check_rate("stale-client")
    now[0] = 30.0
    main._check_rate("recent-client")
    now[0] = 61.0
    main._check_rate("new-client")

    assert "stale-client" not in main._rate
    assert "recent-client" in main._rate

def test_rate_limit_evicts_oldest_client_at_capacity(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(main, "monotonic", lambda: now[0])
    monkeypatch.setattr(main, "_MAX_RATE_CLIENTS", 2)
    monkeypatch.setattr(main, "_rate", {})
    monkeypatch.setattr(main, "_rate_lock", threading.Lock())
    monkeypatch.setattr(main, "_rate_last_cleanup", 0.0)

    main._check_rate("first-client")
    now[0] = 1.0
    main._check_rate("second-client")
    now[0] = 2.0
    main._check_rate("third-client")

    assert len(main._rate) == 2
    assert "first-client" not in main._rate
    assert "second-client" in main._rate
    assert "third-client" in main._rate

def test_rate_limit_is_atomic_under_concurrent_requests(monkeypatch):
    monkeypatch.setattr(main, "RATE_LIMIT", 8)
    monkeypatch.setattr(main, "_rate", {})
    monkeypatch.setattr(main, "_rate_lock", threading.Lock())
    barrier = threading.Barrier(32)

    def check_rate():
        barrier.wait(timeout=5)
        try:
            main._check_rate("same-client")
        except main.HTTPException as error:
            assert error.status_code == 429
            return False
        return True

    with ThreadPoolExecutor(max_workers=32) as executor:
        results = list(executor.map(lambda _: check_rate(), range(32)))

    assert sum(results) == 8
    assert len(main._rate["same-client"]) == 8
