import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app.engine.spec import parse_config
from app.graph.export import graph_to_svg
from app.graph.mapping import map_tensor
from app.graph.tensors import TensorInfo
from app.graph.topology import build_graph
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app, raise_server_exceptions=False)
FIX = pathlib.Path(__file__).resolve().parent / "fixtures"

def test_mapping():
    assert map_tensor("model.layers.0.self_attn.q_proj.weight") == (0, "attention", "attention", None)
    assert map_tensor("model.embed_tokens.weight")[1] == "embedding"
    assert map_tensor("lm_head.weight")[1] == "lm_head"
    assert map_tensor("model.layers.3.mlp.experts.17.gate_proj.weight")[3] == 17
    assert map_tensor("model.layers.0.self_attn.q_a_proj.weight")[1] == "attention_q_a"
    assert map_tensor("totally.custom.tensor")[1] == "unknown"

def test_graph_dense_from_tensors():
    spec = parse_config(json.loads((FIX / "qwen3_06b.json").read_text()), name="t")
    ts = [TensorInfo("model.embed_tokens.weight", [151936, 1024], "BF16", 151936*1024, 0, "model.safetensors"),
          TensorInfo("model.layers.0.input_layernorm.weight", [1024], "BF16", 1024, 2048, "model.safetensors"),
          TensorInfo("model.layers.0.self_attn.q_proj.weight", [2048, 1024], "BF16", 2048*1024, 0, "model.safetensors"),
          TensorInfo("model.layers.0.mlp.gate_proj.weight", [3072, 1024], "BF16", 3072*1024, 0, "model.safetensors")]
    g = build_graph("org/test", spec, ts, True, None)
    assert g.validate_graph() == []
    assert g.metadata_source == "safetensors" and g.verified_params > 0
    labels = " ".join(n.label for n in g.nodes)
    assert "embeddings" in labels.lower() and "Layer 0" in labels
    svg = graph_to_svg(g)
    assert "<svg" in svg and "architecture graph" in svg

def test_graph_config_only():
    spec = parse_config(json.loads((FIX / "qwen3_06b.json").read_text()), name="t")
    g = build_graph("org/test", spec, [], False, "no safetensors")
    assert g.confidence == "partial" and g.metadata_source == "config_only"
    assert not any(n.id.startswith("block:0:") for n in g.nodes)  # no fabricated internals

def test_live_graph():
    r = client.get("/api/v1/models/graph", params={"model": "Qwen/Qwen2.5-1.5B-Instruct"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["metadata_source"] == "safetensors" and d["verified_params"] > 1_000_000_000
    ids = {n["id"] for n in d["nodes"]}
    assert "embed" in ids and "blocks" in ids
    r2 = client.get("/api/v1/models/graph", params={"model": "Qwen/Qwen2.5-1.5B-Instruct", "layer": 0})
    assert r2.status_code == 200 and any("attn" in n["id"] for n in r2.json()["nodes"])
    r3 = client.get("/api/v1/models/tensors", params={"model": "Qwen/Qwen2.5-1.5B-Instruct", "layer": 0, "limit": 5})
    assert r3.status_code == 200 and r3.json()["available"] and len(r3.json()["tensors"]) == 5
    r4 = client.get("/api/v1/models/graph/download", params={"model": "Qwen/Qwen2.5-1.5B-Instruct", "format": "png", "scale": 1})
    assert r4.status_code == 200 and r4.content[:4] == b"\x89PNG"


def test_smollm3_rotary_schedule():
    cfg = json.loads((FIX / "smollm3_3b.json").read_text())
    spec = parse_config(cfg)
    assert spec.rope_layers == [True, True, True, False] * 9
    assert parse_config(dict(cfg, no_rope_layer_interval=1)).rope_layers == spec.rope_layers
    cfg.pop("no_rope_layers")
    assert parse_config(cfg).rope_layers == spec.rope_layers
    for layer in (2, 3):
        tensor = TensorInfo(f"model.layers.{layer}.self_attn.q_proj.weight", [2048, 2048], "BF16", 2048**2, 0, "model.safetensors")
        graph = build_graph("smollm3", spec, [tensor], True, None, rep_layer=layer)
        assert any(n.id.endswith(":rope") for n in graph.nodes) == (layer == 2)


def test_olmo3_post_norm():
    spec = parse_config(json.loads((FIX / "olmo3_7b.json").read_text()))
    assert spec.norm_mode == "post"
    assert spec.attention.qk_norm and not spec.attention.qk_norm_per_head
    assert spec.layer_types == (["sliding_attention"] * 3 + ["full_attention"]) * 8
    assert spec.attention.sliding_pattern == "24 local / 8 global"
    tensors = [
        TensorInfo(f"model.layers.0.{key}.weight", [4096], "BF16", 4096, 0, "model.safetensors")
        for key in ("post_attention_layernorm", "post_feedforward_layernorm", "self_attn.q_norm")
    ]
    graph = build_graph("olmo3", spec, tensors, True, None)
    nodes = {node.id.split(":")[-1]: node for node in graph.nodes}
    assert nodes["norm1"].tensors[0].name == tensors[0].name
    assert nodes["norm2"].tensors[0].name == tensors[1].name
    assert nodes["qk_norm"].tensors[0].name == tensors[2].name
    assert any(e.src.endswith(":mlp") and e.dst.endswith(":norm2") for e in graph.edges)


def test_qwen_hybrid_layers_and_metadata():
    for fixture, heads, kv in (("qwen4_35b_a3b.json", 32, 20480), ("qwen35_08b.json", 16, 12288)):
        spec = parse_config(json.loads((FIX / fixture).read_text()))
        assert spec.delta.valueHeads == heads
        assert spec.vision.norm_type == "layernorm" and not spec.vision.post_norm
        assert not spec.vision.has_cls_token
        assert spec.projector.kind == "qwen_spatial_merger"
        assert spec.fusion.mrope_section == [11, 11, 10]
        assert spec.rope_theta == 10000000
        assert spec.kv_cache_per_token_bytes == kv
        for layer, key in ((2, "linear_attn.out_proj"), (3, "self_attn.o_proj")):
            tensor = TensorInfo(f"model.language_model.layers.{layer}.{key}.weight", [8, 8], "BF16", 64, 0, "model.safetensors")
            graph = build_graph(fixture, spec, [tensor], True, None, rep_layer=layer)
            ops = {n.id.split(":")[-1] for n in graph.nodes}
            assert ("linear_attn" in ops) == (layer == 2)
            assert ("softmax" in ops) == (layer == 3)
            assert ("rope" in ops) == (layer == 3)


def test_qwen4_auxiliary_modules():
    for key, module in (
        ("linear_attn.A_log", "linear_attn"),
        ("linear_attn.unrecognized.weight", "unknown"),
        ("attn_hyper_connection.hc_norm.weight", "attn_hyper"),
        ("mlp_hyper_connection.block_inject_weight.weight", "mlp_hyper"),
        ("ple.ple_embedding.ngram_embedding.shard_127.weight", "ple"),
        ("self_attn.indexer.index_qk_proj.weight", "qsa_indexer"),
        ("mlp.shared_expert_gate.weight", "shared_expert_gate"),
        ("mlp.experts.3.gate_proj.weight_scale_inv", "quant_scale"),
    ):
        assert map_tensor("model.language_model.layers.2." + key)[:2] == (2, module)
    assert map_tensor("mtp.layers.0.self_attn.q_proj.weight")[:2] == (None, "mtp")


def test_qwen4_ngram_checkpoint_layout():
    spec = parse_config(json.loads((FIX / "qwen4_35b_a3b.json").read_text()))
    table, = spec.delta.tables
    assert (table.layer, table.order, table.headsPerOrder) == (1, 3, 8)
    assert (table.rows, table.width, table.shards, table.kernel) == (160003584, 128, 128, 4)
    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    shard = TensorInfo(name, [1250028, 128], "BF16", 1250028 * 128, 0, "model.safetensors")
    graph = build_graph("qwen4", spec, [shard], True, None, rep_layer=1)
    node = next(n for n in graph.nodes if n.id.endswith(":ngram_table"))
    assert node.confidence == "partial" and node.estimated_params == 20480458752
    assert any(e.src.endswith(":ple_update") and e.dst.endswith(":norm1") for e in graph.edges)
    assert not parse_config(json.loads((FIX / "qwen35_08b.json").read_text())).delta.tables
