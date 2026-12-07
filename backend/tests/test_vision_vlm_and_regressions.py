import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.engine.render.block import render_model
from app.engine.spec import QK_NORM_MODEL_TYPES, parse_config
from app.graph.mapping import map_tensor, map_tensor_full
from app.graph.tensors import TensorInfo
from app.graph.topology import build_graph

FIX = pathlib.Path(__file__).resolve().parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIX / name).read_text())


# --- 1. Pure Vision Encoders ---


def test_pure_vision_fixtures_and_invariants():
    # ViT-Base
    vit = parse_config(_load("vit_base.json"), name="vit-base")
    assert vit.modality == "vision"
    assert vit.vocab_size is None
    assert vit.context_length == 0
    assert vit.kv_cache_per_token_bytes == 0
    assert vit.vision is not None
    assert vit.vision.attention.is_causal is False
    assert vit.vision.has_cls_token is True
    assert vit.vision.num_patches == 196
    assert vit.vision.num_vision_tokens == 197
    assert vit.vision.head_type == "classifier"
    assert vit.vision.num_labels == 2

    # CLIP dual-encoder contrastive -> Vision encoder without fabricating causal decoder
    clip = parse_config(_load("clip_vit_l14.json"), name="clip-vit-l14")
    assert clip.modality == "vision"
    assert clip.vocab_size is None
    assert clip.vision is not None
    assert clip.vision.attention.is_causal is False
    assert clip.vision.pre_norm is True
    assert clip.vision.has_cls_token is True
    assert clip.vision.num_patches == 256
    assert clip.vision.head_type == "projection"
    assert clip.vision.projection_dim == 768
    assert clip.metadata_note and "Dual-encoder contrastive" in clip.metadata_note

    # SigLIP SO400M
    siglip = parse_config(_load("siglip_so400m.json"), name="siglip-so400m")
    assert siglip.modality == "vision"
    assert siglip.vision is not None
    assert siglip.vision.has_cls_token is False
    assert siglip.vision.attention.is_causal is False
    assert siglip.vision.head_type == "map_head"
    assert siglip.vision.num_patches == (384 // 14) ** 2

    # DINOv2 with registers
    dinov2 = parse_config(_load("dinov2_reg.json"), name="dinov2-reg")
    assert dinov2.modality == "vision"
    assert dinov2.vision is not None
    assert dinov2.vision.has_cls_token is True
    assert dinov2.vision.num_register_tokens == 4
    assert dinov2.vision.layerscale is True
    assert dinov2.vision.num_patches == 37 * 37
    assert dinov2.vision.num_vision_tokens == 1 + 4 + 37 * 37

    for spec in (vit, clip, siglip, dinov2):
        svg = render_model(spec)
        assert "<svg" in svg
        assert "Masked" not in svg
        assert "Output logits" not in svg
        assert "Sample input text" not in svg
        assert "Bidirectional" in svg
        if spec is siglip:
            assert "FeedForward (GELU) module" in svg
            assert "GeGLU" not in svg

        # Config-only graph: must not fabricate vision_block:0:* internals
        g_cfg = build_graph("org/" + spec.name, spec, [], False, "config only")
        assert g_cfg.modality == "vision"
        assert g_cfg.confidence == "partial"
        assert g_cfg.validate_graph() == []
        assert not any(n.id.startswith("vision_block:0:") for n in g_cfg.nodes)


# --- 2. VLM Architectures ---


def test_vlm_fixtures_and_math():
    qwen3_vl_moe = parse_config(_load("qwen3_vl_moe.json"), name="qwen3-vl-moe")
    assert qwen3_vl_moe.modality == "vlm"
    assert qwen3_vl_moe.num_layers == 48
    assert qwen3_vl_moe.attention.qk_norm is True
    assert qwen3_vl_moe.vision is not None
    assert qwen3_vl_moe.vision.num_layers == 27
    assert qwen3_vl_moe.vision.post_norm is False
    assert qwen3_vl_moe.vision.attention.qkv_fused is True
    assert qwen3_vl_moe.projector is not None
    assert qwen3_vl_moe.projector.kind == "qwen_spatial_merger"
    assert qwen3_vl_moe.projector.in_dim == 1152 * 4
    assert qwen3_vl_moe.projector.out_dim == 2048
    assert qwen3_vl_moe.moe is not None
    assert qwen3_vl_moe.moe.num_experts == 128
    assert qwen3_vl_moe.moe.experts_per_tok == 8
    assert qwen3_vl_moe.active_params == 3_796_885_232
    assert qwen3_vl_moe.fusion is not None
    assert qwen3_vl_moe.fusion.strategy == "token_concat"
    assert qwen3_vl_moe.fusion.mrope_section == [24, 20, 20]
    assert qwen3_vl_moe.fusion.image_token_index == 151655

    # Qwen2.5-VL-7B
    qvl = parse_config(_load("qwen2_5_vl_7b.json"), name="qwen2.5-vl-7b")
    assert qvl.modality == "vlm"
    assert qvl.attention.qk_norm is False  # Qwen2.5 text decoder has no QK-norm
    assert qvl.vision is not None and qvl.projector is not None and qvl.fusion is not None
    assert qvl.vision.num_layers == 32
    assert qvl.vision.patch_embed_kind == "conv3d"
    assert qvl.vision.temporal_patch_size == 2
    assert qvl.vision.image_size is None
    assert qvl.vision.num_patches is None
    assert qvl.vision.positional == "rope_2d"
    assert qvl.vision.mlp_type == "swiglu"
    assert qvl.vision.attention.attention_mode == "windowed_plus_full"
    assert qvl.vision.attention.window_size == 112
    assert qvl.vision.attention.fullatt_block_indexes == [7, 15, 23, 31]
    assert qvl.projector.kind == "qwen_spatial_merger"
    assert qvl.projector.spatial_merge_size == 2
    assert qvl.projector.in_dim == 1280 * 4
    assert qvl.projector.out_dim == 3584
    assert qvl.projector.estimated_params == 1280 + (5120 * 5120 + 5120) + (5120 * 3584 + 3584)
    assert qvl.fusion.mrope_section == [16, 24, 24]

    # LLaVA-1.5-7B
    llava = parse_config(_load("llava_1_5_7b.json"), name="llava-1.5-7b")
    assert llava.modality == "vlm"
    assert llava.projector is not None
    assert llava.projector.kind == "mlp2x_gelu"
    assert llava.projector.vision_feature_layer == -2
    assert llava.projector.vision_feature_select_strategy == "default"
    assert llava.projector.tokens_per_image == (336 // 14) ** 2  # 576, CLS stripped

    # Gemma 3 4B
    gemma3 = parse_config(_load("gemma3_4b.json"), name="gemma3-4b")
    assert gemma3.modality == "vlm"
    assert gemma3.norm_mode == "sandwich"
    assert gemma3.attention.qk_norm is True
    assert gemma3.tied_embeddings is True  # omitted in config -> True
    assert gemma3.projector is not None and gemma3.fusion is not None
    assert gemma3.projector.kind == "gemma3_avg_pool_proj"
    assert gemma3.projector.tokens_per_image == 256
    assert gemma3.projector.spatial_merge_size == 4  # sqrt(4096 / 256)
    assert gemma3.fusion.image_token_bidirectional is True

    # Llama-3.2-11B-Vision (Mllama)
    mllama = parse_config(_load("llama3_2_11b_vision.json"), name="llama-3.2-11b-vision")
    assert mllama.modality == "vlm"
    assert mllama.vision is not None and mllama.projector is not None and mllama.fusion is not None
    assert mllama.vision.num_global_layers == 8
    assert mllama.vision.vision_output_dim == 7680
    assert mllama.projector.kind == "linear"
    assert mllama.projector.in_dim == 7680
    assert mllama.fusion.strategy == "cross_attention"
    assert mllama.fusion.cross_attention_layers == [3, 8, 13, 18, 23, 28, 33, 38]
    mllama_no_cross_cfg = _load("llama3_2_11b_vision.json")
    mllama_no_cross_cfg["text_config"]["cross_attention_layers"] = []
    mllama_no_cross = parse_config(mllama_no_cross_cfg, name="mllama-no-cross")
    assert mllama.total_params > mllama_no_cross.total_params

    # InternVL2.5-8B (uses llm_config!)
    internvl = parse_config(_load("internvl2_5_8b.json"), name="internvl2.5-8b")
    assert internvl.modality == "vlm"
    assert internvl.hidden_size == 3584
    assert internvl.vision is not None and internvl.projector is not None
    assert internvl.vision.attention.qk_norm is True
    assert internvl.vision.layerscale is True
    assert internvl.projector.kind == "pixel_unshuffle_mlp"
    assert internvl.projector.spatial_merge_size == 2
    assert internvl.projector.in_dim == 1024 * 4
    assert internvl.projector.tokens_per_image == ((448 // 14) ** 2) // 4  # 256

    # Pixtral-12B (Mistral3)
    pixtral = parse_config(_load("pixtral_12b.json"), name="pixtral-12b")
    assert pixtral.modality == "vlm"
    assert pixtral.vision is not None and pixtral.projector is not None
    assert pixtral.vision.positional == "rope_2d"
    assert pixtral.vision.attention.attention_mode == "block_diagonal"
    assert pixtral.projector.kind == "pixtral_patch_merger"
    assert pixtral.projector.spatial_merge_size == 2

    for spec in (qvl, llava, gemma3, mllama, internvl, pixtral):
        svg = render_model(spec)
        assert "<svg" in svg
        assert "bidirectional" in svg.lower()
        g_cfg = build_graph("org/" + spec.name, spec, [], False, "config only")
        assert g_cfg.modality == "vlm"
        assert g_cfg.validate_graph() == []
        assert not any(n.id.startswith("block:0:") for n in g_cfg.nodes)
        assert not any(n.id.startswith("vision_block:0:") for n in g_cfg.nodes)


# --- 3. VLM Verified Graph & Mapping ---


def test_mapping_vision_projector_cross_attn_and_llm_families():
    # Vision patterns
    assert map_tensor_full("visual.patch_embed.proj.weight")[:4] == ("vision", None, "vision_patch_embed", "vision_embed")
    assert map_tensor_full("vision_tower.vision_model.encoder.layers.3.self_attn.q_proj.weight")[:4] == ("vision", 3, "vision_q_proj", "vision_attention")
    assert map_tensor_full("vision_model.global_transformer.layers.2.self_attn.o_proj.weight") == ("vision", 2, "vision_o_proj", "vision_attention", None, "global")
    assert map_tensor_full("dinov2.embeddings.register_tokens")[:4] == ("vision", None, "vision_reg_tokens", "vision_embed")
    assert map_tensor_full("visual.blocks.7.attn.qkv.weight")[:4] == ("vision", 7, "vision_qkv_fused", "vision_attention")

    # Projector patterns
    assert map_tensor_full("multi_modal_projector.linear_1.weight")[:4] == ("projector", None, "projector_linear1", "projector")
    assert map_tensor_full("visual.merger.mlp.0.weight")[:4] == ("projector", None, "projector_linear1", "projector")
    assert map_tensor_full("mlp1.1.weight")[:4] == ("projector", None, "projector_linear1", "projector")

    # Gemma 2/3 sandwich norms & language_model prefix
    assert map_tensor_full("language_model.model.layers.4.pre_feedforward_layernorm.weight")[:4] == ("text", 4, "pre_ffn_norm", "norm")
    assert map_tensor_full("language_model.model.layers.4.post_feedforward_layernorm.weight")[:4] == ("text", 4, "post_ffn_norm", "norm")
    assert map_tensor_full("language_model.model.embed_tokens.weight")[:4] == ("text", None, "embedding", "embedding")

    # Qwen3-VL vision, spatial merger, and stacked MoE tensors
    assert map_tensor_full("model.visual.pos_embed.weight")[:4] == (
        "vision", None, "vision_pos_embed", "vision_embed"
    )
    assert map_tensor_full("model.visual.blocks.0.mlp.linear_fc1.weight")[:4] == (
        "vision", 0, "vision_fc1", "vision_mlp"
    )
    assert map_tensor_full("model.visual.blocks.0.mlp.linear_fc2.weight")[:4] == (
        "vision", 0, "vision_fc2", "vision_mlp"
    )
    assert map_tensor_full("model.visual.merger.linear_fc1.weight")[:4] == (
        "projector", None, "projector_linear1", "projector"
    )
    assert map_tensor_full("model.visual.merger.linear_fc2.weight")[:4] == (
        "projector", None, "projector_linear2", "projector"
    )
    assert map_tensor_full("model.language_model.layers.0.mlp.experts.gate_up_proj")[:4] == (
        "text", 0, "expert_gate_up_fused", "moe_expert"
    )
    assert map_tensor_full("model.language_model.layers.0.mlp.experts.down_proj")[:4] == (
        "text", 0, "expert_down", "moe_expert"
    )

    # Cross-attention
    assert map_tensor_full("language_model.model.layers.3.cross_attn.q_proj.weight")[:4] == ("text", 3, "cross_q_proj", "cross_attention")
    assert map_tensor_full("language_model.model.layers.3.cross_attn_attn_gate")[:4] == ("text", 3, "cross_attn_gate", "cross_attention")

    # GPT-2, Mixtral, Phi-3/4
    assert map_tensor("transformer.h.5.attn.c_attn.weight") == (5, "attention_qkv_fused", "attention", None)
    assert map_tensor("transformer.h.5.ln_1.bias") == (5, "input_norm", "norm", None)
    assert map_tensor("transformer.ln_f.weight") == (None, "final_norm", "norm", None)
    assert map_tensor("model.layers.2.block_sparse_moe.experts.6.w1.weight") == (2, "expert", "moe_expert", 6)
    assert map_tensor("model.layers.2.block_sparse_moe.gate.weight") == (2, "router", "moe_router", None)
    assert map_tensor("model.layers.1.self_attn.qkv_proj.weight") == (1, "attention_qkv_fused", "attention", None)
    assert map_tensor("model.layers.1.mlp.gate_up_proj.weight") == (1, "mlp_gate_up_fused", "mlp", None)


def test_vlm_graph_from_tensors():
    spec = parse_config(_load("qwen2_5_vl_7b.json"), name="qwen2.5-vl-7b")
    ts = [
        TensorInfo("visual.patch_embed.proj.weight", [1280, 3, 2, 14, 14], "BF16", 1280 * 3 * 2 * 14 * 14, 0, "s1"),
        TensorInfo("visual.blocks.0.norm1.weight", [1280], "BF16", 1280, 0, "s1"),
        TensorInfo("visual.blocks.0.attn.qkv.weight", [3840, 1280], "BF16", 3840 * 1280, 0, "s1"),
        TensorInfo("visual.blocks.0.mlp.gate_proj.weight", [3420, 1280], "BF16", 3420 * 1280, 0, "s1"),
        TensorInfo("visual.merger.mlp.0.weight", [5120, 5120], "BF16", 5120 * 5120, 0, "s1"),
        TensorInfo("model.embed_tokens.weight", [152064, 3584], "BF16", 152064 * 3584, 0, "s2"),
        TensorInfo("model.layers.0.input_layernorm.weight", [3584], "BF16", 3584, 0, "s2"),
        TensorInfo("model.layers.0.self_attn.q_proj.weight", [3584, 3584], "BF16", 3584 * 3584, 0, "s2"),
        TensorInfo("model.layers.0.mlp.gate_proj.weight", [18944, 3584], "BF16", 18944 * 3584, 0, "s2"),
    ]
    g = build_graph("Qwen/Qwen2.5-VL-7B-Instruct", spec, ts, True, None)
    assert g.validate_graph() == []
    ids = {n.id for n in g.nodes}
    assert {"vision_embed", "vision_blocks", "vision_block:0", "projector", "mm_fusion", "embed", "blocks", "block:0"}.issubset(ids)
    assert any(n.id == "vision_block:0:attn_qkv" for n in g.nodes)
    assert any(n.id == "block:0:attn_qkv" for n in g.nodes)


def test_qwen3_vl_moe_config_and_safetensors_topology():
    spec = parse_config(_load("qwen3_vl_moe.json"), name="qwen3-vl-moe")
    g_config = build_graph("Qwen/Qwen3-VL-30B-A3B-Instruct", spec, [], False, "config only")
    assert g_config.modality == "vlm"
    assert len(g_config.layers) == 48
    assert len(g_config.vision_layers) == 27

    def tensor(name: str, shape: list[int]) -> TensorInfo:
        numel = 1
        for dim in shape:
            numel *= dim
        return TensorInfo(name, shape, "BF16", numel, numel * 2, "model-00001-of-00013.safetensors")

    tensors = [
        tensor("model.visual.patch_embed.proj.weight", [1152, 3, 2, 16, 16]),
        tensor("model.visual.pos_embed.weight", [2304, 1152]),
        tensor("model.visual.blocks.0.norm1.weight", [1152]),
        tensor("model.visual.blocks.0.attn.qkv.weight", [3456, 1152]),
        tensor("model.visual.blocks.0.mlp.linear_fc1.weight", [4304, 1152]),
        tensor("model.visual.blocks.0.mlp.linear_fc2.weight", [1152, 4304]),
        tensor("model.visual.merger.norm.weight", [1152]),
        tensor("model.visual.merger.linear_fc1.weight", [4608, 4608]),
        tensor("model.visual.merger.linear_fc2.weight", [2048, 4608]),
        tensor("model.language_model.embed_tokens.weight", [151936, 2048]),
        tensor("model.language_model.layers.0.input_layernorm.weight", [2048]),
        tensor("model.language_model.layers.0.self_attn.q_proj.weight", [4096, 2048]),
        tensor("model.language_model.layers.0.mlp.gate.weight", [128, 2048]),
        tensor("model.language_model.layers.0.mlp.experts.gate_up_proj", [128, 1536, 2048]),
        tensor("model.language_model.layers.0.mlp.experts.down_proj", [128, 2048, 768]),
    ]
    g = build_graph("Qwen/Qwen3-VL-30B-A3B-Instruct", spec, tensors, True, None)
    assert g.validate_graph() == []
    assert g.layers == [0]
    assert g.vision_layers == [0]
    assert g.unknowns == []
    ids = {node.id for node in g.nodes}
    assert {
        "vision_embed",
        "vision_blocks",
        "vision_block:0:attn_qkv",
        "vision_block:0:mlp",
        "projector",
        "mm_fusion",
        "block:0:router",
        "block:0:experts",
    }.issubset(ids)
    expert_node = next(node for node in g.nodes if node.id == "block:0:experts")
    assert expert_node.params == 128 * 1536 * 2048 + 128 * 2048 * 768
    assert expert_node.evidence == "2 packed expert tensors in layer 0"


# --- 4. LLM Accuracy Regressions ---


def test_llm_spec_accuracy_fixes():
    # 1. qwen2_5 / qwen2.5 NOT in QK_NORM_MODEL_TYPES
    assert "qwen2_5" not in QK_NORM_MODEL_TYPES
    assert "qwen2.5" not in QK_NORM_MODEL_TYPES

    # 2. tie_word_embeddings defaults to True when omitted, False when explicit
    base = {
        "model_type": "llama",
        "hidden_size": 1024,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "intermediate_size": 2048,
        "vocab_size": 32000,
    }
    assert parse_config(base).tied_embeddings is True
    assert parse_config({**base, "tie_word_embeddings": False}).tied_embeddings is False

    # 3. norm_type detects layer_norm_eps and counts 2*h per norm (weight + bias)
    phi_like = parse_config({**base, "model_type": "phi", "layer_norm_eps": 1e-5, "hidden_act": "gelu", "tie_word_embeddings": False})
    assert phi_like.norm_type == "layernorm"

    # 4. Sandwich norm (4 norms/layer) vs Pre-norm (2 norms/layer)
    g2_pre = parse_config({**base, "model_type": "llama", "hidden_act": "gelu_pytorch_tanh", "tie_word_embeddings": True})
    g2_sand = parse_config({**base, "model_type": "gemma2", "hidden_act": "gelu_pytorch_tanh", "tie_word_embeddings": True})
    assert g2_sand.norm_mode == "sandwich"
    # Difference should be exactly 2 extra norms * h * num_layers = 2 * 1024 * 4 = 8192
    assert g2_sand.total_params - g2_pre.total_params == 2 * 1024 * 4

    # 5. mlp_bias respected on gated and non-gated FFNs
    s_nobias = parse_config({**base, "hidden_act": "silu", "mlp_bias": False})
    s_bias = parse_config({**base, "hidden_act": "silu", "mlp_bias": True})
    assert s_bias.total_params - s_nobias.total_params == 4 * (2 * 2048 + 1024)

    # 6. Qwen2 per-projection attention bias (Q/K/V bias only, no O bias)
    qwen2 = parse_config({**base, "model_type": "qwen2", "num_key_value_heads": 2, "hidden_act": "silu"})
    assert qwen2.attention.qkv_bias is True
    assert qwen2.attention.o_proj_bias is False

    # 7. OLMo2 QK-norm uses q_dim + kv_dim (2*hidden_size for MHA) instead of 2*head_dim
    olmo2 = parse_config({**base, "model_type": "olmo2", "hidden_act": "silu", "tie_word_embeddings": False})
    llama_qk = parse_config({**base, "model_type": "llama", "qk_norm": True, "hidden_act": "silu", "tie_word_embeddings": False})
    # Difference per layer = (1024 + 1024) - (2 * 128) = 1792
    assert olmo2.total_params - llama_qk.total_params == 4 * (2048 - 256)

    # 8. MoE decoder_sparse_step, mlp_only_layers, shared_expert_intermediate_size
    moe_cfg = {
        **base,
        "model_type": "qwen3_moe",
        "hidden_act": "silu",
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 512,
        "decoder_sparse_step": 2,
        "mlp_only_layers": [1],
        "shared_expert_intermediate_size": 1536,
    }
    moe_spec = parse_config(moe_cfg)
    assert moe_spec.moe is not None
    assert moe_spec.moe.decoder_sparse_step == 2
    assert moe_spec.moe.mlp_only_layers == [1]
    assert moe_spec.moe.shared_expert_intermediate_size == 1536
    # With step=2 and mlp_only_layers=[1], only layer 3 (1-indexed 4) is MoE (0, 2 fail step, 1 in mlp_only_layers)
    dense_equiv = parse_config({**base, "model_type": "llama", "hidden_act": "silu"})
    assert moe_spec.total_params > dense_equiv.total_params


def test_mla_topology_no_double_count_and_exact_dims():
    ds_cfg = {
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "hidden_size": 7168,
        "num_hidden_layers": 4,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "intermediate_size": 18432,
        "vocab_size": 129280,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
    }
    spec = parse_config(ds_cfg, name="deepseek-v3")
    ts = [
        TensorInfo("model.layers.0.input_layernorm.weight", [7168], "BF16", 7168, 0, "s1"),
        TensorInfo("model.layers.0.self_attn.q_a_proj.weight", [1536, 7168], "BF16", 1536 * 7168, 0, "s1"),
        TensorInfo("model.layers.0.self_attn.q_b_proj.weight", [24576, 1536], "BF16", 24576 * 1536, 0, "s1"),
        TensorInfo("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", [576, 7168], "BF16", 576 * 7168, 0, "s1"),
        TensorInfo("model.layers.0.self_attn.kv_b_proj.weight", [32768, 512], "BF16", 32768 * 512, 0, "s1"),
        TensorInfo("model.layers.0.self_attn.o_proj.weight", [7168, 16384], "BF16", 7168 * 16384, 0, "s1"),
    ]
    g = build_graph("deepseek-ai/DeepSeek-V3", spec, ts, True, None)
    assert g.validate_graph() == []
    nodes = {n.id: n for n in g.nodes}
    assert nodes["block:0:attn_qa"].params == 1536 * 7168
    assert nodes["block:0:attn_qb"].params == 24576 * 1536  # NOT double-counted with q_a!
    assert nodes["block:0:attn_qb"].out_dim == 128 * (128 + 64)
    assert nodes["block:0:attn_kvb"].out_dim == 128 * (128 + 128)
    assert nodes["block:0:attn_o"].in_dim == 128 * 128
    assert nodes["block:0:attn_o"].params == 7168 * 16384
