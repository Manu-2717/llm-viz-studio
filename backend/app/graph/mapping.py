"""Tensor-name -> module hierarchy parser. Extensible via regex adapters; unknowns preserved."""
from __future__ import annotations

import re

_V_LAYER_PRE = (
    r"^(?:model\.)?(?:"
    r"(?:vision_tower\.(?:vision_model\.)?|vision_model\.|vit\.|dinov2\.)(?:encoder|transformer)\.(?:layers|layer)"
    r"|visual\.blocks"
    r"|(?:encoder|transformer)\.(?:layers|layer)"
    r")\.(?P<layer>\d+)\."
)
_V_GLOBAL_PRE = r"^(?:model\.)?vision_model\.global_transformer\.layers\.(?P<layer>\d+)\."
_TXT_PRE = r"(?:(?:model\.)?language_model\.(?:model\.)?|model\.)?"

# (regex, component, module, category, vision_stage) — first match wins.
_PATTERNS: list[tuple[re.Pattern, str, str, str, str | None]] = [
    # --- A. Vision Embeddings & Pre/Post Norms ---
    (re.compile(r"^(?:model\.)?(?:vision_tower\.(?:vision_model\.)?|vision_model\.|visual\.|vit\.|dinov2\.)?embeddings\.(?:patch_embeddings\.projection|patch_embedding)\.(?:weight|bias)$"), "vision", "vision_patch_embed", "vision_embed", None),
    (re.compile(r"^(?:model\.)?visual\.patch_embed\.proj\.(?:weight|bias)$"), "vision", "vision_patch_embed", "vision_embed", None),
    (re.compile(r"^(?:model\.)?(?:vision_tower\.|vision_model\.)?patch_(?:conv|embedding)\.(?:weight|bias)$"), "vision", "vision_patch_embed", "vision_embed", None),
    (re.compile(r"^(?:model\.)?(?:vision_tower\.(?:vision_model\.)?|vision_model\.|vit\.|dinov2\.)?(?:embeddings\.)?(?:class_embedding|cls_token)$"), "vision", "vision_cls_token", "vision_embed", None),
    (re.compile(r"^(?:model\.)?(?:vit\.|dinov2\.)?embeddings\.register_tokens$"), "vision", "vision_reg_tokens", "vision_embed", None),
    (re.compile(r"^(?:model\.)?(?:vision_tower\.(?:vision_model\.)?|vision_model\.|vit\.|dinov2\.)?(?:embeddings\.)?(?:position_embedding(?:\.weight)?|position_embeddings|gated_positional_embedding\.(?:embedding|gate)|pre_tile_positional_embedding\.(?:embedding|gate)|post_tile_positional_embedding\.(?:embedding|gate))$"), "vision", "vision_pos_embed", "vision_embed", None),
    (re.compile(r"^(?:model\.)?visual\.pos_embed\.weight$"), "vision", "vision_pos_embed", "vision_embed", None),
    (re.compile(r"^(?:model\.)?(?:vision_tower\.(?:vision_model\.)?|vision_model\.)?(?:pre_layrnorm|pre_layernorm|ln_pre)\.(?:weight|bias)$"), "vision", "vision_pre_norm", "vision_norm", None),
    (re.compile(r"^(?:model\.)?(?:vision_tower\.(?:vision_model\.)?|vision_model\.|vit\.|dinov2\.)(?:post_layernorm|layernorm|norm)\.(?:weight|bias)$"), "vision", "vision_post_norm", "vision_norm", None),
    (re.compile(r"^(?:post_layernorm|layernorm)\.(?:weight|bias)$"), "vision", "vision_post_norm", "vision_norm", None),

    # --- B. Vision Global Transformer Layer Blocks (Mllama) ---
    (re.compile(_V_GLOBAL_PRE + r"(?:input_layernorm|layernorm_before|layer_norm1|norm1|attention_norm)\.(?:weight|bias)$"), "vision", "vision_norm1", "vision_norm", "global"),
    (re.compile(_V_GLOBAL_PRE + r"(?:post_attention_layernorm|layernorm_after|layer_norm2|norm2|ffn_norm)\.(?:weight|bias)$"), "vision", "vision_norm2", "vision_norm", "global"),
    (re.compile(_V_GLOBAL_PRE + r"(?:self_attn|attention\.attention|attn|attention)\.(?:q_proj|query)\.(?:weight|bias)$"), "vision", "vision_q_proj", "vision_attention", "global"),
    (re.compile(_V_GLOBAL_PRE + r"(?:self_attn|attention\.attention|attn|attention)\.(?:k_proj|key)\.(?:weight|bias)$"), "vision", "vision_k_proj", "vision_attention", "global"),
    (re.compile(_V_GLOBAL_PRE + r"(?:self_attn|attention\.attention|attn|attention)\.(?:v_proj|value)\.(?:weight|bias)$"), "vision", "vision_v_proj", "vision_attention", "global"),
    (re.compile(_V_GLOBAL_PRE + r"(?:self_attn|attention|attn)\.(?:o_proj|out_proj|proj|output\.dense)\.(?:weight|bias)$"), "vision", "vision_o_proj", "vision_attention", "global"),
    (re.compile(_V_GLOBAL_PRE + r"(?:gate_attn|gate_ffn)$"), "vision", "vision_gate", "vision_norm", "global"),
    (re.compile(_V_GLOBAL_PRE + r"(?:mlp\.fc1|intermediate\.dense|mlp\.weights_in)\.(?:weight|bias)$"), "vision", "vision_fc1", "vision_mlp", "global"),
    (re.compile(_V_GLOBAL_PRE + r"(?:mlp\.fc2|output\.dense|mlp\.weights_out)\.(?:weight|bias)$"), "vision", "vision_fc2", "vision_mlp", "global"),

    # --- B2. Vision Encoder Layer Blocks (Local / Main) ---
    (re.compile(_V_LAYER_PRE + r"(?:input_layernorm|layernorm_before|layer_norm1|norm1|attention_norm)\.(?:weight|bias)$"), "vision", "vision_norm1", "vision_norm", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:post_attention_layernorm|layernorm_after|layer_norm2|norm2|ffn_norm)\.(?:weight|bias)$"), "vision", "vision_norm2", "vision_norm", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:self_attn|attention\.attention|attn|attention)\.(?:q_proj|query)\.(?:weight|bias)$"), "vision", "vision_q_proj", "vision_attention", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:self_attn|attention\.attention|attn|attention)\.(?:k_proj|key)\.(?:weight|bias)$"), "vision", "vision_k_proj", "vision_attention", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:self_attn|attention\.attention|attn|attention)\.(?:v_proj|value)\.(?:weight|bias)$"), "vision", "vision_v_proj", "vision_attention", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:self_attn|attention|attn)\.(?:o_proj|out_proj|proj|output\.dense)\.(?:weight|bias)$"), "vision", "vision_o_proj", "vision_attention", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:attn|self_attn)\.qkv\.(?:weight|bias)$"), "vision", "vision_qkv_fused", "vision_attention", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:attn|self_attn)\.q_norm\.(?:weight|bias)$"), "vision", "vision_q_norm", "vision_norm", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:attn|self_attn)\.k_norm\.(?:weight|bias)$"), "vision", "vision_k_norm", "vision_norm", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:layer_scale1\.lambda1|ls1)$"), "vision", "vision_ls1", "vision_norm", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:layer_scale2\.lambda1|ls2)$"), "vision", "vision_ls2", "vision_norm", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:gate_attn|gate_ffn)$"), "vision", "vision_gate", "vision_norm", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:mlp|feed_forward)\.gate_proj\.(?:weight|bias)$"), "vision", "vision_gate_proj", "vision_mlp", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:mlp|feed_forward)\.up_proj\.(?:weight|bias)$"), "vision", "vision_up_proj", "vision_mlp", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:mlp|feed_forward)\.down_proj\.(?:weight|bias)$"), "vision", "vision_down_proj", "vision_mlp", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:mlp\.(?:fc1|linear_fc1)|intermediate\.dense|mlp\.weights_in)\.(?:weight|bias)$"), "vision", "vision_fc1", "vision_mlp", "local"),
    (re.compile(_V_LAYER_PRE + r"(?:mlp\.(?:fc2|linear_fc2)|output\.dense|mlp\.weights_out)\.(?:weight|bias)$"), "vision", "vision_fc2", "vision_mlp", "local"),

    # --- C. Vision Heads ---
    (re.compile(r"^(?:vit\.)?pooler\.dense\.(?:weight|bias)$"), "vision", "vision_pooler", "vision_head", None),
    (re.compile(r"^classifier\.(?:weight|bias)$"), "vision", "vision_classifier", "vision_head", None),
    (re.compile(r"^visual_projection\.weight$"), "vision", "vision_projection", "vision_head", None),
    (re.compile(r"^(?:vision_model\.)?head\.(?:probe|attention\..*|layernorm\..*|mlp\..*)$"), "vision", "vision_map_head", "vision_head", None),

    # --- D. Multimodal Projector & Spatial Merger ---
    (re.compile(r"^(?:model\.)?multi_modal_projector\.linear_1\.(?:weight|bias)$"), "projector", "projector_linear1", "projector", None),
    (re.compile(r"^(?:model\.)?multi_modal_projector\.linear_2\.(?:weight|bias)$"), "projector", "projector_linear2", "projector", None),
    (re.compile(r"^(?:model\.)?multi_modal_projector\.(?:linear\.(?:weight|bias)|weight|bias|mm_input_projection_weight)$"), "projector", "projector_linear", "projector", None),
    (re.compile(r"^(?:model\.)?multi_modal_projector\.mm_soft_emb_norm\.weight$"), "projector", "projector_norm", "projector", None),
    (re.compile(r"^(?:model\.)?multi_modal_projector\.patch_merger\.(?:merging_layer\.(?:weight|bias)|norm\.weight)$"), "projector", "projector_merger", "projector", None),
    (re.compile(r"^(?:model\.)?visual\.merger\.(?:ln_q|norm)\.(?:weight|bias)$"), "projector", "projector_norm", "projector", None),
    (re.compile(r"^(?:model\.)?visual\.merger\.(?:mlp\.0|linear_fc1)\.(?:weight|bias)$"), "projector", "projector_linear1", "projector", None),
    (re.compile(r"^(?:model\.)?visual\.merger\.(?:mlp\.2|linear_fc2)\.(?:weight|bias)$"), "projector", "projector_linear2", "projector", None),
    (re.compile(r"^mlp1\.0\.(?:weight|bias)$"), "projector", "projector_norm", "projector", None),
    (re.compile(r"^mlp1\.1\.(?:weight|bias)$"), "projector", "projector_linear1", "projector", None),
    (re.compile(r"^mlp1\.3\.(?:weight|bias)$"), "projector", "projector_linear2", "projector", None),

    # --- E. LLM Text Decoder + Cross-Attention + New Families ---
    (re.compile(r"^" + _TXT_PRE + r"(?:embed_tokens|wte)\.weight$"), "text", "embedding", "embedding", None),
    (re.compile(r"^(?:transformer\.)?wte\.weight$"), "text", "embedding", "embedding", None),
    (re.compile(r"^(?:transformer\.)?wpe\.weight$"), "text", "pos_embedding", "embedding", None),
    (re.compile(r"^(?:(?:model\.)?language_model\.|model\.)?lm_head\.weight$"), "head", "lm_head", "lm_head", None),
    (re.compile(r"^(?:(?:model\.)?language_model\.(?:model\.)?|model\.)norm\.weight$"), "text", "final_norm", "norm", None),
    (re.compile(r"^(?:transformer\.)?ln_f\.(?:weight|bias)$"), "text", "final_norm", "norm", None),

    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.linear_attn\.(?:A_log|dt_bias|(?:conv1d|in_proj_(?:qkv|z|a|b)|norm|out_proj)\.weight)$"), "text", "linear_attn", "linear_attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.self_attn\.indexer\.(?:index_qk_proj|[qk]_layernorm)\.weight$"), "text", "qsa_indexer", "attention_index", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.ple\.(?:(?:conv1d|key_proj|value_proj|norm_(?:conv|key|query))\.weight|ple_embedding\.(?:layer_multipliers|ngram_heads_(?:offsets|vocab_sizes)|ngram_embedding\.shard_\d+\.weight))$"), "text", "ple", "ple", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.attn_hyper_connection\.(?:hc_norm|input_mix_weight_(?:up|down)|block_inject_weight)\.weight$"), "text", "attn_hyper", "hyper_connection", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.mlp_hyper_connection\.(?:hc_norm|input_mix_weight_(?:up|down)|block_inject_weight)\.weight$"), "text", "mlp_hyper", "hyper_connection", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.mlp\.shared_expert_gate\.weight$"), "text", "shared_expert_gate", "moe_shared", None),
    (re.compile(r"^" + _TXT_PRE + r"hyper_connection_mixer\.(?:hc_norm|input_mix_weight_(?:up|down))\.weight$"), "text", "hyper_mixer", "hyper_connection", None),
    (re.compile(r"^mtp\.(?:(?:pre_fc_norm_|fc_)(?:embedding|hidden)\.weight|hyper_connection_mixer\.\w+\.weight|layers\.\d+\.(?:self_attn|mlp|attn_hyper_connection|mlp_hyper_connection)\.[\w.]+(?:\.weight|_proj))$"), "text", "mtp", "mtp", None),

    # Cross-attention (Mllama)
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.cross_attn\.q_proj\.(?:weight|bias)$"), "text", "cross_q_proj", "cross_attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.cross_attn\.k_proj\.(?:weight|bias)$"), "text", "cross_k_proj", "cross_attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.cross_attn\.v_proj\.(?:weight|bias)$"), "text", "cross_v_proj", "cross_attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.cross_attn\.o_proj\.(?:weight|bias)$"), "text", "cross_o_proj", "cross_attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.cross_attn\.(?:q|k)_norm\.(?:weight|bias)$"), "text", "cross_qk_norm", "norm", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.cross_attn_attn_gate$"), "text", "cross_attn_gate", "cross_attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.cross_attn_mlp_gate$"), "text", "cross_mlp_gate", "cross_attention", None),

    # Sandwich & standard layer norms
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.input_layernorm\.(?:weight|bias)$"), "text", "input_norm", "norm", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.post_attention_layernorm\.(?:weight|bias)$"), "text", "post_attn_norm", "norm", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.pre_feedforward_layernorm\.(?:weight|bias)$"), "text", "pre_ffn_norm", "norm", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.post_feedforward_layernorm\.(?:weight|bias)$"), "text", "post_ffn_norm", "norm", None),

    # Standard / MLA / Fused Attention
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.self_attn\.(q|k|v|o)_proj\.(weight|bias)$"), "text", "attention", "attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.self_attn\.q_a_proj\.weight$"), "text", "attention_q_a", "attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.self_attn\.q_b_proj\.weight$"), "text", "attention_q_b", "attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.self_attn\.(q|kv)_a(_layernorm|_proj).*"), "text", "attention_kv_a", "attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.self_attn\.kv_b_proj\.weight$"), "text", "attention_kv_b", "attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.self_attn\.o_proj\.(?:weight|bias)$"), "text", "attention_o", "attention", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.self_attn\.(q|k|v|o)_norm\.weight$"), "text", "attention_qk_norm", "norm", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.self_attn\.qkv_proj\.(?:weight|bias)$"), "text", "attention_qkv_fused", "attention", None),

    # MLP / MoE
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.mlp\.(gate|up|down)_proj\.(?:weight|bias)$"), "text", "mlp", "mlp", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.mlp\.gate_up_proj\.(?:weight|bias)$"), "text", "mlp_gate_up_fused", "mlp", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\.(gate|up|down)_proj\.(?:weight|bias)$"), "text", "expert", "moe_expert", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.mlp\.shared_experts?\.(gate|up|down)_proj\.(?:weight|bias)$"), "text", "shared_expert", "moe_shared", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.mlp\.(gate|router)\.(?:weight|bias)$"), "text", "router", "moe_router", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.mlp\.experts\.gate_up_proj.*"), "text", "expert_gate_up_fused", "moe_expert", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.mlp\.experts\.down_proj.*"), "text", "expert_down", "moe_expert", None),

    # Mixtral MoE
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.block_sparse_moe\.gate\.(?:weight|bias)$"), "text", "router", "moe_router", None),
    (re.compile(r"^" + _TXT_PRE + r"layers\.(?P<layer>\d+)\.block_sparse_moe\.experts\.(?P<expert>\d+)\.(?:w1|w2|w3)\.weight$"), "text", "expert", "moe_expert", None),

    # GPT-2 (transformer.h.<layer>.*)
    (re.compile(r"^(?:transformer\.)?h\.(?P<layer>\d+)\.ln_1\.(?:weight|bias)$"), "text", "input_norm", "norm", None),
    (re.compile(r"^(?:transformer\.)?h\.(?P<layer>\d+)\.ln_2\.(?:weight|bias)$"), "text", "post_attn_norm", "norm", None),
    (re.compile(r"^(?:transformer\.)?h\.(?P<layer>\d+)\.attn\.c_attn\.(?:weight|bias)$"), "text", "attention_qkv_fused", "attention", None),
    (re.compile(r"^(?:transformer\.)?h\.(?P<layer>\d+)\.attn\.c_proj\.(?:weight|bias)$"), "text", "attention_o", "attention", None),
    (re.compile(r"^(?:transformer\.)?h\.(?P<layer>\d+)\.mlp\.(?:c_fc|c_proj)\.(?:weight|bias)$"), "text", "mlp", "mlp", None),
]

_VISION_GLOBAL_LAYER_RE = re.compile(_V_GLOBAL_PRE)
_VISION_LAYER_RE = re.compile(_V_LAYER_PRE)
_LAYER_RE = re.compile(r"^(?:" + _TXT_PRE + r"layers|(?:transformer\.)?h)\.(?P<layer>\d+)\.")


def _fallback_location(name: str) -> tuple[str, int | None, str | None]:
    mg = _VISION_GLOBAL_LAYER_RE.match(name)
    if mg:
        return "vision", int(mg.group("layer")), "global"
    mv = _VISION_LAYER_RE.match(name)
    if mv:
        return "vision", int(mv.group("layer")), "local"
    if re.match(r"^(?:model\.)?(?:vision_tower|vision_model|visual|vit|dinov2)\.", name):
        return "vision", None, None
    if re.match(r"^(?:model\.)?(?:multi_modal_projector|visual\.merger|mlp1)\.", name):
        return "projector", None, None
    mt = _LAYER_RE.match(name)
    if mt:
        return "text", int(mt.group("layer")), None
    return "unknown", None, None


def map_tensor_full(name: str) -> tuple[str, int | None, str, str, int | None, str | None]:
    """Returns (component, layer:int|None, module, category, expert:int|None, vision_stage)."""
    if "weight_scale_inv" in name or name.endswith(".weight_scale"):
        comp, layer, vstage = _fallback_location(name)
        return comp, layer, "quant_scale", "quant_scale", None, vstage

    for pat, comp, module, category, vstage in _PATTERNS:
        m = pat.match(name)
        if m:
            gd = m.groupdict()
            layer = int(gd["layer"]) if gd.get("layer") is not None else None
            expert = int(gd["expert"]) if gd.get("expert") is not None else None
            return comp, layer, module, category, expert, vstage

    comp, layer, vstage = _fallback_location(name)
    return comp, layer, "unknown", "unknown", None, vstage


def map_tensor(name: str):
    """Returns (layer:int|None, module, category, expert:int|None)."""
    _, layer, module, category, expert, _ = map_tensor_full(name)
    return layer, module, category, expert


def annotate(tensors) -> list:
    for t in tensors:
        comp, layer, module, category, expert, vstage = map_tensor_full(t.name)
        t.layer, t.module, t.category = layer, module, category
        t.expert = expert  # type: ignore[attr-defined]
        t.component = comp  # type: ignore[attr-defined]
        t.vision_stage = vstage  # type: ignore[attr-defined]
    return tensors
