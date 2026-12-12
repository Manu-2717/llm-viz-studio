# Vendored & modified from llmviz by Hesham Haroon (Apache-2.0, https://github.com/h9-tec/llmviz).
# Licensed under Apache-2.0; see NOTICE and LICENSE. Modifications: renamed to LLMViz Studio engine (app.engine), branding/scope ids updated.
"""Normalize a HuggingFace config.json into an ArchSpec and estimate parameter counts."""

from __future__ import annotations

from enum import StrEnum
from math import isqrt
from typing import Any

from pydantic import BaseModel, Field

QWEN_HYBRID_TYPES = (
    "qwen3_5", "qwen3_5_moe", "qwen4_moe",
    "qwen3_5_vision", "qwen3_5_moe_vision", "qwen4_moe_vision",
)
QWEN_VL_TYPES = ("qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", *QWEN_HYBRID_TYPES)

# model_types that apply RMSNorm to Q/K heads (note: qwen2 / qwen2.5 do NOT use QK-norm)
QK_NORM_MODEL_TYPES = {
    "qwen3",
    "qwen3_moe",
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen3_next",
    "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_vl_text",
    "qwen3_vl_moe_text",
    "olmo2",
    "olmo3",
    "gemma3",
    "gemma3_text",
}
POST_NORM_MODEL_TYPES = {"olmo2", "olmo3"}  # norm applied to sublayer output, before the residual add
SANDWICH_NORM_MODEL_TYPES = {"gemma2", "gemma3", "gemma3_text"}

VISION_MODEL_TYPES = {
    "vit",
    "clip_vision_model",
    "siglip_vision_model",
    "siglip2_vision_model",
    "dinov2",
    "dinov2_with_registers",
    "pixtral",
    "intern_vit_6b",
    "internvl_vision",
}

VISION_ARCHS = {
    "ViTModel",
    "ViTForImageClassification",
    "CLIPVisionModel",
    "CLIPVisionModelWithProjection",
    "SiglipVisionModel",
    "Siglip2VisionModel",
    "Dinov2Model",
    "Dinov2ForImageClassification",
    "Dinov2WithRegistersModel",
    "PixtralVisionModel",
    "InternVisionModel",
}


def _hybrid_note(cfg: dict, layers: int) -> str | None:
    """Summarize non-standard token mixers (linear attention, SSM/Mamba, conv) from
    whichever encoding the config uses — new architectures keep inventing new ones."""
    lt = cfg.get("layer_types")
    if lt and isinstance(lt, list):
        counts: dict[str, int] = {}
        for v in lt:
            counts[v] = counts.get(v, 0) + 1
        exotic = {
            k: n
            for k, n in counts.items()
            if k not in ("full_attention", "sliding_attention", "attention")
        }
        if exotic:
            attn = layers - sum(exotic.values())
            parts = " + ".join(f"{n} {k.replace('_', ' ')}" for k, n in exotic.items())
            return f"{parts} : {attn} attention layers"
    la = cfg.get("linear_attn_config")
    if isinstance(la, dict) and la.get("kda_layers"):
        return f"{len(la['kda_layers'])} linear-attention (KDA) : {len(la.get('full_attn_layers', []))} full attention layers"
    if cfg.get("full_attn_idxs") is not None:
        full = len(cfg["full_attn_idxs"])
        return f"{layers - full} conv-mixer : {full} full attention layers"
    if cfg.get("attn_type_list"):
        al = cfg["attn_type_list"]
        return f"{al.count(0)} lightning (linear) : {al.count(1)} softmax attention layers"
    if any(k.startswith("linear_") for k in cfg):
        return "hybrid: linear-attention mixer on most layers"
    if any(k.startswith(("mamba_", "ssm_")) for k in cfg):
        return "hybrid: Mamba/SSM mixer layers"
    return None


class ModelModality(StrEnum):
    LLM = "llm"
    VISION = "vision"
    VLM = "vlm"


class ParamSource(StrEnum):
    SAFETENSORS = "safetensors"
    CONFIG_ESTIMATE = "config_estimate"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class AttentionKind(StrEnum):
    MHA = "MHA"
    GQA = "GQA"
    MQA = "MQA"
    MLA = "MLA"


class MLAConfig(BaseModel):
    q_lora_rank: int | None
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int


class Attention(BaseModel):
    kind: AttentionKind
    num_heads: int
    num_kv_heads: int
    head_dim: int
    sliding_window: int | None = None
    sliding_pattern: str | None = None  # e.g. "5:1 local:global", "alternating"
    qk_norm: bool = False
    qk_norm_per_head: bool = True  # False for OLMo2 (full num_heads*head_dim)
    attention_bias: bool = False
    qkv_bias: bool | None = None
    o_proj_bias: bool | None = None
    mla: MLAConfig | None = None


class MoE(BaseModel):
    num_experts: int
    experts_per_tok: int
    shared_experts: int = 0
    moe_intermediate_size: int
    dense_layers: int = 0  # leading layers that use a dense FFN instead
    decoder_sparse_step: int = 1
    mlp_only_layers: list[int] = Field(default_factory=list)
    shared_expert_intermediate_size: int | None = None


class VisionAttention(BaseModel):
    kind: AttentionKind = AttentionKind.MHA
    num_heads: int
    num_kv_heads: int
    head_dim: int
    is_causal: bool = False  # INVARIANT: Vision encoders are NEVER causal
    attention_mode: str = "bidirectional"  # bidirectional | windowed_plus_full | block_diagonal
    window_size: int | None = None
    fullatt_block_indexes: list[int] | None = None
    qk_norm: bool = False
    qkv_fused: bool = False
    bias: bool = True


class VisionSpec(BaseModel):
    model_type: str
    hidden_size: int
    num_layers: int
    num_global_layers: int = 0
    intermediate_size: int
    mlp_type: str = "mlp"  # mlp | swiglu
    activation: str = "gelu"
    patch_embed_kind: str = "conv2d"  # conv2d | conv3d | linear
    patch_size: int | None = None
    temporal_patch_size: int | None = None
    image_size: int | list[int] | None = None
    num_channels: int = 3
    num_patches: int | None = None
    has_cls_token: bool = False
    num_register_tokens: int = 0
    num_vision_tokens: int | None = None
    positional: str = "learned_abs"  # learned_abs | rope_2d | gated_tile_learned | none
    rope_theta: float | None = None
    norm_type: str = "layernorm"  # layernorm | rmsnorm
    pre_norm: bool = False
    post_norm: bool = True
    layerscale: bool = False
    attention: VisionAttention
    intermediate_layers_indices: list[int] | None = None
    vision_output_dim: int | None = None
    max_num_tiles: int | None = None
    head_type: str = "none"  # none | classifier | projection | map_head | pooler
    num_labels: int | None = None
    projection_dim: int | None = None
    estimated_params: int = 0


class ProjectorSpec(BaseModel):
    kind: str = "none"
    in_dim: int
    hidden_dim: int | None = None
    out_dim: int
    spatial_merge_size: int = 1
    downsample_ratio: float | None = None
    vision_feature_layer: int | list[int] | None = None
    vision_feature_select_strategy: str | None = None
    tokens_per_image: int | None = None
    activation: str | None = None
    has_norm: bool = False
    estimated_params: int = 0


class FusionSpec(BaseModel):
    strategy: str = "token_concat"  # token_concat | cross_attention
    cross_attention_layers: list[int] = Field(default_factory=list)
    image_token_bidirectional: bool = False
    mrope_section: list[int] | None = None
    image_token_index: int | None = None


class NgramTable(BaseModel):
    layer: int
    order: int
    headsPerOrder: int
    rows: int
    width: int
    shards: int
    kernel: int


def _ngram_tables(cfg: dict) -> list[NgramTable]:
    ids = cfg.get("ple_layer_ids")
    if not isinstance(ids, list) or not ids or len(ids) > 256:
        return []
    layers = cfg.get("num_hidden_layers")
    if type(layers) is not int or not all(type(i) is int and 0 < i <= layers for i in ids):
        return []
    order, per = cfg.get("ngram_size"), cfg.get("heads_per_ngram")
    base, pad = cfg.get("ngram_vocab_size_base"), cfg.get("make_ngram_vocab_size_divisible_by")
    dim, shards, kernel = cfg.get("ple_embed_dim"), cfg.get("split_ngram_parts", 1), cfg.get("ple_conv_kernel_size")
    if not all(type(n) is int and 0 < n <= 2**31 for n in (order, per, base, pad, dim, shards, kernel)):
        return []
    heads = (order - 1) * per
    if not heads or heads * len(ids) > 1024 or dim % heads:
        return []

    # Prime-sized hash buckets continue across layers. Only the table is padded.
    bucket = base - 1
    tables = []
    for layer in ids:
        total = 0
        for _ in range(heads):
            bucket += 1
            while bucket < 2 or any(bucket % i == 0 for i in range(2, isqrt(bucket) + 1)):
                bucket += 1
            total += bucket
        tables.append(NgramTable(layer=layer - 1, order=order, headsPerOrder=per,
                                 rows=((total + pad - 1) // pad) * pad, width=dim // heads,
                                 shards=shards, kernel=kernel))
    return tables


class DeltaSpec(BaseModel):
    keyHeads: int
    valueHeads: int
    keyDim: int
    valueDim: int
    kernel: int
    streams: int | None = None
    indexBudget: int | None = None
    tables: list[NgramTable] = Field(default_factory=list)

    def params(self, h: int) -> int:
        v = self.valueHeads * self.valueDim
        qkv = 2 * self.keyHeads * self.keyDim + v
        return h * (qkv + 2 * v + 2 * self.valueHeads) + self.kernel * qkv + 2 * self.valueHeads + self.valueDim


def _delta_spec(cfg: dict, model_type: str) -> DeltaSpec | None:
    if model_type.removesuffix("_text") not in ("qwen4_moe", "qwen3_5", "qwen3_5_moe"):
        return None
    dims = [cfg.get("linear_" + key) for key in ("num_key_heads", "num_value_heads", "key_head_dim", "value_head_dim", "conv_kernel_dim")]
    if not all(type(x) is int and x > 0 for x in dims):
        return None
    return DeltaSpec(keyHeads=dims[0], valueHeads=dims[1], keyDim=dims[2], valueDim=dims[3], kernel=dims[4],
                     streams=cfg.get("hc_count"), indexBudget=cfg.get("indexer_budget"), tables=_ngram_tables(cfg))


class ArchSpec(BaseModel):
    delta: DeltaSpec | None = None
    name: str
    model_type: str
    architecture: str
    modality: str = "llm"  # llm | vision | vlm
    param_source: str = "config_estimate"  # safetensors | config_estimate | partial | unknown
    hidden_size: int
    num_layers: int
    vocab_size: int | None = None
    context_length: int = 0
    intermediate_size: int
    activation: str
    attention: Attention
    moe: MoE | None = None
    norm_type: str  # rmsnorm | layernorm
    norm_mode: str = "pre"  # pre | post (olmo2) | sandwich (gemma)
    layer_types: list[str] | None = None
    rope_layers: list[bool] | None = None
    positional: str  # rope | learned | alibi | nope | learned_abs | rope_2d | gated_tile_learned
    rope_theta: float | None = None
    hybrid_note: str | None = None  # linear-attention / SSM / conv mixer summary
    parallel_block: bool = False  # falcon-style parallel attention + FFN
    tied_embeddings: bool = False
    mlp_bias: bool | None = None
    total_params: int = 0
    active_params: int = 0
    embed_params: int = 0
    kv_cache_per_token_bytes: int = 0
    vision: VisionSpec | None = None
    projector: ProjectorSpec | None = None
    fusion: FusionSpec | None = None
    metadata_note: str | None = None

    @property
    def is_moe(self) -> bool:
        return self.moe is not None


def _get(cfg: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if cfg.get(k) is not None:
            return cfg[k]
    return default


def _is_dual_encoder_contrastive(cfg: dict, outer_arch: str, outer_mt: str) -> bool:
    if any(tag in outer_arch for tag in ("ConditionalGeneration", "Chat", "Vision2Seq")):
        return False
    if "llm_config" in cfg:
        return False
    if outer_arch.endswith(("CLIPModel", "SiglipModel", "Siglip2Model")):
        return True
    return outer_mt in ("clip", "siglip", "siglip2") and "vision_config" in cfg


def _classify_modality(cfg: dict, outer_arch: str, outer_mt: str) -> str:
    if _is_dual_encoder_contrastive(cfg, outer_arch, outer_mt):
        return ModelModality.VISION.value

    has_vision = isinstance(cfg.get("vision_config"), dict)
    has_text_sub = isinstance(cfg.get("text_config"), dict) or isinstance(cfg.get("llm_config"), dict)
    has_top_lm = cfg.get("vocab_size") is not None and (
        cfg.get("num_hidden_layers") is not None or cfg.get("n_layer") is not None
    )
    if has_vision and (has_text_sub or has_top_lm):
        return ModelModality.VLM.value

    if (
        outer_mt in VISION_MODEL_TYPES
        or outer_arch in VISION_ARCHS
        or (has_vision and not has_text_sub and cfg.get("vocab_size") is None)
        or (
            cfg.get("image_size") is not None
            and cfg.get("patch_size") is not None
            and cfg.get("vocab_size") is None
            and not has_text_sub
        )
    ):
        return ModelModality.VISION.value

    return ModelModality.LLM.value


def _compute_num_patches(image_size: int | list[int] | None, patch_size: int | None) -> int | None:
    if image_size is None or not patch_size:
        return None
    if isinstance(image_size, list) and len(image_size) >= 2:
        return (int(image_size[0]) // patch_size) * (int(image_size[1]) // patch_size)
    if isinstance(image_size, (int, float)):
        side = int(image_size) // patch_size
        return side * side
    return None


def _estimate_vision_params(v: VisionSpec) -> int:
    d = v.hidden_size
    p = v.patch_size or 0
    tp = v.temporal_patch_size or 1
    patch_embed = d * v.num_channels * tp * p * p if p else 0
    if v.patch_embed_kind == "conv2d" and p and v.model_type != "pixtral":
        patch_embed += d  # conv2d bias

    special = (1 if v.has_cls_token else 0) * d + v.num_register_tokens * d
    pos_embed = 0
    if v.positional == "learned_abs" and v.num_vision_tokens is not None:
        pos_embed = v.num_vision_tokens * d
    elif v.positional == "gated_tile_learned" and v.num_vision_tokens is not None:
        tiles = v.max_num_tiles or 1
        pos_embed = v.num_vision_tokens * d + tiles * tiles * d * 2

    a = v.attention
    q_dim = a.num_heads * a.head_dim
    kv_dim = a.num_kv_heads * a.head_dim
    attn_per_layer = d * q_dim + 2 * d * kv_dim + q_dim * d
    if a.bias:
        attn_per_layer += q_dim + 2 * kv_dim + d
    if a.qk_norm:
        attn_per_layer += 2 * a.head_dim

    if v.mlp_type == "swiglu":
        mlp_per_layer = 3 * d * v.intermediate_size
    else:
        mlp_per_layer = 2 * d * v.intermediate_size + v.intermediate_size + d

    norm_mult = 2 if v.norm_type == "layernorm" else 1
    norms_per_layer = 2 * norm_mult * d
    ls_per_layer = 2 * d if v.layerscale else 0

    total_layers = v.num_layers + v.num_global_layers
    blocks = total_layers * (attn_per_layer + mlp_per_layer + norms_per_layer + ls_per_layer)

    pre = norm_mult * d if v.pre_norm else 0
    post = norm_mult * d if v.post_norm else 0

    head = 0
    if v.head_type == "classifier" and v.num_labels:
        head = d * v.num_labels + v.num_labels
    elif v.head_type == "projection" and v.projection_dim:
        head = d * v.projection_dim
    elif v.head_type == "pooler":
        head = d * d + d
    elif v.head_type == "map_head":
        head = d + 4 * d * d + 2 * d * v.intermediate_size + d

    return patch_embed + special + pos_embed + blocks + pre + post + head


def _parse_vision_spec(raw_cfg: dict, outer_mt: str, outer_arch: str, is_vlm: bool, name: str) -> VisionSpec:
    vcfg = raw_cfg.get("vision_config") if isinstance(raw_cfg.get("vision_config"), dict) else raw_cfg
    v_mt = str(vcfg.get("model_type") or outer_mt or "vit").lower()

    hidden = _get(vcfg, "hidden_size", "embed_dim", "d_model", "dim")
    layers = _get(vcfg, "num_hidden_layers", "depth", "num_layers", "n_layer")
    if hidden is None or layers is None:
        raise SystemExit(
            f"vision config for '{name}' has no recognizable hidden_size/num_hidden_layers "
            f"(model_type={v_mt!r})."
        )
    global_layers = int(_get(vcfg, "num_global_layers", default=0) or 0)
    heads = _get(vcfg, "num_attention_heads", "num_heads", "n_head")
    if heads is None:
        heads = max(hidden // 64, 1)
    kv_heads = _get(vcfg, "num_key_value_heads", "num_kv_heads", default=heads)
    head_dim = _get(vcfg, "head_dim", default=hidden // heads)

    inter = _get(vcfg, "intermediate_size", "ffn_dim")
    if inter is None:
        mlp_ratio = vcfg.get("mlp_ratio")
        inter = round(hidden * float(mlp_ratio)) if mlp_ratio else 4 * hidden

    patch_size = vcfg.get("patch_size")
    temporal_patch_size = vcfg.get("temporal_patch_size")
    patch_embed_kind = "conv3d" if temporal_patch_size is not None else "conv2d"

    image_size = vcfg.get("image_size")
    num_channels = int(_get(vcfg, "num_channels", "in_chans", "in_channels", default=3))
    num_patches = _compute_num_patches(image_size, patch_size)

    if vcfg.get("class_token") is not None:
        has_cls = bool(vcfg["class_token"])
    elif vcfg.get("use_cls_token") is not None:
        has_cls = bool(vcfg["use_cls_token"])
    elif (
        v_mt in ("siglip_vision_model", "siglip2_vision_model", "siglip", "siglip2", *QWEN_VL_TYPES, "pixtral")
        or outer_mt in ("siglip", "siglip2", "paligemma", "gemma3", *QWEN_VL_TYPES, "pixtral", "mistral3")
    ):
        has_cls = False
    else:
        has_cls = True

    reg_tokens = int(vcfg.get("num_register_tokens") or 0)
    num_vision_tokens = (
        (1 if has_cls else 0) + reg_tokens + num_patches if num_patches is not None else None
    )

    if v_mt in (*QWEN_VL_TYPES, "pixtral") or outer_mt in (
        *QWEN_VL_TYPES,
        "pixtral",
        "mistral3",
    ):
        positional = "rope_2d"
    elif v_mt == "mllama" or outer_mt == "mllama" or vcfg.get("max_num_tiles") is not None:
        positional = "gated_tile_learned"
    else:
        positional = "learned_abs"

    mlp_type = (
        "swiglu"
        if (
            vcfg.get("use_swiglu_ffn") is True
            or v_mt == "pixtral"
            or (v_mt in ("qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", *QWEN_HYBRID_TYPES) and vcfg.get("hidden_act") == "silu")
        )
        else "mlp"
    )
    act = str(
        _get(
            vcfg,
            "hidden_act",
            "hidden_activation",
            "activation_function",
            default="silu" if mlp_type == "swiglu" else "gelu",
        )
    )

    hybrid = outer_mt in QWEN_HYBRID_TYPES or v_mt in QWEN_HYBRID_TYPES
    if hybrid:
        norm_type = "layernorm"
    elif vcfg.get("norm_type") == "rmsnorm" or (
        v_mt in (*QWEN_VL_TYPES, "pixtral")
        or outer_mt in (*QWEN_VL_TYPES, "pixtral", "mistral3")
        or ("rms_norm_eps" in vcfg and "layer_norm_eps" not in vcfg and "layer_norm_epsilon" not in vcfg)
    ):
        norm_type = "rmsnorm"
    else:
        norm_type = "layernorm"

    pre_norm = v_mt in ("clip_vision_model", "clip", "pixtral") or outer_mt in ("clip", "pixtral", "mistral3")
    post_norm = not hybrid and v_mt not in (
        "pixtral",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_vl_vision",
        "qwen3_vl_moe_vision",
    )
    layerscale = bool(
        vcfg.get("layerscale_value") is not None
        or vcfg.get("layer_scale_init_value") is not None
        or v_mt in ("dinov2", "dinov2_with_registers", "intern_vit_6b", "internvl_vision")
    )

    window_size = vcfg.get("window_size")
    fullatt_indexes = vcfg.get("fullatt_block_indexes")
    if window_size is not None:
        attn_mode = "windowed_plus_full"
    elif v_mt == "pixtral" or outer_mt in ("pixtral", "mistral3"):
        attn_mode = "block_diagonal"
    else:
        attn_mode = "bidirectional"

    qkv_fused = bool(
        v_mt in (*QWEN_VL_TYPES, "intern_vit_6b", "internvl_vision")
        or outer_mt in (*QWEN_VL_TYPES, "internvl_chat", "internvl")
    )
    qk_norm = bool(vcfg.get("qk_normalization") or vcfg.get("qk_norm"))
    attn_bias = bool(vcfg.get("qkv_bias", vcfg.get("attention_bias", v_mt != "pixtral")))

    id2label = raw_cfg.get("id2label") or vcfg.get("id2label")
    num_labels = raw_cfg.get("num_labels") or vcfg.get("num_labels")
    if num_labels is None and isinstance(id2label, dict):
        num_labels = len(id2label)
    proj_dim = raw_cfg.get("projection_dim") or vcfg.get("projection_dim")

    if is_vlm:
        head_type = "none"
    elif "ForImageClassification" in outer_arch or isinstance(id2label, dict):
        head_type = "classifier"
    elif ("siglip" in v_mt or outer_mt in ("siglip", "siglip2")) and vcfg.get("vision_use_head", True) is not False:
        head_type = "map_head"
    elif (
        "WithProjection" in outer_arch
        or outer_arch.endswith(("CLIPModel", "SiglipModel", "Siglip2Model"))
        or proj_dim is not None
    ):
        head_type = "projection"
    elif v_mt == "vit":
        head_type = "pooler"
    else:
        head_type = "none"

    v_spec = VisionSpec(
        model_type=v_mt,
        hidden_size=hidden,
        num_layers=layers,
        num_global_layers=global_layers,
        intermediate_size=inter,
        mlp_type=mlp_type,
        activation=act,
        patch_embed_kind=patch_embed_kind,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        image_size=image_size,
        num_channels=num_channels,
        num_patches=num_patches,
        has_cls_token=has_cls,
        num_register_tokens=reg_tokens,
        num_vision_tokens=num_vision_tokens,
        positional=positional,
        rope_theta=_get(vcfg, "rope_theta", "rotary_emb_base"),
        norm_type=norm_type,
        pre_norm=pre_norm,
        post_norm=post_norm,
        layerscale=layerscale,
        attention=VisionAttention(
            kind=AttentionKind.GQA if kv_heads < heads else AttentionKind.MHA,
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            is_causal=False,
            attention_mode=attn_mode,
            window_size=window_size,
            fullatt_block_indexes=fullatt_indexes,
            qk_norm=qk_norm,
            qkv_fused=qkv_fused,
            bias=attn_bias,
        ),
        intermediate_layers_indices=vcfg.get("intermediate_layers_indices"),
        vision_output_dim=vcfg.get("vision_output_dim"),
        max_num_tiles=vcfg.get("max_num_tiles"),
        head_type=head_type,
        num_labels=num_labels,
        projection_dim=proj_dim,
    )
    v_spec.estimated_params = _estimate_vision_params(v_spec)
    return v_spec


def _parse_projector_spec(raw_cfg: dict, vision: VisionSpec, text_hidden: int, outer_mt: str) -> ProjectorSpec:
    vcfg = raw_cfg.get("vision_config") if isinstance(raw_cfg.get("vision_config"), dict) else {}

    if outer_mt in QWEN_VL_TYPES:
        merge = int(_get(vcfg, "spatial_merge_size", default=_get(raw_cfg, "spatial_merge_size", default=2)))
        in_dim = vision.hidden_size * (merge ** 2)
        out_dim = int(_get(vcfg, "out_hidden_size", default=text_hidden))
        tokens = vision.num_patches // (merge ** 2) if vision.num_patches is not None else None
        est = vision.hidden_size + (in_dim * in_dim + in_dim) + (in_dim * out_dim + out_dim)
        return ProjectorSpec(
            kind="qwen_spatial_merger",
            in_dim=in_dim,
            hidden_dim=in_dim,
            out_dim=out_dim,
            spatial_merge_size=merge,
            tokens_per_image=tokens,
            activation="gelu",
            has_norm=True,
            estimated_params=est,
        )

    if outer_mt == "gemma3":
        tokens = raw_cfg.get("mm_tokens_per_image")
        if tokens is None:
            tokens = 256
        merge = (
            max(1, round((vision.num_patches / tokens) ** 0.5))
            if vision.num_patches is not None and tokens
            else 4
        )
        in_dim = vision.hidden_size
        out_dim = text_hidden
        est = in_dim + in_dim * out_dim
        return ProjectorSpec(
            kind="gemma3_avg_pool_proj",
            in_dim=in_dim,
            out_dim=out_dim,
            spatial_merge_size=merge,
            tokens_per_image=tokens,
            has_norm=True,
            estimated_params=est,
        )

    if outer_mt == "paligemma":
        out_dim = int(raw_cfg.get("projection_dim") or text_hidden)
        in_dim = vision.hidden_size
        return ProjectorSpec(
            kind="linear",
            in_dim=in_dim,
            out_dim=out_dim,
            spatial_merge_size=1,
            tokens_per_image=vision.num_patches,
            has_norm=False,
            estimated_params=in_dim * out_dim + out_dim,
        )

    if outer_mt == "mllama":
        inter_idx = vision.intermediate_layers_indices or []
        in_dim = vision.vision_output_dim or (vision.hidden_size * (1 + len(inter_idx)))
        out_dim = text_hidden
        return ProjectorSpec(
            kind="linear",
            in_dim=in_dim,
            out_dim=out_dim,
            spatial_merge_size=1,
            tokens_per_image=vision.num_vision_tokens,
            has_norm=False,
            estimated_params=in_dim * out_dim + out_dim,
        )

    if outer_mt in ("internvl_chat", "internvl") or "downsample_ratio" in raw_cfg:
        ds = float(raw_cfg.get("downsample_ratio") or 0.5)
        merge = max(1, round(1.0 / ds))
        in_dim = vision.hidden_size * (merge ** 2)
        out_dim = text_hidden
        tokens = vision.num_patches // (merge ** 2) if vision.num_patches is not None else None
        est = (2 * in_dim) + (in_dim * out_dim + out_dim) + (out_dim * out_dim + out_dim)
        return ProjectorSpec(
            kind="pixel_unshuffle_mlp",
            in_dim=in_dim,
            hidden_dim=out_dim,
            out_dim=out_dim,
            spatial_merge_size=merge,
            downsample_ratio=ds,
            tokens_per_image=tokens,
            activation="gelu",
            has_norm=True,
            estimated_params=est,
        )

    if outer_mt == "mistral3" or (outer_mt == "pixtral" and "spatial_merge_size" in raw_cfg):
        merge = int(raw_cfg.get("spatial_merge_size") or 2)
        in_dim = vision.hidden_size * (merge ** 2)
        out_dim = text_hidden
        tokens = vision.num_patches // (merge ** 2) if vision.num_patches is not None else None
        est = vision.hidden_size + (in_dim * vision.hidden_size) + (vision.hidden_size * out_dim + out_dim) + (out_dim * out_dim + out_dim)
        return ProjectorSpec(
            kind="pixtral_patch_merger",
            in_dim=in_dim,
            hidden_dim=out_dim,
            out_dim=out_dim,
            spatial_merge_size=merge,
            tokens_per_image=tokens,
            activation="gelu",
            has_norm=True,
            estimated_params=est,
        )

    # Default LLaVA / LLaVA-NeXT / LLaVA-OneVision / LlavaForConditionalGeneration
    proj_type = raw_cfg.get("mm_projector_type", "")
    kind = "linear" if proj_type == "linear" else "mlp2x_gelu"
    feat_layer = raw_cfg.get("vision_feature_layer", -2)
    select_strategy = raw_cfg.get("vision_feature_select_strategy", "default")
    tokens = None
    if vision.num_patches is not None:
        tokens = vision.num_vision_tokens if select_strategy == "full" else vision.num_patches
    in_dim = vision.hidden_size
    out_dim = text_hidden
    if kind == "linear":
        est = in_dim * out_dim + out_dim
        hidden_dim = None
        act = None
    else:
        hidden_dim = out_dim
        act = "gelu"
        est = (in_dim * hidden_dim + hidden_dim) + (hidden_dim * out_dim + out_dim)
    return ProjectorSpec(
        kind=kind,
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        spatial_merge_size=1,
        vision_feature_layer=feat_layer,
        vision_feature_select_strategy=select_strategy,
        tokens_per_image=tokens,
        activation=act,
        has_norm=False,
        estimated_params=est,
    )


def _parse_fusion_spec(raw_cfg: dict, text_raw: dict, outer_mt: str) -> FusionSpec:
    if outer_mt == "mllama":
        cross_layers = list(text_raw.get("cross_attention_layers") or raw_cfg.get("cross_attention_layers") or [])
        return FusionSpec(
            strategy="cross_attention",
            cross_attention_layers=cross_layers,
            image_token_bidirectional=False,
            image_token_index=_get(raw_cfg, "image_token_index", "image_token_id"),
        )
    rope_scaling = text_raw.get("rope_parameters") or text_raw.get("rope_scaling") or {}
    return FusionSpec(
        strategy="token_concat",
        cross_attention_layers=[],
        image_token_bidirectional=(outer_mt == "gemma3"),
        mrope_section=rope_scaling.get("mrope_section") if isinstance(rope_scaling, dict) else None,
        image_token_index=_get(raw_cfg, "image_token_index", "image_token_id"),
    )


def _smol_rope_layers(cfg: dict, layers: int) -> list[bool] | None:
    flags = cfg.get("no_rope_layers")
    if flags is not None:
        if isinstance(flags, list) and len(flags) == layers and all(x in (0, 1) for x in flags):
            return list(map(bool, flags))
        return None
    interval = cfg.get("no_rope_layer_interval")
    if type(interval) is int and interval > 0:
        return [(i + 1) % interval != 0 for i in range(layers)]
    return None


def _parse_text_spec(
    cfg: dict,
    outer_cfg: dict,
    name: str,
    outer_arch: str,
    outer_mt: str,
    modality: str,
) -> ArchSpec:
    model_type = str(cfg.get("model_type") or outer_mt or "unknown").lower()
    hidden = _get(cfg, "hidden_size", "n_embd", "d_model", "dim", "hidden_dim")
    layers = _get(cfg, "num_hidden_layers", "n_layer", "num_layers", "n_layers")
    heads = _get(cfg, "num_attention_heads", "n_head", "num_heads", "n_heads")
    if hidden is None or layers is None:
        raise SystemExit(
            f"config for '{name}' has no recognizable hidden-size/layer fields "
            f"(model_type={model_type!r}) — not a decoder LM config this engine understands yet."
        )
    if heads is None:
        heads = max(hidden // 128, 1)  # last-resort guess; only affects the heads callout
    kv_heads = _get(cfg, "num_key_value_heads", "num_kv_heads", "n_kv_heads", default=heads)
    if cfg.get("multi_query"):
        kv_heads = 1
    head_dim = _get(cfg, "head_dim", default=hidden // heads)
    vocab = _get(cfg, "vocab_size", "padded_vocab_size")
    if vocab is None:
        vocab = _get(outer_cfg, "vocab_size", "padded_vocab_size")
    ctx = _get(
        cfg,
        "max_position_embeddings",
        "n_positions",
        "n_ctx",
        "max_seq_len",
        "max_sequence_length",
        "seq_length",
        "model_max_length",
        default=0,
    )
    inter = _get(
        cfg,
        "intermediate_size",
        "n_inner",
        "ffn_hidden_size",
        "ffn_dim",
        "block_ff_dim",
        default=4 * hidden,
    )
    act = _get(
        cfg,
        "hidden_act",
        "hidden_activation",
        "activation_function",
        default="silu" if cfg.get("block_use_swiglu") else "gelu",
    )

    # --- attention variant ---
    mla = None
    mla_keys = ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    if all(cfg.get(k) for k in mla_keys):
        kind = AttentionKind.MLA
        mla = MLAConfig(
            q_lora_rank=cfg.get("q_lora_rank"),
            kv_lora_rank=cfg["kv_lora_rank"],
            qk_nope_head_dim=cfg["qk_nope_head_dim"],
            qk_rope_head_dim=cfg["qk_rope_head_dim"],
            v_head_dim=cfg["v_head_dim"],
        )
    elif kv_heads == 1:
        kind = AttentionKind.MQA
    elif kv_heads < heads:
        kind = AttentionKind.GQA
    else:
        kind = AttentionKind.MHA

    sliding = cfg.get("sliding_window") if cfg.get("use_sliding_window", True) else None
    pattern = None
    if sliding:
        if cfg.get("sliding_window_pattern"):
            n = cfg["sliding_window_pattern"]
            pattern = f"{n - 1} local : 1 global"
        elif cfg.get("layer_types"):
            lt = cfg["layer_types"]
            pattern = f"{lt.count('sliding_attention')} local / {lt.count('full_attention')} global"
        else:
            pattern = "all layers"

    qk_norm = bool(
        cfg.get("qk_norm")
        or cfg.get("use_qk_norm")
        or model_type in QK_NORM_MODEL_TYPES
        or outer_mt in QK_NORM_MODEL_TYPES
    )
    qk_norm_per_head = model_type not in POST_NORM_MODEL_TYPES

    # Qwen2 / Qwen2.5 / Qwen2-VL / Qwen2.5-VL have bias on Q/K/V projections only (not O_proj)
    if model_type in ("qwen2", "qwen2_vl", "qwen2_5_vl") or outer_mt in ("qwen2", "qwen2_vl", "qwen2_5_vl"):
        qkv_bias = bool(cfg.get("attention_bias", True))
        o_proj_bias = False
        att_bias = qkv_bias
    else:
        att_bias = bool(cfg.get("attention_bias", model_type == "gpt2"))
        qkv_bias = att_bias
        o_proj_bias = att_bias

    attention = Attention(
        kind=kind,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        sliding_window=sliding,
        sliding_pattern=pattern,
        qk_norm=qk_norm,
        qk_norm_per_head=qk_norm_per_head,
        attention_bias=att_bias,
        qkv_bias=qkv_bias,
        o_proj_bias=o_proj_bias,
        mla=mla,
    )

    # --- MoE ---
    moe = None
    n_experts = _get(cfg, "num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts")
    if n_experts and n_experts > 1:
        shared = _get(cfg, "n_shared_experts", "num_shared_experts", default=0)
        shared_inter = _get(cfg, "shared_expert_intermediate_size", "shared_intermediate_size")
        if not shared and shared_inter:
            shared = 1
        moe = MoE(
            num_experts=n_experts,
            experts_per_tok=_get(
                cfg,
                "num_experts_per_tok",
                "experts_per_token",
                "num_experts_per_token",
                "moe_topk",
                "moe_top_k",
                "num_selected_experts",
                default=1,
            ),
            shared_experts=shared,
            moe_intermediate_size=_get(cfg, "moe_intermediate_size", default=inter),
            dense_layers=cfg.get("first_k_dense_replace", 0),
            decoder_sparse_step=int(cfg.get("decoder_sparse_step") or 1),
            mlp_only_layers=list(cfg.get("mlp_only_layers") or []),
            shared_expert_intermediate_size=shared_inter,
        )

    theta = _get(cfg, "rope_theta", "rotary_emb_base", "rope_embedding_base")
    if theta is None and isinstance(cfg.get("rope_parameters"), dict):
        theta = cfg["rope_parameters"].get("rope_theta")
    if cfg.get("alibi"):
        positional = "alibi"
    elif theta is not None:
        positional = "rope"
    elif "alibi" in cfg or cfg.get("rotary"):
        positional = "rope"  # falcon-style: rotary unless alibi
        theta = 10000.0
    elif model_type == "gpt2":
        positional = "learned"
    else:
        positional = "nope"

    is_ln = (
        ("layer_norm_epsilon" in cfg or "layer_norm_eps" in cfg or model_type in ("gpt2", "opt", "bloom"))
        and "rms_norm_eps" not in cfg
    )
    norm_type = "layernorm" if is_ln else "rmsnorm"

    norm_mode_mt = model_type if model_type in (POST_NORM_MODEL_TYPES | SANDWICH_NORM_MODEL_TYPES) else outer_mt
    norm_mode = (
        "post"
        if norm_mode_mt in POST_NORM_MODEL_TYPES
        else "sandwich" if norm_mode_mt in SANDWICH_NORM_MODEL_TYPES else "pre"
    )

    gated = act in ("silu", "swiglu") or "gelu_pytorch_tanh" in act
    raw_mlp_bias = cfg.get("mlp_bias")
    mlp_bias = bool(raw_mlp_bias) if raw_mlp_bias is not None else (not gated)

    tied_val = cfg.get("tie_word_embeddings")
    if tied_val is None:
        tied_val = outer_cfg.get("tie_word_embeddings")
    tied_embeddings = True if tied_val is None else bool(tied_val)

    spec = ArchSpec(
        name=name,
        model_type=outer_mt if modality == ModelModality.VLM.value and outer_mt else model_type,
        architecture=outer_arch,
        modality=modality,
        param_source=ParamSource.CONFIG_ESTIMATE.value,
        hidden_size=hidden,
        num_layers=layers,
        vocab_size=vocab,
        context_length=ctx,
        intermediate_size=inter,
        activation=act,
        attention=attention,
        moe=moe,
        norm_type=norm_type,
        norm_mode=norm_mode,
        positional=positional,
        delta=_delta_spec(cfg, model_type),
        layer_types=cfg.get("layer_types") if isinstance(cfg.get("layer_types"), list) else None,
        rope_layers=_smol_rope_layers(cfg, layers) if model_type == "smollm3" else None,
        rope_theta=theta,
        hybrid_note=_hybrid_note(cfg, layers),
        parallel_block=bool(cfg.get("parallel_attn")),
        tied_embeddings=tied_embeddings,
        mlp_bias=mlp_bias,
    )
    try:
        _estimate_params(spec)
    except (TypeError, ZeroDivisionError):  # exotic config beyond the estimator; render anyway
        spec.total_params = spec.active_params = 0
    return spec


def parse_config(cfg: dict, name: str = "model") -> ArchSpec:
    outer_arch = (cfg.get("architectures") or ["?"])[0]
    outer_mt = str(cfg.get("model_type") or "").lower()
    modality = _classify_modality(cfg, outer_arch, outer_mt)

    if modality == ModelModality.VISION.value:
        is_contrastive = _is_dual_encoder_contrastive(cfg, outer_arch, outer_mt)
        vision = _parse_vision_spec(cfg, outer_mt, outer_arch, is_vlm=False, name=name)
        patch_embed_est = (
            vision.hidden_size * vision.num_channels * (vision.temporal_patch_size or 1) * ((vision.patch_size or 0) ** 2)
        )
        spec = ArchSpec(
            name=name,
            model_type=vision.model_type if not outer_mt else outer_mt,
            architecture=outer_arch,
            modality=ModelModality.VISION.value,
            param_source=ParamSource.CONFIG_ESTIMATE.value,
            hidden_size=vision.hidden_size,
            num_layers=vision.num_layers + vision.num_global_layers,
            vocab_size=None,
            context_length=0,
            intermediate_size=vision.intermediate_size,
            activation=vision.activation,
            attention=Attention(
                kind=vision.attention.kind,
                num_heads=vision.attention.num_heads,
                num_kv_heads=vision.attention.num_kv_heads,
                head_dim=vision.attention.head_dim,
                qk_norm=vision.attention.qk_norm,
                attention_bias=vision.attention.bias,
                qkv_bias=vision.attention.bias,
                o_proj_bias=vision.attention.bias,
            ),
            norm_type=vision.norm_type,
            norm_mode="pre",
            positional=vision.positional,
            rope_theta=vision.rope_theta,
            tied_embeddings=False,
            mlp_bias=vision.mlp_type != "swiglu",
            total_params=vision.estimated_params,
            active_params=vision.estimated_params,
            embed_params=patch_embed_est,
            kv_cache_per_token_bytes=0,
            vision=vision,
            metadata_note="Dual-encoder contrastive model; showing Vision Encoder" if is_contrastive else None,
        )
        return spec

    if modality == ModelModality.VLM.value:
        if isinstance(cfg.get("text_config"), dict):
            text_raw = {**cfg["text_config"]}
        elif isinstance(cfg.get("llm_config"), dict):
            text_raw = {**cfg["llm_config"]}
        else:
            text_raw = {**cfg}
        if "architectures" not in text_raw and "architectures" in cfg:
            text_raw["architectures"] = cfg["architectures"]

        text_spec = _parse_text_spec(text_raw, cfg, name, outer_arch, outer_mt, ModelModality.VLM.value)
        vision = _parse_vision_spec(cfg, outer_mt, outer_arch, is_vlm=True, name=name)
        projector = _parse_projector_spec(cfg, vision, text_spec.hidden_size, outer_mt)
        fusion = _parse_fusion_spec(cfg, text_raw, outer_mt)

        text_spec.vision = vision
        text_spec.projector = projector
        text_spec.fusion = fusion
        cross_params = _estimate_cross_attn_params(text_spec, fusion)
        text_spec.total_params += vision.estimated_params + projector.estimated_params + cross_params
        text_spec.active_params += vision.estimated_params + projector.estimated_params + cross_params
        return text_spec

    # LLM (preserve text_config fallback if a wrapper has only text_config)
    text_raw = cfg
    if isinstance(cfg.get("text_config"), dict):
        text_raw = {**cfg["text_config"], "architectures": cfg.get("architectures")}
    return _parse_text_spec(text_raw, cfg, name, outer_arch, outer_mt, ModelModality.LLM.value)


# --- parameter estimation ---


def _estimate_cross_attn_params(s: ArchSpec, fusion: FusionSpec | None) -> int:
    if not fusion or fusion.strategy != "cross_attention" or not fusion.cross_attention_layers:
        return 0
    h = s.hidden_size
    a = s.attention
    q_dim = a.num_heads * a.head_dim
    kv_dim = a.num_kv_heads * a.head_dim
    per_cross_layer = h * q_dim + 2 * h * kv_dim + q_dim * h + 2 * a.head_dim + 2
    return len(fusion.cross_attention_layers) * per_cross_layer


def _attn_params(s: ArchSpec) -> int:
    a = s.attention
    h = s.hidden_size
    if a.mla is not None:
        m = a.mla
        qk_dim = m.qk_nope_head_dim + m.qk_rope_head_dim
        q = (
            h * m.q_lora_rank + m.q_lora_rank + m.q_lora_rank * a.num_heads * qk_dim
            if m.q_lora_rank
            else h * a.num_heads * qk_dim
        )
        kv = (
            h * (m.kv_lora_rank + m.qk_rope_head_dim)
            + m.kv_lora_rank
            + m.kv_lora_rank * a.num_heads * (m.qk_nope_head_dim + m.v_head_dim)
        )
        o = a.num_heads * m.v_head_dim * h
        return q + kv + o
    q_dim, kv_dim = a.num_heads * a.head_dim, a.num_kv_heads * a.head_dim
    p = h * q_dim + 2 * h * kv_dim + q_dim * h
    has_qkv_bias = a.qkv_bias if a.qkv_bias is not None else a.attention_bias
    has_o_bias = a.o_proj_bias if a.o_proj_bias is not None else a.attention_bias
    if has_qkv_bias:
        p += q_dim + 2 * kv_dim
    if has_o_bias:
        p += h
    if a.qk_norm:
        p += (2 * a.head_dim) if a.qk_norm_per_head else (q_dim + kv_dim)
    return p


def _ffn_params(s: ArchSpec, intermediate: int) -> int:
    h = s.hidden_size
    gated = s.activation in ("silu", "swiglu") or "gelu_pytorch_tanh" in s.activation
    has_bias = s.mlp_bias if s.mlp_bias is not None else (not gated)
    if gated:
        n = 3 * h * intermediate
        if has_bias:
            n += 2 * intermediate + h
    else:
        n = 2 * h * intermediate
        if has_bias:
            n += intermediate + h
    return n


def _is_moe_layer(m: MoE, layer_idx: int) -> bool:
    if layer_idx < m.dense_layers:
        return False
    if layer_idx in m.mlp_only_layers:
        return False
    return not (m.decoder_sparse_step > 1 and (layer_idx + 1) % m.decoder_sparse_step != 0)


def _estimate_params(s: ArchSpec) -> None:
    h = s.hidden_size
    vocab = s.vocab_size or 0
    embed = vocab * h + (s.context_length * h if s.positional == "learned" else 0)
    head = 0 if s.tied_embeddings else vocab * h
    norms_per_block = 4 if s.norm_mode == "sandwich" else 2
    norm_mult = 2 if s.norm_type == "layernorm" else 1
    norms_per_layer = norms_per_block * norm_mult * h
    final_norm = norm_mult * h

    full = _attn_params(s) + (h * s.attention.num_heads * s.attention.head_dim if s.delta else 0)
    types = s.layer_types or []
    total = active = 0
    for layer in range(s.num_layers):
        attn = s.delta.params(h) if s.delta and layer < len(types) and types[layer] == "linear_attention" else full
        total += attn + norms_per_layer
        active += attn + norms_per_layer
        if s.moe and _is_moe_layer(s.moe, layer):
            m = s.moe
            router = h * m.num_experts
            expert = _ffn_params(s, m.moe_intermediate_size)
            if m.shared_expert_intermediate_size:
                shared = _ffn_params(s, m.shared_expert_intermediate_size)
            elif m.shared_experts:
                shared = _ffn_params(s, m.moe_intermediate_size * m.shared_experts)
            else:
                shared = 0
            total += router + m.num_experts * expert + shared
            active += router + m.experts_per_tok * expert + shared
        else:
            dense = _ffn_params(s, s.intermediate_size)
            total += dense
            active += dense

    s.embed_params = embed
    s.total_params = embed + head + total + final_norm
    s.active_params = embed + head + active + final_norm

    # KV cache per token (fp16 = 2 bytes)
    a = s.attention
    if a.mla is not None:
        per_layer = a.mla.kv_lora_rank + a.mla.qk_rope_head_dim
    else:
        per_layer = 2 * a.num_kv_heads * a.head_dim
    recurrent = types.count("linear_attention") if s.delta else 0
    s.kv_cache_per_token_bytes = 2 * (s.num_layers - recurrent) * per_layer
