import type { MetadataCoverage, TensorInfo } from '../graph/types'

export const QK_NORM_MODEL_TYPES = new Set([
  'qwen3',
  'qwen3_moe',
  'qwen4_moe',
  'qwen4_moe_text',
  'qwen3_next',
  'qwen3_5',
  'qwen3_5_text',
  'qwen3_5_moe',
  'qwen3_5_moe_text',
  'qwen3.5',
  'qwen3_vl',
  'qwen3_vl_text',
  'qwen3_vl_moe',
  'qwen3_vl_moe_text',
  'olmo2',
  'olmo3',
  'gemma3',
  'gemma3_text',
])

const QWEN_HYBRID_TYPES = new Set([
  'qwen3_5', 'qwen3_5_moe', 'qwen4_moe',
  'qwen3_5_vision', 'qwen3_5_moe_vision', 'qwen4_moe_vision',
])
const QWEN_VL_MODEL_TYPES = new Set([
  'qwen2_vl',
  'qwen2_5_vl',
  'qwen3_vl',
  'qwen3_vl_vision',
  'qwen3_vl_moe',
  'qwen3_vl_moe_vision',
  ...QWEN_HYBRID_TYPES,
])
export const POST_NORM_MODEL_TYPES = new Set(['olmo2', 'olmo3'])
export const SANDWICH_NORM_MODEL_TYPES = new Set(['gemma2', 'gemma3', 'gemma3_text'])

export const VISION_MODEL_TYPES = new Set([
  'vit',
  'clip_vision_model',
  'siglip_vision_model',
  'siglip2_vision_model',
  'dinov2',
  'dinov2_with_registers',
  'pixtral',
  'intern_vit_6b',
  'internvl_vision',
])

export const VISION_ARCHITECTURES = new Set([
  'ViTModel',
  'ViTForImageClassification',
  'CLIPVisionModel',
  'CLIPVisionModelWithProjection',
  'SiglipVisionModel',
  'Siglip2VisionModel',
  'Dinov2Model',
  'Dinov2ForImageClassification',
  'Dinov2WithRegistersModel',
  'PixtralVisionModel',
  'InternVisionModel',
])

export const DUAL_ENCODER_ARCHITECTURES = new Set([
  'CLIPModel',
  'SiglipModel',
  'Siglip2Model',
])

const LOCAL_DTYPE_BYTES: Record<string, number> = {
  BF16: 2,
  F16: 2,
  F32: 4,
  F64: 8,
  I8: 1,
  U8: 1,
  I16: 2,
  U16: 2,
  I32: 4,
  U32: 4,
  I64: 8,
  U64: 8,
  BOOL: 1,
  F8_E4M3: 1,
  F8_E5M2: 1,
}

export type AttentionKind = 'MHA' | 'GQA' | 'MQA' | 'MLA'
export type ModelModality = 'llm' | 'vision' | 'vlm'
export type ParamSource = 'safetensors' | 'config_estimate' | 'partial' | 'unknown'

export type VisionPositionalKind =
  | 'learned_abs'
  | 'rope_2d'
  | 'gated_tile_learned'
  | 'none'

export type VisionPatchEmbedKind = 'conv2d' | 'conv3d' | 'linear'

export type ProjectorKind =
  | 'none'
  | 'linear'
  | 'mlp2x_gelu'
  | 'qwen_spatial_merger'
  | 'pixel_unshuffle_mlp'
  | 'gemma3_avg_pool_proj'
  | 'pixtral_patch_merger'

export interface MLAConfig {
  q_lora_rank: number | null
  kv_lora_rank: number
  qk_nope_head_dim: number
  qk_rope_head_dim: number
  v_head_dim: number
}

export interface Attention {
  kind: AttentionKind
  num_heads: number
  num_kv_heads: number
  head_dim: number
  sliding_window: number | null
  sliding_pattern: string | null
  qk_norm: boolean
  qk_norm_per_head?: boolean
  attention_bias: boolean
  o_proj_bias?: boolean
  qkv_fused?: boolean
  mla: MLAConfig | null
}

export interface MoE {
  num_experts: number
  experts_per_tok: number
  shared_experts: number
  moe_intermediate_size: number
  shared_expert_intermediate_size?: number | null
  dense_layers: number
  decoder_sparse_step?: number
  mlp_only_layers?: number[]
}

export interface VisionSpec {
  model_type: string
  hidden_size: number
  num_layers: number
  num_global_layers: number
  intermediate_size: number
  mlp_type: 'mlp' | 'swiglu'
  activation: string
  patch_embed_kind: VisionPatchEmbedKind
  patch_size: number | null
  temporal_patch_size: number | null
  image_size: number | [number, number] | null
  num_channels: number
  num_patches: number | null
  has_cls_token: boolean
  num_register_tokens: number
  num_vision_tokens: number | null
  positional: VisionPositionalKind
  rope_theta: number | null
  norm_type: 'layernorm' | 'rmsnorm'
  pre_norm: boolean
  post_norm: boolean
  layerscale: boolean
  attention: {
    kind: 'MHA' | 'GQA'
    num_heads: number
    num_kv_heads: number
    head_dim: number
    is_causal: false
    attention_mode: 'bidirectional' | 'windowed_plus_full' | 'block_diagonal'
    window_size: number | null
    fullatt_block_indexes: number[] | null
    qk_norm: boolean
    qkv_fused: boolean
    bias: boolean
  }
  intermediate_layers_indices: number[] | null
  vision_output_dim: number | null
  max_num_tiles: number | null
  head_type: 'none' | 'classifier' | 'projection' | 'map_head' | 'pooler'
  num_labels: number | null
  projection_dim: number | null
  estimated_params: number
}

export interface ProjectorSpec {
  kind: ProjectorKind
  in_dim: number
  hidden_dim: number | null
  out_dim: number
  spatial_merge_size: number
  downsample_ratio: number | null
  vision_feature_layer: number | number[] | null
  vision_feature_select_strategy: 'default' | 'full' | 'patch' | null
  tokens_per_image: number | null
  activation: string | null
  has_norm: boolean
  estimated_params: number
}

export interface FusionSpec {
  strategy: 'token_concat' | 'cross_attention'
  cross_attention_layers: number[]
  image_token_bidirectional: boolean
  mrope_section: number[] | null
  image_token_index: number | null
}

export interface SpecVerificationIssue {
  code: string
  severity: 'warning' | 'mismatch'
  message: string
  tensorName?: string
}

export interface SpecVerificationResult {
  status: 'verified' | 'partial' | 'mismatch' | 'unverified'
  verified_params: number | null
  issues: SpecVerificationIssue[]
}

export interface ArchSpec {
  name: string
  model_type: string
  architecture: string
  modality: ModelModality
  param_source: ParamSource
  hidden_size: number
  num_layers: number
  vocab_size: number | null
  context_length: number
  intermediate_size: number
  activation: string
  is_gated_mlp?: boolean
  attention: Attention
  moe: MoE | null
  norm_type: string
  norm_mode: 'pre' | 'post' | 'sandwich' | 'parallel'
  positional: 'rope' | 'learned' | 'alibi' | 'nope'
  rope_theta: number | null
  hybrid_note: string | null
  parallel_block: boolean
  /** Parallel blocks: 1 shared input norm (Falcon-7B, GPT-J, Phi-2) or 2 norms on the same input (GPT-NeoX, Falcon-40B+). */
  parallel_norms?: 1 | 2
  tied_embeddings: boolean
  mlp_bias?: boolean
  delta?: DeltaSpec | null
  rope_layers?: boolean[] | null
  layer_types?: string[] | null
  total_params: number
  active_params: number
  embed_params: number
  verified_params?: number | null
  estimated_params?: number | null
  kv_cache_per_token_bytes: number
  kv_cache_dtype?: string | null
  kv_cache_dtype_assumed?: boolean
  kv_cache_note?: string | null
  is_moe?: boolean
  vision: VisionSpec | null
  projector: ProjectorSpec | null
  fusion: FusionSpec | null
  metadata_note?: string | null
  verification?: SpecVerificationResult | null
}

function getVal<T>(cfg: Record<string, any>, ...keys: string[]): T | null {
  for (const k of keys) {
    if (cfg[k] !== undefined && cfg[k] !== null) return cfg[k]
  }
  return null
}

function dtypeFromConfig(cfg: Record<string, any>): { bytes: number; dtype: string | null; assumed: boolean } {
  const raw = String(cfg.torch_dtype ?? cfg.dtype ?? '').toLowerCase()
  if (!raw) return { bytes: 2, dtype: null, assumed: true }
  if (raw.includes('float32') || raw === 'f32' || raw === 'fp32') return { bytes: 4, dtype: 'F32', assumed: false }
  if (raw.includes('bfloat16') || raw === 'bf16') return { bytes: 2, dtype: 'BF16', assumed: false }
  if (raw.includes('float16') || raw === 'f16' || raw === 'fp16') return { bytes: 2, dtype: 'F16', assumed: false }
  if (raw.includes('float8') || raw.includes('fp8') || raw.startsWith('f8_')) {
    return { bytes: 1, dtype: raw.includes('e5m2') ? 'F8_E5M2' : 'F8_E4M3', assumed: false }
  }
  return { bytes: 2, dtype: null, assumed: true }
}

export interface NgramTable {
  layer: number
  order: number
  headsPerOrder: number
  rows: number
  width: number
  shards: number
  kernel: number
}

// Qwen4MoeTextNGramEmbedding assigns successive prime bucket counts across all
// heads and layers. Pad once per table. Bound work for untrusted config files.
function parseTables(cfg: Record<string, any>): NgramTable[] {
  const { ple_layer_ids: ids, ngram_size: order, heads_per_ngram: headsPerOrder,
    ngram_vocab_size_base: base, make_ngram_vocab_size_divisible_by: pad,
    ple_embed_dim: dim, split_ngram_parts: shards = 1, ple_conv_kernel_size: kernel } = cfg
  if (!Array.isArray(ids) || !ids.length || ids.length > 256 ||
      !ids.every(id => Number.isInteger(id) && id > 0 && id <= cfg.num_hidden_layers) ||
      ![order, headsPerOrder, base, pad, dim, shards, kernel].every(n => Number.isInteger(n) && n > 0 && n <= 2 ** 31)) return []
  const heads = (order - 1) * headsPerOrder
  if (!heads || heads * ids.length > 1024 || dim % heads) return []
  function prime(n: number) {
    if (n < 2 || n % 2 === 0) return n === 2
    for (let i = 3; i * i <= n; i += 2) if (n % i === 0) return false
    return true
  }
  let bucket = base - 1
  return ids.map(id => {
    let total = 0
    for (let i = 0; i < heads; i++) {
      do { bucket++ } while (!prime(bucket))
      total += bucket
    }
    return { layer: id - 1, order, headsPerOrder, rows: Math.ceil(total / pad) * pad,
      width: dim / heads, shards, kernel }
  })
}

export function completeTable(table: NgramTable, weights: TensorInfo[]) {
  if (weights.length !== table.shards) return false
  const ids = new Set<number>()
  for (const t of weights) {
    const match = /shard_(\d+)\.weight$/.exec(t.name)
    if (!match || Number(match[1]) >= table.shards || !t.is_verified_shape || t.shape?.length !== 2 ||
        t.shape[0] !== table.rows / table.shards || t.shape[1] !== table.width) return false
    ids.add(Number(match[1]))
  }
  return ids.size === table.shards
}

export function tableAt(spec: ArchSpec, layer: number) {
  return spec.delta?.tables.find(t => t.layer === layer)
}

export interface DeltaSpec {
  keyHeads: number
  valueHeads: number
  keyDim: number
  valueDim: number
  kernel: number
  streams: number | null
  indexBudget: number | null
  tables: NgramTable[]
}

function parseDelta(cfg: Record<string, any>, modelType: string): DeltaSpec | null {
  if (!/^qwen(?:4_moe|3_5(?:_moe)?)(?:_text)?$/.test(modelType)) return null
  const { linear_num_key_heads: keyHeads, linear_num_value_heads: valueHeads,
    linear_key_head_dim: keyDim, linear_value_head_dim: valueDim, linear_conv_kernel_dim: kernel } = cfg
  if (![keyHeads, valueHeads, keyDim, valueDim, kernel].every(x => Number.isInteger(x) && x > 0)) return null
  return { keyHeads, valueHeads, keyDim, valueDim, kernel, streams: cfg.hc_count ?? null,
    indexBudget: cfg.indexer_budget ?? null, tables: parseTables(cfg) }
}

export function deltaAt(spec: ArchSpec, layer: number): DeltaSpec | null {
  return spec.layer_types?.[layer] === 'linear_attention' ? spec.delta ?? null : null
}

export function deltaParams(d: DeltaSpec, h: number): number {
  const v = d.valueHeads * d.valueDim
  const qkv = 2 * d.keyHeads * d.keyDim + v
  // QKV, output gate, output projection, two head gates, depthwise convolution, A, dt and norm.
  return h * (qkv + 2 * v + 2 * d.valueHeads) + d.kernel * qkv + 2 * d.valueHeads + d.valueDim
}

export function usesRope(spec: ArchSpec, layer: number): boolean {
  return !deltaAt(spec, layer) && spec.positional === 'rope' && spec.rope_layers?.[layer] !== false
}

// Despite its name, HF no_rope_layers uses 1 for a layer that applies RoPE.
function smolRopeLayers(cfg: Record<string, any>, layers: number): boolean[] | null {
  const flags = cfg.no_rope_layers
  if (flags != null) {
    return Array.isArray(flags) && flags.length === layers && flags.every(x => [0, 1, true, false].includes(x))
      ? flags.map(Boolean)
      : null
  }
  const interval = cfg.no_rope_layer_interval
  return Number.isInteger(interval) && interval > 0
    ? Array.from({ length: layers }, (_, i) => (i + 1) % interval !== 0)
    : null
}

export function isLayerMoe(spec: ArchSpec, layerIndex: number): boolean {
  if (!spec.moe) return false
  if (layerIndex < (spec.moe.dense_layers ?? 0)) return false
  if (spec.moe.mlp_only_layers && spec.moe.mlp_only_layers.includes(layerIndex)) return false
  const step = spec.moe.decoder_sparse_step ?? 1
  if (step > 1 && (layerIndex + 1) % step !== 0) return false
  return true
}

function hybridNote(cfg: Record<string, any>, layers: number): string | null {
  const lt = cfg.layer_types
  if (lt && Array.isArray(lt)) {
    const counts: Record<string, number> = {}
    for (const v of lt) counts[v] = (counts[v] || 0) + 1
    const exotic: Record<string, number> = {}
    for (const [k, n] of Object.entries(counts)) {
      if (k !== 'full_attention' && k !== 'sliding_attention' && k !== 'attention') {
        exotic[k] = n
      }
    }
    if (Object.keys(exotic).length > 0) {
      const exoticSum = Object.values(exotic).reduce((a, b) => a + b, 0)
      const attn = layers - exoticSum
      const parts = Object.entries(exotic).map(([k, n]) => `${n} ${k.replace(/_/g, ' ')}`).join(' + ')
      return `${parts} : ${attn} attention layers`
    }
  }
  const la = cfg.linear_attn_config
  if (la && typeof la === 'object' && Array.isArray(la.kda_layers)) {
    return `${la.kda_layers.length} linear-attention (KDA) : ${(la.full_attn_layers || []).length} full attention layers`
  }
  if (Array.isArray(cfg.full_attn_idxs)) {
    const full = cfg.full_attn_idxs.length
    return `${layers - full} conv-mixer : ${full} full attention layers`
  }
  if (Array.isArray(cfg.attn_type_list)) {
    const al = cfg.attn_type_list
    const linear = al.filter((x: any) => x === 0).length
    const softmax = al.filter((x: any) => x === 1).length
    return `${linear} lightning (linear) : ${softmax} softmax attention layers`
  }
  if (Object.keys(cfg).some(k => k.startsWith('linear_'))) {
    return 'hybrid: linear-attention mixer on most layers'
  }
  if (Object.keys(cfg).some(k => k.startsWith('mamba_') || k.startsWith('ssm_'))) {
    return 'hybrid: Mamba/SSM mixer layers'
  }
  return null
}

function isGatedActivation(act: string, cfg?: Record<string, any>): boolean {
  if (cfg && (cfg.model_type === 'gpt2' || cfg.model_type === 'vit' || cfg.model_type === 'dinov2')) {
    return Boolean(cfg.use_swiglu_ffn)
  }
  const a = act.toLowerCase()
  return (
    a === 'silu' ||
    a === 'swiglu' ||
    a === 'geglu' ||
    a === 'reglu' ||
    a.includes('gelu_pytorch_tanh')
  )
}

function attnParams(s: ArchSpec): number {
  const a = s.attention
  const h = s.hidden_size
  if (a.mla) {
    const m = a.mla
    const qkDim = m.qk_nope_head_dim + m.qk_rope_head_dim
    const q = m.q_lora_rank
      ? h * m.q_lora_rank + m.q_lora_rank + m.q_lora_rank * a.num_heads * qkDim
      : h * a.num_heads * qkDim
    const kv =
      h * (m.kv_lora_rank + m.qk_rope_head_dim) +
      m.kv_lora_rank +
      m.kv_lora_rank * a.num_heads * (m.qk_nope_head_dim + m.v_head_dim)
    const o = a.num_heads * m.v_head_dim * h
    return q + kv + o
  }
  const qDim = a.num_heads * a.head_dim
  const kvDim = a.num_kv_heads * a.head_dim
  let p = h * qDim + 2 * h * kvDim + qDim * h
  if (a.attention_bias) {
    p += qDim + 2 * kvDim + (a.o_proj_bias ? h : 0)
  }
  if (a.qk_norm) {
    p += a.qk_norm_per_head === false ? qDim + kvDim : 2 * a.head_dim
  }
  return p
}

function ffnParams(s: ArchSpec, intermediate: number): number {
  const h = s.hidden_size
  const gated = s.is_gated_mlp ?? isGatedActivation(s.activation)
  if (gated) {
    return 3 * h * intermediate + (s.mlp_bias ? 2 * intermediate + h : 0)
  }
  return 2 * h * intermediate + (s.mlp_bias ? intermediate + h : 0)
}

export function computeKvCachePerTokenBytes(s: ArchSpec, dtypeBytes = 2): number {
  if (s.modality === 'vision') return 0
  const a = s.attention
  const perLayer = a.mla
    ? a.mla.kv_lora_rank + a.mla.qk_rope_head_dim
    : 2 * a.num_kv_heads * a.head_dim
  const recurrent = s.delta ? s.layer_types?.filter(t => t === 'linear_attention').length ?? 0 : 0
  return (s.num_layers - recurrent) * perLayer * dtypeBytes
}

function buildKvCacheNote(
  s: ArchSpec,
  dtypeBytes: number,
  dtypeName: string | null,
  assumed: boolean
): string | null {
  if (s.modality === 'vision') return null
  const parts: string[] = [
    assumed ? 'FP16/BF16 (2B/elem) assumed' : `${dtypeName ?? 'Checkpoint'} (${dtypeBytes}B/elem)`,
  ]
  if (s.attention.mla) {
    parts.push(`MLA latent (${s.attention.mla.kv_lora_rank} + ${s.attention.mla.qk_rope_head_dim} dims/layer)`)
  }
  if (s.delta) parts.push('Attention KV only, excludes recurrent and indexer state')
  if (s.attention.sliding_window) {
    parts.push(
      s.attention.sliding_pattern
        ? `Sliding window ${s.attention.sliding_window} tokens (${s.attention.sliding_pattern})`
        : `Sliding window capped at ${s.attention.sliding_window} tokens`
    )
  }
  return parts.join(' · ')
}

function estimateCrossAttnParams(s: ArchSpec, fusion: FusionSpec | null): number {
  if (!fusion || fusion.strategy !== 'cross_attention' || fusion.cross_attention_layers.length === 0) {
    return 0
  }
  const h = s.hidden_size
  const a = s.attention
  const qDim = a.num_heads * a.head_dim
  const kvDim = a.num_kv_heads * a.head_dim
  // Per cross-attention layer: q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, 2 gates
  const perCrossLayer = h * qDim + 2 * h * kvDim + qDim * h + 2 * a.head_dim + 2
  return fusion.cross_attention_layers.length * perCrossLayer
}

function estimateTextParams(s: ArchSpec, dtypeBytes: number, dtypeName: string | null, dtypeAssumed: boolean): void {
  const h = s.hidden_size
  const vocab = s.vocab_size || 0
  const embed = vocab * h + (s.positional === 'learned' ? s.context_length * h : 0)
  const head = s.tied_embeddings ? 0 : vocab * h
  const normWeightMultiplier = s.norm_type === 'layernorm' ? 2 : 1
  const singleNormParams = normWeightMultiplier * h
  const normsPerBlock = s.norm_mode === 'sandwich' ? 4 : s.norm_mode === 'parallel' ? 1 : 2
  const normsPerLayer = normsPerBlock * singleNormParams
  const finalNorm = singleNormParams

  const full = attnParams(s) + (s.delta ? h * s.attention.num_heads * s.attention.head_dim : 0)
  let total = 0
  let active = 0
  for (let layer = 0; layer < s.num_layers; layer++) {
    const delta = deltaAt(s, layer)
    const attn = delta ? deltaParams(delta, h) : full
    total += attn + normsPerLayer
    active += attn + normsPerLayer
    if (isLayerMoe(s, layer)) {
      const m = s.moe!
      const router = h * m.num_experts
      const expert = ffnParams(s, m.moe_intermediate_size)
      const sharedInter = m.shared_expert_intermediate_size
        ? m.shared_expert_intermediate_size
        : m.shared_experts
          ? m.moe_intermediate_size * m.shared_experts
          : 0
      const shared = sharedInter > 0 ? ffnParams(s, sharedInter) : 0
      total += router + m.num_experts * expert + shared
      active += router + m.experts_per_tok * expert + shared
    } else {
      const dense = ffnParams(s, s.intermediate_size)
      total += dense
      active += dense
    }
  }

  s.embed_params = embed
  s.total_params = embed + head + total + finalNorm
  s.active_params = embed + head + active + finalNorm
  s.estimated_params = s.total_params
  s.kv_cache_dtype = dtypeName
  s.kv_cache_dtype_assumed = dtypeAssumed
  s.kv_cache_per_token_bytes = computeKvCachePerTokenBytes(s, dtypeBytes)
  s.kv_cache_note = buildKvCacheNote(s, dtypeBytes, dtypeName, dtypeAssumed)
}

function estimateVisionParams(v: VisionSpec): number {
  const D = v.hidden_size
  const I = v.intermediate_size
  const L = v.num_layers + v.num_global_layers
  const P = v.patch_size ?? 0
  const C = v.num_channels
  const normMult = v.norm_type === 'layernorm' ? 2 : 1

  let patchEmbed = 0
  if (P > 0) {
    if (v.patch_embed_kind === 'conv3d') {
      const Tp = v.temporal_patch_size ?? 2
      patchEmbed = D * C * Tp * P * P
    } else {
      patchEmbed = D * C * P * P + (v.model_type === 'vit' || v.model_type.startsWith('siglip') || v.model_type.startsWith('dinov2') ? D : 0)
    }
  }

  const clsParams = v.has_cls_token ? D : 0
  const regParams = v.num_register_tokens * D
  const posParams = v.positional === 'learned_abs' && v.num_vision_tokens != null ? v.num_vision_tokens * D : 0

  const preNormParams = v.pre_norm ? normMult * D : 0
  const postNormParams = v.post_norm ? normMult * D : 0

  const qDim = v.attention.num_heads * v.attention.head_dim
  const kvDim = v.attention.num_kv_heads * v.attention.head_dim
  const attnW = D * qDim + 2 * D * kvDim + qDim * D
  const attnB = v.attention.bias ? qDim + 2 * kvDim + D : 0
  const qkNorm = v.attention.qk_norm ? 2 * D : 0
  const mlpW = v.mlp_type === 'swiglu' ? 3 * D * I : 2 * D * I
  const mlpB = v.mlp_type === 'mlp' && v.attention.bias ? I + D : 0
  const ls = v.layerscale ? 2 * D : 0
  const normsPerLayer = 2 * normMult * D

  const blocksParams = L * (normsPerLayer + attnW + attnB + qkNorm + mlpW + mlpB + ls)

  let headParams = 0
  if (v.head_type === 'classifier' && v.num_labels) {
    headParams = D * v.num_labels + v.num_labels
  } else if (v.head_type === 'projection' && v.projection_dim) {
    headParams = D * v.projection_dim
  } else if (v.head_type === 'pooler') {
    headParams = D * D + D
  } else if (v.head_type === 'map_head') {
    headParams = D + 4 * D * D + 4 * D + 2 * D + 2 * D * I + I + D
  }

  return patchEmbed + clsParams + regParams + posParams + preNormParams + postNormParams + blocksParams + headParams
}

function estimateProjectorParams(p: ProjectorSpec, visionHidden: number): number {
  switch (p.kind) {
    case 'none':
      return 0
    case 'linear':
      return p.in_dim * p.out_dim + (p.has_norm ? visionHidden : 0)
    case 'mlp2x_gelu': {
      const h = p.hidden_dim ?? p.out_dim
      return p.in_dim * h + h + h * p.out_dim + p.out_dim
    }
    case 'qwen_spatial_merger': {
      const h = p.hidden_dim ?? p.in_dim
      return visionHidden + p.in_dim * h + h + h * p.out_dim + p.out_dim
    }
    case 'pixel_unshuffle_mlp': {
      const h = p.hidden_dim ?? p.out_dim
      return 2 * p.in_dim + p.in_dim * h + h + h * p.out_dim + p.out_dim
    }
    case 'gemma3_avg_pool_proj':
      return visionHidden + p.in_dim * p.out_dim
    case 'pixtral_patch_merger':
      return visionHidden + p.in_dim * p.out_dim
  }
}

function parseVisionConfig(
  vcfg: Record<string, any>,
  outerCfg: Record<string, any>,
  isStandalone: boolean
): { vision: VisionSpec; diffNote: string | null } {
  const vmt = String(vcfg.model_type ?? outerCfg.model_type ?? 'vision').toLowerCase()
  const outerArch = String((outerCfg.architectures && outerCfg.architectures[0]) || '')
  const isSiglipDiff =
    vmt === 'siglip_vision_model' ||
    vmt === 'siglip2_vision_model' ||
    vmt === 'siglip' ||
    vmt === 'siglip2'
  let diffDefaultsApplied = false

  let hidden = getVal<number>(vcfg, 'hidden_size', 'embed_dim', 'd_model', 'dim')
  let layers = getVal<number>(vcfg, 'num_hidden_layers', 'depth', 'num_layers', 'n_layer')
  if (isSiglipDiff) {
    // HF PretrainedConfig.to_diff_dict() strips fields matching SiglipVisionConfig/Siglip2VisionConfig defaults
    if (hidden === null) {
      hidden = 768
      diffDefaultsApplied = true
    }
    if (layers === null) {
      layers = 12
      diffDefaultsApplied = true
    }
  }
  if (hidden === null || layers === null) {
    throw new Error(`vision config has no recognizable hidden_size/num_layers (model_type='${vmt}')`)
  }

  const numGlobalLayers = getVal<number>(vcfg, 'num_global_layers') ?? 0
  let heads = getVal<number>(vcfg, 'num_attention_heads', 'num_heads', 'n_head')
  if (heads === null && isSiglipDiff) {
    heads = 12
    diffDefaultsApplied = true
  }
  heads = heads ?? Math.max(Math.floor(hidden / 64), 1)
  const kvHeads = getVal<number>(vcfg, 'num_key_value_heads', 'num_kv_heads') ?? heads
  const headDim = getVal<number>(vcfg, 'head_dim') ?? Math.floor(hidden / heads)

  let inter = getVal<number>(vcfg, 'intermediate_size', 'ffn_dim')
  if (inter === null && typeof vcfg.mlp_ratio === 'number') {
    inter = Math.round(hidden * vcfg.mlp_ratio)
  }
  if (inter === null && isSiglipDiff) {
    inter = 3072
    diffDefaultsApplied = true
  }
  inter = inter ?? 4 * hidden

  let patchSize = getVal<number>(vcfg, 'patch_size')
  if (patchSize === null && isSiglipDiff) {
    patchSize = 16
    diffDefaultsApplied = true
  }
  const temporalPatchSize = getVal<number>(vcfg, 'temporal_patch_size') ?? (QWEN_VL_MODEL_TYPES.has(vmt) ? 2 : null)
  const patchEmbedKind: VisionPatchEmbedKind =
    temporalPatchSize !== null ? 'conv3d' : 'conv2d'

  const rawImageSize = getVal<number | [number, number]>(vcfg, 'image_size')
  const explicitNullImageSize = vcfg.image_size === null
  const hasExplicitNumPatches = typeof vcfg.num_patches === 'number' && vcfg.num_patches > 0
  let imageSize: number | [number, number] | null =
    typeof rawImageSize === 'number' || (Array.isArray(rawImageSize) && rawImageSize.length === 2)
      ? rawImageSize
      : null
  if (imageSize === null && isSiglipDiff && !explicitNullImageSize && !hasExplicitNumPatches) {
    imageSize = 224
    diffDefaultsApplied = true
  }

  const numChannels = getVal<number>(vcfg, 'num_channels', 'in_chans', 'in_channels') ?? 3

  let numPatches: number | null = null
  if (imageSize !== null && patchSize !== null && patchSize > 0) {
    if (typeof imageSize === 'number') {
      numPatches = Math.floor(imageSize / patchSize) * Math.floor(imageSize / patchSize)
    } else {
      numPatches = Math.floor(imageSize[0] / patchSize) * Math.floor(imageSize[1] / patchSize)
    }
  } else if (hasExplicitNumPatches) {
    numPatches = vcfg.num_patches
  }

  const noClsTypes = new Set([
    'siglip',
    'siglip2',
    'siglip_vision_model',
    'siglip2_vision_model',
    'paligemma',
    'gemma3',
    ...QWEN_VL_MODEL_TYPES,
    'pixtral',
  ])
  const explicitCls = getVal<boolean>(vcfg, 'class_token', 'use_cls_token')
  const hasCls = explicitCls !== null ? explicitCls : !noClsTypes.has(vmt)
  const numReg = getVal<number>(vcfg, 'num_register_tokens') ?? (vmt === 'dinov2_with_registers' ? 4 : 0)
  const numVisionTokens = numPatches !== null ? (hasCls ? 1 : 0) + numReg + numPatches : null

  const ropeTheta = getVal<number>(vcfg, 'rope_theta')
  let positional: VisionPositionalKind = 'learned_abs'
  if (QWEN_VL_MODEL_TYPES.has(vmt) || vmt === 'pixtral') {
    positional = 'rope_2d'
  } else if (vmt === 'mllama' || vmt === 'mllama_vision_model') {
    positional = 'gated_tile_learned'
  } else if (ropeTheta !== null) {
    positional = 'rope_2d'
  }

  const activation =
    getVal<string>(vcfg, 'hidden_act', 'hidden_activation') ??
    (vmt.startsWith('clip') ? 'quick_gelu' : isSiglipDiff ? 'gelu_pytorch_tanh' : 'gelu')
  const mlpType: 'mlp' | 'swiglu' =
    vcfg.use_swiglu_ffn === true ||
    vmt === 'pixtral' ||
    (QWEN_VL_MODEL_TYPES.has(vmt) && vmt !== 'qwen2_vl' && activation === 'silu')
      ? 'swiglu'
      : 'mlp'

  const normType: 'layernorm' | 'rmsnorm' =
    vcfg.norm_type === 'rmsnorm' ||
    'rms_norm_eps' in vcfg ||
    (QWEN_VL_MODEL_TYPES.has(vmt) && !QWEN_HYBRID_TYPES.has(vmt)) ||
    vmt === 'pixtral'
      ? 'rmsnorm'
      : 'layernorm'

  const layerscale =
    vcfg.layerscale_value != null ||
    vcfg.layer_scale_init_value != null ||
    vmt === 'dinov2' ||
    vmt === 'dinov2_with_registers' ||
    vmt === 'intern_vit_6b' ||
    vmt === 'internvl_vision'

  const qkvFused =
    QWEN_VL_MODEL_TYPES.has(vmt) ||
    vmt === 'intern_vit_6b' ||
    vmt === 'internvl_vision'

  const windowSize = getVal<number>(vcfg, 'window_size')
  const fullattBlocks = Array.isArray(vcfg.fullatt_block_indexes) ? vcfg.fullatt_block_indexes : null
  const attentionMode: 'bidirectional' | 'windowed_plus_full' | 'block_diagonal' =
    windowSize !== null && fullattBlocks !== null
      ? 'windowed_plus_full'
      : vmt === 'pixtral'
        ? 'block_diagonal'
        : 'bidirectional'

  const preNorm = vmt.startsWith('clip') || vmt === 'pixtral' || vmt === 'mllama' || vmt === 'mllama_vision_model'
  const postNorm =
    vmt === 'vit' ||
    vmt.startsWith('clip') ||
    vmt.startsWith('siglip') ||
    vmt.startsWith('dinov2') ||
    vmt === 'mllama' ||
    vmt === 'mllama_vision_model'

  const numLabels =
    outerCfg.id2label && typeof outerCfg.id2label === 'object'
      ? Object.keys(outerCfg.id2label).length
      : getVal<number>(outerCfg, 'num_labels')
  const projDim = getVal<number>(vcfg, 'projection_dim') ?? getVal<number>(outerCfg, 'projection_dim')

  let headType: VisionSpec['head_type'] = 'none'
  if (isStandalone) {
    if (outerArch.includes('ForImageClassification') || (outerCfg.id2label && Object.keys(outerCfg.id2label).length > 0)) {
      headType = 'classifier'
    } else if (outerArch === 'CLIPModel' || outerArch === 'CLIPVisionModelWithProjection') {
      headType = 'projection'
    } else if (vmt.startsWith('siglip') && vcfg.vision_use_head !== false) {
      headType = 'map_head'
    } else if (vmt === 'vit' || vmt.startsWith('dinov2')) {
      headType = 'pooler'
    }
  }

  const visionSpec: VisionSpec = {
    model_type: vmt,
    hidden_size: hidden,
    num_layers: layers,
    num_global_layers: numGlobalLayers,
    intermediate_size: inter,
    mlp_type: mlpType,
    activation,
    patch_embed_kind: patchEmbedKind,
    patch_size: patchSize,
    temporal_patch_size: temporalPatchSize,
    image_size: imageSize,
    num_channels: numChannels,
    num_patches: numPatches,
    has_cls_token: hasCls,
    num_register_tokens: numReg,
    num_vision_tokens: numVisionTokens,
    positional,
    rope_theta: ropeTheta,
    norm_type: normType,
    pre_norm: preNorm,
    post_norm: postNorm,
    layerscale,
    attention: {
      kind: kvHeads < heads ? 'GQA' : 'MHA',
      num_heads: heads,
      num_kv_heads: kvHeads,
      head_dim: headDim,
      is_causal: false,
      attention_mode: attentionMode,
      window_size: windowSize,
      fullatt_block_indexes: fullattBlocks,
      qk_norm: Boolean(vcfg.qk_normalization ?? vcfg.qk_norm),
      qkv_fused: qkvFused,
      bias: Boolean(vcfg.attention_bias ?? vcfg.qkv_bias ?? (vmt === 'vit' || vmt.startsWith('clip') || vmt.startsWith('siglip') || vmt.startsWith('dinov2') || vmt.startsWith('qwen'))),
    },
    intermediate_layers_indices: Array.isArray(vcfg.intermediate_layers_indices) ? vcfg.intermediate_layers_indices : null,
    vision_output_dim: getVal<number>(vcfg, 'vision_output_dim'),
    max_num_tiles: getVal<number>(vcfg, 'max_num_tiles'),
    head_type: headType,
    num_labels: numLabels,
    projection_dim: projDim,
    estimated_params: 0,
  }

  visionSpec.estimated_params = estimateVisionParams(visionSpec)
  const diffNote = diffDefaultsApplied
    ? 'Base SiglipVisionConfig defaults applied for omitted HF diff_dict fields'
    : null
  return { vision: visionSpec, diffNote }
}

function parseProjectorConfig(
  rawCfg: Record<string, any>,
  vcfg: Record<string, any>,
  vision: VisionSpec,
  textSpec: ArchSpec
): ProjectorSpec {
  const mt = String(rawCfg.model_type || '').toLowerCase()
  const vmt = vision.model_type.toLowerCase()
  const outDim = textSpec.hidden_size

  if (QWEN_VL_MODEL_TYPES.has(mt)) {
    const mergeSize = vcfg.spatial_merge_size ?? rawCfg.spatial_merge_size ?? 2
    const inDim = vision.hidden_size * mergeSize * mergeSize
    const projOut = vcfg.out_hidden_size ?? outDim
    const spec: ProjectorSpec = {
      kind: 'qwen_spatial_merger',
      in_dim: inDim,
      hidden_dim: inDim,
      out_dim: projOut,
      spatial_merge_size: mergeSize,
      downsample_ratio: null,
      vision_feature_layer: null,
      vision_feature_select_strategy: null,
      tokens_per_image: vision.num_patches != null ? Math.floor(vision.num_patches / (mergeSize * mergeSize)) : null,
      activation: 'gelu',
      has_norm: true,
      estimated_params: 0,
    }
    spec.estimated_params = estimateProjectorParams(spec, vision.hidden_size)
    return spec
  }

  if (mt === 'gemma3') {
    const tokensPerImage = rawCfg.mm_tokens_per_image ?? 256
    const mergeSize =
      vision.num_patches != null && tokensPerImage > 0
        ? Math.max(1, Math.round(Math.sqrt(vision.num_patches / tokensPerImage)))
        : 4
    const spec: ProjectorSpec = {
      kind: 'gemma3_avg_pool_proj',
      in_dim: vision.hidden_size,
      hidden_dim: null,
      out_dim: outDim,
      spatial_merge_size: mergeSize,
      downsample_ratio: null,
      vision_feature_layer: null,
      vision_feature_select_strategy: null,
      tokens_per_image: tokensPerImage,
      activation: null,
      has_norm: true,
      estimated_params: 0,
    }
    spec.estimated_params = estimateProjectorParams(spec, vision.hidden_size)
    return spec
  }

  if (mt === 'paligemma') {
    const projOut = rawCfg.projection_dim ?? outDim
    const spec: ProjectorSpec = {
      kind: 'linear',
      in_dim: vision.hidden_size,
      hidden_dim: null,
      out_dim: projOut,
      spatial_merge_size: 1,
      downsample_ratio: null,
      vision_feature_layer: null,
      vision_feature_select_strategy: null,
      tokens_per_image: vision.num_patches,
      activation: null,
      has_norm: false,
      estimated_params: 0,
    }
    spec.estimated_params = estimateProjectorParams(spec, vision.hidden_size)
    return spec
  }

  if (mt === 'mllama') {
    const interCount = vision.intermediate_layers_indices?.length ?? 0
    const inDim = vcfg.vision_output_dim ?? vision.hidden_size * (1 + interCount)
    const spec: ProjectorSpec = {
      kind: 'linear',
      in_dim: inDim,
      hidden_dim: null,
      out_dim: outDim,
      spatial_merge_size: 1,
      downsample_ratio: null,
      vision_feature_layer: vision.intermediate_layers_indices,
      vision_feature_select_strategy: 'full',
      tokens_per_image: vision.num_vision_tokens,
      activation: null,
      has_norm: false,
      estimated_params: 0,
    }
    spec.estimated_params = estimateProjectorParams(spec, vision.hidden_size)
    return spec
  }

  if (mt === 'internvl_chat' || mt === 'internvl' || 'downsample_ratio' in rawCfg) {
    const downsampleRatio = rawCfg.downsample_ratio ?? 0.5
    const mergeSize = Math.max(1, Math.round(1 / downsampleRatio))
    const inDim = vision.hidden_size * mergeSize * mergeSize
    const tokensPerImage =
      vision.num_patches != null ? Math.floor(vision.num_patches / (mergeSize * mergeSize)) : null
    const spec: ProjectorSpec = {
      kind: 'pixel_unshuffle_mlp',
      in_dim: inDim,
      hidden_dim: outDim,
      out_dim: outDim,
      spatial_merge_size: mergeSize,
      downsample_ratio: downsampleRatio,
      vision_feature_layer: rawCfg.select_layer ?? -1,
      vision_feature_select_strategy: 'default',
      tokens_per_image: tokensPerImage,
      activation: 'gelu',
      has_norm: true,
      estimated_params: 0,
    }
    spec.estimated_params = estimateProjectorParams(spec, vision.hidden_size)
    return spec
  }

  if (mt === 'mistral3' || ((mt === 'pixtral' || vmt === 'pixtral') && 'spatial_merge_size' in rawCfg)) {
    const mergeSize = rawCfg.spatial_merge_size ?? 2
    const inDim = vision.hidden_size * mergeSize * mergeSize
    const spec: ProjectorSpec = {
      kind: 'pixtral_patch_merger',
      in_dim: inDim,
      hidden_dim: null,
      out_dim: outDim,
      spatial_merge_size: mergeSize,
      downsample_ratio: null,
      vision_feature_layer: rawCfg.vision_feature_layer ?? -1,
      vision_feature_select_strategy: rawCfg.vision_feature_select_strategy ?? 'full',
      tokens_per_image: vision.num_patches != null ? Math.floor(vision.num_patches / (mergeSize * mergeSize)) : null,
      activation: null,
      has_norm: true,
      estimated_params: 0,
    }
    spec.estimated_params = estimateProjectorParams(spec, vision.hidden_size)
    return spec
  }

  // LLaVA / LLaVA-NeXT / LLaVA-OneVision / generic MLP projector
  const kind: ProjectorKind = rawCfg.mm_projector_type === 'linear' ? 'linear' : 'mlp2x_gelu'
  const selectStrategy: ProjectorSpec['vision_feature_select_strategy'] =
    rawCfg.vision_feature_select_strategy ?? 'default'
  const tokensPerImage =
    vision.num_patches != null
      ? selectStrategy === 'full'
        ? vision.num_vision_tokens
        : vision.num_patches
      : null
  const spec: ProjectorSpec = {
    kind,
    in_dim: vision.hidden_size,
    hidden_dim: kind === 'mlp2x_gelu' ? outDim : null,
    out_dim: outDim,
    spatial_merge_size: 1,
    downsample_ratio: null,
    vision_feature_layer: rawCfg.vision_feature_layer ?? -2,
    vision_feature_select_strategy: selectStrategy,
    tokens_per_image: tokensPerImage,
    activation: kind === 'mlp2x_gelu' ? (rawCfg.projector_hidden_act ?? 'gelu') : null,
    has_norm: false,
    estimated_params: 0,
  }
  spec.estimated_params = estimateProjectorParams(spec, vision.hidden_size)
  return spec
}

function parseFusionConfig(rawCfg: Record<string, any>, textRaw: Record<string, any>): FusionSpec {
  const mt = String(rawCfg.model_type || '').toLowerCase()
  if (mt === 'mllama') {
    return {
      strategy: 'cross_attention',
      cross_attention_layers: Array.isArray(textRaw.cross_attention_layers) ? textRaw.cross_attention_layers : [],
      image_token_bidirectional: false,
      mrope_section: null,
      image_token_index: getVal<number>(rawCfg, 'image_token_index', 'image_token_id'),
    }
  }
  const rope = textRaw.rope_parameters ?? textRaw.rope_scaling
  return {
    strategy: 'token_concat',
    cross_attention_layers: [],
    image_token_bidirectional: mt === 'gemma3',
    mrope_section: Array.isArray(rope?.mrope_section) ? rope.mrope_section : null,
    image_token_index: getVal<number>(rawCfg, 'image_token_index', 'image_token_id'),
  }
}

function parseTextSpec(
  rawCfg: Record<string, any>,
  name: string,
  outerModelType?: string,
  modality: ModelModality = 'llm'
): ArchSpec {
  const cfg = rawCfg
  const outerArch = (cfg.architectures && cfg.architectures[0]) || '?'
  const modelType = String(cfg.model_type || outerModelType || 'unknown')
  const mtLower = modelType.toLowerCase()
  const outerMtLower = (outerModelType || mtLower).toLowerCase()

  let hidden = getVal<number>(cfg, 'hidden_size', 'n_embd', 'd_model', 'dim', 'hidden_dim')
  let layers = getVal<number>(cfg, 'num_hidden_layers', 'n_layer', 'num_layers', 'n_layers')
  let heads = getVal<number>(cfg, 'num_attention_heads', 'n_head', 'num_heads', 'n_heads')
  let interOverride: number | null = null
  let actOverride: string | null = null
  let diffNote: string | null = null

  if ((hidden === null || layers === null) && mtLower === 'llama' && (cfg._name_or_path || outerMtLower === 'llava' || outerMtLower === 'llava_next')) {
    // Hugging Face PretrainedConfig.to_diff_dict() strips fields matching LlamaConfig defaults
    hidden = hidden ?? 4096
    layers = layers ?? 32
    heads = heads ?? 32
    interOverride = 11008
    actOverride = 'silu'
    diffNote = 'Base LlamaConfig defaults applied for omitted HF diff_dict fields'
  }

  if (hidden === null || layers === null) {
    throw new Error(`config for '${name}' has no recognizable hidden-size/layer fields (model_type='${modelType}')`)
  }
  if (heads === null) {
    heads = Math.max(Math.floor(hidden / 128), 1)
  }

  let kvHeads = getVal<number>(cfg, 'num_key_value_heads', 'num_kv_heads', 'n_kv_heads') ?? heads
  if (cfg.multi_query) kvHeads = 1
  const headDim = getVal<number>(cfg, 'head_dim') ?? Math.floor(hidden / heads)
  const vocab = getVal<number>(cfg, 'vocab_size', 'padded_vocab_size')
  const ctx =
    getVal<number>(
      cfg,
      'max_position_embeddings',
      'n_positions',
      'n_ctx',
      'max_seq_len',
      'max_sequence_length',
      'seq_length',
      'model_max_length'
    ) ?? 0
  const inter =
    getVal<number>(cfg, 'intermediate_size', 'n_inner', 'ffn_hidden_size', 'ffn_dim', 'block_ff_dim') ??
    interOverride ??
    4 * hidden
  const act =
    getVal<string>(cfg, 'hidden_act', 'hidden_activation', 'activation_function') ??
    actOverride ??
    (cfg.block_use_swiglu ? 'silu' : 'gelu')

  let mla: MLAConfig | null = null
  const mlaKeys = ['kv_lora_rank', 'qk_nope_head_dim', 'qk_rope_head_dim', 'v_head_dim']
  let kind: AttentionKind = 'MHA'
  if (mlaKeys.every(k => cfg[k] !== undefined && cfg[k] !== null)) {
    kind = 'MLA'
    mla = {
      q_lora_rank: cfg.q_lora_rank ?? null,
      kv_lora_rank: cfg.kv_lora_rank,
      qk_nope_head_dim: cfg.qk_nope_head_dim,
      qk_rope_head_dim: cfg.qk_rope_head_dim,
      v_head_dim: cfg.v_head_dim,
    }
  } else if (kvHeads === 1) {
    kind = 'MQA'
  } else if (kvHeads < heads) {
    kind = 'GQA'
  }

  const sliding = (cfg.use_sliding_window ?? true) ? getVal<number>(cfg, 'sliding_window') : null
  let pattern: string | null = null
  if (sliding) {
    if (cfg.sliding_window_pattern) {
      pattern = `${cfg.sliding_window_pattern - 1} local : 1 global`
    } else if (Array.isArray(cfg.layer_types)) {
      const lt = cfg.layer_types
      const local = lt.filter((x: any) => x === 'sliding_attention').length
      const global = lt.filter((x: any) => x === 'full_attention').length
      pattern = `${local} local / ${global} global`
    } else if (mtLower === 'gemma2') {
      pattern = '1 local : 1 global'
    } else {
      pattern = 'all layers'
    }
  }

  const qkNorm =
    Boolean(cfg.qk_norm ?? cfg.use_qk_norm) ||
    QK_NORM_MODEL_TYPES.has(mtLower) ||
    QK_NORM_MODEL_TYPES.has(outerMtLower)

  const qwenAttnBiasDefault =
    mtLower === 'qwen2' ||
    mtLower === 'qwen2_5' ||
    mtLower === 'qwen2.5' ||
    mtLower === 'qwen2_moe' ||
    mtLower === 'qwen2_vl' ||
    mtLower === 'qwen2_5_vl' ||
    outerMtLower === 'qwen2_vl' ||
    outerMtLower === 'qwen2_5_vl'
  const attentionBias = Boolean(cfg.attention_bias ?? cfg.qkv_bias ?? (mtLower === 'gpt2' || qwenAttnBiasDefault))
  const oProjBias = Boolean(
    cfg.o_proj_bias ?? (qwenAttnBiasDefault ? false : attentionBias)
  )
  const qkvFused = Boolean(
    cfg.qkv_fused ||
      mtLower === 'gpt2' ||
      mtLower === 'phi3' ||
      mtLower === 'phi4' ||
      outerArch.includes('Phi3') ||
      outerArch.includes('Phi4')
  )

  const attention: Attention = {
    kind,
    num_heads: heads,
    num_kv_heads: kvHeads,
    head_dim: headDim,
    sliding_window: sliding,
    sliding_pattern: pattern,
    qk_norm: qkNorm,
    qk_norm_per_head: !POST_NORM_MODEL_TYPES.has(mtLower),
    attention_bias: attentionBias,
    o_proj_bias: oProjBias,
    qkv_fused: qkvFused,
    mla,
  }

  let moe: MoE | null = null
  const nExperts = getVal<number>(cfg, 'num_experts', 'n_routed_experts', 'num_local_experts', 'moe_num_experts')
  if (nExperts && nExperts > 1) {
    const sharedInterSize = getVal<number>(cfg, 'shared_expert_intermediate_size', 'shared_intermediate_size')
    let shared = getVal<number>(cfg, 'n_shared_experts', 'num_shared_experts') ?? 0
    if (!shared && sharedInterSize) {
      shared = 1
    }
    moe = {
      num_experts: nExperts,
      experts_per_tok:
        getVal<number>(
          cfg,
          'num_experts_per_tok',
          'experts_per_token',
          'num_experts_per_token',
          'moe_topk',
          'moe_top_k',
          'num_selected_experts'
        ) ?? 1,
      shared_experts: shared,
      moe_intermediate_size: getVal<number>(cfg, 'moe_intermediate_size') ?? inter,
      shared_expert_intermediate_size: sharedInterSize,
      dense_layers: cfg.first_k_dense_replace || 0,
      decoder_sparse_step: getVal<number>(cfg, 'decoder_sparse_step') ?? 1,
      mlp_only_layers: Array.isArray(cfg.mlp_only_layers) ? cfg.mlp_only_layers : [],
    }
  }

  const rawTheta = getVal<number>(cfg, 'rope_theta', 'rotary_emb_base', 'rope_embedding_base')
  const theta = rawTheta ?? cfg.rope_parameters?.rope_theta ?? (mtLower === 'llama' && !cfg.alibi ? 10000 : null)
  let positional: 'rope' | 'learned' | 'alibi' | 'nope' = 'nope'
  if (cfg.alibi) {
    positional = 'alibi'
  } else if (theta !== null) {
    positional = 'rope'
  } else if ('alibi' in cfg || cfg.rotary) {
    positional = 'rope'
  } else if (mtLower === 'gpt2') {
    positional = 'learned'
  }

  const normType =
    'layer_norm_epsilon' in cfg || 'layer_norm_eps' in cfg || String(cfg.norm_type || '').toLowerCase() === 'layernorm'
      ? 'layernorm'
      : 'rmsnorm'
  // Attention and MLP read the same normalized input and are summed into the stream in one step.
  // Falcon: parallel_attn. GPT-NeoX / Pythia: use_parallel_residual (default true). GPT-J, CodeGen,
  // Phi-1/1.5/2 (model_type "phi", not "phi3") and Cohere are parallel by construction.
  const parallelBlock =
    Boolean(cfg.parallel_attn) ||
    (mtLower === 'gpt_neox' && cfg.use_parallel_residual !== false) ||
    mtLower === 'gptj' ||
    mtLower === 'codegen' ||
    mtLower === 'phi' ||
    mtLower === 'cohere'
  const normMode: ArchSpec['norm_mode'] = parallelBlock
    ? 'parallel'
    : POST_NORM_MODEL_TYPES.has(mtLower)
      ? 'post'
      : SANDWICH_NORM_MODEL_TYPES.has(mtLower) || SANDWICH_NORM_MODEL_TYPES.has(outerMtLower)
        ? 'sandwich'
        : 'pre'

  const gatedMlp = isGatedActivation(act, cfg)
  const defaultMlpBias = !gatedMlp && (mtLower === 'gpt2' || mtLower === 'opt' || mtLower === 'phi')
  const mlpBias = Boolean(cfg.mlp_bias ?? defaultMlpBias)
  const tiedEmbeddings = cfg.tie_word_embeddings !== undefined && cfg.tie_word_embeddings !== null
    ? Boolean(cfg.tie_word_embeddings)
    : true

  const { bytes: dtypeBytes, dtype: dtypeName, assumed: dtypeAssumed } = dtypeFromConfig(cfg)

  const layerTypes: string[] | null = Array.isArray(cfg.layer_types)
    ? cfg.layer_types
    : typeof cfg.sliding_window_pattern === 'number' && cfg.sliding_window_pattern > 1
      ? Array.from({ length: layers }, (_, i) =>
          (i + 1) % cfg.sliding_window_pattern === 0 ? 'full_attention' : 'sliding_attention'
        )
      : mtLower === 'gemma2' && getVal<number>(cfg, 'sliding_window')
        ? // HF Gemma2: is_sliding = not (layer_idx % 2) -> even layers local, odd layers global
          Array.from({ length: layers }, (_, i) => (i % 2 === 0 ? 'sliding_attention' : 'full_attention'))
        : null

  const spec: ArchSpec = {
    name,
    model_type: modelType,
    architecture: outerArch,
    modality,
    param_source: 'config_estimate',
    hidden_size: hidden,
    num_layers: layers,
    vocab_size: vocab,
    context_length: ctx,
    intermediate_size: inter,
    activation: act,
    is_gated_mlp: gatedMlp,
    attention,
    moe,
    norm_type: normType,
    norm_mode: normMode,
    positional,
    rope_theta: theta,
    hybrid_note: hybridNote(cfg, layers),
    parallel_block: parallelBlock,
    parallel_norms: parallelBlock ? (mtLower === 'gpt_neox' || Boolean(cfg.new_decoder_architecture) ? 2 : 1) : undefined,
    tied_embeddings: tiedEmbeddings,
    mlp_bias: mlpBias,
    delta: parseDelta(cfg, mtLower),
    layer_types: layerTypes,
    rope_layers: mtLower === 'smollm3' ? smolRopeLayers(cfg, layers) : null,
    total_params: 0,
    active_params: 0,
    embed_params: 0,
    verified_params: null,
    estimated_params: null,
    kv_cache_per_token_bytes: 0,
    kv_cache_dtype: dtypeName,
    kv_cache_dtype_assumed: dtypeAssumed,
    kv_cache_note: null,
    is_moe: Boolean(moe),
    vision: null,
    projector: null,
    fusion: null,
    metadata_note: diffNote,
    verification: null,
  }

  try {
    estimateTextParams(spec, dtypeBytes, dtypeName, dtypeAssumed)
  } catch {
    spec.total_params = 0
    spec.active_params = 0
  }

  return spec
}

export function parseConfig(rawCfg: Record<string, any>, name = 'model'): ArchSpec {
  const outerArch = String((rawCfg.architectures && rawCfg.architectures[0]) || '?')
  const outerMt = String(rawCfg.model_type || 'unknown').toLowerCase()

  const hasVisionCfg = Boolean(rawCfg.vision_config && typeof rawCfg.vision_config === 'object')
  const hasTextSubCfg = Boolean(
    (rawCfg.text_config && typeof rawCfg.text_config === 'object') ||
    (rawCfg.llm_config && typeof rawCfg.llm_config === 'object')
  )
  const hasTopLevelText =
    rawCfg.vocab_size != null &&
    (rawCfg.num_hidden_layers != null || rawCfg.num_layers != null)

  // 1. Dual-Encoder Contrastive (CLIPModel / SiglipModel / Siglip2Model)
  const isDualEncoder =
    DUAL_ENCODER_ARCHITECTURES.has(outerArch) ||
    ((outerMt === 'clip' || outerMt === 'siglip' || outerMt === 'siglip2') &&
      !outerArch.includes('ForConditionalGeneration') &&
      !outerArch.includes('Chat'))

  // 2. Pure Vision
  const isPureVision =
    isDualEncoder ||
    VISION_MODEL_TYPES.has(outerMt) ||
    VISION_ARCHITECTURES.has(outerArch) ||
    ('image_size' in rawCfg && 'patch_size' in rawCfg && rawCfg.vocab_size == null && !hasTextSubCfg) ||
    (hasVisionCfg && !hasTextSubCfg && rawCfg.vocab_size == null)

  if (isPureVision) {
    const vcfg = hasVisionCfg ? rawCfg.vision_config : rawCfg
    const { vision, diffNote } = parseVisionConfig(vcfg, rawCfg, true)
    const patchSize = vision.patch_size ?? 0
    const embedParams =
      (patchSize > 0
        ? vision.hidden_size * vision.num_channels * (vision.temporal_patch_size ?? 1) * patchSize * patchSize
        : 0) +
      (vision.has_cls_token ? vision.hidden_size : 0) +
      vision.num_register_tokens * vision.hidden_size +
      (vision.positional === 'learned_abs' && vision.num_vision_tokens != null
        ? vision.num_vision_tokens * vision.hidden_size
        : 0)

    const notes = [
      isDualEncoder ? 'Dual-encoder contrastive model; showing Vision Encoder' : null,
      diffNote,
    ].filter(Boolean)

    const spec: ArchSpec = {
      name,
      model_type: vision.model_type || outerMt,
      architecture: outerArch,
      modality: 'vision',
      param_source: 'config_estimate',
      hidden_size: vision.hidden_size,
      num_layers: vision.num_layers,
      vocab_size: null,
      context_length: 0,
      intermediate_size: vision.intermediate_size,
      activation: vision.activation,
      is_gated_mlp: vision.mlp_type === 'swiglu',
      attention: {
        kind: vision.attention.kind,
        num_heads: vision.attention.num_heads,
        num_kv_heads: vision.attention.num_kv_heads,
        head_dim: vision.attention.head_dim,
        sliding_window: vision.attention.window_size,
        sliding_pattern: null,
        qk_norm: vision.attention.qk_norm,
        qk_norm_per_head: true,
        attention_bias: vision.attention.bias,
        o_proj_bias: vision.attention.bias,
        qkv_fused: vision.attention.qkv_fused,
        mla: null,
      },
      moe: null,
      norm_type: vision.norm_type,
      norm_mode: 'pre',
      positional: vision.positional === 'rope_2d' ? 'rope' : vision.positional === 'none' ? 'nope' : 'learned',
      rope_theta: vision.rope_theta,
      hybrid_note: null,
      parallel_block: false,
      tied_embeddings: false,
      mlp_bias: vision.mlp_type === 'mlp' && vision.attention.bias,
      layer_types: null,
      total_params: vision.estimated_params,
      active_params: vision.estimated_params,
      embed_params: embedParams,
      verified_params: null,
      estimated_params: vision.estimated_params,
      kv_cache_per_token_bytes: 0,
      kv_cache_dtype: null,
      kv_cache_dtype_assumed: false,
      kv_cache_note: null,
      is_moe: false,
      vision,
      projector: null,
      fusion: null,
      metadata_note: notes.length > 0 ? notes.join(' · ') : null,
      verification: null,
    }
    return spec
  }

  // 3. VLM (Composite Vision + Text)
  if (hasVisionCfg && (hasTextSubCfg || hasTopLevelText)) {
    const vcfg = rawCfg.vision_config
    const { vision, diffNote: visionDiffNote } = parseVisionConfig(vcfg, rawCfg, false)
    const textRaw = rawCfg.text_config ?? rawCfg.llm_config ?? rawCfg
    const mergedTextCfg: Record<string, any> = {
      ...textRaw,
      architectures: rawCfg.architectures ?? textRaw.architectures,
      model_type: textRaw.model_type ?? rawCfg.model_type,
      tie_word_embeddings: textRaw.tie_word_embeddings ?? rawCfg.tie_word_embeddings,
      vocab_size: textRaw.vocab_size ?? rawCfg.vocab_size,
      torch_dtype: textRaw.torch_dtype ?? rawCfg.torch_dtype,
    }
    const textSpec = parseTextSpec(mergedTextCfg, name, outerMt, 'vlm')
    const projector = parseProjectorConfig(rawCfg, vcfg, vision, textSpec)
    const fusion = parseFusionConfig(rawCfg, textRaw)
    const crossParams = estimateCrossAttnParams(textSpec, fusion)

    const notes = [textSpec.metadata_note, visionDiffNote].filter(Boolean)
    textSpec.modality = 'vlm'
    textSpec.vision = vision
    textSpec.projector = projector
    textSpec.fusion = fusion
    textSpec.total_params = textSpec.total_params + vision.estimated_params + projector.estimated_params + crossParams
    textSpec.active_params = textSpec.active_params + vision.estimated_params + projector.estimated_params + crossParams
    textSpec.estimated_params = textSpec.total_params
    textSpec.metadata_note = notes.length > 0 ? notes.join(' · ') : null
    return textSpec
  }

  // 4. LLM (with optional text_config / llm_config unwrapping while preserving top-level metadata)
  const textRaw = rawCfg.text_config ?? rawCfg.llm_config
  const cfg = textRaw
    ? {
        ...textRaw,
        architectures: rawCfg.architectures ?? textRaw.architectures,
        model_type: textRaw.model_type ?? rawCfg.model_type,
        tie_word_embeddings: textRaw.tie_word_embeddings ?? rawCfg.tie_word_embeddings,
        vocab_size: textRaw.vocab_size ?? rawCfg.vocab_size,
        torch_dtype: textRaw.torch_dtype ?? rawCfg.torch_dtype,
      }
    : rawCfg
  return parseTextSpec(cfg, name, outerMt, 'llm')
}

export function verifySpecAgainstTensors(
  spec: ArchSpec,
  tensors: TensorInfo[],
  coverage?: MetadataCoverage
): SpecVerificationResult {
  if (!tensors || tensors.length === 0) {
    const res: SpecVerificationResult = {
      status: 'unverified',
      verified_params: null,
      issues: [],
    }
    spec.verification = res
    return res
  }

  const issues: SpecVerificationIssue[] = []
  let verifiedParams = 0
  let hasVerifiedTensor = false
  for (const t of tensors) {
    if (t.category === 'quant_scale') continue
    if (t.is_verified_shape && t.numel !== null && t.numel !== undefined) {
      verifiedParams += t.numel
      hasVerifiedTensor = true
    }
  }

  const verifiedTotal = hasVerifiedTensor ? verifiedParams : null
  const completeCheckpoint = coverage ? coverage.shardsNotInspected === 0 : true

  // 1. Tied embeddings & KV-cache dtype (LLM / VLM)
  if (spec.modality !== 'vision') {
    const hasLmHead = tensors.some(
      t =>
        t.module === 'lm_head' ||
        t.name === 'lm_head.weight' ||
        t.name === 'language_model.lm_head.weight'
    )
    if (hasLmHead) {
      spec.tied_embeddings = false
    } else if (completeCheckpoint) {
      spec.tied_embeddings = true
    }

    const kvSample = tensors.find(
      t =>
        t.dtype &&
        (t.module === 'k_proj' ||
          t.module === 'attention_kv_a' ||
          t.module === 'attention_qkv_fused' ||
          t.module === 'q_proj')
    )
    if (kvSample?.dtype && LOCAL_DTYPE_BYTES[kvSample.dtype]) {
      const b = LOCAL_DTYPE_BYTES[kvSample.dtype]
      spec.kv_cache_dtype = kvSample.dtype
      spec.kv_cache_dtype_assumed = false
      spec.kv_cache_per_token_bytes = computeKvCachePerTokenBytes(spec, b)
      spec.kv_cache_note = buildKvCacheNote(spec, b, kvSample.dtype, false)
    }

    // QK-Norm verification
    const qNorm = tensors.find(t => t.module === 'q_norm' && t.shape && t.shape.length > 0)
    if (qNorm && qNorm.shape) {
      spec.attention.qk_norm = true
      spec.attention.qk_norm_per_head = qNorm.shape[0] === spec.attention.head_dim
    }
    const oProjBias = tensors.find(t => t.module === 'o_proj' && t.name.endsWith('.bias'))
    if (oProjBias) {
      spec.attention.o_proj_bias = true
    } else if (completeCheckpoint && tensors.some(t => t.module === 'o_proj')) {
      spec.attention.o_proj_bias = false
    }
  }

  // 2. Vision invariants
  if (spec.vision) {
    const v = spec.vision
    const patchEmbed = tensors.find(
      t => t.module === 'vision_patch_embed' && t.name.endsWith('.weight') && Array.isArray(t.shape)
    )
    if (patchEmbed && patchEmbed.shape) {
      const s = patchEmbed.shape
      if (v.patch_embed_kind === 'conv2d') {
        const ok =
          s.length === 4 &&
          s[0] === v.hidden_size &&
          (v.patch_size === null || (s[2] === v.patch_size && s[3] === v.patch_size))
        if (!ok) {
          issues.push({
            code: 'patch_embed_shape',
            severity: 'mismatch',
            tensorName: patchEmbed.name,
            message: `Vision patch_embed shape [${s.join(', ')}] does not match config [D_v=${v.hidden_size}, C=${v.num_channels}, P=${v.patch_size}]`,
          })
        }
      } else if (v.patch_embed_kind === 'conv3d') {
        const ok =
          s.length === 5 &&
          s[0] === v.hidden_size &&
          (v.temporal_patch_size === null || s[2] === v.temporal_patch_size) &&
          (v.patch_size === null || (s[3] === v.patch_size && s[4] === v.patch_size))
        if (!ok) {
          issues.push({
            code: 'patch_embed_shape',
            severity: 'mismatch',
            tensorName: patchEmbed.name,
            message: `Vision Conv3d patch_embed shape [${s.join(', ')}] does not match config [D_v=${v.hidden_size}, T_p=${v.temporal_patch_size}, P=${v.patch_size}]`,
          })
        }
      }
    }

    const hasClsTensor = tensors.some(t => t.module === 'vision_cls_token')
    const hasVisionTensors = tensors.some(t => t.component === 'vision' || t.module.startsWith('vision_'))
    if (hasClsTensor) {
      v.has_cls_token = true
    } else if (completeCheckpoint && hasVisionTensors) {
      v.has_cls_token = false
    }
    if (v.num_patches !== null) {
      v.num_vision_tokens = (v.has_cls_token ? 1 : 0) + v.num_register_tokens + v.num_patches
    }

    const qkvFused = tensors.find(t => t.module === 'vision_qkv_fused' && t.name.endsWith('.weight') && Array.isArray(t.shape))
    if (qkvFused?.shape && qkvFused.shape[0] === 3 * v.hidden_size) {
      v.attention.qkv_fused = true
    }
    if (tensors.some(t => t.module === 'vision_gate_proj')) {
      v.mlp_type = 'swiglu'
    }
  }

  // 3. Projector input/output checks
  if (spec.projector && spec.projector.kind !== 'none') {
    const p = spec.projector
    const isProjWeight = (t: TensorInfo, ...modules: string[]) =>
      modules.includes(t.module) &&
      (t.name.endsWith('.weight') || t.name.endsWith('mm_input_projection_weight')) &&
      Array.isArray(t.shape) &&
      t.shape.length === 2

    if (p.kind === 'pixtral_patch_merger') {
      const mergerWeight = tensors.find(t => isProjWeight(t, 'projector_merger'))
      if (mergerWeight?.shape) {
        const [outDim, inDim] = mergerWeight.shape
        if (inDim !== p.in_dim && outDim !== p.in_dim) {
          issues.push({
            code: 'projector_in_dim',
            severity: 'mismatch',
            tensorName: mergerWeight.name,
            message: `Projector weight shape [${outDim}, ${inDim}] does not match expected in_dim=${p.in_dim}`,
          })
        }
      }
      const l1Weight = tensors.find(t => isProjWeight(t, 'projector_linear1'))
      const l2Weight = tensors.find(t => isProjWeight(t, 'projector_linear2'))
      if (l1Weight?.shape) {
        const [d0, d1] = l1Weight.shape
        const expectedIn = spec.vision?.hidden_size
        const matchesOut = d0 === p.out_dim || d1 === p.out_dim
        const matchesIn = !expectedIn || d0 === expectedIn || d1 === expectedIn
        if (!matchesOut || !matchesIn) {
          issues.push({
            code: 'projector_out_dim',
            severity: 'mismatch',
            tensorName: l1Weight.name,
            message: `Projector linear_1 weight shape [${d0}, ${d1}] does not match expected [${p.out_dim}, ${expectedIn ?? '?'}]`,
          })
        }
      }
      if (l2Weight?.shape) {
        const [d0, d1] = l2Weight.shape
        if (d0 !== p.out_dim && d1 !== p.out_dim) {
          issues.push({
            code: 'projector_out_dim',
            severity: 'mismatch',
            tensorName: l2Weight.name,
            message: `Projector output weight shape [${d0}, ${d1}] does not match expected out_dim=${p.out_dim}`,
          })
        }
      }
      if (!l1Weight && !l2Weight && mergerWeight?.shape) {
        const [d0, d1] = mergerWeight.shape
        if (d0 !== p.out_dim && d1 !== p.out_dim) {
          issues.push({
            code: 'projector_out_dim',
            severity: 'mismatch',
            tensorName: mergerWeight.name,
            message: `Projector output weight shape [${d0}, ${d1}] does not match expected out_dim=${p.out_dim}`,
          })
        }
      }
    } else {
      const firstLinear = tensors.find(t =>
        isProjWeight(t, 'projector_linear1', 'projector_linear', 'projector_merger')
      )
      if (firstLinear?.shape) {
        const [outDim, inDim] = firstLinear.shape
        if (inDim !== p.in_dim && outDim !== p.in_dim) {
          issues.push({
            code: 'projector_in_dim',
            severity: 'mismatch',
            tensorName: firstLinear.name,
            message: `Projector weight shape [${outDim}, ${inDim}] does not match expected in_dim=${p.in_dim}`,
          })
        }
      }
      const lastLinear = tensors.find(t =>
        isProjWeight(t, 'projector_linear2', 'projector_linear', 'projector_merger')
      )
      if (lastLinear?.shape) {
        const [d0, d1] = lastLinear.shape
        if (d0 !== p.out_dim && d1 !== p.out_dim) {
          issues.push({
            code: 'projector_out_dim',
            severity: 'mismatch',
            tensorName: lastLinear.name,
            message: `Projector output weight shape [${d0}, ${d1}] does not match expected out_dim=${p.out_dim}`,
          })
        }
      }
    }
  }

  const hasMismatch = issues.some(i => i.severity === 'mismatch')
  const isPartial = !completeCheckpoint || verifiedTotal === null
  const status: SpecVerificationResult['status'] = hasMismatch
    ? 'mismatch'
    : isPartial
      ? 'partial'
      : 'verified'

  spec.verified_params = verifiedTotal
  spec.estimated_params = spec.total_params
  spec.param_source = isPartial
    ? verifiedTotal !== null
      ? 'partial'
      : 'config_estimate'
    : 'safetensors'

  const result: SpecVerificationResult = {
    status,
    verified_params: verifiedTotal,
    issues,
  }
  spec.verification = result
  return result
}
