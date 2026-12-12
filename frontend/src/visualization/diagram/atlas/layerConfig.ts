import { tableAt, type NgramTable, deltaAt, usesRope, type DeltaSpec } from '../../../engine/spec'
import { isLayerMoe, type ArchSpec } from '../../../engine/spec'
import type { FlowMoeRouting } from '../../../engine/semantic/flowSimulation'
import { MASK, type AtlasOptions } from './core'
import { applyArchPlugins } from './plugins'

/* ------------------------------------------------------------------------------------------------
 * Layer configs
 * ---------------------------------------------------------------------------------------------- */

export interface LayerCfg {
  stream: 'text' | 'vision'
  prefix: string
  sk: (name: string) => string
  T: number
  H: number
  nh: number
  nkv: number
  dh: number
  I: number
  gated: boolean
  actName: string
  normName: string
  isRms: boolean
  moe: { E: number; k: number; shared: number; I: number; routing?: FlowMoeRouting } | null
  mask: number
  maskParam: number
  qkNorm: boolean
  rope: 'rope' | 'rope_2d' | 'mrope' | 'none'
  table?: NgramTable
  delta?: DeltaSpec | null
  streams?: number | null
  gatedQuery?: boolean
  indexBudget?: number | null
  skipRope?: boolean
  headsShown: number
  hasAttention: boolean
  mla: boolean
  /** How the sub-layers are wired: pre/post/sandwich norm all run sequentially; some models run attention and MLP in parallel. */
  topology: 'sequential' | 'parallel'
  /** Index of this layer in its stack. */
  layer: number
  /** Image tokens at the start of the decoder sequence (VLMs), 0 otherwise. */
  prefixLen: number
  /** Normalization placement mode ('pre' | 'post' | 'sandwich' | 'parallel'). */
  normMode: ArchSpec['norm_mode']
  /** Optional local sliding-window size for hybrid/sliding layers. */
  slidingWindow: number | null
  /** Optional raw layer type from `spec.layer_types?.[layer]`. */
  layerType: string | null
}

export function textStageKey(name: string): string {
  return name
}

export function visionStageKey(name: string): string {
  const map: Record<string, string> = {
    norm_1: 'vision_norm_1',
    attention: 'vision_attention',
    qkv_proj: 'vision_qkv_proj',
    qk_norm: 'vision_qk_norm',
    rope: 'vision_rope_2d',
    attn_scores_softmax: 'vision_attn_scores_softmax',
    attn_context: 'vision_attn_context',
    o_proj: 'vision_o_proj',
    post_attn_norm: 'vision_layerscale_1',
    residual_1: 'vision_residual_1',
    norm_2: 'vision_norm_2',
    ffn_or_moe: 'vision_mlp',
    ffn_gate_up: 'vision_ffn_gate_up',
    ffn_fc1: 'vision_ffn_fc1',
    ffn_activation: 'vision_ffn_fc1',
    ffn_down: 'vision_ffn_down',
    ffn_fc2: 'vision_ffn_fc2',
    post_ffn_norm: 'vision_layerscale_2',
    residual_2: 'vision_residual_2',
  }
  return map[name] ?? `vision_${name}`
}

/**
 * Generic decoder-layer config straight from the parsed spec. Architecture-specific rules (masks,
 * MLA widths, parallel blocks, ...) are applied afterwards by arch plugins (see builtins.ts).
 */
export function textLayerCfg(spec: ArchSpec, T: number, layer: number, opts: AtlasOptions, prefixLen = 0): LayerCfg {
  const attn = spec.attention ?? null
  const H = spec.hidden_size
  const nh = Math.max(1, attn?.num_heads ?? 1)
  const nkv = Math.max(1, Math.min(nh, attn?.num_kv_heads ?? nh))
  const dh = attn?.head_dim ?? Math.max(1, Math.floor(H / nh))
  const isMoe = Boolean(spec.moe) && isLayerMoe(spec, layer)
  const act = (spec.activation || 'silu').toLowerCase()
  const gated = spec.is_gated_mlp ?? (act.includes('silu') || act.includes('swiglu') || act.includes('geglu') || act.includes('gelu_pytorch_tanh'))
  const delta = deltaAt(spec, layer)
  const base: LayerCfg = {
    delta,
    table: tableAt(spec, layer),
    streams: spec.delta?.streams,
    gatedQuery: Boolean(spec.delta && !delta),
    indexBudget: delta ? null : spec.delta?.indexBudget,
    stream: 'text',
    prefix: 't',
    sk: textStageKey,
    T,
    H,
    nh: delta?.valueHeads ?? nh,
    nkv: delta?.keyHeads ?? nkv,
    dh: delta?.valueDim ?? dh,
    I: spec.intermediate_size || H * 4,
    gated,
    actName: act.includes('gelu') ? 'GELU' : 'SiLU',
    normName: spec.norm_type === 'layernorm' ? 'LayerNorm' : 'RMSNorm',
    isRms: spec.norm_type !== 'layernorm',
    moe:
      isMoe && spec.moe
        ? {
            E: spec.moe.num_experts,
            k: spec.moe.experts_per_tok,
            shared: spec.moe.shared_experts,
            I: spec.moe.moe_intermediate_size || spec.intermediate_size,
            routing: opts.routing,
          }
        : null,
    mask: MASK.causal,
    maskParam: 0,
    qkNorm: !delta && Boolean(attn?.qk_norm),
    skipRope: spec.rope_layers?.[layer] === false,
    rope: usesRope(spec, layer) ? (spec.fusion?.mrope_section ? 'mrope' : 'rope') : 'none',
    headsShown: Math.min(nh, opts.preset >= 3 ? 4 : 3),
    hasAttention: !delta && Boolean(attn) && nh > 0,
    mla: false,
    topology: 'sequential',
    layer,
    prefixLen,
    normMode: spec.norm_mode,
    slidingWindow: null,
    layerType: spec.layer_types?.[layer] ?? null,
  }
  return applyArchPlugins('text', base, spec, layer)
}

/** Generic vision-encoder layer config; arch plugins refine it (e.g. windowed attention). */
export function visionLayerCfg(spec: ArchSpec, T: number, opts: AtlasOptions, layer = opts.selectedVisionLayer): LayerCfg | null {
  const v = spec.vision
  if (!v) return null
  const nh = Math.max(1, v.attention?.num_heads ?? 1)
  const nkv = Math.max(1, Math.min(nh, v.attention?.num_kv_heads ?? nh))
  const H = v.hidden_size
  const act = (v.activation || 'gelu').toLowerCase()
  const base: LayerCfg = {
    stream: 'vision',
    prefix: 'v',
    sk: visionStageKey,
    T,
    H,
    nh,
    nkv,
    dh: v.attention?.head_dim ?? Math.max(1, Math.floor(H / nh)),
    I: v.intermediate_size || H * 4,
    gated: v.mlp_type === 'swiglu',
    actName: act.includes('silu') ? 'SiLU' : act.includes('quick') ? 'QuickGELU' : 'GELU',
    normName: v.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm',
    isRms: v.norm_type === 'rmsnorm',
    moe: null,
    mask: MASK.none,
    maskParam: 0,
    qkNorm: Boolean(v.attention?.qk_norm),
    rope: v.positional === 'rope_2d' ? 'rope_2d' : 'none',
    headsShown: Math.min(nh, opts.preset >= 3 ? 4 : 3),
    hasAttention: true,
    mla: false,
    topology: 'sequential',
    layer,
    prefixLen: 0,
    normMode: v.norm_type === 'layernorm' ? 'pre' : 'pre',
    slidingWindow: null,
    layerType: null,
  }
  return applyArchPlugins('vision', base, spec, layer)
}

export function maskSentence(mask: number, slidingWindow?: number | null): string {
  if (mask === MASK.causal) return 'Causal mask: a token may only look at itself and earlier tokens (upper triangle hatched).'
  if (mask === MASK.sliding) return `Sliding-window causal mask${slidingWindow ? ` (W=${slidingWindow.toLocaleString('en-US')})` : ''}: only the most recent tokens are visible.`
  if (mask === MASK.windowed) return 'Windowed mask: patches only attend within their local window.'
  if (mask === MASK.prefix) {
    return slidingWindow
      ? `Prefix + sliding mask: image tokens attend bidirectionally; text tokens use a ${slidingWindow.toLocaleString('en-US')}-token sliding causal window.`
      : 'Prefix mask: image tokens see each other; text tokens are causal.'
  }
  return 'Bidirectional: every token sees every other token.'
}

