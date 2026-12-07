import * as THREE from 'three'
import { isLayerMoe, type ArchSpec } from '../../engine/spec'
import type { DetailPreset } from '../../engine/semantic/types'
import type { FlowMoeRouting, FlowPrediction, VisionPatchGrid } from '../../engine/semantic/flowSimulation'

/* ------------------------------------------------------------------------------------------------
 * Tensor Atlas: a bbycroft.net/llm-style 3D layout built directly from the model spec.
 *
 * Every tensor is a box whose X / Y extents follow its real dimensions (compressed so that very large
 * dims stay on screen) and whose shader grid shows the true cell count. Data flows top-to-bottom down a
 * central residual stream; layer internals branch to the left; attention heads are stacked in depth.
 * ---------------------------------------------------------------------------------------------- */

export type AtlasRole = 'weight' | 'act' | 'agg' | 'vision' | 'adapter' | 'io'

export interface RoleStyle {
  base: string
  dark: string
  pos: string
  neg: string
  tag: string
  label: string
}

export const ATLAS_COLORS: Record<AtlasRole, RoleStyle> = {
  weight: { base: '#7d8fe0', dark: '#5868c2', pos: '#e3e8ff', neg: '#1c2566', tag: '#3346ad', label: 'Weights (learned)' },
  act: { base: '#5dc39d', dark: '#3d9f7c', pos: '#e2fbef', neg: '#0b3a2a', tag: '#17714f', label: 'Activations (per token)' },
  agg: { base: '#ecb86a', dark: '#cf9038', pos: '#fff3da', neg: '#5f3305', tag: '#9a5a0b', label: 'Norm / Softmax' },
  vision: { base: '#9d78df', dark: '#7a55c2', pos: '#f1eaff', neg: '#2b0f5c', tag: '#6337b3', label: 'Vision input' },
  adapter: { base: '#e36ea3', dark: '#c24a84', pos: '#ffe6f2', neg: '#540b30', tag: '#a22e66', label: 'Projector' },
  io: { base: '#a3b0c2', dark: '#748297', pos: '#f8fafc', neg: '#1e293b', tag: '#334155', label: 'Tokens / IO' },
}

export const STUDIO_BG = '#f5f7fb'

/** Tracks every GPU resource of one scene build so a rebuild / unmount disposes cleanly. */
export class ResourceRegistry {
  private geometries = new Set<THREE.BufferGeometry>()
  private materials = new Set<THREE.Material>()
  private textures = new Set<THREE.Texture>()

  trackGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.geometries.add(geo)
    return geo
  }

  trackMat<T extends THREE.Material>(mat: T): T {
    this.materials.add(mat)
    return mat
  }

  trackTex<T extends THREE.Texture>(tex: T): T {
    this.textures.add(tex)
    return tex
  }

  disposeAll(): void {
    for (const g of this.geometries) g.dispose()
    for (const m of this.materials) m.dispose()
    for (const t of this.textures) t.dispose()
    this.geometries.clear()
    this.materials.clear()
    this.textures.clear()
  }
}

/* ------------------------------------------------------------------------------------------------
 * Layout data model
 * ---------------------------------------------------------------------------------------------- */

export type BlockRender = 'tensor' | 'tokens' | 'image' | 'predictions'

/** Mask codes understood by the tensor shader. */
export const MASK = { none: 0, causal: 1, sliding: 2, windowed: 3, prefix: 4, cross: 5 } as const

export interface AtlasBlock {
  id: string
  name: string
  desc: string
  role: AtlasRole
  render: BlockRender
  /** Center in world units. */
  x: number
  y: number
  z: number
  dx: number
  dy: number
  dz: number
  /** True cell counts along x / y / z. */
  cx: number
  cy: number
  cz: number
  dimX?: string
  dimY?: string
  shape: string
  /** Which axis enumerates tokens (columns = 'x', rows = 'y'). */
  tokenAxis?: 'x' | 'y'
  mask?: number
  maskParam?: number
  stream: 'text' | 'vision' | 'proj'
  layer?: number
  stages: string[]
  label?: { text: string; size: number } | null
  seed: number
  condensed?: boolean
  /** Payload for special renders. */
  tokens?: Array<{ text: string; tokenId: number }>
  predictions?: FlowPrediction[]
  gridRows?: number
  gridCols?: number
  ghost?: boolean
  /** For the token tile row: how many sequence columns each tile covers. */
  tileSpans?: number[]
}

export type FlowKind = 'matmul' | 'map' | 'add' | 'attn' | 'context' | 'lookup' | 'focus'

export interface FlowPair {
  dst: string
  /** Activation-like operand (band follows the current token). */
  a?: string
  /** Weight / second operand (band follows the current output feature or key). */
  b?: string
}

export interface AtlasFlow {
  kind: FlowKind
  pairs: FlowPair[]
  focus: string[]
}

export interface AtlasArrow {
  id: string
  from: [number, number]
  to: [number, number]
  z: number
  color: string
  width: number
  stages: string[]
}

export interface AtlasText {
  id: string
  text: string
  x: number
  y: number
  z: number
  size: number
  color: string
  weight: number
  align: 'left' | 'center' | 'right'
  stages?: string[]
  pill?: string | null
}

export interface AtlasStream {
  id: string
  x: number
  top: number
  bottom: number
  w: number
  z: number
  stages: string[]
}

export interface AtlasSection {
  id: string
  title: string
  subtitle: string
  x: number
  top: number
  bottom: number
  z: number
  color: string
}

export interface AtlasLayout {
  /** Label / token id for every text-sequence column (image tokens included for VLMs). */
  columnLabels: string[]
  columnTokenIds: number[]
  sections: AtlasSection[]
  blocks: AtlasBlock[]
  blockById: Map<string, AtlasBlock>
  flows: Map<string, AtlasFlow>
  arrows: AtlasArrow[]
  texts: AtlasText[]
  streams: AtlasStream[]
  bounds: THREE.Box3
  /** Blocks framed by the default "overview" camera (embedding + first opened layer). */
  heroIds: string[]
}

export interface AtlasOptions {
  tokens: Array<{ text: string; tokenId: number }>
  grid: VisionPatchGrid | null
  preset: DetailPreset
  selectedLayer: number
  selectedVisionLayer: number
  routing?: FlowMoeRouting
  predictions?: FlowPrediction[]
  visionPredictions?: FlowPrediction[]
}

/* ------------------------------------------------------------------------------------------------
 * Dimension compression (world units)
 * ---------------------------------------------------------------------------------------------- */

const TOKEN_CELL = 1.3
const SHEET = 0.9
const GAP_X = 3.4
const GAP_Y = 3.8

export function seqLen(T: number): number {
  const t = Math.max(1, T)
  return (t <= 12 ? t : 12 + 5 * Math.log2(t / 12)) * TOKEN_CELL
}

export function featLen(d: number): number {
  if (!(d > 0)) return 2
  if (d <= 4096) return Math.max(1.6, 0.87 * Math.sqrt(d))
  return 55.7 + 6 * Math.log2(d / 4096)
}

export function fmtNum(n: number): string {
  return Number.isFinite(n) ? Math.round(n).toLocaleString('en-US') : String(n)
}

/* ------------------------------------------------------------------------------------------------
 * Builder
 * ---------------------------------------------------------------------------------------------- */

interface BlockArgs {
  id: string
  name: string
  desc: string
  role: AtlasRole
  render?: BlockRender
  w: number
  h: number
  d?: number
  left?: number
  right?: number
  xc?: number
  top: number
  z?: number
  cells: [number, number, number]
  dimX?: string
  dimY?: string
  shape: string
  tokenAxis?: 'x' | 'y'
  mask?: number
  maskParam?: number
  stream: 'text' | 'vision' | 'proj'
  layer?: number
  label?: string | null
  labelSize?: number
  condensed?: boolean
  tokens?: Array<{ text: string; tokenId: number }>
  predictions?: FlowPrediction[]
  gridRows?: number
  gridCols?: number
  ghost?: boolean
  tileSpans?: number[]
}

class AtlasBuilder {
  blocks: AtlasBlock[] = []
  blockById = new Map<string, AtlasBlock>()
  flows = new Map<string, AtlasFlow>()
  arrows: AtlasArrow[] = []
  texts: AtlasText[] = []
  streams: AtlasStream[] = []
  sectionDefs: Array<{ id: string; title: string; subtitle: string; ids: string[]; color: string }> = []
  private seed = 1

  section(id: string, title: string, subtitle: string, ids: string[], color = '#334155'): void {
    if (ids.length) this.sectionDefs.push({ id, title, subtitle, ids, color })
  }

  mk(a: BlockArgs): AtlasBlock {
    const d = a.d ?? SHEET
    let x: number
    if (a.xc != null) x = a.xc
    else if (a.left != null) x = a.left + a.w / 2
    else if (a.right != null) x = a.right - a.w / 2
    else x = 0
    const blk: AtlasBlock = {
      id: a.id,
      name: a.name,
      desc: a.desc,
      role: a.role,
      render: a.render ?? 'tensor',
      x,
      y: a.top - a.h / 2,
      z: a.z ?? 0,
      dx: a.w,
      dy: a.h,
      dz: d,
      cx: Math.max(1, Math.round(a.cells[0])),
      cy: Math.max(1, Math.round(a.cells[1])),
      cz: Math.max(1, Math.round(a.cells[2])),
      dimX: a.dimX,
      dimY: a.dimY,
      shape: a.shape,
      tokenAxis: a.tokenAxis,
      mask: a.mask,
      maskParam: a.maskParam,
      stream: a.stream,
      layer: a.layer,
      stages: [],
      label: a.label === null ? null : { text: a.label ?? a.name, size: a.labelSize ?? labelSizeFor(a.w, a.h) },
      seed: (this.seed += 1.37),
      condensed: a.condensed,
      tokens: a.tokens,
      predictions: a.predictions,
      gridRows: a.gridRows,
      gridCols: a.gridCols,
      ghost: a.ghost,
      tileSpans: a.tileSpans,
    }
    this.blocks.push(blk)
    this.blockById.set(blk.id, blk)
    return blk
  }

  flow(stage: string, kind: FlowKind, pairs: FlowPair[], extraFocus: string[] = []): void {
    const ids = new Set<string>(extraFocus)
    for (const p of pairs) {
      ids.add(p.dst)
      if (p.a) ids.add(p.a)
      if (p.b) ids.add(p.b)
    }
    const existing = this.flows.get(stage)
    if (existing) {
      existing.pairs.push(...pairs)
      for (const id of ids) if (!existing.focus.includes(id)) existing.focus.push(id)
      if (existing.kind === 'focus' && kind !== 'focus') existing.kind = kind
      return
    }
    this.flows.set(stage, { kind, pairs: [...pairs], focus: [...ids] })
  }

  arrow(id: string, from: [number, number], to: [number, number], color: string, stages: string[], width = 1.1, z = 0.6): void {
    this.arrows.push({ id, from, to, z, color, width, stages })
  }

  text(t: Omit<AtlasText, 'weight' | 'align' | 'color'> & Partial<Pick<AtlasText, 'weight' | 'align' | 'color'>>): void {
    this.texts.push({ weight: 600, align: 'left', color: '#334155', ...t })
  }

  stream(id: string, top: number, bottom: number, w: number, stages: string[], x = 0): void {
    if (top - bottom < 0.4) return
    this.streams.push({ id, x, top, bottom, w, z: -0.15, stages })
  }
}

function labelSizeFor(w: number, h: number): number {
  return Math.max(0.62, Math.min(1.35, Math.min(w, h) * 0.13 + 0.5))
}

const ACT_COLOR = '#2f9e78'
const WEIGHT_COLOR = '#5568d6'
const AGG_COLOR = '#d0912f'

/* ------------------------------------------------------------------------------------------------
 * Layer configs
 * ---------------------------------------------------------------------------------------------- */

interface LayerCfg {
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
  headsShown: number
  hasAttention: boolean
  mla: boolean
}

function textStageKey(name: string): string {
  return name
}

function visionStageKey(name: string): string {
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

function textLayerCfg(spec: ArchSpec, T: number, layer: number, opts: AtlasOptions, prefixLen = 0): LayerCfg {
  const attn = spec.attention ?? null
  const H = spec.hidden_size
  const nh = Math.max(1, attn?.num_heads ?? 1)
  const nkv = Math.max(1, Math.min(nh, attn?.num_kv_heads ?? nh))
  let dh = attn?.head_dim ?? Math.max(1, Math.floor(H / nh))
  const mla = attn?.kind === 'MLA' && Boolean(attn.mla)
  if (mla && attn?.mla) dh = attn.mla.qk_nope_head_dim + attn.mla.qk_rope_head_dim
  const isMoe = Boolean(spec.moe) && isLayerMoe(spec, layer)
  const act = (spec.activation || 'silu').toLowerCase()
  const gated = spec.is_gated_mlp ?? (act.includes('silu') || act.includes('swiglu') || act.includes('geglu') || act.includes('gelu_pytorch_tanh'))
  let mask: number = MASK.causal
  let maskParam = 0
  if (spec.modality === 'vlm' && spec.fusion?.image_token_bidirectional) {
    mask = MASK.prefix
    maskParam = Math.max(1, prefixLen || Math.floor(T / 2))
  } else if (attn?.sliding_window) {
    const lt = spec.layer_types?.[layer]
    if (!lt || lt === 'sliding_attention') {
      mask = MASK.sliding
      maskParam = attn.sliding_window
    }
  }
  return {
    stream: 'text',
    prefix: 't',
    sk: textStageKey,
    T,
    H,
    nh,
    nkv,
    dh,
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
    mask,
    maskParam,
    qkNorm: Boolean(attn?.qk_norm),
    rope: spec.positional === 'rope' ? (spec.fusion?.mrope_section ? 'mrope' : 'rope') : 'none',
    headsShown: Math.min(nh, opts.preset >= 3 ? 4 : 3),
    hasAttention: Boolean(attn) && nh > 0,
    mla,
  }
}

function visionLayerCfg(spec: ArchSpec, T: number, opts: AtlasOptions): LayerCfg | null {
  const v = spec.vision
  if (!v) return null
  const nh = Math.max(1, v.attention?.num_heads ?? 1)
  const nkv = Math.max(1, Math.min(nh, v.attention?.num_kv_heads ?? nh))
  const H = v.hidden_size
  const fullLayers = v.attention?.fullatt_block_indexes ?? []
  const windowed = v.attention?.attention_mode === 'windowed_plus_full' && !fullLayers.includes(opts.selectedVisionLayer)
  const act = (v.activation || 'gelu').toLowerCase()
  const ws = v.attention?.window_size ?? 0
  const ps = v.patch_size ?? 0
  const windowTokens = ws > 0 && ps > 0 ? Math.round((ws / ps) ** 2) : 0
  return {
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
    mask: windowed && windowTokens > 0 ? MASK.windowed : MASK.none,
    maskParam: windowed ? windowTokens : 0,
    qkNorm: Boolean(v.attention?.qk_norm),
    rope: v.positional === 'rope_2d' ? 'rope_2d' : 'none',
    headsShown: Math.min(nh, opts.preset >= 3 ? 4 : 3),
    hasAttention: true,
    mla: false,
  }
}

/* ------------------------------------------------------------------------------------------------
 * Column pieces
 * ---------------------------------------------------------------------------------------------- */

interface ColumnState {
  b: AtlasBuilder
  WT: number
  tokenLabels: string[]
  stream: 'text' | 'vision'
}

function sectionHeader(b: AtlasBuilder, id: string, title: string, subtitle: string | null, x: number, y: number, stages: string[]): void {
  b.text({ id: `${id}_h`, text: title, x, y, z: 0.5, size: 1.9, weight: 750, color: '#1e293b', stages })
  if (subtitle) {
    b.text({ id: `${id}_s`, text: subtitle, x, y: y - 2.0, z: 0.5, size: 1.05, weight: 500, color: '#64748b', stages })
  }
}

function buildDetailedLayer(
  st: ColumnState,
  cfg: LayerCfg,
  layer: number,
  numLayers: number,
  top: number,
  residIn: AtlasBlock,
): { bottom: number; residOut: AtlasBlock } {
  const { b, WT } = st
  const { T, H, sk, stream, prefix } = cfg
  const p = `${prefix}L${layer}_`
  const fH = featLen(H)
  const fDh = featLen(cfg.dh)
  const fI = featLen(cfg.I)
  const lnR = -WT / 2 - GAP_X
  const lnL = lnR - WT
  const lnC = (lnR + lnL) / 2
  const vecR = lnL - GAP_X
  const vecL = vecR - WT
  const wR = vecL - GAP_X
  const headerX = WT / 2 + 4
  const tokenDim = `T = ${T}`
  const chanDim = `C = ${fmtNum(H)}`

  const layerWord = stream === 'vision' ? 'Vision layer' : 'Layer'
  sectionHeader(
    b,
    `${p}hdr`,
    `${layerWord} ${layer} of ${numLayers}  (opened)`,
    `${cfg.normName} -> ${cfg.hasAttention ? `self-attention, ${cfg.nh} heads` : 'token mixer'} -> ${cfg.moe ? `MoE ${cfg.moe.k}/${cfg.moe.E} experts` : cfg.gated ? `${cfg.actName} gated MLP` : `${cfg.actName} MLP`}`,
    headerX,
    top + 0.4,
    [sk('attention'), sk('norm_1')],
  )

  let y = top - 3.2
  // ---- Norm 1
  const agg1 = b.mk({
    id: `${p}ln1_agg`,
    name: cfg.isRms ? 'RMS' : 'mean, std',
    desc: cfg.isRms
      ? 'Root-mean-square of each token vector, used to rescale it to unit size.'
      : 'Mean and standard deviation of each token vector.',
    role: 'agg',
    xc: lnC,
    w: WT,
    top: y,
    h: cfg.isRms ? 0.9 : 1.7,
    cells: [T, cfg.isRms ? 1 : 2, 1],
    shape: `[${T}, ${cfg.isRms ? 1 : 2}]`,
    dimX: tokenDim,
    stream,
    layer,
    labelSize: 0.62,
  })
  y -= agg1.dy + 1.6
  const ln1 = b.mk({
    id: `${p}ln1`,
    name: `${cfg.normName} 1`,
    desc: `Each token column is normalized (divided by its ${cfg.isRms ? 'RMS' : 'std after subtracting the mean'}) and scaled by a learned gain vector, so attention sees well-conditioned inputs.`,
    role: 'act',
    xc: lnC,
    w: WT,
    top: y,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: tokenDim,
    dimY: chanDim,
    tokenAxis: 'x',
    stream,
    layer,
  })
  b.flow(sk('norm_1'), 'map', [{ dst: agg1.id, a: residIn.id }, { dst: ln1.id, a: residIn.id, b: agg1.id }])
  b.arrow(`${p}a_res_ln1`, [-WT * 0.22, ln1.y + fH * 0.25], [lnR + 0.3, ln1.y + fH * 0.25], ACT_COLOR, [sk('norm_1')])

  let bandBottom = ln1.y - ln1.dy / 2
  const vouts: AtlasBlock[] = []

  if (cfg.hasAttention) {
    const yA = y
    const hs = cfg.headsShown
    const groupSize = Math.max(1, Math.round(cfg.nh / cfg.nkv))
    for (let h = hs - 1; h >= 0; h--) {
      const ox = 0
      const oz = -h * 4.2
      const oy = 0
      const hp = `${p}h${h}_`
      const group = Math.floor(h / groupSize)
      const ownsKv = cfg.nkv === cfg.nh || h % groupSize === 0
      const stagesQkv = [sk('qkv_proj'), sk('attention')]
      const mkW = (key: string, name: string, row: number) =>
        b.mk({
          id: `${hp}w${key}`,
          name,
          desc: `Learned projection that turns each ${fmtNum(H)}-dim token vector into a ${cfg.dh}-dim ${key.toUpperCase()} vector for head ${h}.`,
          role: 'weight',
          right: wR + ox,
          w: fH,
          top: yA + oy - row * (fDh + 1.5),
          h: fDh,
          z: oz,
          cells: [H, cfg.dh, 1],
          shape: `[${fmtNum(H)}, ${cfg.dh}]`,
          dimX: chanDim,
          dimY: `d_head = ${cfg.dh}`,
          stream,
          layer,
          label: h === 0 ? name : null,
        })
      const mkV = (key: string, name: string, row: number, extra: string) =>
        b.mk({
          id: `${hp}${key}`,
          name,
          desc: `${name} for head ${h}: one ${cfg.dh}-dim vector per token. ${extra}`,
          role: 'act',
          right: vecR + ox,
          w: WT,
          top: yA + oy - row * (fDh + 1.5),
          h: fDh,
          z: oz,
          cells: [T, cfg.dh, 1],
          shape: `[${T}, ${cfg.dh}]`,
          dimX: tokenDim,
          dimY: `d = ${cfg.dh}`,
          tokenAxis: 'x',
          stream,
          layer,
          label: h === 0 ? name : null,
        })
      const wq = mkW('q', 'W_Q', 0)
      const q = mkV('q', 'Q', 0, 'Queries ask "what am I looking for?"')
      const k = mkV('k', ownsKv ? 'K' : `K (shared, group ${group})`, 1, 'Keys advertise "what do I contain?"')
      const v = mkV('v', ownsKv ? 'V' : `V (shared, group ${group})`, 2, 'Values carry the content that gets mixed.')
      const pairs: FlowPair[] = [{ dst: q.id, a: ln1.id, b: wq.id }]
      if (ownsKv) {
        const wk = mkW('k', 'W_K', 1)
        const wv = mkW('v', 'W_V', 2)
        pairs.push({ dst: k.id, a: ln1.id, b: wk.id }, { dst: v.id, a: ln1.id, b: wv.id })
      } else {
        k.ghost = true
        v.ghost = true
        b.flow(sk('qkv_proj'), 'focus', [], [k.id, v.id])
      }
      b.flow(sk('qkv_proj'), 'matmul', pairs)
      if (cfg.qkNorm) b.flow(sk('qk_norm'), 'map', [{ dst: q.id, a: q.id }, { dst: k.id, a: k.id }])
      if (cfg.rope !== 'none') b.flow(sk('rope'), 'map', [{ dst: q.id, a: q.id }, { dst: k.id, a: k.id }])
      if (cfg.mla) b.flow(sk('mla_latent_proj'), 'matmul', [{ dst: q.id, a: ln1.id, b: wq.id }])
      if (cfg.mla) b.flow(sk('mla_up_proj'), 'map', [{ dst: k.id, a: k.id }, { dst: v.id, a: v.id }])

      const yAtt = yA - 3 * (fDh + 1.5) - GAP_Y + 1.5
      const scores = b.mk({
        id: `${hp}scores`,
        name: 'Q.K^T scores',
        desc: `Head ${h}: every query token (row) is dot-producted with every key token (column), then divided by sqrt(${cfg.dh}). ${maskSentence(cfg.mask)}`,
        role: 'act',
        right: vecR + ox,
        w: WT,
        top: yAtt + oy,
        h: WT,
        z: oz,
        cells: [T, T, 1],
        shape: `[${T}, ${T}]`,
        dimX: 'keys',
        dimY: 'queries',
        tokenAxis: 'y',
        mask: cfg.mask,
        maskParam: cfg.maskParam,
        stream,
        layer,
        label: h === 0 ? 'Q.K^T' : null,
      })
      const probs = b.mk({
        id: `${hp}softmax`,
        name: 'Softmax',
        desc: `Head ${h}: each row is exponentiated and normalized to sum to 1, giving how much each query attends to each key. Masked cells become exactly 0.`,
        role: 'agg',
        right: wR + ox,
        w: WT,
        top: yAtt + oy,
        h: WT,
        z: oz,
        cells: [T, T, 1],
        shape: `[${T}, ${T}]`,
        dimX: 'keys',
        dimY: 'queries',
        tokenAxis: 'y',
        mask: cfg.mask,
        maskParam: cfg.maskParam,
        stream,
        layer,
        label: h === 0 ? 'Softmax' : null,
      })
      b.flow(sk('attn_scores_softmax'), 'attn', [{ dst: scores.id, a: q.id, b: k.id }, { dst: probs.id, a: scores.id }])
      const yV = yAtt - WT - GAP_Y
      const vout = b.mk({
        id: `${hp}vout`,
        name: 'Attn @ V',
        desc: `Head ${h}: each token's output is the attention-weighted average of the V vectors of the tokens it may see.`,
        role: 'act',
        right: vecR + ox,
        w: WT,
        top: yV + oy,
        h: fDh,
        z: oz,
        cells: [T, cfg.dh, 1],
        shape: `[${T}, ${cfg.dh}]`,
        dimX: tokenDim,
        dimY: `d = ${cfg.dh}`,
        tokenAxis: 'x',
        stream,
        layer,
        label: h === 0 ? 'Attn @ V' : null,
      })
      vouts.push(vout)
      if (h > 0) {
        b.text({
          id: `${hp}tag`,
          text: `Head ${h}`,
          x: vecR - WT + ox,
          y: yA + oy + 1.4 + h * 1.35,
          z: oz + 0.5,
          size: 1.0,
          weight: 750,
          color: '#334155',
          stages: [sk('attention'), sk('qkv_proj'), sk('attn_scores_softmax'), sk('attn_context')],
        })
      }
      b.flow(sk('attn_context'), 'context', [{ dst: vout.id, a: probs.id, b: v.id }])
      for (const id of [wq.id, q.id, k.id, v.id, scores.id, probs.id, vout.id]) b.flow(sk('attention'), 'focus', [], [id])
      for (const id of [q.id]) b.flow(sk('qkv_proj'), 'focus', [], [id])
      b.flow(stagesQkv[1], 'focus', [], [ln1.id])

      if (h === 0) {
        b.text({
          id: `${hp}tag`,
          text: `Head 0 of ${cfg.nh}`,
          x: vecR - WT,
          y: yA + 1.4,
          z: oz + 0.5,
          size: 1.05,
          weight: 700,
          color: '#334155',
          stages: [sk('attention')],
        })
        b.arrow(`${p}a_ln_q`, [lnL - 0.2, yA - fDh / 2], [vecR + 0.4, yA - fDh / 2], ACT_COLOR, [sk('qkv_proj')], 0.9)
        b.arrow(`${p}a_wq_q`, [wR + 0.2, yA - fDh / 2], [vecL - 0.4, yA - fDh / 2], WEIGHT_COLOR, [sk('qkv_proj')], 0.9)
        b.arrow(`${p}a_v_att`, [vecR - WT / 2, yA - 3 * (fDh + 1.5) + 1.3], [vecR - WT / 2, yAtt + 0.4], ACT_COLOR, [sk('attn_scores_softmax')], 0.9)
        b.arrow(`${p}a_att_sm`, [vecL - 0.2, yAtt - WT / 2], [wR + 0.4, yAtt - WT / 2], AGG_COLOR, [sk('attn_scores_softmax')], 0.9)
        b.arrow(`${p}a_sm_out`, [wR - WT / 2, yAtt - WT - 0.2], [vecL - 0.3, yV - fDh / 2], AGG_COLOR, [sk('attn_context')], 0.9)
      }
      if (h === hs - 1 && hs < cfg.nh) {
        b.text({
          id: `${p}more_heads`,
          text: `+ ${cfg.nh - hs} more heads not drawn`,
          x: wR - fH + ox,
          y: yA + oy + 1.6,
          z: oz,
          size: 0.95,
          weight: 600,
          color: '#64748b',
          stages: [sk('attention')],
        })
      }
      bandBottom = Math.min(bandBottom, yV - fDh)
    }
    if (cfg.nkv < cfg.nh) {
      b.text({
        id: `${p}gqa`,
        text: `GQA: ${cfg.nh} query heads share ${cfg.nkv} K/V heads (${groupSize} per group)`,
        x: wR - fH,
        y: yA + 6.4,
        z: 0.5,
        size: 1.1,
        weight: 650,
        color: '#3346ad',
        stages: [sk('qkv_proj'), sk('attention')],
      })
    }
  } else {
    const mixer = b.mk({
      id: `${p}mixer`,
      name: 'Token mixer',
      desc: 'This layer mixes information across tokens without softmax attention (e.g. a state-space / recurrent block).',
      role: 'weight',
      right: vecR,
      w: fH,
      top: y,
      h: fH,
      cells: [H, H, 1],
      shape: `[${fmtNum(H)}, ${fmtNum(H)}]`,
      stream,
      layer,
    })
    vouts.push(mixer)
    b.flow(sk('attention'), 'focus', [], [mixer.id])
    bandBottom = Math.min(bandBottom, mixer.y - mixer.dy / 2)
  }

  // ---- Output projection + residual 1
  const yO = bandBottom - GAP_Y
  const wo = b.mk({
    id: `${p}wo`,
    name: 'W_O',
    desc: `Concatenates the ${cfg.nh} head outputs (${fmtNum(cfg.nh * cfg.dh)} numbers per token) and projects them back to the ${fmtNum(H)}-dim residual stream.`,
    role: 'weight',
    right: vecR,
    w: featLen(cfg.nh * cfg.dh),
    top: yO,
    h: fH,
    cells: [cfg.nh * cfg.dh, H, 1],
    shape: `[${fmtNum(cfg.nh * cfg.dh)}, ${fmtNum(H)}]`,
    dimX: `${cfg.nh} x ${cfg.dh}`,
    dimY: chanDim,
    stream,
    layer,
  })
  const attnOut = b.mk({
    id: `${p}attn_out`,
    name: 'Attention output',
    desc: 'What attention wants to add to each token: information gathered from the other tokens, in residual-stream coordinates.',
    role: 'act',
    xc: lnC,
    w: WT,
    top: yO,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: tokenDim,
    dimY: chanDim,
    tokenAxis: 'x',
    stream,
    layer,
  })
  const res1 = b.mk({
    id: `${p}res1`,
    name: 'Residual + attention',
    desc: 'The residual stream after adding the attention output: x = x + Attention(Norm(x)). Every layer reads from and writes to this stream.',
    role: 'act',
    xc: 0,
    w: WT,
    top: yO,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: tokenDim,
    dimY: chanDim,
    tokenAxis: 'x',
    stream,
    layer,
  })
  b.flow(sk('o_proj'), 'matmul', [{ dst: attnOut.id, a: vouts[vouts.length - 1].id, b: wo.id }], vouts.map(vv => vv.id))
  b.flow(sk('post_attn_norm'), 'map', [{ dst: attnOut.id, a: attnOut.id }])
  b.flow(sk('residual_1'), 'add', [{ dst: res1.id, a: residIn.id, b: attnOut.id }])
  b.flow(sk('attention'), 'focus', [], [wo.id, attnOut.id])
  b.arrow(`${p}a_wo`, [vecR + 0.2, yO - fH / 2], [lnL - 0.4, yO - fH / 2], WEIGHT_COLOR, [sk('o_proj')])
  b.arrow(`${p}a_ao_res`, [lnR + 0.2, yO - fH / 2], [-WT / 2 - 0.4, yO - fH / 2], ACT_COLOR, [sk('residual_1')])
  if (vouts.length) {
    const v0 = vouts[vouts.length - 1]
    b.arrow(`${p}a_vout_wo`, [v0.x, v0.y - v0.dy / 2 - 0.2], [v0.x, yO + 0.5], ACT_COLOR, [sk('o_proj')], 0.9)
  }
  b.stream(`${p}s1`, residIn.y - residIn.dy / 2, yO, WT * 0.38, [sk('residual_1')])
  b.text({ id: `${p}plus1`, text: '+', x: 0, y: yO + 1.6, z: 0.6, size: 2.2, weight: 800, color: '#17714f', align: 'center', stages: [sk('residual_1')] })

  // ---- Norm 2
  let y2 = yO - fH - GAP_Y
  const agg2 = b.mk({
    id: `${p}ln2_agg`,
    name: cfg.isRms ? 'RMS' : 'mean, std',
    desc: 'Per-token normalization statistics for the MLP branch.',
    role: 'agg',
    xc: lnC,
    w: WT,
    top: y2,
    h: cfg.isRms ? 0.9 : 1.7,
    cells: [T, cfg.isRms ? 1 : 2, 1],
    shape: `[${T}, ${cfg.isRms ? 1 : 2}]`,
    stream,
    layer,
    labelSize: 0.62,
  })
  y2 -= agg2.dy + 1.6
  const ln2 = b.mk({
    id: `${p}ln2`,
    name: `${cfg.normName} 2`,
    desc: 'Normalized copy of the residual stream that feeds the MLP.',
    role: 'act',
    xc: lnC,
    w: WT,
    top: y2,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: tokenDim,
    dimY: chanDim,
    tokenAxis: 'x',
    stream,
    layer,
  })
  b.flow(sk('norm_2'), 'map', [{ dst: agg2.id, a: res1.id }, { dst: ln2.id, a: res1.id, b: agg2.id }])
  b.arrow(`${p}a_res_ln2`, [-WT * 0.22, ln2.y + fH * 0.25], [lnR + 0.3, ln2.y + fH * 0.25], ACT_COLOR, [sk('norm_2')])

  const mlpR = lnL - GAP_X
  const mlpStages = [sk('ffn_or_moe')]
  let mlpOut: AtlasBlock
  let downTop: number
  sectionHeader(
    b,
    `${p}mlp_hdr`,
    cfg.moe ? `Mixture of Experts (${cfg.moe.k} of ${cfg.moe.E} experts per token)` : cfg.gated ? `Gated MLP (${cfg.actName})` : `MLP (${cfg.actName})`,
    cfg.moe
      ? `router picks experts per token; expert width ${fmtNum(cfg.moe.I)}`
      : `${fmtNum(H)} -> ${fmtNum(cfg.I)} -> ${fmtNum(H)}, applied to every token independently`,
    headerX,
    y2 + 0.6,
    mlpStages,
  )

  if (cfg.moe) {
    const E = cfg.moe.E
    const fE = featLen(E)
    const router = b.mk({
      id: `${p}router`,
      name: 'Router W_r',
      desc: `Scores all ${E} experts for each token. Only the top ${cfg.moe.k} are used.`,
      role: 'weight',
      right: mlpR,
      w: Math.max(4, fE),
      top: y2,
      h: fH,
      cells: [E, H, 1],
      shape: `[${E}, ${fmtNum(H)}]`,
      dimX: `E = ${E}`,
      dimY: chanDim,
      stream,
      layer,
    })
    const logits = b.mk({
      id: `${p}router_logits`,
      name: 'Expert scores',
      desc: `Router softmax over ${E} experts for each token; the ${cfg.moe.k} highest win.`,
      role: 'agg',
      right: mlpR,
      w: Math.max(4, fE),
      top: y2 - fH - GAP_Y,
      h: WT,
      cells: [E, T, 1],
      shape: `[${E}, ${T}]`,
      dimX: `E = ${E}`,
      dimY: tokenDim,
      tokenAxis: 'y',
      stream,
      layer,
    })
    b.flow(sk('moe_router'), 'matmul', [{ dst: logits.id, a: ln2.id, b: router.id }])
    const active = new Set<number>((cfg.moe.routing?.activeExperts ?? []).slice(0, cfg.moe.k))
    if (active.size === 0) for (let i = 0; i < cfg.moe.k; i++) active.add(i)
    const shown: number[] = [...active].sort((a, c) => a - c)
    for (let e = 0; shown.length < Math.min(E, 6) && e < E; e++) if (!active.has(e)) shown.push(e)
    shown.sort((a, c) => a - c)
    const fIm = featLen(cfg.moe.I)
    const expTop = y2
    const expR = router.x - router.dx / 2 - GAP_X
    const expertIds: string[] = []
    shown.forEach((e, i) => {
      const ox = -i * 2.2
      const oz = -i * 3.4
      const on = active.has(e)
      const ex = b.mk({
        id: `${p}expert${e}`,
        name: `Expert ${e}${on ? ' (active)' : ''}`,
        desc: on
          ? `Expert ${e} was selected by the router for this token; it is a full ${cfg.gated ? 'gated ' : ''}MLP of width ${fmtNum(cfg.moe!.I)}.`
          : `Expert ${e} is idle for this token (not in the top ${cfg.moe!.k}). Its weights still exist but are skipped.`,
        role: 'weight',
        right: expR + ox,
        w: fIm,
        top: expTop,
        h: fH,
        z: oz,
        cells: [cfg.moe!.I, H, cfg.gated ? 3 : 2],
        shape: `[${fmtNum(cfg.moe!.I)}, ${fmtNum(H)}] x ${cfg.gated ? 3 : 2}`,
        dimX: `I = ${fmtNum(cfg.moe!.I)}`,
        dimY: chanDim,
        stream,
        layer,
        ghost: !on,
      })
      expertIds.push(ex.id)
    })
    if (cfg.moe.shared > 0) {
      const sh = b.mk({
        id: `${p}shared_expert`,
        name: `Shared expert${cfg.moe.shared > 1 ? `s x${cfg.moe.shared}` : ''}`,
        desc: 'Always-on expert that every token passes through in addition to the routed experts.',
        role: 'weight',
        right: mlpR,
        w: fIm,
        top: logits.y - logits.dy / 2 - GAP_Y,
        h: fH * 0.6,
        cells: [cfg.moe.I, H, 1],
        shape: `[${fmtNum(cfg.moe.I)}, ${fmtNum(H)}]`,
        stream,
        layer,
      })
      expertIds.push(sh.id)
    }
    if (E > shown.length) {
      b.text({
        id: `${p}more_exp`,
        text: `${E - shown.length} more experts idle (not drawn)`,
        x: expR - fIm,
        y: expTop + 1.6,
        z: 0.4,
        size: 0.95,
        weight: 600,
        color: '#64748b',
        stages: mlpStages,
      })
    }
    downTop = Math.min(logits.y - logits.dy / 2, ...expertIds.map(id => {
      const bb = b.blockById.get(id)!
      return bb.y - bb.dy / 2
    })) - GAP_Y
    mlpOut = b.mk({
      id: `${p}mlp_out`,
      name: 'MoE output',
      desc: 'Gate-weighted sum of the selected experts\u2019 outputs for each token.',
      role: 'act',
      xc: lnC,
      w: WT,
      top: downTop,
      h: fH,
      cells: [T, H, 1],
      shape: `[${T}, ${fmtNum(H)}]`,
      dimX: tokenDim,
      dimY: chanDim,
      tokenAxis: 'x',
      stream,
      layer,
    })
    b.flow(sk('moe_experts'), 'map', [{ dst: mlpOut.id, a: ln2.id }], expertIds.filter(id => !b.blockById.get(id)?.ghost))
    b.flow(sk('ffn_or_moe'), 'focus', [], [router.id, logits.id, ...expertIds, mlpOut.id])
  } else {
    const gate = b.mk({
      id: `${p}w_up`,
      name: cfg.gated ? 'W_gate' : 'W_fc1',
      desc: cfg.gated
        ? `Gate projection ${fmtNum(H)} -> ${fmtNum(cfg.I)}; its ${cfg.actName} output decides how much of each hidden feature passes.`
        : `First MLP layer: expands each token from ${fmtNum(H)} to ${fmtNum(cfg.I)} features.`,
      role: 'weight',
      right: mlpR,
      w: fI,
      top: y2,
      h: fH,
      cells: [cfg.I, H, 1],
      shape: `[${fmtNum(H)}, ${fmtNum(cfg.I)}]`,
      dimX: `I = ${fmtNum(cfg.I)}`,
      dimY: chanDim,
      stream,
      layer,
    })
    let up: AtlasBlock | null = null
    if (cfg.gated) {
      up = b.mk({
        id: `${p}w_up2`,
        name: 'W_up',
        desc: `Up projection ${fmtNum(H)} -> ${fmtNum(cfg.I)}; multiplied element-wise with the gated branch.`,
        role: 'weight',
        right: mlpR - 2.0,
        w: fI,
        top: y2,
        h: fH,
        z: -3.4,
        cells: [cfg.I, H, 1],
        shape: `[${fmtNum(H)}, ${fmtNum(cfg.I)}]`,
        dimX: `I = ${fmtNum(cfg.I)}`,
        dimY: chanDim,
        stream,
        layer,
      })
    }
    const yH = y2 - fH - GAP_Y
    const hid = b.mk({
      id: `${p}hid`,
      name: cfg.gated ? 'gate(x)' : 'fc1(x)',
      desc: 'Hidden activations: one wide vector per token (drawn transposed: tokens are rows).',
      role: 'act',
      right: mlpR,
      w: fI,
      top: yH,
      h: WT,
      cells: [cfg.I, T, 1],
      shape: `[${T}, ${fmtNum(cfg.I)}]`,
      dimX: `I = ${fmtNum(cfg.I)}`,
      dimY: tokenDim,
      tokenAxis: 'y',
      stream,
      layer,
    })
    let hidUp: AtlasBlock | null = null
    if (up) {
      hidUp = b.mk({
        id: `${p}hid_up`,
        name: 'up(x)',
        desc: 'Up-projected hidden activations (the value branch of the gated MLP).',
        role: 'act',
        right: mlpR - 2.0,
        w: fI,
        top: yH,
        h: WT,
        z: -3.4,
        cells: [cfg.I, T, 1],
        shape: `[${T}, ${fmtNum(cfg.I)}]`,
        tokenAxis: 'y',
        stream,
        layer,
      })
    }
    const yAct = yH - WT - GAP_Y
    const act = b.mk({
      id: `${p}act`,
      name: cfg.gated ? `${cfg.actName}(gate) * up` : `${cfg.actName}(fc1)`,
      desc: cfg.gated
        ? `The non-linearity: ${cfg.actName} squashes the gate branch, then it is multiplied element-wise with the up branch.`
        : `The non-linearity: ${cfg.actName} is applied to every hidden value independently.`,
      role: 'act',
      right: mlpR,
      w: fI,
      top: yAct,
      h: WT,
      cells: [cfg.I, T, 1],
      shape: `[${T}, ${fmtNum(cfg.I)}]`,
      dimX: `I = ${fmtNum(cfg.I)}`,
      dimY: tokenDim,
      tokenAxis: 'y',
      stream,
      layer,
    })
    downTop = yAct - WT - GAP_Y
    const down = b.mk({
      id: `${p}w_down`,
      name: cfg.gated ? 'W_down' : 'W_fc2',
      desc: `Projects the ${fmtNum(cfg.I)} hidden features of each token back to ${fmtNum(H)}.`,
      role: 'weight',
      right: mlpR,
      w: fI,
      top: downTop,
      h: fH,
      cells: [cfg.I, H, 1],
      shape: `[${fmtNum(cfg.I)}, ${fmtNum(H)}]`,
      dimX: `I = ${fmtNum(cfg.I)}`,
      dimY: chanDim,
      stream,
      layer,
    })
    mlpOut = b.mk({
      id: `${p}mlp_out`,
      name: 'MLP output',
      desc: 'What the MLP adds to each token. MLPs are where most of the model\u2019s stored knowledge lives.',
      role: 'act',
      xc: lnC,
      w: WT,
      top: downTop,
      h: fH,
      cells: [T, H, 1],
      shape: `[${T}, ${fmtNum(H)}]`,
      dimX: tokenDim,
      dimY: chanDim,
      tokenAxis: 'x',
      stream,
      layer,
    })
    const upPairs: FlowPair[] = [{ dst: hid.id, a: ln2.id, b: gate.id }]
    if (up && hidUp) upPairs.push({ dst: hidUp.id, a: ln2.id, b: up.id })
    b.flow(sk(cfg.gated ? 'ffn_gate_up' : 'ffn_fc1'), 'matmul', upPairs)
    b.flow(sk('ffn_activation'), 'map', [{ dst: act.id, a: hid.id, b: hidUp?.id }])
    b.flow(sk(cfg.gated ? 'ffn_down' : 'ffn_fc2'), 'matmul', [{ dst: mlpOut.id, a: act.id, b: down.id }])
    b.flow(sk('ffn_or_moe'), 'focus', [], [gate.id, ...(up ? [up.id] : []), hid.id, ...(hidUp ? [hidUp.id] : []), act.id, down.id, mlpOut.id])
    b.arrow(`${p}a_ln2_hid`, [lnC, ln2.y - fH / 2 - 0.2], [mlpR - fI * 0.1, yH - WT / 2], ACT_COLOR, [sk(cfg.gated ? 'ffn_gate_up' : 'ffn_fc1')], 0.9)
    b.arrow(`${p}a_w_hid`, [mlpR - fI / 2, y2 - fH - 0.2], [mlpR - fI / 2, yH + 0.4], WEIGHT_COLOR, [sk(cfg.gated ? 'ffn_gate_up' : 'ffn_fc1')], 0.9)
    b.arrow(`${p}a_hid_act`, [mlpR - fI / 2, yH - WT - 0.2], [mlpR - fI / 2, yAct + 0.4], ACT_COLOR, [sk('ffn_activation')], 0.9)
    b.arrow(`${p}a_act_down`, [mlpR - fI / 2, yAct - WT - 0.2], [mlpR - fI / 2, downTop + 0.4], ACT_COLOR, [sk(cfg.gated ? 'ffn_down' : 'ffn_fc2')], 0.9)
    b.arrow(`${p}a_down_out`, [mlpR + 0.2, downTop - fH / 2], [lnL - 0.4, downTop - fH / 2], WEIGHT_COLOR, [sk(cfg.gated ? 'ffn_down' : 'ffn_fc2')])
  }
  b.flow(sk('post_ffn_norm'), 'map', [{ dst: mlpOut.id, a: mlpOut.id }])

  const res2 = b.mk({
    id: `${p}res2`,
    name: `Residual after ${stream === 'vision' ? 'vision ' : ''}layer ${layer}`,
    desc: 'The residual stream after this whole layer: x = x + MLP(Norm(x)). It flows straight down into the next layer.',
    role: 'act',
    xc: 0,
    w: WT,
    top: mlpOut.y + mlpOut.dy / 2,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: tokenDim,
    dimY: chanDim,
    tokenAxis: 'x',
    stream,
    layer,
  })
  b.flow(sk('residual_2'), 'add', [{ dst: res2.id, a: res1.id, b: mlpOut.id }])
  b.flow(sk('ffn_or_moe'), 'focus', [], [ln2.id])
  b.arrow(`${p}a_mo_res`, [lnR + 0.2, res2.y], [-WT / 2 - 0.4, res2.y], ACT_COLOR, [sk('residual_2')])
  b.stream(`${p}s2`, res1.y - res1.dy / 2, res2.y + res2.dy / 2, WT * 0.38, [sk('residual_2')])
  b.text({ id: `${p}plus2`, text: '+', x: 0, y: res2.y + res2.dy / 2 + 1.6, z: 0.6, size: 2.2, weight: 800, color: '#17714f', align: 'center', stages: [sk('residual_2')] })

  return { bottom: res2.y - res2.dy / 2, residOut: res2 }
}

function maskSentence(mask: number): string {
  if (mask === MASK.causal) return 'Causal mask: a token may only look at itself and earlier tokens (upper triangle hatched).'
  if (mask === MASK.sliding) return 'Sliding-window causal mask: only the most recent tokens are visible.'
  if (mask === MASK.windowed) return 'Windowed mask: patches only attend within their local window.'
  if (mask === MASK.prefix) return 'Prefix mask: image tokens see each other; text tokens are causal.'
  return 'Bidirectional: every token sees every other token.'
}

function buildCondensedLayer(
  st: ColumnState,
  cfg: LayerCfg,
  layer: number,
  top: number,
  residIn: AtlasBlock,
  isSelectedOverview: boolean,
): { bottom: number; residOut: AtlasBlock } {
  const { b, WT } = st
  const { T, H, sk, stream, prefix } = cfg
  const p = `${prefix}C${layer}_`
  const h = 2.5
  const fH = featLen(H)
  const fI = featLen(cfg.moe ? cfg.moe.I : cfg.I)
  const attnR = -WT / 2 - GAP_X
  const res = b.mk({
    id: `${p}res`,
    name: `Residual after ${stream === 'vision' ? 'vision ' : ''}layer ${layer}`,
    desc: `Residual stream after layer ${layer}. Every layer has the same structure as the opened layer, with its own weights.`,
    role: 'act',
    xc: 0,
    w: WT,
    top,
    h,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    tokenAxis: 'x',
    stream,
    layer,
    label: null,
    condensed: true,
  })
  const attn = b.mk({
    id: `${p}attn`,
    name: `Layer ${layer} attention`,
    desc: cfg.hasAttention
      ? `Layer ${layer} self-attention weights: ${cfg.nh} heads (Q/K/V/O).`
      : `Layer ${layer} token-mixing weights.`,
    role: 'weight',
    right: attnR,
    w: fH,
    top,
    h,
    d: Math.min(5.5, 0.9 + cfg.nh * 0.22),
    cells: [H, 4, Math.max(1, cfg.nh)],
    shape: cfg.hasAttention ? `${cfg.nh} heads x [${fmtNum(H)}, ${cfg.dh}] x 4` : `[${fmtNum(H)}, ${fmtNum(H)}]`,
    stream,
    layer,
    label: null,
    condensed: true,
  })
  const mlp = b.mk({
    id: `${p}mlp`,
    name: cfg.moe ? `Layer ${layer} experts` : `Layer ${layer} MLP`,
    desc: cfg.moe ? `Layer ${layer}: ${cfg.moe.E} expert MLPs + router.` : `Layer ${layer} MLP weights (${fmtNum(H)} -> ${fmtNum(cfg.I)} -> ${fmtNum(H)}).`,
    role: 'weight',
    right: attnR - fH - GAP_X,
    w: fI,
    top,
    h,
    d: cfg.moe ? 4.2 : 1.6,
    cells: [cfg.moe ? cfg.moe.I : cfg.I, 4, cfg.moe ? Math.min(64, cfg.moe.E) : cfg.gated ? 3 : 2],
    shape: cfg.moe ? `${cfg.moe.E} x MLP(${fmtNum(cfg.moe.I)})` : `MLP ${fmtNum(H)} -> ${fmtNum(cfg.I)}`,
    stream,
    layer,
    label: null,
    condensed: true,
  })
  b.text({
    id: `${p}tag`,
    text: `${stream === 'vision' ? 'Vision layer' : 'Layer'} ${layer}`,
    x: WT / 2 + 1.4,
    y: top - h / 2 + 0.55,
    z: 0.5,
    size: 1.1,
    weight: 650,
    color: '#475569',
  })
  b.stream(`${p}s`, residIn.y - residIn.dy / 2, top, WT * 0.38, [])
  if (isSelectedOverview) {
    const keys = ['norm_1', 'attention', 'qkv_proj', 'qk_norm', 'rope', 'attn_scores_softmax', 'attn_context', 'o_proj', 'post_attn_norm']
    for (const k of keys) b.flow(sk(k), 'map', [{ dst: res.id, a: residIn.id }], [attn.id])
    const mk2 = ['norm_2', 'ffn_or_moe', 'moe_router', 'moe_experts', 'ffn_gate_up', 'ffn_fc1', 'ffn_activation', 'ffn_down', 'ffn_fc2', 'post_ffn_norm']
    for (const k of mk2) b.flow(sk(k), 'map', [{ dst: res.id, a: residIn.id }], [mlp.id])
    b.flow(sk('residual_1'), 'add', [{ dst: res.id, a: residIn.id }], [attn.id])
    b.flow(sk('residual_2'), 'add', [{ dst: res.id, a: residIn.id }], [mlp.id])
  }
  return { bottom: top - h, residOut: res }
}

function buildLayerStack(
  st: ColumnState,
  numLayers: number,
  selected: number,
  top: number,
  residIn: AtlasBlock,
  detailed: boolean,
  cfgForLayer: (l: number) => LayerCfg,
  globalStage: string | null,
): { bottom: number; residOut: AtlasBlock; openedIds: string[] } {
  const { b } = st
  let y = top
  let res = residIn
  const opened: string[] = []
  const condensedIds: string[] = []
  for (let l = 0; l < numLayers; l++) {
    const before = b.blocks.length
    if (l === selected && detailed) {
      y -= 2.4
      const r = buildDetailedLayer(st, cfgForLayer(l), l, numLayers, y, res)
      y = r.bottom - GAP_Y - 1.6
      res = r.residOut
      for (let i = before; i < b.blocks.length; i++) opened.push(b.blocks[i].id)
    } else {
      const r = buildCondensedLayer(st, cfgForLayer(l), l, y, res, l === selected && !detailed)
      y = r.bottom - 1.5
      res = r.residOut
      for (let i = before; i < b.blocks.length; i++) {
        if (l === selected) opened.push(b.blocks[i].id)
        else condensedIds.push(b.blocks[i].id)
      }
    }
  }
  if (globalStage) b.flow(globalStage, 'focus', [], condensedIds)
  const word = st.stream === 'vision' ? 'Vision layer' : 'Layer'
  const words = st.stream === 'vision' ? 'vision layers' : 'layers'
  const before = condensedIds.filter(id => (b.blockById.get(id)?.layer ?? 0) < selected)
  const after = condensedIds.filter(id => (b.blockById.get(id)?.layer ?? 0) > selected)
  if (before.length) b.section(`${st.stream}_stack_before`, `${word}s 0-${selected - 1}`, `${selected} ${words}, same structure`, before)
  b.section(`${st.stream}_opened`, `${word} ${selected} of ${numLayers}${detailed ? ' (opened)' : ''}`, detailed ? 'norm, attention, MLP in detail' : 'attention + MLP', opened, '#0369a1')
  if (after.length) b.section(`${st.stream}_stack_after`, `${word}s ${selected + 1}-${numLayers - 1}`, `${numLayers - selected - 1} more ${words}, same structure, own weights`, after)
  return { bottom: y, residOut: res, openedIds: opened }
}

/* ------------------------------------------------------------------------------------------------
 * Embedding / output sections
 * ---------------------------------------------------------------------------------------------- */

function buildTextInput(
  st: ColumnState,
  spec: ArchSpec,
  tokens: Array<{ text: string; tokenId: number }>,
  spans: number[],
  T: number,
  top: number,
  imageTokens: number,
) {
  const { b, WT } = st
  const H = spec.hidden_size
  const V = spec.vocab_size ?? 32000
  const fH = featLen(H)
  const textOnly = tokens.slice(imageTokens > 0 ? 1 : 0)
  sectionHeader(
    b,
    'emb_hdr',
    'Input and embedding',
    imageTokens > 0
      ? `${imageTokens} image tokens + "${textOnly.map(t => t.text).join('')}" (${textOnly.length} text tokens) -> ${T} vectors of ${fmtNum(H)}`
      : `"${tokens.map(t => t.text).join('')}" -> ${T} tokens -> ${T} vectors of ${fmtNum(H)} numbers`,
    WT / 2 + 4,
    top + 0.4,
    ['input_tokens', 'embed_tokens'],
  )
  const tiles = b.mk({
    id: 'tokens_row',
    name: 'Input tokens',
    desc: 'The prompt split into sub-word tokens. Each column of every tensor below belongs to one of these tokens.',
    role: 'io',
    render: 'tokens',
    xc: 0,
    w: tokens.length * 3.4,
    top: top - 3.2,
    h: 3.4 * (264 / 220),
    d: 0.5,
    cells: [tokens.length, 1, 1],
    shape: imageTokens > 0 ? `[${imageTokens} image + ${textOnly.length} text]` : `[${T}] text pieces`,
    stream: 'text',
    tokens,
    tileSpans: spans,
    label: null,
  })
  const ids = b.mk({
    id: 'token_ids',
    name: 'Token IDs',
    desc: `Each token is replaced by its integer index in the ${fmtNum(V)}-entry vocabulary.`,
    role: 'io',
    xc: 0,
    w: WT,
    top: tiles.y - tiles.dy / 2 - 4.2,
    h: 1.0,
    cells: [T, 1, 1],
    shape: `[${T}]`,
    dimX: `T = ${T}`,
    tokenAxis: 'x',
    stream: 'text',
    labelSize: 0.7,
  })
  const yE = ids.y - ids.dy / 2 - GAP_Y
  const we = b.mk({
    id: 'w_embed',
    name: 'Token embedding W_E',
    desc: `A learned table with one ${fmtNum(H)}-dim row per vocabulary entry (${fmtNum(V)} rows). Looking up a token ID copies its row.`,
    role: 'weight',
    right: -WT / 2 - GAP_X,
    w: featLen(V),
    top: yE,
    h: fH,
    cells: [V, H, 1],
    shape: `[${fmtNum(V)}, ${fmtNum(H)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `C = ${fmtNum(H)}`,
    stream: 'text',
  })
  const res0 = b.mk({
    id: 'resid0',
    name: 'Input embeddings X0',
    desc: 'One column per token: the token\u2019s embedding vector. This tensor is the start of the residual stream that runs through every layer.',
    role: 'act',
    xc: 0,
    w: WT,
    top: yE,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: `T = ${T}`,
    dimY: `C = ${fmtNum(H)}`,
    tokenAxis: 'x',
    stream: 'text',
  })
  b.flow('input_tokens', 'focus', [], [tiles.id])
  b.flow('tokenizer', 'map', [{ dst: ids.id }], [tiles.id])
  b.flow('embed_tokens', 'lookup', [{ dst: res0.id, a: ids.id, b: we.id }])
    b.arrow('a_ids_res', [0, ids.y - ids.dy / 2 - 0.2], [0, yE + 0.4], ACT_COLOR, ['embed_tokens'])
  b.arrow('a_we_res', [-WT / 2 - GAP_X + 0.2, yE - fH * 0.5], [-WT / 2 - 0.4, yE - fH * 0.5], WEIGHT_COLOR, ['embed_tokens'])
  if (spec.positional === 'learned') {
    const pe = b.mk({
      id: 'w_pos',
      name: 'Position embedding',
      desc: 'A learned vector per position, added so the model knows token order.',
      role: 'weight',
      left: WT / 2 + GAP_X,
      w: WT,
      top: yE,
      h: fH,
      cells: [T, H, 1],
      shape: `[${T}, ${fmtNum(H)}]`,
      tokenAxis: 'x',
      stream: 'text',
    })
    b.flow('embed_tokens', 'lookup', [{ dst: res0.id, a: ids.id, b: pe.id }])
    b.arrow('a_pe_res', [WT / 2 + GAP_X - 0.2, yE - fH * 0.5], [WT / 2 + 0.4, yE - fH * 0.5], WEIGHT_COLOR, ['embed_tokens'])
  }
  return { res0, bottom: yE - fH }
}

function buildTextOutput(st: ColumnState, spec: ArchSpec, T: number, top: number, residIn: AtlasBlock, predictions: FlowPrediction[]) {
  const { b, WT } = st
  const H = spec.hidden_size
  const V = spec.vocab_size ?? 32000
  const fH = featLen(H)
  const lnR = -WT / 2 - GAP_X
  const lnC = lnR - WT / 2
  const normName = spec.norm_type === 'layernorm' ? 'LayerNorm' : 'RMSNorm'
  sectionHeader(b, 'out_hdr', 'Output: predict the next token', `final ${normName} -> unembed to ${fmtNum(V)} logits -> softmax`, WT / 2 + 4, top + 0.4, ['final_norm', 'lm_head', 'output_logits'])
  const y = top - 3.2
  const lnf = b.mk({
    id: 'ln_f',
    name: `Final ${normName}`,
    desc: 'Normalizes the residual stream after the last layer.',
    role: 'act',
    xc: lnC,
    w: WT,
    top: y,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: `T = ${T}`,
    dimY: `C = ${fmtNum(H)}`,
    tokenAxis: 'x',
    stream: 'text',
  })
  const wl = b.mk({
    id: 'w_lm',
    name: spec.tied_embeddings ? 'LM head (= W_E, tied)' : 'LM head W_U',
    desc: `Compares each final token vector with all ${fmtNum(V)} vocabulary vectors (a dot product each) to score every possible next token.${spec.tied_embeddings ? ' The weights are shared with the input embedding.' : ''}`,
    role: 'weight',
    right: lnC - WT / 2 - GAP_X,
    w: featLen(V),
    top: y,
    h: fH,
    cells: [V, H, 1],
    shape: `[${fmtNum(H)}, ${fmtNum(V)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `C = ${fmtNum(H)}`,
    stream: 'text',
  })
  const yL = y - fH - GAP_Y
  const logits = b.mk({
    id: 'logits',
    name: 'Logits',
    desc: 'One raw score per vocabulary entry for every position (tokens are rows here).',
    role: 'act',
    right: wl.x + wl.dx / 2,
    w: featLen(V),
    top: yL,
    h: WT,
    cells: [V, T, 1],
    shape: `[${T}, ${fmtNum(V)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `T = ${T}`,
    tokenAxis: 'y',
    stream: 'text',
  })
  const probs = b.mk({
    id: 'probs',
    name: 'Softmax probabilities',
    desc: 'Logits turned into probabilities that sum to 1 across the vocabulary. The last row predicts the next token.',
    role: 'agg',
    right: wl.x + wl.dx / 2,
    w: featLen(V),
    top: yL - WT - GAP_Y,
    h: WT,
    cells: [V, T, 1],
    shape: `[${T}, ${fmtNum(V)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `T = ${T}`,
    tokenAxis: 'y',
    stream: 'text',
  })
  const preds = b.mk({
    id: 'predictions',
    name: 'Next-token prediction',
    desc: 'Most likely next tokens from the last position (illustrative values; no weights are loaded in the browser).',
    role: 'io',
    render: 'predictions',
    left: WT / 2 + 4,
    w: 32,
    top: yL + 2,
    h: (32 * (150 + Math.max(1, Math.min(5, predictions.length || 1)) * 104)) / 1000,
    d: 0.5,
    cells: [1, 1, 1],
    shape: 'top-k',
    stream: 'text',
    predictions,
    label: null,
  })
  b.flow('final_norm', 'map', [{ dst: lnf.id, a: residIn.id }])
  b.flow('lm_head', 'matmul', [{ dst: logits.id, a: lnf.id, b: wl.id }])
  b.flow('output_logits', 'map', [{ dst: probs.id, a: logits.id }], [preds.id])
  b.arrow('a_res_lnf', [-WT * 0.22, y - fH * 0.3], [lnR + 0.3, y - fH * 0.3], ACT_COLOR, ['final_norm'])
  b.arrow('a_lnf_logits', [lnC, y - fH - 0.2], [lnC - WT / 2 - GAP_X - 2, yL - WT / 2], ACT_COLOR, ['lm_head'], 0.9)
  b.arrow('a_wl_logits', [wl.x, y - fH - 0.2], [wl.x, yL + 0.4], WEIGHT_COLOR, ['lm_head'], 0.9)
  b.arrow('a_logits_probs', [wl.x, yL - WT - 0.2], [wl.x, yL - WT - GAP_Y + 0.4], AGG_COLOR, ['output_logits'], 0.9)
  b.stream('s_final', residIn.y - residIn.dy / 2, y - fH * 0.3, WT * 0.38, ['final_norm'])
  return { bottom: Math.min(probs.y - probs.dy / 2, preds.y - preds.dy / 2) }
}

function buildVisionInput(st: ColumnState, spec: ArchSpec, grid: VisionPatchGrid, Tv: number, top: number) {
  const { b, WT } = st
  const v = spec.vision!
  const Hv = v.hidden_size
  const fH = featLen(Hv)
  const p = grid.patchSize
  const tp = v.temporal_patch_size ?? 1
  const patchIn = grid.channels * p * p * (v.patch_embed_kind === 'conv3d' ? tp : 1)
  sectionHeader(
    b,
    'vimg_hdr',
    'Image input and patch embedding',
    `${grid.imageWidth}x${grid.imageHeight} image -> ${grid.rows}x${grid.cols} patches of ${p}px -> ${Tv} vectors of ${fmtNum(Hv)}`,
    WT / 2 + 4,
    top + 0.4,
    ['image_input', 'patch_embed'],
  )
  const side = 22
  const img = b.mk({
    id: 'image',
    name: 'Input image',
    desc: `The image is cut into a ${grid.rows}x${grid.cols} grid of ${p}x${p}-pixel patches. Each patch becomes one token.`,
    role: 'vision',
    render: 'image',
    xc: 0,
    w: side,
    top: top - 3.2,
    h: side,
    d: 0.4,
    cells: [grid.cols, grid.rows, 1],
    shape: `[${grid.channels}, ${grid.imageHeight}, ${grid.imageWidth}]`,
    stream: 'vision',
    gridRows: grid.rows,
    gridCols: grid.cols,
    label: null,
  })
  const yE = img.y - side / 2 - GAP_Y - 1
  const wp = b.mk({
    id: 'w_patch',
    name: 'Patch embedding W_P',
    desc: `A learned ${v.patch_embed_kind === 'conv3d' ? '3D ' : ''}convolution: each flattened patch of ${fmtNum(patchIn)} pixel values is projected to ${fmtNum(Hv)} features.`,
    role: 'weight',
    right: -WT / 2 - GAP_X,
    w: featLen(patchIn),
    top: yE,
    h: fH,
    cells: [patchIn, Hv, 1],
    shape: `[${fmtNum(patchIn)}, ${fmtNum(Hv)}]`,
    dimX: `${grid.channels}x${p}x${p}${v.patch_embed_kind === 'conv3d' ? `x${tp}` : ''}`,
    dimY: `C = ${fmtNum(Hv)}`,
    stream: 'vision',
  })
  const res0 = b.mk({
    id: 'v_resid0',
    name: 'Patch embeddings',
    desc: `One column per patch${grid.hasCls ? ' (plus a learned [CLS] summary token)' : ''}${grid.numRegisters ? ` and ${grid.numRegisters} register tokens` : ''}. This starts the vision residual stream.`,
    role: 'act',
    xc: 0,
    w: WT,
    top: yE,
    h: fH,
    cells: [Tv, Hv, 1],
    shape: `[${Tv}, ${fmtNum(Hv)}]`,
    dimX: `N = ${Tv}`,
    dimY: `C = ${fmtNum(Hv)}`,
    tokenAxis: 'x',
    stream: 'vision',
  })
  b.flow('image_input', 'focus', [], [img.id])
  b.flow('patch_embed', 'matmul', [{ dst: res0.id, a: img.id, b: wp.id }])
  b.flow('cls_pos_embed', 'map', [{ dst: res0.id, a: res0.id }])
  b.flow('vision_pre_norm', 'map', [{ dst: res0.id, a: res0.id }])
  b.arrow('a_img_res', [0, img.y - side / 2 - 0.2], [0, yE + 0.4], ACT_COLOR, ['patch_embed'])
  b.arrow('a_wp_res', [-WT / 2 - GAP_X + 0.2, yE - fH / 2], [-WT / 2 - 0.4, yE - fH / 2], WEIGHT_COLOR, ['patch_embed'])
  return { res0, bottom: yE - fH }
}

function buildVisionOutput(st: ColumnState, spec: ArchSpec, Tv: number, top: number, residIn: AtlasBlock, predictions: FlowPrediction[]) {
  const { b, WT } = st
  const v = spec.vision!
  const Hv = v.hidden_size
  const fH = featLen(Hv)
  const lnR = -WT / 2 - GAP_X
  const lnC = lnR - WT / 2
  const y = top - 3.2
  sectionHeader(b, 'vout_hdr', 'Vision output', v.head_type === 'classifier' ? `post-norm -> [CLS] -> ${fmtNum(v.num_labels ?? 1000)} class scores` : 'post-norm -> visual features', WT / 2 + 4, top + 0.4, ['vision_post_norm', 'vision_head'])
  const post = b.mk({
    id: 'v_post',
    name: `Post ${v.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'}`,
    desc: 'Final normalization of every patch vector after the last vision layer.',
    role: 'act',
    xc: lnC,
    w: WT,
    top: y,
    h: fH,
    cells: [Tv, Hv, 1],
    shape: `[${Tv}, ${fmtNum(Hv)}]`,
    dimX: `N = ${Tv}`,
    dimY: `C = ${fmtNum(Hv)}`,
    tokenAxis: 'x',
    stream: 'vision',
  })
  b.flow('vision_post_norm', 'map', [{ dst: post.id, a: residIn.id }])
  b.arrow('a_vres_post', [-WT * 0.22, y - fH * 0.3], [lnR + 0.3, y - fH * 0.3], ACT_COLOR, ['vision_post_norm'])
  b.stream('vs_final', residIn.y - residIn.dy / 2, y - fH * 0.3, WT * 0.38, ['vision_post_norm'])
  let bottom = y - fH
  if (spec.modality === 'vision') {
    const nl = v.num_labels ?? v.projection_dim ?? 1000
    const wh = b.mk({
      id: 'w_vhead',
      name: v.head_type === 'classifier' ? 'Classifier W_cls' : 'Head projection',
      desc: v.head_type === 'classifier' ? `Maps the [CLS] vector to ${fmtNum(nl)} class scores.` : `Projects pooled features to ${fmtNum(nl)} dims.`,
      role: 'weight',
      right: lnC - WT / 2 - GAP_X,
      w: featLen(nl),
      top: y,
      h: fH,
      cells: [nl, Hv, 1],
      shape: `[${fmtNum(Hv)}, ${fmtNum(nl)}]`,
      dimX: `K = ${fmtNum(nl)}`,
      dimY: `C = ${fmtNum(Hv)}`,
      stream: 'vision',
    })
    const logits = b.mk({
      id: 'v_logits',
      name: v.head_type === 'classifier' ? 'Class scores' : 'Image embedding',
      desc: 'One score per class (or one feature per output dim) for the whole image.',
      role: 'agg',
      right: wh.x + wh.dx / 2,
      w: featLen(nl),
      top: y - fH - GAP_Y,
      h: 1.4,
      cells: [nl, 1, 1],
      shape: `[${fmtNum(nl)}]`,
      dimX: `K = ${fmtNum(nl)}`,
      stream: 'vision',
    })
    const preds = b.mk({
      id: 'v_predictions',
      name: 'Top classes',
      desc: 'Highest-scoring classes (illustrative values; no weights are loaded in the browser).',
      role: 'io',
      render: 'predictions',
      left: WT / 2 + 4,
      w: 32,
      top: y - fH - GAP_Y + 2,
      h: (32 * (150 + Math.max(1, Math.min(5, predictions.length || 1)) * 104)) / 1000,
      d: 0.5,
      cells: [1, 1, 1],
      shape: 'top-k',
      stream: 'vision',
      predictions,
      label: null,
    })
    b.flow('vision_head', 'matmul', [{ dst: logits.id, a: post.id, b: wh.id }], [preds.id])
    b.arrow('a_wh', [wh.x, y - fH - 0.2], [wh.x, y - fH - GAP_Y + 0.4], WEIGHT_COLOR, ['vision_head'], 0.9)
    bottom = Math.min(logits.y - logits.dy / 2, preds.y - preds.dy / 2)
  }
  return { post, bottom }
}

function buildProjector(st: ColumnState, spec: ArchSpec, grid: VisionPatchGrid, Tv: number, top: number, visOut: AtlasBlock) {
  const { b, WT } = st
  const pr = spec.projector!
  const Nm = Math.max(1, grid.mergedTokens || Math.floor(Tv / Math.max(1, pr.spatial_merge_size ** 2)))
  const WTm = seqLen(Nm)
  const y = top - 3.2
  sectionHeader(
    b,
    'proj_hdr',
    'Projector: vision -> language space',
    `${Tv} patches -> ${Nm} image tokens of ${fmtNum(pr.out_dim)} (the text model\u2019s width)`,
    WT / 2 + 4,
    top + 0.4,
    ['projector_merger'],
  )
  const merged = b.mk({
    id: 'p_merged',
    name: pr.spatial_merge_size > 1 ? `${pr.spatial_merge_size}x${pr.spatial_merge_size} merged patches` : 'Selected patches',
    desc: pr.spatial_merge_size > 1 ? `Neighboring ${pr.spatial_merge_size}x${pr.spatial_merge_size} patches are concatenated into one vector, cutting the token count by ${pr.spatial_merge_size ** 2}x.` : 'Vision features handed to the projector.',
    role: 'adapter',
    xc: 0,
    w: WTm,
    top: y,
    h: featLen(pr.in_dim),
    cells: [Nm, pr.in_dim, 1],
    shape: `[${Nm}, ${fmtNum(pr.in_dim)}]`,
    dimX: `N' = ${Nm}`,
    dimY: `${fmtNum(pr.in_dim)}`,
    tokenAxis: 'x',
    stream: 'proj',
  })
  const yW = y - merged.dy - GAP_Y
  const wproj = b.mk({
    id: 'w_proj',
    name: pr.kind === 'linear' ? 'W_proj' : 'Projector MLP',
    desc: `Learned ${pr.kind === 'linear' ? 'linear layer' : '2-layer MLP'} mapping ${fmtNum(pr.in_dim)} -> ${fmtNum(pr.out_dim)} so image tokens live in the same space as word embeddings.`,
    role: 'weight',
    right: -WTm / 2 - GAP_X,
    w: featLen(pr.in_dim),
    top: yW,
    h: featLen(pr.out_dim),
    cells: [pr.in_dim, pr.out_dim, pr.kind === 'linear' ? 1 : 2],
    shape: `[${fmtNum(pr.in_dim)}, ${fmtNum(pr.out_dim)}]`,
    dimX: fmtNum(pr.in_dim),
    dimY: `C = ${fmtNum(pr.out_dim)}`,
    stream: 'proj',
  })
  const out = b.mk({
    id: 'p_out',
    name: 'Image tokens',
    desc: `${Nm} visual tokens, each a ${fmtNum(pr.out_dim)}-dim vector ready to sit next to the text tokens.`,
    role: 'adapter',
    xc: 0,
    w: WTm,
    top: yW,
    h: featLen(pr.out_dim),
    cells: [Nm, pr.out_dim, 1],
    shape: `[${Nm}, ${fmtNum(pr.out_dim)}]`,
    dimX: `N' = ${Nm}`,
    dimY: `C = ${fmtNum(pr.out_dim)}`,
    tokenAxis: 'x',
    stream: 'proj',
  })
  b.flow('projector_merger', 'map', [{ dst: merged.id, a: visOut.id }], [wproj.id, out.id])
  for (const k of ['proj_spatial_merge', 'proj_pixel_unshuffle', 'proj_avg_pool']) b.flow(k, 'map', [{ dst: merged.id, a: visOut.id }])
  for (const k of ['proj_mlp', 'proj_linear']) b.flow(k, 'matmul', [{ dst: out.id, a: merged.id, b: wproj.id }])
  b.arrow('a_vis_merge', [0, visOut.y - visOut.dy / 2 - 0.2], [0, y + 0.4], ACT_COLOR, ['projector_merger'])
  b.arrow('a_merge_out', [0, merged.y - merged.dy / 2 - 0.2], [0, yW + 0.4], ACT_COLOR, ['proj_mlp', 'proj_linear'])
  b.arrow('a_wproj_out', [-WTm / 2 - GAP_X + 0.2, out.y], [-WTm / 2 - 0.4, out.y], WEIGHT_COLOR, ['proj_mlp', 'proj_linear'])
  return { out, bottom: yW - out.dy }
}

/* ------------------------------------------------------------------------------------------------
 * Entry point
 * ---------------------------------------------------------------------------------------------- */

function shiftBlocks(b: AtlasBuilder, fromBlock: number, fromArrow: number, fromText: number, fromStream: number, dx: number, dy: number) {
  for (let i = fromBlock; i < b.blocks.length; i++) {
    b.blocks[i].x += dx
    b.blocks[i].y += dy
  }
  for (let i = fromArrow; i < b.arrows.length; i++) {
    const a = b.arrows[i]
    a.from = [a.from[0] + dx, a.from[1] + dy]
    a.to = [a.to[0] + dx, a.to[1] + dy]
  }
  for (let i = fromText; i < b.texts.length; i++) {
    b.texts[i].x += dx
    b.texts[i].y += dy
  }
  for (let i = fromStream; i < b.streams.length; i++) {
    b.streams[i].x += dx
    b.streams[i].top += dy
    b.streams[i].bottom += dy
  }
}

function blocksMinX(b: AtlasBuilder, from: number, to: number): number {
  let m = Infinity
  for (let i = from; i < to; i++) m = Math.min(m, b.blocks[i].x - b.blocks[i].dx / 2)
  return m
}

function blocksMaxX(b: AtlasBuilder, from: number, to: number): number {
  let m = -Infinity
  for (let i = from; i < to; i++) m = Math.max(m, b.blocks[i].x + b.blocks[i].dx / 2)
  return m
}

export function buildModelAtlas(spec: ArchSpec, opts: AtlasOptions): AtlasLayout {
  const b = new AtlasBuilder()
  const tokens = opts.tokens.length > 0 ? opts.tokens : [{ text: '<s>', tokenId: 1 }]
  const detailed = opts.preset >= 2
  const heroIds: string[] = []

  const hasVision = Boolean(spec.vision) && (spec.modality === 'vision' || spec.modality === 'vlm')
  let projOut: AtlasBlock | null = null
  let imageTokens = 0
  let columnLabels: string[] = tokens.map(t => t.text)
  let columnTokenIds: number[] = tokens.map(t => t.tokenId)

  if (hasVision && spec.vision) {
    const grid: VisionPatchGrid =
      opts.grid ?? {
        rows: 14,
        cols: 14,
        patchSize: spec.vision.patch_size ?? 16,
        numPatches: spec.vision.num_patches ?? 196,
        hasCls: spec.vision.has_cls_token,
        numRegisters: spec.vision.num_register_tokens,
        spatialMergeSize: spec.projector?.spatial_merge_size ?? 1,
        mergedTokens: spec.vision.num_patches ?? 196,
        totalVisionTokens: spec.vision.num_patches ?? 196,
        imageHeight: 224,
        imageWidth: 224,
        channels: spec.vision.num_channels || 3,
        temporalPatchSize: spec.vision.temporal_patch_size,
      }
    const Tv = Math.max(1, grid.numPatches + (grid.hasCls ? 1 : 0) + (grid.numRegisters || 0))
    const st: ColumnState = { b, WT: seqLen(Tv), tokenLabels: [], stream: 'vision' }
    const vinStart = b.blocks.length
    const vin = buildVisionInput(st, spec, grid, Tv, 0)
    b.section('vision_input', 'Image -> patches', `${grid.rows}x${grid.cols} patches -> ${Tv} x ${fmtNum(spec.vision.hidden_size)}`, b.blocks.slice(vinStart).map(x => x.id), '#6337b3')
    heroIds.push('image', 'w_patch', 'v_resid0')
    const baseCfg = visionLayerCfg(spec, Tv, opts)!
    const nL = Math.max(1, spec.vision.num_layers)
    const sel = Math.max(0, Math.min(nL - 1, opts.selectedVisionLayer))
    const stack = buildLayerStack(st, nL, sel, vin.bottom - GAP_Y, vin.res0, detailed, () => baseCfg, 'vision_global_encoder')
    if (spec.modality === 'vision') heroIds.push(...stack.openedIds.slice(0, 18))
    const voutStart = b.blocks.length
    const vout = buildVisionOutput(st, spec, Tv, stack.bottom - 1, stack.residOut, opts.visionPredictions ?? [])
    b.section('vision_output', 'Vision output', spec.modality === 'vision' ? 'post-norm + classifier' : 'post-norm features', b.blocks.slice(voutStart).filter(x => x.render === 'tensor').map(x => x.id), '#6337b3')
    if (spec.modality === 'vlm' && spec.projector && spec.fusion?.strategy !== 'cross_attention') {
      imageTokens = Math.max(1, grid.mergedTokens || 1)
    }
    if (spec.modality === 'vlm' && spec.projector) {
      const pjStart = b.blocks.length
      const pj = buildProjector(st, spec, grid, Tv, vout.bottom - GAP_Y, vout.post)
      b.section('projector', 'Projector', 'image features -> text space', b.blocks.slice(pjStart).map(x => x.id), '#a22e66')
      projOut = pj.out
    }
  }

  if (spec.modality !== 'vision') {
    const T = imageTokens + tokens.length
    const tiles = imageTokens > 0 ? [{ text: `<image> x${imageTokens}`, tokenId: spec.fusion?.image_token_index ?? 0 }, ...tokens] : tokens
    const spans = imageTokens > 0 ? [imageTokens, ...tokens.map(() => 1)] : tokens.map(() => 1)
    if (imageTokens > 0) {
      columnLabels = [...Array.from({ length: imageTokens }, (_, i) => `image ${i}`), ...tokens.map(t => t.text)]
      columnTokenIds = [...Array.from({ length: imageTokens }, () => spec.fusion?.image_token_index ?? 0), ...tokens.map(t => t.tokenId)]
    }
    const st: ColumnState = { b, WT: seqLen(T), tokenLabels: columnLabels, stream: 'text' }
    const startBlock = b.blocks.length
    const startArrow = b.arrows.length
    const startText = b.texts.length
    const startStream = b.streams.length
    const tinStart = b.blocks.length
    const tin = buildTextInput(st, spec, tiles, spans, T, 0, imageTokens)
    b.section('text_input', 'Input + embedding', `${T} tokens -> ${T} x ${fmtNum(spec.hidden_size)}`, b.blocks.slice(tinStart).map(x => x.id), '#17714f')
    heroIds.push('tokens_row', 'token_ids', 'w_embed', 'resid0')
    const nL = Math.max(1, spec.num_layers)
    const sel = Math.max(0, Math.min(nL - 1, opts.selectedLayer))
    const cfgFor = (l: number) => textLayerCfg(spec, T, l, opts, imageTokens)
    const stack = buildLayerStack(st, nL, sel, tin.bottom - GAP_Y, tin.res0, detailed, cfgFor, null)
    if (spec.modality !== 'vlm') heroIds.push(...stack.openedIds.slice(0, 18))
    const toutStart = b.blocks.length
    buildTextOutput(st, spec, T, stack.bottom - 1, stack.residOut, opts.predictions ?? [])
    b.section('text_output', 'Output head', `next-token scores over ${fmtNum(spec.vocab_size ?? 0)} words`, b.blocks.slice(toutStart).filter(x => x.render === 'tensor').map(x => x.id), '#9a5a0b')

    if (hasVision && projOut) {
      // Place the text column to the right of the vision column, starting where the projector ends.
      const visMaxX = blocksMaxX(b, 0, startBlock)
      const textMinX = blocksMinX(b, startBlock, b.blocks.length)
      const dx = visMaxX - textMinX + 26
      const dy = projOut.y - (b.blockById.get('resid0')!.y)
      shiftBlocks(b, startBlock, startArrow, startText, startStream, dx, dy)
      const r0 = b.blockById.get('resid0')!
      b.flow('mm_fusion', 'add', [{ dst: r0.id, a: projOut.id, b: 'token_ids' }])
      b.flow('cross_attention', 'map', [{ dst: r0.id, a: projOut.id }])
      b.arrow('a_proj_text', [projOut.x + projOut.dx / 2 + 0.3, projOut.y], [r0.x - r0.dx / 2 - featLen(spec.vocab_size ?? 32000) - GAP_X - 1.2, projOut.y], '#c24a84', ['mm_fusion', 'cross_attention', 'projector_merger'], 1.4)
      b.text({
        id: 'fusion_note',
        text: 'image tokens join the text sequence',
        x: projOut.x + projOut.dx / 2 + 2,
        y: projOut.y + 2.2,
        z: 0.6,
        size: 1.1,
        weight: 650,
        color: '#a22e66',
        stages: ['mm_fusion', 'cross_attention'],
      })
      heroIds.push('p_out', 'w_proj')
    }
  }

  // Stage membership per block.
  for (const [stage, f] of b.flows) {
    for (const id of f.focus) {
      const blk = b.blockById.get(id)
      if (blk && !blk.stages.includes(stage)) blk.stages.push(stage)
    }
  }

  const bounds = new THREE.Box3()
  for (const blk of b.blocks) {
    bounds.expandByPoint(new THREE.Vector3(blk.x - blk.dx / 2, blk.y - blk.dy / 2, blk.z - blk.dz / 2))
    bounds.expandByPoint(new THREE.Vector3(blk.x + blk.dx / 2, blk.y + blk.dy / 2, blk.z + blk.dz / 2))
  }
  for (const t of b.texts) bounds.expandByPoint(new THREE.Vector3(t.x + t.text.length * t.size * 0.42, t.y, t.z))

  const sections: AtlasSection[] = []
  for (const def of b.sectionDefs) {
    let top = -Infinity
    let bottom = Infinity
    let maxX = -Infinity
    for (const id of def.ids) {
      const blk = b.blockById.get(id)
      if (!blk) continue
      top = Math.max(top, blk.y + blk.dy / 2)
      bottom = Math.min(bottom, blk.y - blk.dy / 2)
      if (blk.render === 'tensor') maxX = Math.max(maxX, blk.x + blk.dx / 2)
    }
    if (!Number.isFinite(top) || !Number.isFinite(maxX)) continue
    sections.push({ id: def.id, title: def.title, subtitle: def.subtitle, x: maxX + 30, top, bottom, z: 0, color: def.color })
  }

  return {
    columnLabels,
    columnTokenIds,
    sections,
    blocks: b.blocks,
    blockById: b.blockById,
    flows: b.flows,
    arrows: b.arrows,
    texts: b.texts,
    streams: b.streams,
    bounds,
    heroIds: heroIds.filter(id => b.blockById.has(id)),
  }
}

/* ------------------------------------------------------------------------------------------------
 * Tensor shader
 * ---------------------------------------------------------------------------------------------- */

const VERT = /* glsl */ `
out vec2 vUv;
out vec3 vNormal;
void main() {
  vUv = uv;
  vNormal = normal;
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0);
}
`

const FRAG = /* glsl */ `
precision highp float;
in vec2 vUv;
in vec3 vNormal;
out vec4 fragColor;

uniform vec3 uColor;
uniform vec3 uDark;
uniform vec3 uPos;
uniform vec3 uNeg;
uniform vec3 uBg;
uniform vec3 uCells;
uniform float uSeed;
uniform float uHighlight;
uniform float uDim;
uniform float uFill;
uniform float uFillAxis;
uniform float uMask;
uniform float uMaskParam;
uniform vec4 uBandA;
uniform vec4 uBandB;
uniform vec3 uFocusCell;
uniform float uDetail;
uniform float uGhost;
uniform float uOpacity;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float lineAt(float coord, float cellsPerPx, float period) {
  float d = abs(fract(coord / period + 0.5) - 0.5) * period / max(cellsPerPx, 1e-5);
  return 1.0 - smoothstep(0.35, 1.15, d);
}

float bandMask(vec4 band, vec2 uv, vec2 cells, vec2 fw) {
  if (band.w <= 0.001) return 0.0;
  bool col = band.x < 0.5;
  float coord = col ? uv.x : 1.0 - uv.y;
  float n = col ? cells.x : cells.y;
  float cpp = col ? fw.x : fw.y;
  float target = floor(clamp(band.y, 0.0, 0.9999) * n) + 0.5;
  float d = abs(coord * n - target);
  float halfW = max(0.5, 1.6 * cpp);
  return (1.0 - smoothstep(halfW, halfW + cpp, d)) * band.w;
}

void main() {
  vec3 an = abs(vNormal);
  bool front = an.z > 0.5;
  bool topFace = an.y > 0.5;
  vec2 cells = topFace ? uCells.xz : (an.x > 0.5 ? uCells.zy : uCells.xy);
  cells = max(cells, vec2(1.0));
  vec2 cc = vUv * cells;
  vec2 fw = max(fwidth(cc), vec2(1e-5));
  float pxMin = 1.0 / max(fw.x, fw.y);

  float shade = topFace ? (vNormal.y > 0.0 ? 1.07 : 0.72) : (front ? (vNormal.z > 0.0 ? 1.0 : 0.78) : 0.84);
  vec3 col = mix(uDark, uColor, 0.8 + 0.2 * vUv.y) * shade;

  ivec2 ci = ivec2(floor(cc));
  if (((ci.x + ci.y) & 1) == 0) col *= mix(1.0, 0.95, smoothstep(3.0, 9.0, pxMin));

  // Per-cell signed value (illustrative).
  float val = hash12(vec2(ci) + vec2(uSeed * 17.0, uSeed * 5.3)) * 2.0 - 1.0;
  val = sign(val) * pow(abs(val), 1.4);

  // Each cell carries its own value: subtle light/dark shading once cells are a few pixels wide,
  // so tensors read as grids of numbers instead of flat slabs.
  float cellVis = smoothstep(2.5, 7.0, pxMin);
  col *= 1.0 + val * 0.13 * cellVis;

  // Raised-cell bevel: light top-left edge, dark bottom-right edge.
  vec2 fc = fract(cc);
  float bev = smoothstep(6.0, 14.0, pxMin);
  float edgeL = 1.0 - smoothstep(0.0, 0.12, fc.x);
  float edgeT = 1.0 - smoothstep(0.0, 0.12, 1.0 - fc.y);
  float edgeR = 1.0 - smoothstep(0.0, 0.12, 1.0 - fc.x);
  float edgeB = 1.0 - smoothstep(0.0, 0.12, fc.y);
  col *= 1.0 + bev * (0.09 * max(edgeL, edgeT) - 0.12 * max(edgeR, edgeB));
  vec2 f = fract(cc) - 0.5;
  float r = length(f);
  float aa = 0.8 / max(pxMin, 1.0);
  float dotMask = 1.0 - smoothstep(0.31 - aa, 0.31 + aa, r);
  float dotVis = uDetail * smoothstep(9.0, 20.0, pxMin);
  vec3 zeroC = mix(col, vec3(0.60, 0.63, 0.68), 0.45);
  vec3 valC = val >= 0.0 ? mix(zeroC, uPos, abs(val)) : mix(zeroC, uNeg, abs(val));
  col = mix(col, valC, dotMask * dotVis);

  // Attention masks (front face, exact per cell).
  if (uMask > 0.5 && front) {
    float qi = floor((1.0 - vUv.y) * cells.y);
    float kj = floor(vUv.x * cells.x);
    bool masked = false;
    if (uMask < 1.5) masked = kj > qi;
    else if (uMask < 2.5) masked = kj > qi || (qi - kj) >= uMaskParam;
    else if (uMask < 3.5) masked = floor(qi / max(uMaskParam, 1.0)) != floor(kj / max(uMaskParam, 1.0));
    else if (uMask < 4.5) masked = !(qi < uMaskParam && kj < uMaskParam) && kj > qi;
    if (masked) {
      float hatch = step(0.5, fract((vUv.x - vUv.y) * cells.x * 2.5));
      col = mix(vec3(0.89, 0.90, 0.93), vec3(0.80, 0.82, 0.86), hatch * smoothstep(4.0, 10.0, pxMin));
    }
  }

  // Progressive "being computed" fill: cells after the current front are not yet computed.
  if (uFill > -0.5 && (front || topFace)) {
    bool alongX = uFillAxis < 0.5;
    if (alongX || front) {
      float s = alongX ? vUv.x : 1.0 - vUv.y;
      float n = alongX ? cells.x : cells.y;
      float idx = floor(s * n);
      float cur = floor(clamp(uFill, 0.0, 0.9999) * n);
      if (idx > cur) col = mix(col, uBg * 0.96, 0.8);
      else if (idx == cur) col = mix(col, vec3(1.0, 0.97, 0.80), 0.42);
      else if (idx >= cur - 2.0) col = mix(col, vec3(1.0, 0.93, 0.62), 0.22 * (3.0 - (cur - idx)) / 3.0);
    }
  }

  // Dependency bands (the row / column feeding the current output cell).
  if (front) {
    float bA = bandMask(uBandA, vUv, cells, fw);
    float bB = bandMask(uBandB, vUv, cells, fw);
    float bm = max(bA, bB);
    col = mix(col, vec3(1.0, 0.84, 0.30), bm * 0.62);
  }

  // Grid hierarchy: 1 / 16 / 256 cells (256 lines in orange), each level fading in by pixel density.
  float vis1 = smoothstep(5.0, 11.0, pxMin);
  float g1 = max(lineAt(cc.x, fw.x, 1.0), lineAt(cc.y, fw.y, 1.0)) * vis1;
  float g16x = lineAt(cc.x, fw.x, 16.0) * step(16.5, cells.x) * smoothstep(2.5, 9.0, 16.0 / fw.x);
  float g16y = lineAt(cc.y, fw.y, 16.0) * step(16.5, cells.y) * smoothstep(2.5, 9.0, 16.0 / fw.y);
  float g256x = lineAt(cc.x, fw.x, 256.0) * step(256.5, cells.x) * smoothstep(2.0, 6.0, 256.0 / fw.x);
  float g256y = lineAt(cc.y, fw.y, 256.0) * step(256.5, cells.y) * smoothstep(2.0, 6.0, 256.0 / fw.y);
  col = mix(col, vec3(1.0), g1 * 0.24);
  col = mix(col, vec3(1.0), max(g16x, g16y) * 0.36);
  col = mix(col, vec3(1.0, 0.36, 0.06), max(g256x, g256y) * 0.85);

  // Focused output cell.
  if (uFocusCell.z > 0.0 && front) {
    vec2 tc = floor(clamp(vec2(uFocusCell.x, uFocusCell.y), 0.0, 0.9999) * cells) + 0.5;
    vec2 p = vec2(vUv.x, 1.0 - vUv.y) * cells;
    vec2 d = abs(p - tc);
    vec2 hw = max(vec2(0.5), 2.2 * fw);
    float m = (1.0 - smoothstep(hw.x, hw.x + fw.x, d.x)) * (1.0 - smoothstep(hw.y, hw.y + fw.y, d.y));
    float ring = m * (1.0 - (1.0 - smoothstep(hw.x * 0.55, hw.x * 0.55 + fw.x, d.x)) * (1.0 - smoothstep(hw.y * 0.55, hw.y * 0.55 + fw.y, d.y)));
    col = mix(col, vec3(1.0, 0.95, 0.70), m * uFocusCell.z);
    col = mix(col, vec3(0.85, 0.25, 0.02), ring * uFocusCell.z);
  }

  // Face border hairline.
  vec2 e = min(vUv, 1.0 - vUv) / max(fwidth(vUv), vec2(1e-5));
  float rim = 1.0 - smoothstep(0.5, 1.5, min(e.x, e.y));
  vec3 rimCol = mix(uDark * 0.5, vec3(0.95, 0.42, 0.04), uHighlight);
  col = mix(col, rimCol, rim * (0.75 + 0.25 * uHighlight));

  col = mix(col, col * 1.08 + vec3(0.05, 0.04, 0.0), uHighlight * 0.55);

  if (uGhost > 0.5) col = mix(col, uBg, 0.62);
  col = mix(col, uBg, clamp(uDim, 0.0, 0.85));

  fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), uOpacity);
}
`

export function createTensorMaterial(reg: ResourceRegistry, blk: AtlasBlock, detail: number): THREE.ShaderMaterial {
  const style = ATLAS_COLORS[blk.role]
  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: VERT,
    fragmentShader: FRAG,
    transparent: false,
    uniforms: {
      uColor: { value: new THREE.Color(style.base) },
      uDark: { value: new THREE.Color(style.dark) },
      uPos: { value: new THREE.Color(style.pos) },
      uNeg: { value: new THREE.Color(style.neg) },
      uBg: { value: new THREE.Color(STUDIO_BG) },
      uCells: { value: new THREE.Vector3(blk.cx, blk.cy, blk.cz) },
      uSeed: { value: blk.seed },
      uHighlight: { value: 0 },
      uDim: { value: 0 },
      uFill: { value: -1 },
      uFillAxis: { value: blk.tokenAxis === 'y' ? 1 : 0 },
      uMask: { value: blk.mask ?? 0 },
      uMaskParam: { value: blk.maskParam ?? 0 },
      uBandA: { value: new THREE.Vector4(0, 0, 0, 0) },
      uBandB: { value: new THREE.Vector4(0, 0, 0, 0) },
      uFocusCell: { value: new THREE.Vector3(0, 0, 0) },
      uDetail: { value: detail },
      uGhost: { value: blk.ghost ? 1 : 0 },
      uOpacity: { value: 1 },
    },
  })
  return reg.trackMat(mat)
}

/* ------------------------------------------------------------------------------------------------
 * Text, arrows and special renders
 * ---------------------------------------------------------------------------------------------- */

const SANS = 'Inter, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
const MONO = 'ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace'

function makeCanvas(w: number, h: number): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null
  const c = document.createElement('canvas')
  c.width = Math.max(2, Math.ceil(w))
  c.height = Math.max(2, Math.ceil(h))
  return c
}

function finishTexture(reg: ResourceRegistry, canvas: HTMLCanvasElement): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 8
  tex.generateMipmaps = true
  tex.minFilter = THREE.LinearMipmapLinearFilter
  tex.magFilter = THREE.LinearFilter
  return reg.trackTex(tex)
}

export interface TextPlaneOpts {
  height: number
  color?: string
  bg?: string | null
  border?: string | null
  weight?: number
  mono?: boolean
  align?: 'left' | 'center' | 'right'
}

/** A crisp canvas-rendered text label lying in the XY plane (faces +Z). */
export function createTextPlane(reg: ResourceRegistry, text: string, o: TextPlaneOpts): THREE.Mesh | null {
  const fontPx = 72
  const probe = makeCanvas(8, 8)
  const pctx = probe?.getContext('2d')
  if (!probe || !pctx) return null
  const font = `${o.weight ?? 600} ${fontPx}px ${o.mono ? MONO : SANS}`
  pctx.font = font
  const tw = Math.ceil(pctx.measureText(text).width)
  const padX = o.bg ? fontPx * 0.42 : fontPx * 0.08
  const cw = tw + padX * 2
  const ch = Math.round(fontPx * (o.bg ? 1.5 : 1.28))
  const canvas = makeCanvas(cw, ch)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  if (o.bg) {
    ctx.fillStyle = o.bg
    ctx.beginPath()
    ctx.roundRect(2, 2, canvas.width - 4, canvas.height - 4, fontPx * 0.26)
    ctx.fill()
    if (o.border) {
      ctx.strokeStyle = o.border
      ctx.lineWidth = 4
      ctx.stroke()
    }
  }
  ctx.font = font
  ctx.fillStyle = o.color ?? '#0f172a'
  ctx.textBaseline = 'middle'
  ctx.textAlign = 'left'
  ctx.fillText(text, padX, canvas.height / 2 + fontPx * 0.04)
  const tex = finishTexture(reg, canvas)
  const w = o.height * (canvas.width / canvas.height)
  const geo = reg.trackGeo(new THREE.PlaneGeometry(w, o.height))
  if (o.align === 'left' || o.align === undefined) geo.translate(w / 2, 0, 0)
  else if (o.align === 'right') geo.translate(-w / 2, 0, 0)
  const mat = reg.trackMat(
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, toneMapped: false }),
  )
  const mesh = new THREE.Mesh(geo, mat)
  mesh.userData.worldH = o.height
  mesh.userData.worldW = w
  mesh.renderOrder = 5
  return mesh
}

/** Name + shape tag (centered) placed above a tensor: [ name ] [1,024 x 128] */
export function createTagPlane(reg: ResourceRegistry, name: string, shape: string, bg: string, height: number): THREE.Mesh | null {
  const fontPx = 72
  const probe = makeCanvas(8, 8)?.getContext('2d')
  if (!probe) return null
  const nameFont = `700 ${fontPx}px ${SANS}`
  const shapeFont = `650 ${Math.round(fontPx * 0.78)}px ${MONO}`
  probe.font = nameFont
  const nw = Math.ceil(probe.measureText(name).width)
  probe.font = shapeFont
  const sw = shape ? Math.ceil(probe.measureText(shape).width) : 0
  const pad = fontPx * 0.42
  const gap = shape ? fontPx * 0.35 : 0
  const pillW = nw + pad * 2
  const cw = pillW + gap + (shape ? sw + pad * 1.4 : 0)
  const ch = Math.round(fontPx * 1.5)
  const canvas = makeCanvas(cw, ch)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  ctx.fillStyle = bg
  ctx.beginPath()
  ctx.roundRect(2, 2, pillW - 4, ch - 4, fontPx * 0.26)
  ctx.fill()
  ctx.font = nameFont
  ctx.fillStyle = '#ffffff'
  ctx.textBaseline = 'middle'
  ctx.fillText(name, pad, ch / 2 + fontPx * 0.04)
  if (shape) {
    ctx.fillStyle = 'rgba(255,255,255,0.94)'
    ctx.beginPath()
    ctx.roundRect(pillW + gap - 2, 6, sw + pad * 1.4, ch - 12, fontPx * 0.22)
    ctx.fill()
    ctx.strokeStyle = bg
    ctx.lineWidth = 4
    ctx.stroke()
    ctx.font = shapeFont
    ctx.fillStyle = '#1e293b'
    ctx.fillText(shape, pillW + gap + pad * 0.7 - 2, ch / 2 + fontPx * 0.04)
  }
  const tex = finishTexture(reg, canvas)
  const w = height * (canvas.width / canvas.height)
  const geo = reg.trackGeo(new THREE.PlaneGeometry(w, height))
  const mat = reg.trackMat(new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, toneMapped: false }))
  const mesh = new THREE.Mesh(geo, mat)
  mesh.userData.worldH = height
  mesh.renderOrder = 5
  return mesh
}

/** Chunky translucent flow arrow lying in the XY plane (bbycroft style). */
export function createArrowMesh(reg: ResourceRegistry, a: AtlasArrow): THREE.Mesh {
  const dx = a.to[0] - a.from[0]
  const dy = a.to[1] - a.from[1]
  const len = Math.max(0.6, Math.hypot(dx, dy))
  const w = a.width
  const headLen = Math.min(len * 0.55, w * 1.5)
  const shaft = len - headLen
  const shape = new THREE.Shape()
  shape.moveTo(0, -w * 0.28)
  shape.lineTo(shaft, -w * 0.28)
  shape.lineTo(shaft, -w * 0.75)
  shape.lineTo(len, 0)
  shape.lineTo(shaft, w * 0.75)
  shape.lineTo(shaft, w * 0.28)
  shape.lineTo(0, w * 0.28)
  shape.closePath()
  const geo = reg.trackGeo(new THREE.ShapeGeometry(shape))
  const mat = reg.trackMat(
    new THREE.MeshBasicMaterial({ color: a.color, transparent: true, opacity: 0.42, depthWrite: false, side: THREE.DoubleSide, toneMapped: false }),
  )
  const mesh = new THREE.Mesh(geo, mat)
  mesh.position.set(a.from[0], a.from[1], a.z)
  mesh.rotation.z = Math.atan2(dy, dx)
  mesh.renderOrder = 3
  return mesh
}

export function createTokenRowTexture(reg: ResourceRegistry, tokens: Array<{ text: string; tokenId: number }>): THREE.Texture | null {
  const cellW = 220
  const n = Math.max(1, tokens.length)
  const canvas = makeCanvas(cellW * n, 264)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  tokens.forEach((t, i) => {
    const x = i * cellW
    ctx.fillStyle = i % 2 === 0 ? '#f8fafc' : '#eef2f7'
    ctx.fillRect(x, 0, cellW, canvas.height)
    ctx.strokeStyle = '#94a3b8'
    ctx.lineWidth = 3
    ctx.strokeRect(x + 1.5, 1.5, cellW - 3, canvas.height - 3)
    const label = t.text.replace(/\s/g, '\u00b7') || '\u2205'
    let size = 96
    ctx.font = `700 ${size}px ${SANS}`
    while (ctx.measureText(label).width > cellW - 24 && size > 30) {
      size -= 6
      ctx.font = `700 ${size}px ${SANS}`
    }
    ctx.fillStyle = '#0f172a'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(label, x + cellW / 2, 100)
    ctx.font = `600 44px ${MONO}`
    ctx.fillStyle = '#0369a1'
    ctx.fillText(String(t.tokenId), x + cellW / 2, 205)
  })
  return finishTexture(reg, canvas)
}

export function createPredictionsTexture(reg: ResourceRegistry, preds: FlowPrediction[], title: string): THREE.Texture | null {
  const list = preds.slice(0, 5)
  const rows = Math.max(1, list.length)
  const canvas = makeCanvas(1000, 150 + rows * 104)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  ctx.fillStyle = '#ffffff'
  ctx.beginPath()
  ctx.roundRect(3, 3, canvas.width - 6, canvas.height - 6, 28)
  ctx.fill()
  ctx.strokeStyle = '#334155'
  ctx.lineWidth = 5
  ctx.stroke()
  ctx.fillStyle = '#0f172a'
  ctx.font = `750 56px ${SANS}`
  ctx.textBaseline = 'middle'
  ctx.fillText(title, 40, 72)
  const maxP = Math.max(0.01, ...list.map(p => p.prob))
  list.forEach((p, i) => {
    const y = 150 + i * 104
    ctx.fillStyle = i === 0 ? '#dcfce7' : '#f1f5f9'
    ctx.fillRect(320, y + 12, 600 * (p.prob / maxP), 66)
    ctx.fillStyle = i === 0 ? '#15803d' : '#334155'
    ctx.font = `700 52px ${SANS}`
    ctx.fillText(p.label.length > 10 ? `${p.label.slice(0, 9)}..` : p.label, 40, y + 46)
    ctx.font = `650 44px ${MONO}`
    ctx.fillStyle = '#0f172a'
    ctx.fillText(`${(p.prob * 100).toFixed(1)}%`, 336, y + 46)
  })
  ctx.font = `500 30px ${SANS}`
  ctx.fillStyle = '#94a3b8'
  ctx.fillText('illustrative values', 40, canvas.height - 26)
  return finishTexture(reg, canvas)
}

export function createImageTexture(reg: ResourceRegistry, rows: number, cols: number): THREE.Texture | null {
  const S = 768
  const canvas = makeCanvas(S, S)
  const ctx = canvas?.getContext('2d')
  if (!canvas || !ctx) return null
  const sky = ctx.createLinearGradient(0, 0, 0, S)
  sky.addColorStop(0, '#7dd3fc')
  sky.addColorStop(0.55, '#e0f2fe')
  sky.addColorStop(1, '#fef3c7')
  ctx.fillStyle = sky
  ctx.fillRect(0, 0, S, S)
  ctx.fillStyle = '#fbbf24'
  ctx.beginPath()
  ctx.arc(S * 0.72, S * 0.24, S * 0.09, 0, Math.PI * 2)
  ctx.fill()
  const hill = (color: string, pts: Array<[number, number]>) => {
    ctx.fillStyle = color
    ctx.beginPath()
    ctx.moveTo(0, S)
    for (const [x, y] of pts) ctx.lineTo(x * S, y * S)
    ctx.lineTo(S, S)
    ctx.closePath()
    ctx.fill()
  }
  hill('#64748b', [[0, 0.62], [0.22, 0.4], [0.38, 0.55], [0.55, 0.33], [0.78, 0.58], [1, 0.48]])
  hill('#16a34a', [[0, 0.78], [0.3, 0.68], [0.6, 0.76], [1, 0.66]])
  hill('#15803d', [[0, 0.9], [0.4, 0.84], [0.75, 0.9], [1, 0.86]])
  const r = Math.max(1, rows)
  const c = Math.max(1, cols)
  const step = Math.max(1, Math.ceil(Math.max(r, c) / 32))
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.55)'
  ctx.lineWidth = 2
  ctx.beginPath()
  for (let i = 0; i <= r; i += step) {
    ctx.moveTo(0, (i / r) * S)
    ctx.lineTo(S, (i / r) * S)
  }
  for (let j = 0; j <= c; j += step) {
    ctx.moveTo((j / c) * S, 0)
    ctx.lineTo((j / c) * S, S)
  }
  ctx.stroke()
  ctx.strokeStyle = '#7c3aed'
  ctx.lineWidth = 8
  ctx.strokeRect(4, 4, S - 8, S - 8)
  return finishTexture(reg, canvas)
}

/** World-space dimension bracket (|---- label ----|) along the top edge (x) or left edge (y). */
export function createDimCallout(reg: ResourceRegistry, blk: AtlasBlock, axis: 'x' | 'y', text: string, color: string): THREE.Group | null {
  const g = new THREE.Group()
  const z = blk.z + blk.dz / 2 + 0.05
  const label = createTextPlane(reg, text, { height: 0.95, color, bg: 'rgba(255,255,255,0.92)', weight: 700, mono: true, align: 'center' })
  if (!label) return null
  const pts: THREE.Vector3[] = []
  const tick = 0.45
  if (axis === 'x') {
    const y = blk.y + blk.dy / 2 + 0.95
    const x0 = blk.x - blk.dx / 2
    const x1 = blk.x + blk.dx / 2
    pts.push(new THREE.Vector3(x0, y, z), new THREE.Vector3(x1, y, z))
    pts.push(new THREE.Vector3(x0, y - tick, z), new THREE.Vector3(x0, y + tick, z))
    pts.push(new THREE.Vector3(x1, y - tick, z), new THREE.Vector3(x1, y + tick, z))
    label.position.set(blk.x, y, z + 0.02)
  } else {
    const x = blk.x - blk.dx / 2 - 0.95
    const y0 = blk.y - blk.dy / 2
    const y1 = blk.y + blk.dy / 2
    pts.push(new THREE.Vector3(x, y0, z), new THREE.Vector3(x, y1, z))
    pts.push(new THREE.Vector3(x - tick, y0, z), new THREE.Vector3(x + tick, y0, z))
    pts.push(new THREE.Vector3(x - tick, y1, z), new THREE.Vector3(x + tick, y1, z))
    label.position.set(x, blk.y, z + 0.02)
    label.rotation.z = Math.PI / 2
  }
  const geo = reg.trackGeo(new THREE.BufferGeometry().setFromPoints(pts))
  const mat = reg.trackMat(new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95, depthWrite: false }))
  const lines = new THREE.LineSegments(geo, mat)
  lines.renderOrder = 6
  label.renderOrder = 7
  g.add(lines, label)
  return g
}

/** Point on the front face of a block for normalized (u, vTop) coordinates. */
export function frontPoint(blk: AtlasBlock, u: number, vTop: number, out: THREE.Vector3): THREE.Vector3 {
  return out.set(blk.x - blk.dx / 2 + u * blk.dx, blk.y + blk.dy / 2 - vTop * blk.dy, blk.z + blk.dz / 2 + 0.04)
}

/** Number of tokens represented along a block's token axis (1 when it has none). */
export function tokenCount(blk: AtlasBlock): number {
  if (blk.tokenAxis === 'x') return blk.cx
  if (blk.tokenAxis === 'y') return blk.cy
  return Math.max(1, blk.cx)
}
