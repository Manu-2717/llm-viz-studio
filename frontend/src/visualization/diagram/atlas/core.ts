import type { Box3 } from 'three'
import type { DetailPreset } from '../../../engine/semantic/types'
import type { FlowMoeRouting, FlowPrediction, VisionPatchGrid } from '../../../engine/semantic/flowSimulation'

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
  weight: { base: '#527bee', dark: '#2646a4', pos: '#e3e8ff', neg: '#1c2566', tag: '#3346ad', label: 'Weights (learned)' },
  act: { base: '#23bf98', dark: '#067660', pos: '#e2fbef', neg: '#0b3a2a', tag: '#17714f', label: 'Activations (per token)' },
  agg: { base: '#ffb447', dark: '#bf6a13', pos: '#fff3da', neg: '#5f3305', tag: '#9a5a0b', label: 'Norm / Softmax' },
  vision: { base: '#9d78df', dark: '#7a55c2', pos: '#f1eaff', neg: '#2b0f5c', tag: '#6337b3', label: 'Vision input' },
  adapter: { base: '#e36ea3', dark: '#c24a84', pos: '#ffe6f2', neg: '#540b30', tag: '#a22e66', label: 'Projector' },
  io: { base: '#a3b0c2', dark: '#748297', pos: '#f8fafc', neg: '#1e293b', tag: '#334155', label: 'Tokens / IO' },
}

export const STUDIO_BG = '#f5f7fb'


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
  /** Optional architecture note (e.g. 'Sliding W=1,024', 'Full Attn') shown in layer-stack readouts. */
  meta?: string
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

/**
 * How a step animates. `cascade` walks its pairs one after another (layer by layer): finished pairs
 * stay filled, the current one sweeps token by token, later ones wait.
 */
export type FlowKind = 'matmul' | 'map' | 'add' | 'attn' | 'context' | 'lookup' | 'focus' | 'cascade' | (string & {})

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
  blockIds: string[]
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
  bounds: Box3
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
  depth?: 'compact' | 'standard' | 'expanded'
}

/* ------------------------------------------------------------------------------------------------
 * Dimension compression (world units)
 * ---------------------------------------------------------------------------------------------- */

export const TOKEN_CELL = 1.3
export const SHEET = 2.4
export const GAP_X = 3.4
export const GAP_Y = 3.8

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

/** Number of tokens represented along a block's token axis (1 when it has none). */
export function tokenCount(blk: AtlasBlock): number {
  if (blk.tokenAxis === 'x') return blk.cx
  if (blk.tokenAxis === 'y') return blk.cy
  return Math.max(1, blk.cx)
}

/* ------------------------------------------------------------------------------------------------
 * Builder
 * ---------------------------------------------------------------------------------------------- */

export interface BlockArgs {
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
  meta?: string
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

export class AtlasBuilder {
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
      meta: a.meta,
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

export function labelSizeFor(w: number, h: number): number {
  return Math.max(0.62, Math.min(1.35, Math.min(w, h) * 0.13 + 0.5))
}

export const ACT_COLOR = '#2f9e78'
export const WEIGHT_COLOR = '#5568d6'
export const AGG_COLOR = '#d0912f'


/* ------------------------------------------------------------------------------------------------
 * Column pieces
 * ---------------------------------------------------------------------------------------------- */

export interface ColumnState {
  b: AtlasBuilder
  WT: number
  tokenLabels: string[]
  stream: 'text' | 'vision'
}

export function sectionHeader(b: AtlasBuilder, id: string, title: string, subtitle: string | null, x: number, y: number, stages: string[]): void {
  b.text({ id: `${id}_h`, text: title, x, y, z: 0.5, size: 1.9, weight: 750, color: '#1e293b', stages })
  if (subtitle) {
    b.text({ id: `${id}_s`, text: subtitle, x, y: y - 2.0, z: 0.5, size: 1.05, weight: 500, color: '#64748b', stages })
  }
}

