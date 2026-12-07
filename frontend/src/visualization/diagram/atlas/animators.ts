import type { Vector3 } from 'three'
import type { ArchSpec } from '../../../engine/spec'
import { MASK, tokenCount, type AtlasBlock, type AtlasFlow, type FlowKind, type FlowPair } from './core'

/* ------------------------------------------------------------------------------------------------
 * Modular 3D Flow Animator Registry
 *
 * Each step in the 3D Tour declares a `FlowKind` ('matmul', 'attn', 'context', 'lookup', 'add',
 * 'map', 'cascade', 'focus', or any custom kind added by an architecture plugin). Registering an
 * animator decouples how a step animates in Scene3DCanvas from the WebGL render loop itself.
 * ---------------------------------------------------------------------------------------------- */

export interface AnimatorBlockHandle {
  blk: AtlasBlock
  /** Mark progressive compute fill along the block's token axis [0, 1]. */
  setFill: (fill: number) => void
  /** Highlight a single column (axis=0) or row (axis=1) band in slot A or B. */
  setBand: (slot: 'A' | 'B', axis: 0 | 1, pos: number, weight?: number) => void
  /** Highlight the currently computed cell (normalized u, vTop) on the front face. */
  setFocusCell: (u: number, vTop: number, weight?: number) => void
  /** Compute world-space coordinates on the block's front face into `out` (returns `out`). */
  frontPoint: (u: number, vTop: number, out: Vector3) => Vector3
}

export interface FlowAnimatorContext {
  flow: AtlasFlow
  /** Overall normalized stage progress in [0, 1). */
  progress: number
  /** Sub-step progress inside sequential (`cascade`) flows in [0, 1). */
  subProgress: number
  /** Currently active pair index in a sequential (`cascade`) flow; -1 otherwise. */
  activeIndex: number
  /** Pairs already completed in a sequential (`cascade`) flow. */
  completedPairs: FlowPair[]
  /** Active pair(s) driving this frame. */
  activePairs: FlowPair[]
  /** Human-readable token identifier for token index `t`. */
  tokenLabel: (blk: AtlasBlock, t: number) => string
  /** Token IDs along the sequence axis (for embedding lookup visualization). */
  columnTokenIds: number[]
  /** Lookup a runtime block handle by ID. */
  block: (id: string | undefined) => AnimatorBlockHandle | undefined
  /** Emit an animated thread between two front-face world points. */
  addThread: (a: Vector3, b: Vector3, phase: number) => void
  /** Pre-allocated scratch vectors owned by the frame loop. */
  tmpA: Vector3
  tmpB: Vector3
  tmpC: Vector3
}

export interface FlowAnimatorResult {
  readout: string
}

export interface FlowAnimatorPlugin {
  id: string
  kind: FlowKind
  matches?: (flow: AtlasFlow, spec?: ArchSpec) => boolean
  /** True when `pairs` run sequentially one after another (layer cascades) instead of simultaneously. */
  isSequential?: boolean
  animate: (ctx: FlowAnimatorContext) => FlowAnimatorResult
}

const ANIMATORS: FlowAnimatorPlugin[] = []

export function registerFlowAnimator(plugin: FlowAnimatorPlugin): void {
  const i = ANIMATORS.findIndex(x => x.id === plugin.id)
  if (i >= 0) ANIMATORS[i] = plugin
  else ANIMATORS.unshift(plugin)
}

export function resolveFlowAnimator(flow: AtlasFlow, spec?: ArchSpec): FlowAnimatorPlugin {
  const found = ANIMATORS.find(a => a.kind === flow.kind && (!a.matches || a.matches(flow, spec)))
  return found ?? focusAnimator
}

export function listRegisteredFlowAnimatorIds(): string[] {
  return ANIMATORS.map(a => a.id)
}

/* ------------------------------------------------------------------------------------------------
 * Shared helpers
 * ---------------------------------------------------------------------------------------------- */

function isCausalMask(mask: number | undefined): boolean {
  return mask === MASK.causal || mask === MASK.sliding || mask === MASK.prefix
}

function bandForToken(
  handle: AnimatorBlockHandle | undefined,
  tokenIdx: number,
  slot: 'A' | 'B',
  out: Vector3,
): Vector3 | null {
  if (!handle || !handle.blk.tokenAxis) return null
  const n = tokenCount(handle.blk)
  const pos = (Math.min(n - 1, tokenIdx) + 0.5) / n
  const axis: 0 | 1 = handle.blk.tokenAxis === 'x' ? 0 : 1
  handle.setBand(slot, axis, pos, 1)
  return axis === 0 ? handle.frontPoint(pos, 0.5, out) : handle.frontPoint(0.5, pos, out)
}

interface PairStepState {
  d: AnimatorBlockHandle
  A: AnimatorBlockHandle | undefined
  B: AnimatorBlockHandle | undefined
  Tn: number
  t: number
  tPos: number
  q: number
  feat: number
  outFeat: number
  drawThreads: boolean
  firstPair: boolean
}

function runSimultaneousPairs(
  ctx: FlowAnimatorContext,
  handler: (s: PairStepState) => string | undefined,
): FlowAnimatorResult {
  let readout = ''
  let pairCount = 0
  for (const p of ctx.activePairs) {
    const d = ctx.block(p.dst)
    if (!d) continue
    pairCount += 1
    if (pairCount > 10) break
    const Tn = tokenCount(d.blk)
    const prog = ctx.progress * Tn
    const t = Math.min(Tn - 1, Math.floor(prog))
    const q = prog - t
    const tPos = (t + 0.5) / Tn
    d.setFill(tPos)
    const outFeat = d.blk.tokenAxis === 'y' ? d.blk.cx : d.blk.cy
    const feat = Math.min(outFeat - 1, Math.floor(q * outFeat))
    const r = handler({
      d,
      A: ctx.block(p.a),
      B: ctx.block(p.b),
      Tn,
      t,
      tPos,
      q,
      feat,
      outFeat,
      drawThreads: pairCount <= 3,
      firstPair: pairCount === 1,
    })
    if (pairCount === 1 && r) readout = r
  }
  return { readout }
}

/* ------------------------------------------------------------------------------------------------
 * Built-in animators (registered lowest-priority first; later registrations take precedence)
 * ---------------------------------------------------------------------------------------------- */

const focusAnimator: FlowAnimatorPlugin = {
  id: 'builtin-focus',
  kind: 'focus',
  animate: () => ({ readout: '' }),
}

const mapAnimator: FlowAnimatorPlugin = {
  id: 'builtin-map',
  kind: 'map',
  animate: ctx =>
    runSimultaneousPairs(ctx, ({ d, A, B, Tn, t, tPos, q, drawThreads, firstPair }) => {
      const center = d.blk.tokenAxis === 'y'
        ? d.frontPoint(0.5, tPos, ctx.tmpB)
        : d.frontPoint(tPos, 0.5, ctx.tmpB)
      const pa = bandForToken(A, t, 'A', ctx.tmpA)
      const pb = bandForToken(B, t, 'B', ctx.tmpC)
      if (drawThreads && pa && A !== d) ctx.addThread(pa, center, q)
      if (drawThreads && pb && B !== d) ctx.addThread(pb, center, (q + 0.5) % 1)
      if (!firstPair) return undefined
      return `${d.blk.name}: token ${ctx.tokenLabel(d.blk, t)} (${t + 1} of ${Tn})`
    }),
}

const addAnimator: FlowAnimatorPlugin = {
  id: 'builtin-add',
  kind: 'add',
  animate: ctx =>
    runSimultaneousPairs(ctx, ({ d, A, B, t, tPos, q, drawThreads, firstPair }) => {
      const center = d.blk.tokenAxis === 'y'
        ? d.frontPoint(0.5, tPos, ctx.tmpB)
        : d.frontPoint(tPos, 0.5, ctx.tmpB)
      const pa = bandForToken(A, t, 'A', ctx.tmpA)
      const pb = bandForToken(B, t, 'B', ctx.tmpC)
      if (drawThreads && pa && A !== d) ctx.addThread(pa, center, q)
      if (drawThreads && pb && B !== d) ctx.addThread(pb, center, (q + 0.5) % 1)
      if (!firstPair) return undefined
      const tl = ctx.tokenLabel(d.blk, t)
      return `${d.blk.name}[${tl}] = ${A?.blk.name ?? 'x'}[${tl}] + ${B?.blk.name ?? 'f(x)'}[${tl}]`
    }),
}

const matmulAnimator: FlowAnimatorPlugin = {
  id: 'builtin-matmul',
  kind: 'matmul',
  animate: ctx =>
    runSimultaneousPairs(ctx, ({ d, A, B, t, tPos, q, feat, drawThreads, firstPair }) => {
      const cellU = d.blk.tokenAxis === 'y' ? q : tPos
      const cellV = d.blk.tokenAxis === 'y' ? tPos : q
      d.setFocusCell(cellU, cellV, 1)
      d.frontPoint(cellU, cellV, ctx.tmpB)
      const pa = bandForToken(A, t, 'A', ctx.tmpA)
      if (!pa && A && A.blk.render !== 'tensor') A.frontPoint(0.5, 0.5, ctx.tmpA)
      if (drawThreads && A) ctx.addThread(pa ?? ctx.tmpA, ctx.tmpB, (q * 3) % 1)
      if (B) {
        const axis: 0 | 1 = d.blk.tokenAxis === 'y' ? 0 : 1
        B.setBand('B', axis, q, 1)
        const pb = axis === 0 ? B.frontPoint(q, 0.5, ctx.tmpC) : B.frontPoint(0.5, q, ctx.tmpC)
        if (drawThreads) ctx.addThread(pb, ctx.tmpB, (q * 3 + 0.5) % 1)
      }
      if (!firstPair) return undefined
      const tl = ctx.tokenLabel(d.blk, t)
      const kA = A ? (A.blk.tokenAxis === 'y' ? A.blk.cx : A.blk.cy) : 0
      const kB = B ? (d.blk.tokenAxis === 'y' ? d.blk.cy : d.blk.cx) : 0
      const K = kB || kA
      const aName = kB && kA && kB !== kA ? `concat(${Math.round(kB / kA)} heads)` : (A?.blk.name ?? 'x')
      return `${d.blk.name}[${tl}, ${feat}] = sum over ${K.toLocaleString('en-US')} of ${aName} x ${B?.blk.name ?? 'W'}`
    }),
}

const attnAnimator: FlowAnimatorPlugin = {
  id: 'builtin-attn',
  kind: 'attn',
  animate: ctx =>
    runSimultaneousPairs(ctx, ({ d, A, B, Tn, t, tPos, q, drawThreads, firstPair }) => {
      const causal = isCausalMask(d.blk.mask)
      const j = Math.min(Tn - 1, Math.floor(q * (causal ? t + 1 : Tn)))
      const ju = (j + 0.5) / Tn
      d.setFocusCell(ju, tPos, 1)
      d.frontPoint(ju, tPos, ctx.tmpB)
      const pa = bandForToken(A, t, 'A', ctx.tmpA)
      const pb = bandForToken(B, j, 'B', ctx.tmpC)
      if (drawThreads && pa) ctx.addThread(pa, ctx.tmpB, q)
      if (drawThreads && pb) ctx.addThread(pb, ctx.tmpB, (q + 0.5) % 1)
      if (!firstPair) return undefined
      const tl = ctx.tokenLabel(d.blk, t)
      return `score[query ${tl}, key ${ctx.tokenLabel(d.blk, j)}] = Q . K / sqrt(d)${causal ? `   (future keys after ${tl} masked)` : ''}`
    }),
}

const contextAnimator: FlowAnimatorPlugin = {
  id: 'builtin-context',
  kind: 'context',
  animate: ctx =>
    runSimultaneousPairs(ctx, ({ d, A, B, Tn, t, tPos, q, drawThreads, firstPair }) => {
      const causal = isCausalMask(A?.blk.mask)
      const j = Math.min(Tn - 1, Math.floor(q * (causal ? t + 1 : Tn)))
      d.setFocusCell(tPos, q, 1)
      d.frontPoint(tPos, q, ctx.tmpB)
      const pa = bandForToken(A, t, 'A', ctx.tmpA)
      const pb = bandForToken(B, j, 'B', ctx.tmpC)
      if (drawThreads && pa) ctx.addThread(pa, ctx.tmpB, q)
      if (drawThreads && pb) ctx.addThread(pb, ctx.tmpB, (q + 0.5) % 1)
      if (!firstPair) return undefined
      const tl = ctx.tokenLabel(d.blk, t)
      return `out[${tl}] += p[${tl}, ${ctx.tokenLabel(d.blk, j)}] x V[${ctx.tokenLabel(d.blk, j)}]`
    }),
}

const lookupAnimator: FlowAnimatorPlugin = {
  id: 'builtin-lookup',
  kind: 'lookup',
  animate: ctx =>
    runSimultaneousPairs(ctx, ({ d, A, B, t, tPos, q, drawThreads, firstPair }) => {
      d.frontPoint(tPos, 0.5, ctx.tmpB)
      const pa = bandForToken(A, t, 'A', ctx.tmpA)
      if (drawThreads && pa) ctx.addThread(pa, ctx.tmpB, q)
      const tokId = ctx.columnTokenIds[t]
      if (B) {
        const pos = tokId != null ? Math.min(0.9999, (Math.abs(tokId) % B.blk.cx) / B.blk.cx) : 0.5
        B.setBand('B', 0, pos, 1)
        if (drawThreads) ctx.addThread(B.frontPoint(pos, 0.5, ctx.tmpC), ctx.tmpB, (q + 0.5) % 1)
      }
      if (!firstPair) return undefined
      return `${d.blk.name}[${ctx.tokenLabel(d.blk, t)}] = row ${tokId ?? '?'} of ${B?.blk.name ?? 'W_E'}`
    }),
}

const cascadeAnimator: FlowAnimatorPlugin = {
  id: 'builtin-cascade',
  kind: 'cascade',
  isSequential: true,
  animate: ctx => {
    for (const donePair of ctx.completedPairs) {
      const doneDst = ctx.block(donePair.dst)
      doneDst?.setFill(1)
    }
    const cur = ctx.activePairs[0]
    if (!cur) return { readout: '' }
    const d = ctx.block(cur.dst)
    if (!d) return { readout: '' }
    const Tn = tokenCount(d.blk)
    const t = Math.min(Tn - 1, Math.floor(ctx.subProgress * Tn))
    const tPos = (t + 0.5) / Tn
    d.setFill(tPos)
    const center = d.frontPoint(tPos, 0.5, ctx.tmpB)
    const A = ctx.block(cur.a)
    if (A) {
      const pa = bandForToken(A, t, 'A', ctx.tmpA)
      if (pa) ctx.addThread(pa, center, ctx.subProgress)
    }
    const B = ctx.block(cur.b)
    if (B) {
      ctx.addThread(B.frontPoint(0.5, 0.5, ctx.tmpC), center, (ctx.subProgress + 0.5) % 1)
    }
    const word = d.blk.stream === 'vision' ? 'Vision layer' : 'Layer'
    const nPairs = ctx.flow.pairs.length
    const metaTag = d.blk.meta ? ` [${d.blk.meta}]` : ''
    return {
      readout: `${word} ${d.blk.layer ?? ctx.activeIndex}${metaTag} (${ctx.activeIndex + 1} of ${nPairs}, token ${ctx.tokenLabel(d.blk, t)})`,
    }
  },
}

registerFlowAnimator(focusAnimator)
registerFlowAnimator(mapAnimator)
registerFlowAnimator(addAnimator)
registerFlowAnimator(matmulAnimator)
registerFlowAnimator(attnAnimator)
registerFlowAnimator(contextAnimator)
registerFlowAnimator(lookupAnimator)
registerFlowAnimator(cascadeAnimator)
