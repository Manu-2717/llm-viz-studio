import { deltaSteps } from '../../../../engine/semantic/delta'
import { ACT_COLOR, GAP_Y, featLen, fmtNum, type AtlasBlock } from '../core'
import type { LayerCtx, MixerResult } from './context'

/** One state matrix per value head, shared across sequence positions. */
export function buildDelta(ctx: LayerCtx, input: AtlasBlock, top: number): MixerResult {
  const { b, cfg, H, T, WT, p, vecR, stream, layer, sk } = ctx
  const d = cfg.delta!
  const steps = deltaSteps(d, H)
  const projected = steps[0].width
  const weights = b.mk({
    id: p + 'w_delta_qkv', name: 'W_QKV', desc: steps[0].subtitle, role: 'weight',
    right: vecR - WT - GAP_Y, w: featLen(H), top, h: featLen(projected),
    cells: [H, projected, 1], shape: `[${fmtNum(projected)}, ${fmtNum(H)}]`, stream, layer,
  })
  let y = top
  let prev = input
  // The standard output projection builder consumes the final gated activation.
  for (const step of steps.slice(0, -1)) {
    const state = step.id === 'delta_state'
    const qkv = step.id === 'delta_qkv'
    const block = b.mk({
      id: p + step.id, name: step.title, desc: step.subtitle, role: state ? 'agg' : 'act',
      right: vecR, w: state ? featLen(d.valueDim) : WT, top: y,
      h: featLen(state ? d.keyDim : step.width), d: state ? 6 : undefined,
      cells: state ? [d.valueDim, d.keyDim, d.valueHeads] : [T, step.width, 1],
      shape: state ? `[${d.valueHeads}, ${d.keyDim}, ${d.valueDim}]` : `[${T}, ${fmtNum(step.width)}]`,
      tokenAxis: state ? undefined : 'x', stream, layer,
    })
    b.flow(sk(step.id), qkv ? 'matmul' : 'map', [{ dst: block.id, a: prev.id, b: qkv ? weights.id : undefined }])
    b.flow(sk('attention'), 'focus', [], [block.id, weights.id])
    if (!qkv) b.arrow(p + 'to_' + step.id, [prev.x, prev.y - prev.dy / 2], [block.x, y], ACT_COLOR, [sk(step.id)])
    prev = block
    y -= block.dy + GAP_Y
  }
  return { outputs: [prev], bottom: y + GAP_Y }
}
