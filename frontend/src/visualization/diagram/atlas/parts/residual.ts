import { ACT_COLOR, GAP_Y, WEIGHT_COLOR, featLen, fmtNum, type AtlasBlock } from '../core'
import type { LayerCtx } from './context'

/** W_O: concatenated head outputs projected back to the residual width. */
export function buildMixerOutput(ctx: LayerCtx, vouts: AtlasBlock[], bandBottom: number): { attnOut: AtlasBlock; y: number } {
  const { b, cfg, T, H, WT, sk, stream, layer, p, fH, lnC, lnL, vecR, tokenDim, chanDim } = ctx
  const yO = bandBottom - GAP_Y
  const wo = b.mk({
    id: `${p}wo`,
    name: 'W_O',
    desc: cfg.delta ? 'Projects the gated recurrent output back to the residual width.' : `Concatenates the ${cfg.nh} head outputs (${fmtNum(cfg.nh * cfg.dh)} numbers per token) and projects them back to the ${fmtNum(H)}-dim residual stream.`,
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
    name: cfg.delta ? 'DeltaNet output' : 'Attention output',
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
  b.flow(sk('o_proj'), 'matmul', [{ dst: attnOut.id, a: vouts[vouts.length - 1].id, b: wo.id }], vouts.map(vv => vv.id))
  b.flow(sk('attention'), 'focus', [], [wo.id, attnOut.id])
  b.arrow(`${p}a_wo`, [vecR + 0.2, yO - fH / 2], [lnL - 0.4, yO - fH / 2], WEIGHT_COLOR, [sk('o_proj')])
  if (vouts.length) {
    const v0 = vouts[vouts.length - 1]
    b.arrow(`${p}a_vout_wo`, [v0.x, v0.y - v0.dy / 2 - 0.2], [v0.x, yO + 0.5], ACT_COLOR, [sk('o_proj')], 0.9)
  }
  if (cfg.normMode === 'sandwich' || cfg.normMode === 'post') {
    const normStage = sk(cfg.normMode === 'post' ? 'norm_1' : 'post_attn_norm')
    const postNorm = b.mk({
      id: `${p}post_attn_ln`,
      name: `Post-Attn ${cfg.normName}`,
      desc: 'Rescales the attention output before adding it back to the residual stream.',
      role: 'agg',
      xc: lnC,
      w: WT,
      top: yO - fH - GAP_Y * 0.55,
      h: fH * 0.72,
      cells: [T, H, 1],
      shape: `[${T}, ${fmtNum(H)}]`,
      dimX: tokenDim,
      dimY: chanDim,
      tokenAxis: 'x',
      stream,
      layer,
      label: `Post-Attn Norm`,
      labelSize: 0.68,
    })
    b.flow(normStage, 'map', [{ dst: postNorm.id, a: attnOut.id }])
    b.arrow(`${p}a_ao_pan`, [lnC, yO - fH - 0.15], [lnC, postNorm.y + postNorm.dy / 2 + 0.15], ACT_COLOR, [normStage], 0.9)
    return { attnOut: postNorm, y: postNorm.y + postNorm.dy / 2 }
  }
  b.flow(sk('post_attn_norm'), 'map', [{ dst: attnOut.id, a: attnOut.id }])
  return { attnOut, y: yO }
}

/**
 * x = x + branch: a new residual-stream tensor on the center column, the arrow from the branch, the
 * stream segment from the previous residual tensor and the "+" marker.
 */
export function buildResidualAdd(
  ctx: LayerCtx,
  opts: {
    id: 'res1' | 'res2'
    stage: string
    name: string
    desc: string
    residIn: AtlasBlock
    branches: AtlasBlock[]
    top: number
    /** y of the horizontal arrow from the branch into the stream. */
    arrowY: number
  },
): AtlasBlock {
  const { b, T, H, WT, stream, layer, p, fH, lnR, tokenDim, chanDim } = ctx
  const { residIn, branches, top } = opts
  const res = b.mk({
    id: `${p}${opts.id}`,
    name: opts.name,
    desc: opts.desc,
    role: 'act',
    xc: 0,
    w: WT,
    top,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: tokenDim,
    dimY: chanDim,
    tokenAxis: 'x',
    stream,
    layer,
  })
  b.flow(opts.stage, 'add', branches.map(br => ({ dst: res.id, a: residIn.id, b: br.id })))
  const n = opts.id === 'res1' ? '1' : '2'
  b.arrow(`${p}a_${n === '1' ? 'ao' : 'mo'}_res`, [lnR + 0.2, opts.arrowY], [-WT / 2 - 0.4, opts.arrowY], ACT_COLOR, [opts.stage])
  b.stream(`${p}s${n}`, residIn.y - residIn.dy / 2, top, WT * 0.38, [opts.stage])
  b.text({ id: `${p}plus${n}`, text: '+', x: 0, y: top + 1.6, z: 0.6, size: 2.2, weight: 800, color: '#17714f', align: 'center', stages: [opts.stage] })
  return res
}
