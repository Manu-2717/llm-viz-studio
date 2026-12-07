import { GAP_X, GAP_Y, featLen, fmtNum, type AtlasBlock } from '../core'
import type { FfnResult, LayerCtx } from './context'

/** Mixture of Experts: router, expert scores, the routed experts (idle ones ghosted), shared experts. */
export function buildMoeFfn(ctx: LayerCtx, ln2: AtlasBlock, top: number): FfnResult {
  const { b, WT, T, H, sk, stream, p, fH, lnC, tokenDim, chanDim, layer, cfg } = ctx
  const y2 = top
  const mlpR = ctx.lnL - GAP_X
  const mlpStages = [sk('ffn_or_moe')]
  let mlpOut: AtlasBlock
  let downTop: number
  const moeCfg = cfg.moe!
  const E = moeCfg.E
  const fE = featLen(E)
  const router = b.mk({
    id: `${p}router`,
    name: 'Router W_r',
    desc: `Scores all ${E} experts for each token. Only the top ${moeCfg.k} are used.`,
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
    desc: `Router softmax over ${E} experts for each token; the ${moeCfg.k} highest win.`,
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
  const active = new Set<number>((moeCfg.routing?.activeExperts ?? []).slice(0, moeCfg.k))
  if (active.size === 0) for (let i = 0; i < moeCfg.k; i++) active.add(i)
  const shown: number[] = [...active].sort((a, c) => a - c)
  for (let e = 0; shown.length < Math.min(E, 6) && e < E; e++) if (!active.has(e)) shown.push(e)
  shown.sort((a, c) => a - c)
  const fIm = featLen(moeCfg.I)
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
        ? `Expert ${e} was selected by the router for this token; it is a full ${cfg.gated ? 'gated ' : ''}MLP of width ${fmtNum(moeCfg.I)}.`
        : `Expert ${e} is idle for this token (not in the top ${moeCfg.k}). Its weights still exist but are skipped.`,
      role: 'weight',
      right: expR + ox,
      w: fIm,
      top: expTop,
      h: fH,
      z: oz,
      cells: [moeCfg.I, H, cfg.gated ? 3 : 2],
      shape: `[${fmtNum(moeCfg.I)}, ${fmtNum(H)}] x ${cfg.gated ? 3 : 2}`,
      dimX: `I = ${fmtNum(moeCfg.I)}`,
      dimY: chanDim,
      stream,
      layer,
      ghost: !on,
    })
    expertIds.push(ex.id)
  })
  if (moeCfg.shared > 0) {
    const sh = b.mk({
      id: `${p}shared_expert`,
      name: `Shared expert${moeCfg.shared > 1 ? `s x${moeCfg.shared}` : ''}`,
      desc: 'Always-on expert that every token passes through in addition to the routed experts.',
      role: 'weight',
      right: mlpR,
      w: fIm,
      top: logits.y - logits.dy / 2 - GAP_Y,
      h: fH * 0.6,
      cells: [moeCfg.I, H, 1],
      shape: `[${fmtNum(moeCfg.I)}, ${fmtNum(H)}]`,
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
  return { out: mlpOut }
}
