import { ACT_COLOR, GAP_X, GAP_Y, WEIGHT_COLOR, fmtNum, type AtlasBlock, type FlowPair } from '../core'
import type { FfnResult, LayerCtx } from './context'

/** Dense MLP: gated (W_gate, W_up, act(gate) * up, W_down) or classic (W_fc1, act, W_fc2). */
export function buildDenseFfn(ctx: LayerCtx, ln2: AtlasBlock, top: number): FfnResult {
  const { b, WT, T, H, sk, stream, p, fH, fI, lnL, lnC, tokenDim, chanDim, layer, cfg } = ctx
  const y2 = top
  const mlpR = ctx.lnL - GAP_X
  let mlpOut: AtlasBlock
  let downTop: number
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
  return { out: mlpOut }
}
