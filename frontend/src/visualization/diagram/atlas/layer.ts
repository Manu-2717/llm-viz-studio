import { GAP_X, GAP_Y, MASK, featLen, fmtNum, type AtlasBlock, type ColumnState, type FlowPair } from './core'
import type { LayerCfg } from './layerConfig'
import { resolveFfn, resolveMixer, resolveTopology } from './plugins'
import { makeLayerCtx } from './parts/context'
import { buildLayerHeader, buildNormPart } from './parts/norm'
import { buildMixerOutput } from './parts/residual'
import { buildTable } from './parts/ngram'
import './builtins'

/**
 * One opened layer, assembled from plugins: Norm 1 -> token mixer -> W_O, then the topology plugin
 * wires the residual adds, the second norm (if any) and the FFN plugin.
 */
export function buildDetailedLayer(
  st: ColumnState,
  cfg: LayerCfg,
  layer: number,
  numLayers: number,
  top: number,
  residIn: AtlasBlock,
): { bottom: number; residOut: AtlasBlock } {
  const ctx = makeLayerCtx(st, cfg, layer, numLayers, top)
  const mixer = resolveMixer(cfg)
  const ffn = resolveFfn(cfg)
  const topology = resolveTopology(cfg)
  buildLayerHeader(ctx, mixer.label(cfg), ffn.label(cfg))
  const input = cfg.table ? buildTable(ctx, cfg.table, residIn, top - 3.2) : { block: residIn, bottom: top - 3.2 }
  const norm1 = buildNormPart(ctx, 1, input.block, input.bottom)
  const mix = mixer.build(ctx, norm1.ln, norm1.y)
  const { attnOut, y } = buildMixerOutput(ctx, mix.outputs, mix.bottom)
  return topology.build({ ctx, residIn: input.block, norm1, mixOut: attnOut, mixY: y, ffn })
}

export function buildCondensedLayer(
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
  const attnMeta = cfg.table ? 'N-gram table + ' + (cfg.delta ? 'DeltaNet' : 'attention') : cfg.delta ? 'Gated DeltaNet' : cfg.indexBudget ? 'Indexed GQA' : cfg.slidingWindow
    ? `Sliding W=${fmtNum(cfg.slidingWindow)}`
    : cfg.layerType === 'full_attention'
      ? 'Full Attn'
      : cfg.mask === MASK.windowed
        ? 'Windowed Attn'
        : undefined
  const normMeta = cfg.normMode === 'sandwich' ? '4-Norm Sandwich' : cfg.topology === 'parallel' ? 'Parallel' : undefined
  const layerMeta = [attnMeta, cfg.skipRope ? 'NoPE' : undefined, cfg.moe ? `MoE Top-${cfg.moe.k}` : undefined, normMeta].filter(Boolean).join(' · ') || undefined
  const res = b.mk({
    id: `${p}res`,
    name: `Residual after ${stream === 'vision' ? 'vision ' : ''}layer ${layer}`,
    desc: `Residual stream after layer ${layer}${layerMeta ? ` (${layerMeta})` : ''}.`,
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
    meta: layerMeta,
    label: null,
    condensed: true,
  })
  const attn = b.mk({
    id: `${p}attn`,
    name: `Layer ${layer} ${cfg.delta ? 'Gated DeltaNet' : 'attention'}`,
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
    shape: cfg.delta ? `${cfg.delta.valueHeads} recurrent heads` : cfg.hasAttention ? `${cfg.nh} heads x [${fmtNum(H)}, ${cfg.dh}] x 4` : `[${fmtNum(H)}, ${fmtNum(H)}]`,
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
    text: `${stream === 'vision' ? 'Vision layer' : 'Layer'} ${layer}${attnMeta ? ` · ${attnMeta}` : ''}`,
    x: WT / 2 + 1.4,
    y: top - h / 2 + 0.55,
    z: 0.5,
    size: 1.1,
    weight: 650,
    color: attnMeta === 'Full Attn' ? '#0369a1' : '#475569',
  })
  b.stream(`${p}s`, residIn.y - residIn.dy / 2, top, WT * 0.38, [])
  if (isSelectedOverview) {
    const keys = cfg.delta ? ['norm_1', 'attention', 'delta_qkv', 'delta_conv', 'delta_state', 'delta_gate', 'o_proj'] : ['norm_1', 'attention', 'qkv_proj', 'qk_norm', ...(cfg.rope === 'none' ? [] : ['rope']), 'attn_scores_softmax', 'attn_context', 'o_proj', 'post_attn_norm']
    if (cfg.table) keys.push('ngram_table', 'ple_update')
    for (const k of keys) b.flow(sk(k), 'map', [{ dst: res.id, a: residIn.id }], [attn.id])
    const mk2 = ['norm_2', 'ffn_or_moe', 'moe_router', 'moe_experts', 'ffn_gate_up', 'ffn_fc1', 'ffn_activation', 'ffn_down', 'ffn_fc2', 'post_ffn_norm']
    for (const k of mk2) b.flow(sk(k), 'map', [{ dst: res.id, a: residIn.id }], [mlp.id])
    b.flow(sk('residual_1'), 'add', [{ dst: res.id, a: residIn.id }], [attn.id])
    b.flow(sk('residual_2'), 'add', [{ dst: res.id, a: residIn.id }], [mlp.id])
  }
  return { bottom: top - h, residOut: res }
}

export function buildLayerStack(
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
  const beforePairs: FlowPair[] = []
  const afterPairs: FlowPair[] = []
  for (let l = 0; l < numLayers; l++) {
    const before = b.blocks.length
    if (l === selected && detailed) {
      y -= 2.4
      const r = buildDetailedLayer(st, cfgForLayer(l), l, numLayers, y, res)
      y = r.bottom - GAP_Y - 1.6
      res = r.residOut
      for (let i = before; i < b.blocks.length; i++) opened.push(b.blocks[i].id)
    } else {
      const cfgL = cfgForLayer(l)
      const r = buildCondensedLayer(st, cfgL, l, y, res, l === selected && !detailed)
      if (l !== selected) {
        const pair: FlowPair = { dst: r.residOut.id, a: res.id, b: `${cfgL.prefix}C${l}_attn` }
        ;(l < selected ? beforePairs : afterPairs).push(pair)
      }
      y = r.bottom - 1.5
      res = r.residOut
      for (let i = before; i < b.blocks.length; i++) {
        if (l === selected) opened.push(b.blocks[i].id)
        else condensedIds.push(b.blocks[i].id)
      }
    }
  }
  if (globalStage) b.flow(globalStage, 'focus', [], condensedIds)
  // Layer-by-layer steps for the layers that are not opened (see insertLayerStackStages).
  const stackKey = (where: 'before' | 'after') => `${st.stream === 'vision' ? 'vision_' : ''}layer_stack_${where}`
  const mlpOf = (pp: FlowPair) => pp.b!.replace(/_attn$/, '_mlp')
  if (beforePairs.length) b.flow(stackKey('before'), 'cascade', beforePairs, beforePairs.map(mlpOf))
  if (afterPairs.length) b.flow(stackKey('after'), 'cascade', afterPairs, afterPairs.map(mlpOf))
  const word = st.stream === 'vision' ? 'Vision layer' : 'Layer'
  const cfg = cfgForLayer(selected)
  const summary = [
    cfg.delta ? `${cfg.delta.keyHeads} K · ${cfg.delta.valueHeads} V heads` : cfg.indexBudget ? `Index budget ${fmtNum(cfg.indexBudget)}` : cfg.slidingWindow ? `Window ${fmtNum(cfg.slidingWindow)}` : cfg.hasAttention ? `${cfg.nh} heads` : 'Token mixer',
    cfg.rope === 'mrope' ? 'M-RoPE' : cfg.rope === 'rope' ? 'RoPE' : cfg.skipRope ? 'NoPE' : '',
    cfg.qkNorm ? 'QK-Norm' : '',
  ].filter(Boolean).join(' · ')
  const before = condensedIds.filter(id => (b.blockById.get(id)?.layer ?? 0) < selected)
  const after = condensedIds.filter(id => (b.blockById.get(id)?.layer ?? 0) > selected)
  if (before.length) b.section(`${st.stream}_stack_before`, selected === 1 ? `${word} 0` : `${word}s 0-${selected - 1}`, 'Before selected layer', before)
  // Sequential layers have a natural camera boundary at the first residual add.
  const tableEnd = opened.indexOf(`${cfg.prefix}L${selected}_ple_update`) + 1
  if (tableEnd && cfg.table) {
    b.section('text_ngram', `Layer ${selected} · N-gram table`, `${fmtNum(cfg.table.rows)} × ${cfg.table.width} · ${cfg.table.shards} shards`, opened.slice(0, tableEnd), '#7652ba')
  }
  const split = opened.indexOf(`${cfg.prefix}L${selected}_res1`) + 1
  if (split > 0 && split < opened.length) {
    const mixer = cfg.delta ? 'Gated DeltaNet' : cfg.indexBudget ? 'Indexed GQA' : cfg.hasAttention ? 'Attention' : 'Mixer'
    b.section(`${st.stream}_opened`, `${word} ${selected} · ${mixer}`, summary, opened.slice(tableEnd, split), '#0369a1')
    const ffn = cfg.moe ? `Top-${cfg.moe.k} of ${cfg.moe.E} experts` : `${fmtNum(cfg.H)} → ${fmtNum(cfg.I)} → ${fmtNum(cfg.H)}`
    b.section(`${st.stream}_ffn`, `${word} ${selected} · ${cfg.moe ? 'MoE' : 'MLP'}`, ffn, opened.slice(split), '#17714f')
  } else {
    b.section(`${st.stream}_opened`, `${word} ${selected}`, summary, opened, '#0369a1')
  }
  if (after.length) b.section(`${st.stream}_stack_after`, `${word}s ${selected + 1}-${numLayers - 1}`, 'After selected layer', after)
  return { bottom: y, residOut: res, openedIds: opened }
}

