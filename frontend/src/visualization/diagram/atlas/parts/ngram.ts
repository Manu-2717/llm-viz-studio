import type { NgramTable } from '../../../../engine/spec'
import { ACT_COLOR, GAP_X, GAP_Y, fmtNum, type AtlasBlock } from '../core'
import type { LayerCtx } from './context'

/** Token IDs address the table. Only the gated injection reads the residual stream. */
export function buildTable(ctx: LayerCtx, t: NgramTable, input: AtlasBlock, top: number) {
  const { b, p, sk, layer, stream, WT, T, H, cfg, lnR } = ctx
  const streams = cfg.streams ?? 1
  const heads = (t.order - 1) * t.headsPerOrder
  const split = t.rows % t.shards === 0 ? t.shards : 1
  const lookup = sk('ngram_table')
  const inject = sk('ple_update')
  const table = b.mk({
    id: p + 'ngram_table', name: 'N-gram table', role: 'weight', stream, layer,
    desc: `Hash token IDs for orders 2–${t.order} into ${t.headsPerOrder} heads per order. ${fmtNum(t.rows * t.width)} parameters across ${t.shards} shards.`,
    right: lnR - WT - GAP_X, top, w: 24, h: 30, d: 8,
    cells: [t.width, t.rows / split, split], shape: `[${fmtNum(t.rows)}, ${t.width}]`,
    dimX: 'features', dimY: 'rows per shard',
  })
  const rows = b.mk({
    id: p + 'ngram_rows', name: 'Gather', role: 'act', stream, layer,
    desc: `Concatenate ${heads} rows of width ${t.width} per token.`,
    right: lnR, top, w: WT, h: 13, cells: [T, heads * t.width, 1],
    tokenAxis: 'x', shape: `[${T}, ${fmtNum(heads * t.width)}]`,
  })
  const gated = b.mk({
    id: p + 'ple_gate', name: 'Gate + Conv', role: 'agg', stream, layer,
    desc: `Gate shared values per stream and add a causal depthwise convolution with kernel ${t.kernel} and dilation ${t.order}.`,
    right: lnR, top: top - 17, w: WT, h: 13, cells: [T, H, streams],
    tokenAxis: 'x', shape: `[${T}, ${streams}, ${fmtNum(H)}]`,
  })
  const block = b.mk({
    id: p + 'ple_update', name: 'Residual + PLE', role: 'act', stream, layer,
    desc: 'Add the gated n-gram update to each residual stream before the attention hyper-connection.',
    xc: 0, top: top - 17, w: WT, h: 13, cells: [T, H, streams],
    tokenAxis: 'x', shape: gated.shape,
  })
  b.flow(lookup, 'focus', [], [table.id, rows.id])
  b.flow(inject, 'map', [{ dst: gated.id, a: rows.id, b: input.id }, { dst: block.id, a: input.id, b: gated.id }])
  b.stream(p + 'ple_stream', input.y - input.dy / 2, top - 17, WT * 0.38, [inject])
  b.arrow(p + 'lookup', [table.x + table.dx / 2, rows.y], [lnR - WT, rows.y], ACT_COLOR, [lookup])
  b.arrow(p + 'gate', [rows.x, top - 13], [rows.x, top - 17], ACT_COLOR, [inject])
  b.arrow(p + 'inject', [lnR, gated.y], [-WT / 2, gated.y], ACT_COLOR, [inject])
  return { block, bottom: top - 30 - GAP_Y }
}
