import { ACT_COLOR, fmtNum, sectionHeader, type AtlasBlock } from '../core'
import type { LayerCtx } from './context'

/** "Layer N of M (opened)" header with a one-line summary of the layer recipe. */
export function buildLayerHeader(ctx: LayerCtx, mixerLabel: string, ffnLabel: string): void {
  const { b, cfg, sk, stream, layer, numLayers, p, headerX } = ctx
  const layerWord = stream === 'vision' ? 'Vision layer' : 'Layer'
  const normTag =
    cfg.normMode === 'sandwich'
      ? `4-norm sandwich (${cfg.normName})`
      : cfg.normMode === 'post'
        ? `Post-${cfg.normName}`
        : cfg.normName
  const attnTag = cfg.indexBudget ? `Indexed GQA, budget ${cfg.indexBudget}` : cfg.slidingWindow ? `${mixerLabel}, W=${fmtNum(cfg.slidingWindow)}` : cfg.layerType === 'full_attention' ? `${mixerLabel}, full` : mixerLabel
  const topo = cfg.topology === 'parallel' ? ' (attention and MLP in parallel)' : ''
  sectionHeader(
    b,
    `${p}hdr`,
    `${layerWord} ${layer} of ${numLayers}  (opened)`,
    cfg.normMode === 'post'
      ? `${attnTag} -> ${normTag} -> ${ffnLabel} -> ${normTag}`
      : `${normTag} -> ${attnTag} -> ${ffnLabel}${topo}`,
    headerX,
    ctx.topY + 0.4,
    [sk('attention'), sk('norm_1')],
  )
}

export interface NormResult {
  ln: AtlasBlock
  /** Top of the normalized tensor: the branch that reads it starts here. */
  y: number
}

/**
 * Pre-norm: per-token statistics (RMS, or mean and std) and the normalized copy of the stream that
 * feeds a sub-layer. `which` = 1 feeds the token mixer, 2 feeds the MLP.
 */
export function buildNormPart(ctx: LayerCtx, which: 1 | 2, input: AtlasBlock, top: number): NormResult {
  const { b, cfg, T, H, WT, sk, stream, layer, p, fH, lnC, lnR, tokenDim, chanDim } = ctx
  // Post-norm branches consume the residual directly. Their outputs are normalized below.
  if (cfg.normMode === 'post') return { ln: input, y: top }
  let y = top
  const agg = b.mk({
    id: `${p}ln${which}_agg`,
    name: cfg.isRms ? 'RMS' : 'mean, std',
    desc:
      which === 1
        ? cfg.isRms
          ? 'Root-mean-square of each token vector, used to rescale it to unit size.'
          : 'Mean and standard deviation of each token vector.'
        : 'Per-token normalization statistics for the MLP branch.',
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
  y -= agg.dy + 1.6
  const ln = b.mk({
    id: `${p}ln${which}`,
    name: cfg.streams ? `Mix ${cfg.streams} streams` : `${cfg.normName} ${which}`,
    desc:
      which === 1
        ? `Each token column is normalized (divided by its ${cfg.isRms ? 'RMS' : 'std after subtracting the mean'}) and scaled by a learned gain vector, so ${cfg.hasAttention ? 'attention' : 'the token mixer'} sees well-conditioned inputs.`
        : 'Normalized copy of the residual stream that feeds the MLP.',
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
  const stage = sk(which === 1 ? 'norm_1' : 'norm_2')
  b.flow(stage, 'map', [{ dst: agg.id, a: input.id }, { dst: ln.id, a: input.id, b: agg.id }])
  b.arrow(`${p}a_res_ln${which}`, [-WT * 0.22, ln.y + fH * 0.25], [lnR + 0.3, ln.y + fH * 0.25], ACT_COLOR, [stage])
  return { ln, y }
}
