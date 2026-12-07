import { GAP_X, featLen, fmtNum, type AtlasBuilder, type ColumnState } from '../core'
import type { LayerCfg } from '../layerConfig'

/** Everything a layer part needs: the builder, the layer config and the shared column geometry. */
export interface LayerCtx {
  st: ColumnState
  b: AtlasBuilder
  WT: number
  cfg: LayerCfg
  layer: number
  numLayers: number
  /** Top y of the layer band. */
  topY: number
  T: number
  H: number
  sk: (name: string) => string
  stream: 'text' | 'vision'
  prefix: string
  /** Id prefix for every block of this layer. */
  p: string
  fH: number
  fDh: number
  fI: number
  /** Column x positions, right to left: residual stream (0), norm column, vector column, weights. */
  lnR: number
  lnL: number
  lnC: number
  vecR: number
  vecL: number
  wR: number
  headerX: number
  tokenDim: string
  chanDim: string
}

export function makeLayerCtx(st: ColumnState, cfg: LayerCfg, layer: number, numLayers: number, topY: number): LayerCtx {
  const { b, WT } = st
  const lnR = -WT / 2 - GAP_X
  const lnL = lnR - WT
  const vecR = lnL - GAP_X
  const vecL = vecR - WT
  return {
    st,
    b,
    WT,
    cfg,
    layer,
    numLayers,
    topY,
    T: cfg.T,
    H: cfg.H,
    sk: cfg.sk,
    stream: cfg.stream,
    prefix: cfg.prefix,
    p: `${cfg.prefix}L${layer}_`,
    fH: featLen(cfg.H),
    fDh: featLen(cfg.dh),
    fI: featLen(cfg.I),
    lnR,
    lnL,
    lnC: (lnR + lnL) / 2,
    vecR,
    vecL,
    wR: vecL - GAP_X,
    headerX: WT / 2 + 4,
    tokenDim: `T = ${cfg.T}`,
    chanDim: `C = ${fmtNum(cfg.H)}`,
  }
}

/** What a token mixer (attention or otherwise) hands to the output projection. */
export interface MixerResult {
  /** Per-head (or single) outputs, last one is the front-most. */
  outputs: import('../core').AtlasBlock[]
  /** Lowest y used by the mixer band. */
  bottom: number
}

export interface FfnResult {
  out: import('../core').AtlasBlock
}
