import { ACT_COLOR, GAP_Y, fmtNum, sectionHeader, type AtlasBlock } from './core'
import type { TopologyArgs, TopologyPlugin } from './plugins'
import { buildNormPart } from './parts/norm'
import { buildResidualAdd } from './parts/residual'

function ffnHeader(args: TopologyArgs, top: number): void {
  const { ctx, ffn } = args
  const d = ffn.describe(ctx.cfg)
  sectionHeader(ctx.b, `${ctx.p}mlp_hdr`, d.title, d.subtitle, ctx.headerX, top + 0.6, [ctx.sk('ffn_or_moe')])
}

/**
 * x = x + Mixer(Norm1(x)); x = x + FFN(Norm2(x)). Covers pre-norm, post-norm and sandwich norm: the
 * extra post-sub-layer norms are animated on the branch outputs (post_attn_norm / post_ffn_norm).
 */
export const sequentialTopology: TopologyPlugin = {
  id: 'sequential',
  matches: () => true,
  build(args) {
    const { ctx, residIn, mixOut, mixY, ffn } = args
    const { b, cfg, sk, stream, layer, fH, WT, lnC, T, H, tokenDim, chanDim, p } = ctx
    const mixH = mixOut.dy
    const res1 = buildResidualAdd(ctx, {
      id: 'res1',
      stage: sk('residual_1'),
      name: 'Residual + attention',
      desc: 'The residual stream after adding the attention output: the attention branch joins the skip connection. Every layer reads from and writes to this stream.',
      residIn,
      branches: [mixOut],
      top: mixY,
      arrowY: mixOut.y,
    })
    const n2 = buildNormPart(ctx, 2, res1, mixY - mixH - GAP_Y)
    ffnHeader(args, n2.y)
    const { out: mlpOut } = ffn.build(ctx, n2.ln, n2.y)
    let branchOut = mlpOut
    if (cfg.normMode === 'sandwich' || cfg.normMode === 'post') {
      const normStage = sk(cfg.normMode === 'post' ? 'norm_2' : 'post_ffn_norm')
      const postFfn = b.mk({
        id: `${p}post_ffn_ln`,
        name: `Post-FFN ${cfg.normName}`,
        desc: 'Rescales the MLP output before adding it back to the residual stream.',
        role: 'agg',
        xc: lnC,
        w: WT,
        top: mlpOut.y - mlpOut.dy / 2 - GAP_Y * 0.55,
        h: fH * 0.72,
        cells: [T, H, 1],
        shape: `[${T}, ${fmtNum(H)}]`,
        dimX: tokenDim,
        dimY: chanDim,
        tokenAxis: 'x',
        stream,
        layer,
        label: 'Post-FFN Norm',
        labelSize: 0.68,
      })
      b.flow(normStage, 'map', [{ dst: postFfn.id, a: mlpOut.id }])
      b.arrow(`${p}a_mo_pfn`, [lnC, mlpOut.y - mlpOut.dy / 2 - 0.15], [lnC, postFfn.y + postFfn.dy / 2 + 0.15], ACT_COLOR, [normStage], 0.9)
      branchOut = postFfn
    } else {
      b.flow(sk('post_ffn_norm'), 'map', [{ dst: mlpOut.id, a: mlpOut.id }])
    }
    const res2 = buildResidualAdd(ctx, {
      id: 'res2',
      stage: sk('residual_2'),
      name: `Residual after ${stream === 'vision' ? 'vision ' : ''}layer ${layer}`,
      desc: 'The residual stream after this whole layer: the MLP branch joins the skip connection. It flows straight down into the next layer.',
      residIn: res1,
      branches: [branchOut],
      top: branchOut.y + branchOut.dy / 2,
      arrowY: branchOut.y,
    })
    b.flow(sk('ffn_or_moe'), 'focus', [], [n2.ln.id])
    return { bottom: res2.y - res2.dy / 2, residOut: res2 }
  },
}

/**
 * x = x + Mixer(Norm(x)) + FFN(Norm(x)): both branches read the same normalized input and are added to
 * the stream together, so there is no intermediate residual and no second norm.
 */
export const parallelTopology: TopologyPlugin = {
  id: 'parallel',
  matches: cfg => cfg.topology === 'parallel',
  build(args) {
    const { ctx, residIn, norm1, mixOut, mixY, ffn } = args
    const { b, sk, stream, layer, fH, WT, lnR, p } = ctx
    const ffnTop = mixY - fH - GAP_Y
    ffnHeader(args, ffnTop)
    const { out: mlpOut } = ffn.build(ctx, norm1.ln, ffnTop)
    b.flow(sk('ffn_or_moe'), 'focus', [], [norm1.ln.id])
    // The attention output waits beside the stream until the MLP output joins it.
    b.arrow(`${p}a_ao_wait`, [lnR + 0.2, mixY - fH / 2], [-WT / 2 - 0.4, mixY - fH / 2], ACT_COLOR, [sk('residual_2')])
    const res2: AtlasBlock = buildResidualAdd(ctx, {
      id: 'res2',
      stage: sk('residual_2'),
      name: `Residual after ${stream === 'vision' ? 'vision ' : ''}layer ${layer}`,
      desc: 'Parallel block: x = x + Attention(Norm(x)) + MLP(Norm(x)). Both branches read the same normalized input and are added in one step.',
      residIn,
      branches: [mlpOut, mixOut],
      top: mlpOut.y + mlpOut.dy / 2,
      arrowY: mlpOut.y,
    })
    return { bottom: res2.y - res2.dy / 2, residOut: res2 }
  },
}
