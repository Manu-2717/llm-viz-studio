import type { ArchSpec } from '../../../engine/spec'
import type { FlowPrediction, VisionPatchGrid } from '../../../engine/semantic/flowSimulation'
import { ACT_COLOR, AGG_COLOR, GAP_X, GAP_Y, WEIGHT_COLOR, featLen, fmtNum, sectionHeader, seqLen, type AtlasBlock, type ColumnState } from './core'

/* ------------------------------------------------------------------------------------------------
 * Embedding / output sections
 * ---------------------------------------------------------------------------------------------- */

export function buildTextInput(
  st: ColumnState,
  spec: ArchSpec,
  tokens: Array<{ text: string; tokenId: number }>,
  spans: number[],
  T: number,
  top: number,
  imageTokens: number,
) {
  const { b, WT } = st
  const H = spec.hidden_size
  const V = spec.vocab_size ?? 32000
  const fH = featLen(H)
  const textOnly = tokens.slice(imageTokens > 0 ? 1 : 0)
  sectionHeader(
    b,
    'emb_hdr',
    'Input and embedding',
    imageTokens > 0
      ? `${imageTokens} image tokens + "${textOnly.map(t => t.text).join('')}" (${textOnly.length} text tokens) -> ${T} vectors of ${fmtNum(H)}`
      : `"${tokens.map(t => t.text).join('')}" -> ${T} tokens -> ${T} vectors of ${fmtNum(H)} numbers`,
    WT / 2 + 4,
    top + 0.4,
    ['input_tokens', 'embed_tokens'],
  )
  const tiles = b.mk({
    id: 'tokens_row',
    name: 'Input tokens',
    desc: 'The prompt split into sub-word tokens. Each column of every tensor below belongs to one of these tokens.',
    role: 'io',
    render: 'tokens',
    xc: 0,
    w: tokens.length * 3.4,
    top: top - 3.2,
    h: 3.4 * (264 / 220),
    d: 0.5,
    cells: [tokens.length, 1, 1],
    shape: imageTokens > 0 ? `[${imageTokens} image + ${textOnly.length} text]` : `[${T}] text pieces`,
    stream: 'text',
    tokens,
    tileSpans: spans,
    label: null,
  })
  const ids = b.mk({
    id: 'token_ids',
    name: 'Token IDs',
    desc: `Each token is replaced by its integer index in the ${fmtNum(V)}-entry vocabulary.`,
    role: 'io',
    xc: 0,
    w: WT,
    top: tiles.y - tiles.dy / 2 - 4.2,
    h: 1.0,
    cells: [T, 1, 1],
    shape: `[${T}]`,
    dimX: `T = ${T}`,
    tokenAxis: 'x',
    stream: 'text',
    labelSize: 0.7,
  })
  const yE = ids.y - ids.dy / 2 - GAP_Y
  const we = b.mk({
    id: 'w_embed',
    name: 'Token embedding W_E',
    desc: `A learned table with one ${fmtNum(H)}-dim row per vocabulary entry (${fmtNum(V)} rows). Looking up a token ID copies its row.`,
    role: 'weight',
    right: -WT / 2 - GAP_X,
    w: featLen(V),
    top: yE,
    h: fH,
    cells: [V, H, 1],
    shape: `[${fmtNum(V)}, ${fmtNum(H)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `C = ${fmtNum(H)}`,
    stream: 'text',
  })
  const res0 = b.mk({
    id: 'resid0',
    name: 'Input embeddings X0',
    desc: 'One column per token: the token\u2019s embedding vector. This tensor is the start of the residual stream that runs through every layer.',
    role: 'act',
    xc: 0,
    w: WT,
    top: yE,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: `T = ${T}`,
    dimY: `C = ${fmtNum(H)}`,
    tokenAxis: 'x',
    stream: 'text',
  })
  b.flow('input_tokens', 'focus', [], [tiles.id])
  b.flow('tokenizer', 'map', [{ dst: ids.id }], [tiles.id])
  b.flow('embed_tokens', 'lookup', [{ dst: res0.id, a: ids.id, b: we.id }])
    b.arrow('a_ids_res', [0, ids.y - ids.dy / 2 - 0.2], [0, yE + 0.4], ACT_COLOR, ['embed_tokens'])
  b.arrow('a_we_res', [-WT / 2 - GAP_X + 0.2, yE - fH * 0.5], [-WT / 2 - 0.4, yE - fH * 0.5], WEIGHT_COLOR, ['embed_tokens'])
  if (spec.positional === 'learned') {
    const pe = b.mk({
      id: 'w_pos',
      name: 'Position embedding',
      desc: 'A learned vector per position, added so the model knows token order.',
      role: 'weight',
      left: WT / 2 + GAP_X,
      w: WT,
      top: yE,
      h: fH,
      cells: [T, H, 1],
      shape: `[${T}, ${fmtNum(H)}]`,
      tokenAxis: 'x',
      stream: 'text',
    })
    b.flow('embed_tokens', 'lookup', [{ dst: res0.id, a: ids.id, b: pe.id }])
    b.arrow('a_pe_res', [WT / 2 + GAP_X - 0.2, yE - fH * 0.5], [WT / 2 + 0.4, yE - fH * 0.5], WEIGHT_COLOR, ['embed_tokens'])
  }
  return { res0, bottom: yE - fH }
}

export function buildTextOutput(st: ColumnState, spec: ArchSpec, T: number, top: number, residIn: AtlasBlock, predictions: FlowPrediction[]) {
  const { b, WT } = st
  const H = spec.hidden_size
  const V = spec.vocab_size ?? 32000
  const fH = featLen(H)
  const lnR = -WT / 2 - GAP_X
  const lnC = lnR - WT / 2
  const normName = spec.norm_type === 'layernorm' ? 'LayerNorm' : 'RMSNorm'
  sectionHeader(b, 'out_hdr', 'Output: predict the next token', `final ${normName} -> unembed to ${fmtNum(V)} logits -> softmax`, WT / 2 + 4, top + 0.4, ['final_norm', 'lm_head', 'output_logits'])
  const y = top - 3.2
  const lnf = b.mk({
    id: 'ln_f',
    name: `Final ${normName}`,
    desc: 'Normalizes the residual stream after the last layer.',
    role: 'act',
    xc: lnC,
    w: WT,
    top: y,
    h: fH,
    cells: [T, H, 1],
    shape: `[${T}, ${fmtNum(H)}]`,
    dimX: `T = ${T}`,
    dimY: `C = ${fmtNum(H)}`,
    tokenAxis: 'x',
    stream: 'text',
  })
  const wl = b.mk({
    id: 'w_lm',
    name: spec.tied_embeddings ? 'LM head (= W_E, tied)' : 'LM head W_U',
    desc: `Compares each final token vector with all ${fmtNum(V)} vocabulary vectors (a dot product each) to score every possible next token.${spec.tied_embeddings ? ' The weights are shared with the input embedding.' : ''}`,
    role: 'weight',
    right: lnC - WT / 2 - GAP_X,
    w: featLen(V),
    top: y,
    h: fH,
    cells: [V, H, 1],
    shape: `[${fmtNum(H)}, ${fmtNum(V)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `C = ${fmtNum(H)}`,
    stream: 'text',
  })
  const yL = y - fH - GAP_Y
  const logits = b.mk({
    id: 'logits',
    name: 'Logits',
    desc: 'One raw score per vocabulary entry for every position (tokens are rows here).',
    role: 'act',
    right: wl.x + wl.dx / 2,
    w: featLen(V),
    top: yL,
    h: WT,
    cells: [V, T, 1],
    shape: `[${T}, ${fmtNum(V)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `T = ${T}`,
    tokenAxis: 'y',
    stream: 'text',
  })
  const probs = b.mk({
    id: 'probs',
    name: 'Softmax probabilities',
    desc: 'Logits turned into probabilities that sum to 1 across the vocabulary. The last row predicts the next token.',
    role: 'agg',
    right: wl.x + wl.dx / 2,
    w: featLen(V),
    top: yL - WT - GAP_Y,
    h: WT,
    cells: [V, T, 1],
    shape: `[${T}, ${fmtNum(V)}]`,
    dimX: `V = ${fmtNum(V)}`,
    dimY: `T = ${T}`,
    tokenAxis: 'y',
    stream: 'text',
  })
  const preds = b.mk({
    id: 'predictions',
    name: 'Next-token prediction',
    desc: 'Most likely next tokens from the last position (illustrative values; no weights are loaded in the browser).',
    role: 'io',
    render: 'predictions',
    left: WT / 2 + 4,
    w: 32,
    top: yL + 2,
    h: (32 * (150 + Math.max(1, Math.min(5, predictions.length || 1)) * 104)) / 1000,
    d: 0.5,
    cells: [1, 1, 1],
    shape: 'top-k',
    stream: 'text',
    predictions,
    label: null,
  })
  b.flow('final_norm', 'map', [{ dst: lnf.id, a: residIn.id }])
  b.flow('lm_head', 'matmul', [{ dst: logits.id, a: lnf.id, b: wl.id }])
  b.flow('output_logits', 'map', [{ dst: probs.id, a: logits.id }], [preds.id])
  b.arrow('a_res_lnf', [-WT * 0.22, y - fH * 0.3], [lnR + 0.3, y - fH * 0.3], ACT_COLOR, ['final_norm'])
  b.arrow('a_lnf_logits', [lnC, y - fH - 0.2], [lnC - WT / 2 - GAP_X - 2, yL - WT / 2], ACT_COLOR, ['lm_head'], 0.9)
  b.arrow('a_wl_logits', [wl.x, y - fH - 0.2], [wl.x, yL + 0.4], WEIGHT_COLOR, ['lm_head'], 0.9)
  b.arrow('a_logits_probs', [wl.x, yL - WT - 0.2], [wl.x, yL - WT - GAP_Y + 0.4], AGG_COLOR, ['output_logits'], 0.9)
  b.stream('s_final', residIn.y - residIn.dy / 2, y - fH * 0.3, WT * 0.38, ['final_norm'])
  return { bottom: Math.min(probs.y - probs.dy / 2, preds.y - preds.dy / 2) }
}

export function buildVisionInput(st: ColumnState, spec: ArchSpec, grid: VisionPatchGrid, Tv: number, top: number) {
  const { b, WT } = st
  const v = spec.vision!
  const Hv = v.hidden_size
  const fH = featLen(Hv)
  const p = grid.patchSize
  const tp = v.temporal_patch_size ?? 1
  const patchIn = grid.channels * p * p * (v.patch_embed_kind === 'conv3d' ? tp : 1)
  sectionHeader(
    b,
    'vimg_hdr',
    'Image input and patch embedding',
    `${grid.imageWidth}x${grid.imageHeight} image -> ${grid.rows}x${grid.cols} patches of ${p}px -> ${Tv} vectors of ${fmtNum(Hv)}`,
    WT / 2 + 4,
    top + 0.4,
    ['image_input', 'patch_embed'],
  )
  const side = 22
  const img = b.mk({
    id: 'image',
    name: 'Input image',
    desc: `The image is cut into a ${grid.rows}x${grid.cols} grid of ${p}x${p}-pixel patches. Each patch becomes one token.`,
    role: 'vision',
    render: 'image',
    xc: 0,
    w: side,
    top: top - 3.2,
    h: side,
    d: 0.4,
    cells: [grid.cols, grid.rows, 1],
    shape: `[${grid.channels}, ${grid.imageHeight}, ${grid.imageWidth}]`,
    stream: 'vision',
    gridRows: grid.rows,
    gridCols: grid.cols,
    label: null,
  })
  const yE = img.y - side / 2 - GAP_Y - 1
  const wp = b.mk({
    id: 'w_patch',
    name: 'Patch embedding W_P',
    desc: `A learned ${v.patch_embed_kind === 'conv3d' ? '3D ' : ''}convolution: each flattened patch of ${fmtNum(patchIn)} pixel values is projected to ${fmtNum(Hv)} features.`,
    role: 'weight',
    right: -WT / 2 - GAP_X,
    w: featLen(patchIn),
    top: yE,
    h: fH,
    cells: [patchIn, Hv, 1],
    shape: `[${fmtNum(patchIn)}, ${fmtNum(Hv)}]`,
    dimX: `${grid.channels}x${p}x${p}${v.patch_embed_kind === 'conv3d' ? `x${tp}` : ''}`,
    dimY: `C = ${fmtNum(Hv)}`,
    stream: 'vision',
  })
  const res0 = b.mk({
    id: 'v_resid0',
    name: 'Patch embeddings',
    desc: `One column per patch${grid.hasCls ? ' (plus a learned [CLS] summary token)' : ''}${grid.numRegisters ? ` and ${grid.numRegisters} register tokens` : ''}. This starts the vision residual stream.`,
    role: 'act',
    xc: 0,
    w: WT,
    top: yE,
    h: fH,
    cells: [Tv, Hv, 1],
    shape: `[${Tv}, ${fmtNum(Hv)}]`,
    dimX: `N = ${Tv}`,
    dimY: `C = ${fmtNum(Hv)}`,
    tokenAxis: 'x',
    stream: 'vision',
  })
  b.flow('image_input', 'focus', [], [img.id])
  b.flow('patch_embed', 'matmul', [{ dst: res0.id, a: img.id, b: wp.id }])
  b.flow('cls_pos_embed', 'map', [{ dst: res0.id, a: res0.id }])
  b.flow('vision_pre_norm', 'map', [{ dst: res0.id, a: res0.id }])
  b.arrow('a_img_res', [0, img.y - side / 2 - 0.2], [0, yE + 0.4], ACT_COLOR, ['patch_embed'])
  b.arrow('a_wp_res', [-WT / 2 - GAP_X + 0.2, yE - fH / 2], [-WT / 2 - 0.4, yE - fH / 2], WEIGHT_COLOR, ['patch_embed'])
  return { res0, bottom: yE - fH }
}

export function buildVisionOutput(st: ColumnState, spec: ArchSpec, Tv: number, top: number, residIn: AtlasBlock, predictions: FlowPrediction[]) {
  const { b, WT } = st
  const v = spec.vision!
  const Hv = v.hidden_size
  const fH = featLen(Hv)
  const lnR = -WT / 2 - GAP_X
  const lnC = lnR - WT / 2
  const y = top - 3.2
  sectionHeader(b, 'vout_hdr', 'Vision output', v.head_type === 'classifier' ? `post-norm -> [CLS] -> ${fmtNum(v.num_labels ?? 1000)} class scores` : 'post-norm -> visual features', WT / 2 + 4, top + 0.4, ['vision_post_norm', 'vision_head'])
  const post = b.mk({
    id: 'v_post',
    name: `Post ${v.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'}`,
    desc: 'Final normalization of every patch vector after the last vision layer.',
    role: 'act',
    xc: lnC,
    w: WT,
    top: y,
    h: fH,
    cells: [Tv, Hv, 1],
    shape: `[${Tv}, ${fmtNum(Hv)}]`,
    dimX: `N = ${Tv}`,
    dimY: `C = ${fmtNum(Hv)}`,
    tokenAxis: 'x',
    stream: 'vision',
  })
  b.flow('vision_post_norm', 'map', [{ dst: post.id, a: residIn.id }])
  b.arrow('a_vres_post', [-WT * 0.22, y - fH * 0.3], [lnR + 0.3, y - fH * 0.3], ACT_COLOR, ['vision_post_norm'])
  b.stream('vs_final', residIn.y - residIn.dy / 2, y - fH * 0.3, WT * 0.38, ['vision_post_norm'])
  let bottom = y - fH
  if (spec.modality === 'vision') {
    const nl = v.num_labels ?? v.projection_dim ?? 1000
    const wh = b.mk({
      id: 'w_vhead',
      name: v.head_type === 'classifier' ? 'Classifier W_cls' : 'Head projection',
      desc: v.head_type === 'classifier' ? `Maps the [CLS] vector to ${fmtNum(nl)} class scores.` : `Projects pooled features to ${fmtNum(nl)} dims.`,
      role: 'weight',
      right: lnC - WT / 2 - GAP_X,
      w: featLen(nl),
      top: y,
      h: fH,
      cells: [nl, Hv, 1],
      shape: `[${fmtNum(Hv)}, ${fmtNum(nl)}]`,
      dimX: `K = ${fmtNum(nl)}`,
      dimY: `C = ${fmtNum(Hv)}`,
      stream: 'vision',
    })
    const logits = b.mk({
      id: 'v_logits',
      name: v.head_type === 'classifier' ? 'Class scores' : 'Image embedding',
      desc: 'One score per class (or one feature per output dim) for the whole image.',
      role: 'agg',
      right: wh.x + wh.dx / 2,
      w: featLen(nl),
      top: y - fH - GAP_Y,
      h: 1.4,
      cells: [nl, 1, 1],
      shape: `[${fmtNum(nl)}]`,
      dimX: `K = ${fmtNum(nl)}`,
      stream: 'vision',
    })
    const preds = b.mk({
      id: 'v_predictions',
      name: 'Top classes',
      desc: 'Highest-scoring classes (illustrative values; no weights are loaded in the browser).',
      role: 'io',
      render: 'predictions',
      left: WT / 2 + 4,
      w: 32,
      top: y - fH - GAP_Y + 2,
      h: (32 * (150 + Math.max(1, Math.min(5, predictions.length || 1)) * 104)) / 1000,
      d: 0.5,
      cells: [1, 1, 1],
      shape: 'top-k',
      stream: 'vision',
      predictions,
      label: null,
    })
    b.flow('vision_head', 'matmul', [{ dst: logits.id, a: post.id, b: wh.id }], [preds.id])
    b.arrow('a_wh', [wh.x, y - fH - 0.2], [wh.x, y - fH - GAP_Y + 0.4], WEIGHT_COLOR, ['vision_head'], 0.9)
    bottom = Math.min(logits.y - logits.dy / 2, preds.y - preds.dy / 2)
  }
  return { post, bottom }
}

export function buildProjector(st: ColumnState, spec: ArchSpec, grid: VisionPatchGrid, Tv: number, top: number, visOut: AtlasBlock) {
  const { b, WT } = st
  const pr = spec.projector!
  const Nm = Math.max(1, grid.mergedTokens || Math.floor(Tv / Math.max(1, pr.spatial_merge_size ** 2)))
  const WTm = seqLen(Nm)
  const y = top - 3.2
  const isGemmaPool = pr.kind === 'gemma3_avg_pool_proj'
  sectionHeader(
    b,
    'proj_hdr',
    isGemmaPool ? 'Projector: AvgPool2d + linear' : 'Projector: vision -> language space',
    isGemmaPool
      ? `${Tv} patches -> ${pr.spatial_merge_size}x${pr.spatial_merge_size} AvgPool2d (${Nm} tokens) -> ${fmtNum(pr.out_dim)} text space`
      : `${Tv} patches -> ${Nm} image tokens of ${fmtNum(pr.out_dim)} (the text model\u2019s width)`,
    WT / 2 + 4,
    top + 0.4,
    ['projector_merger'],
  )
  const merged = b.mk({
    id: 'p_merged',
    name: isGemmaPool
      ? `AvgPool2d (${pr.spatial_merge_size}x${pr.spatial_merge_size})`
      : pr.spatial_merge_size > 1
        ? `${pr.spatial_merge_size}x${pr.spatial_merge_size} merged patches`
        : 'Selected patches',
    desc: isGemmaPool
      ? `2D average pooling (${pr.spatial_merge_size}x${pr.spatial_merge_size} window) downsamples ${Tv} vision patches into ${Nm} tokens of ${fmtNum(pr.in_dim)} dims, then mm_soft_emb_norm rescales each vector.`
      : pr.spatial_merge_size > 1
        ? `Neighboring ${pr.spatial_merge_size}x${pr.spatial_merge_size} patches are concatenated into one vector, cutting the token count by ${pr.spatial_merge_size ** 2}x.`
        : 'Vision features handed to the projector.',
    role: 'adapter',
    xc: 0,
    w: WTm,
    top: y,
    h: featLen(pr.in_dim),
    cells: [Nm, pr.in_dim, 1],
    shape: `[${Nm}, ${fmtNum(pr.in_dim)}]`,
    dimX: `N' = ${Nm}`,
    dimY: `${fmtNum(pr.in_dim)}`,
    tokenAxis: 'x',
    stream: 'proj',
  })
  let stageTop = y - merged.dy - GAP_Y
  let linearIn = merged
  if (isGemmaPool) {
    const softNorm = b.mk({
      id: 'p_norm',
      name: 'mm_soft_emb_norm',
      desc: `Per-token RMSNorm over the ${fmtNum(pr.in_dim)}-dim pooled vision vectors before linear projection.`,
      role: 'agg',
      xc: 0,
      w: WTm,
      top: stageTop,
      h: Math.max(1.8, featLen(pr.in_dim) * 0.42),
      cells: [Nm, pr.in_dim, 1],
      shape: `[${Nm}, ${fmtNum(pr.in_dim)}]`,
      dimX: `N' = ${Nm}`,
      stream: 'proj',
    })
    b.flow('proj_avg_pool', 'map', [{ dst: softNorm.id, a: merged.id }])
    b.arrow('a_pool_norm', [0, merged.y - merged.dy / 2 - 0.2], [0, stageTop + 0.4], ACT_COLOR, ['proj_avg_pool', 'projector_merger'])
    linearIn = softNorm
    stageTop = softNorm.y - softNorm.dy / 2 - GAP_Y
  }
  const yW = stageTop
  const wproj = b.mk({
    id: 'w_proj',
    name: isGemmaPool ? 'mm_input_projection' : pr.kind === 'linear' ? 'W_proj' : 'Projector MLP',
    desc: isGemmaPool
      ? `Learned linear projection (no bias) mapping normalized ${fmtNum(pr.in_dim)}-dim pooled vision embeddings to ${fmtNum(pr.out_dim)}-dim decoder embeddings.`
      : `Learned ${pr.kind === 'linear' ? 'linear layer' : '2-layer MLP'} mapping ${fmtNum(pr.in_dim)} -> ${fmtNum(pr.out_dim)} so image tokens live in the same space as word embeddings.`,
    role: 'weight',
    right: -WTm / 2 - GAP_X,
    w: featLen(pr.in_dim),
    top: yW,
    h: featLen(pr.out_dim),
    cells: [pr.in_dim, pr.out_dim, pr.kind === 'linear' || isGemmaPool ? 1 : 2],
    shape: `[${fmtNum(pr.in_dim)}, ${fmtNum(pr.out_dim)}]`,
    dimX: fmtNum(pr.in_dim),
    dimY: `C = ${fmtNum(pr.out_dim)}`,
    stream: 'proj',
  })
  const out = b.mk({
    id: 'p_out',
    name: 'Image tokens',
    desc: `${Nm} visual tokens, each a ${fmtNum(pr.out_dim)}-dim vector ready to sit next to the text tokens.`,
    role: 'adapter',
    xc: 0,
    w: WTm,
    top: yW,
    h: featLen(pr.out_dim),
    cells: [Nm, pr.out_dim, 1],
    shape: `[${Nm}, ${fmtNum(pr.out_dim)}]`,
    dimX: `N' = ${Nm}`,
    dimY: `C = ${fmtNum(pr.out_dim)}`,
    tokenAxis: 'x',
    stream: 'proj',
  })
  b.flow('projector_merger', 'map', [{ dst: merged.id, a: visOut.id }], [wproj.id, out.id, ...(linearIn !== merged ? [linearIn.id] : [])])
  for (const k of ['proj_spatial_merge', 'proj_pixel_unshuffle', 'proj_avg_pool']) b.flow(k, 'map', [{ dst: merged.id, a: visOut.id }])
  for (const k of ['proj_mlp', 'proj_linear']) b.flow(k, 'matmul', [{ dst: out.id, a: linearIn.id, b: wproj.id }])
  b.arrow('a_vis_merge', [0, visOut.y - visOut.dy / 2 - 0.2], [0, y + 0.4], ACT_COLOR, ['projector_merger'])
  b.arrow('a_merge_out', [0, linearIn.y - linearIn.dy / 2 - 0.2], [0, yW + 0.4], ACT_COLOR, ['proj_mlp', 'proj_linear'])
  b.arrow('a_wproj_out', [-WTm / 2 - GAP_X + 0.2, out.y], [-WTm / 2 - 0.4, out.y], WEIGHT_COLOR, ['proj_mlp', 'proj_linear'])
  return { out, bottom: yW - out.dy }
}

