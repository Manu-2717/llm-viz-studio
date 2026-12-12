import { deltaSteps } from './delta'
import { tableAt, deltaAt, usesRope } from '../spec'
import { isLayerMoe, type ArchSpec, type VisionSpec, type ProjectorSpec } from '../spec'
import type { DetailPreset, DiagramLayout, SemanticNode } from './types'

export type FlowTokenRole = 'text' | 'vision_patch' | 'cls' | 'register' | 'special'

export interface FlowToken {
  index: number
  text: string
  tokenId: number
  role: FlowTokenRole
}

export type ImagePreset = 'native' | '224' | '384' | 'dynamic'

export interface VisionPatchGrid {
  rows: number
  cols: number
  patchSize: number
  numPatches: number
  hasCls: boolean
  numRegisters: number
  spatialMergeSize: number
  mergedTokens: number
  totalVisionTokens: number
  imageHeight: number
  imageWidth: number
  channels: number
  temporalPatchSize: number | null
}

export type FlowStageRole =
  | 'input'
  | 'tokenizer'
  | 'weights'
  | 'activation'
  | 'aggregate'
  | 'vision'
  | 'adapter'
  | 'output'

export type FlowAnimationKind =
  | 'tokens'
  | 'embed'
  | 'patchify'
  | 'norm'
  | 'qkv'
  | 'rope'
  | 'softmax'
  | 'swiglu'
  | 'moe'
  | 'merger'
  | 'residual'
  | 'logits'

export type AttentionMaskKind =
  | 'causal'
  | 'sliding_window'
  | 'bidirectional'
  | 'windowed'
  | 'prefix_bidirectional'
  | 'cross_attention'

export interface FlowAttentionMatrix {
  size: number
  mask: AttentionMaskKind
  weights: number[][]
  rowLabels?: string[]
  colLabels?: string[]
}

export interface FlowMoeRouting {
  numExperts: number
  expertsPerTok: number
  activeExperts: number[]
  gateWeights: number[]
}

export interface FlowPrediction {
  label: string
  prob: number
}

export interface FlowStage {
  id: string
  title: string
  subtitle: string
  formula: string
  role: FlowStageRole
  animationKind: FlowAnimationKind
  targetNodeIds: string[]
  edgeFlowFromIds: string[]
  edgeFlowToIds: string[]
  tensorShape: string
  attentionMatrix?: FlowAttentionMatrix
  moeRouting?: FlowMoeRouting
  topPredictions?: FlowPrediction[]
  minPreset: DetailPreset
  /** Relative playback time for this step (1 = normal). Long steps such as layer stacks get more. */
  dwell?: number
  /** For layer-stack steps: the layer indices this step walks through, in order. */
  layerRange?: [number, number]
}

type RawFlowStage = Omit<FlowStage, 'animationKind'>

export interface FlowTimelineOptions {
  prompt: string
  preset?: DetailPreset
  selectedLayer: number
  selectedVisionLayer: number
  imagePreset?: ImagePreset
}

export const DEFAULT_FLOW_PROMPT = 'The capital of France is'

const COMMON_SUFFIXES = [
  'ization',
  'ational',
  'fulness',
  'lessness',
  'iveness',
  'ability',
  'ibility',
  'ement',
  'ment',
  'ness',
  'tion',
  'sion',
  'ance',
  'ence',
  'able',
  'ible',
  'ical',
  'ally',
  'ing',
  'est',
  'ed',
  'er',
  'ly',
]

function fnv1a32(input: string): number {
  let hash = 0x811c9dc5
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193)
  }
  return hash >>> 0
}

function splitWordSubwords(word: string): string[] {
  if (word.length <= 7) return [word]

  // Split camelCase / PascalCase boundaries first if present
  const camelParts = word.replace(/([a-z])([A-Z])/g, '$1\0$2').split('\0')
  if (camelParts.length > 1) {
    return camelParts.flatMap(p => splitWordSubwords(p))
  }

  const lower = word.toLowerCase()
  for (const suffix of COMMON_SUFFIXES) {
    if (lower.endsWith(suffix) && word.length - suffix.length >= 3) {
      const stem = word.slice(0, word.length - suffix.length)
      const tail = word.slice(word.length - suffix.length)
      return [...splitWordSubwords(stem), tail]
    }
  }

  if (word.length > 10) {
    const mid = Math.ceil(word.length / 2)
    return [word.slice(0, mid), word.slice(mid)]
  }

  return [word]
}

/**
 * Deterministic subword/word tokenizer bounded by spec.vocab_size.
 */
export function tokenizePrompt(prompt: string, spec: ArchSpec): FlowToken[] {
  const trimmed = prompt.trim()
  if (!trimmed) return []

  const vocabSize = spec.vocab_size && spec.vocab_size > 0 ? spec.vocab_size : 32000
  const rawChunks = trimmed.match(/<image>|[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\sA-Za-z\d]/g) ?? []

  const pieces: string[] = []
  for (const chunk of rawChunks) {
    if (chunk === '<image>') {
      pieces.push(chunk)
    } else if (/^[A-Za-z]+$/.test(chunk)) {
      pieces.push(...splitWordSubwords(chunk))
    } else if (/^\d+$/.test(chunk) && chunk.length > 4) {
      for (let i = 0; i < chunk.length; i += 3) {
        pieces.push(chunk.slice(i, i + 3))
      }
    } else {
      pieces.push(chunk)
    }
  }

  return pieces.map((piece, index) => {
    const hash = fnv1a32(piece)
    const tokenId = vocabSize > 1 ? 1 + (hash % (vocabSize - 1)) : 0
    return {
      index,
      text: piece,
      tokenId,
      role: 'text',
    }
  })
}

export function resolveEffectivePrompt(prompt: string): string {
  return prompt.trim() ? prompt : DEFAULT_FLOW_PROMPT
}

/**
 * Tokenize prompt with fallback to DEFAULT_FLOW_PROMPT when cleared/empty.
 */
export function tokenizeEffectivePrompt(prompt: string, spec: ArchSpec): FlowToken[] {
  return tokenizePrompt(resolveEffectivePrompt(prompt), spec)
}

function resolveImageDims(
  vision: VisionSpec,
  spatialMergeSize: number,
  imagePreset?: ImagePreset
): { height: number; width: number } {
  const patchSize = vision.patch_size && vision.patch_size > 0 ? vision.patch_size : 14
  if (imagePreset === '224') return { height: 224, width: 224 }
  if (imagePreset === '384') return { height: 384, width: 384 }

  if (imagePreset !== 'dynamic') {
    if (typeof vision.image_size === 'number' && vision.image_size > 0) {
      return { height: vision.image_size, width: vision.image_size }
    }
    if (Array.isArray(vision.image_size) && vision.image_size.length === 2) {
      return { height: vision.image_size[0], width: vision.image_size[1] }
    }
  }

  // Native fallback when image_size is null, or Dynamic resolution (e.g. Qwen2.5-VL / Pixtral)
  const unit = patchSize * Math.max(1, spatialMergeSize)
  const target = 448
  const snapped = Math.max(unit, Math.round(target / unit) * unit)
  return { height: snapped, width: snapped }
}

/**
 * Compute exact patch grid, special vision tokens, and projector-merged token counts.
 */
export function buildVisionPatches(
  spec: ArchSpec,
  imagePreset?: ImagePreset
): VisionPatchGrid {
  const vision = spec.vision
  if (!vision) {
    return {
      rows: 14,
      cols: 14,
      patchSize: 16,
      numPatches: 196,
      hasCls: false,
      numRegisters: 0,
      spatialMergeSize: 1,
      mergedTokens: 196,
      totalVisionTokens: 196,
      imageHeight: 224,
      imageWidth: 224,
      channels: 3,
      temporalPatchSize: null,
    }
  }

  const patchSize = vision.patch_size && vision.patch_size > 0 ? vision.patch_size : 14
  const spatialMergeSize = Math.max(1, spec.projector?.spatial_merge_size ?? 1)
  const { height, width } = resolveImageDims(vision, spatialMergeSize, imagePreset)

  const rows = Math.max(1, Math.floor(height / patchSize))
  const cols = Math.max(1, Math.floor(width / patchSize))
  const numPatches = rows * cols
  const hasCls = vision.has_cls_token
  const numRegisters = vision.num_register_tokens ?? 0
  const totalVisionTokens = numPatches + (hasCls ? 1 : 0) + numRegisters

  let mergedTokens: number
  if (spatialMergeSize > 1) {
    const mergedRows = Math.max(1, Math.floor(rows / spatialMergeSize))
    const mergedCols = Math.max(1, Math.floor(cols / spatialMergeSize))
    mergedTokens = mergedRows * mergedCols
  } else if (spec.projector?.vision_feature_select_strategy === 'full') {
    mergedTokens = totalVisionTokens
  } else {
    mergedTokens = numPatches
  }

  return {
    rows,
    cols,
    patchSize,
    numPatches,
    hasCls,
    numRegisters,
    spatialMergeSize,
    mergedTokens,
    totalVisionTokens,
    imageHeight: height,
    imageWidth: width,
    channels: vision.num_channels ?? 3,
    temporalPatchSize: vision.temporal_patch_size ?? null,
  }
}

function softmaxMaskedRow(logits: number[], allowed: boolean[]): number[] {
  let maxVal = -Infinity
  for (let j = 0; j < logits.length; j++) {
    if (allowed[j] && logits[j] > maxVal) maxVal = logits[j]
  }
  if (!Number.isFinite(maxVal)) {
    return logits.map(() => 0)
  }
  const exps = new Array<number>(logits.length)
  let sum = 0
  for (let j = 0; j < logits.length; j++) {
    if (!allowed[j]) {
      exps[j] = 0
    } else {
      const e = Math.exp(logits[j] - maxVal)
      exps[j] = e
      sum += e
    }
  }
  if (sum <= 0) return exps.map(() => 0)
  return exps.map(e => (e === 0 ? 0 : e / sum))
}

function pseudoLogit(i: number, j: number, seed: number): number {
  const h = fnv1a32(`${seed}:${i}:${j}`)
  const jitter = ((h % 1000) / 1000) * 1.4 - 0.3
  const dist = Math.abs(i - j)
  const locality = -0.22 * dist
  const anchor = j === 0 ? 0.55 : 0
  return locality + anchor + jitter
}

function buildAttentionMatrix(opts: {
  size: number
  mask: AttentionMaskKind
  seed: number
  windowSize?: number | null
  prefixLen?: number
  rowLabels?: string[]
  colLabels?: string[]
}): FlowAttentionMatrix {
  const size = Math.max(2, Math.min(12, opts.size))
  const weights: number[][] = []
  const prefixLen = Math.max(1, Math.min(size - 1, opts.prefixLen ?? Math.floor(size / 2)))
  const winSpan = opts.windowSize && opts.windowSize > 0
    ? Math.max(2, Math.min(size - 1, opts.windowSize))
    : Math.max(2, Math.floor(size / 2))

  const causalWinSpan = opts.windowSize && opts.windowSize > 0
    ? opts.windowSize
    : Math.max(2, Math.floor(size / 2))

  for (let i = 0; i < size; i++) {
    const logits: number[] = []
    const allowed: boolean[] = []
    for (let j = 0; j < size; j++) {
      logits.push(pseudoLogit(i, j, opts.seed))
      switch (opts.mask) {
        case 'causal':
          allowed.push(j <= i)
          break
        case 'sliding_window':
          allowed.push(j <= i && i - j < causalWinSpan)
          break
        case 'bidirectional':
        case 'cross_attention':
          allowed.push(true)
          break
        case 'windowed':
          // Bidirectional local spatial window (Vision only)
          allowed.push(Math.abs(i - j) <= Math.floor(winSpan / 2))
          break
        case 'prefix_bidirectional':
          // Prefix image tokens attend bidirectionally to each other; text tokens attend causally + to full image prefix
          allowed.push(i < prefixLen ? j < prefixLen : j <= i)
          break
      }
    }
    weights.push(softmaxMaskedRow(logits, allowed))
  }

  return {
    size,
    mask: opts.mask,
    weights,
    rowLabels: opts.rowLabels,
    colLabels: opts.colLabels,
  }
}

function buildMoeRouting(spec: ArchSpec, layerIdx: number, prompt: string): FlowMoeRouting | undefined {
  if (!isLayerMoe(spec, layerIdx) || !spec.moe) return undefined
  const numExperts = spec.moe.num_experts
  const expertsPerTok = Math.min(numExperts, Math.max(1, spec.moe.experts_per_tok))
  const seed = fnv1a32(`${spec.name}:${layerIdx}:${prompt}`)

  const scored: { idx: number; score: number }[] = []
  for (let e = 0; e < numExperts; e++) {
    const h = fnv1a32(`${seed}:expert:${e}`)
    scored.push({ idx: e, score: (h % 10000) / 2500 })
  }
  scored.sort((a, b) => b.score - a.score)
  const top = scored.slice(0, expertsPerTok)

  const maxScore = top[0]?.score ?? 0
  const exps = top.map(t => Math.exp(t.score - maxScore))
  const sum = exps.reduce((a, b) => a + b, 0) || 1

  return {
    numExperts,
    expertsPerTok,
    activeExperts: top.map(t => t.idx),
    gateWeights: exps.map(e => e / sum),
  }
}

function buildTextPredictions(prompt: string, spec: ArchSpec): FlowPrediction[] {
  const lower = prompt.trim().toLowerCase()
  if (lower.includes('france') && (lower.endsWith('is') || lower.endsWith('is:'))) {
    return [
      { label: 'Paris', prob: 0.74 },
      { label: 'a', prob: 0.11 },
      { label: 'known', prob: 0.06 },
      { label: 'located', prob: 0.05 },
      { label: 'the', prob: 0.04 },
    ]
  }
  if (lower.includes('def ') || lower.includes('function')) {
    return [
      { label: 'return', prob: 0.42 },
      { label: '(', prob: 0.24 },
      { label: 'const', prob: 0.14 },
      { label: 'if', prob: 0.11 },
      { label: 'x', prob: 0.09 },
    ]
  }
  if (spec.modality === 'vlm') {
    return [
      { label: 'The', prob: 0.36 },
      { label: 'image', prob: 0.27 },
      { label: 'shows', prob: 0.18 },
      { label: 'a', prob: 0.12 },
      { label: 'scene', prob: 0.07 },
    ]
  }

  const bank = ['the', 'a', 'in', 'of', 'to', 'and', 'is', 'that', 'with', 'for']
  const seed = fnv1a32(`${spec.name}:${lower}`)
  const picks: { label: string; score: number }[] = []
  const used = new Set<string>()
  for (let k = 0; k < 5; k++) {
    let idx = (seed + k * 7) % bank.length
    while (used.has(bank[idx])) idx = (idx + 1) % bank.length
    used.add(bank[idx])
    picks.push({ label: bank[idx], score: 2.2 - k * 0.45 })
  }
  const maxS = picks[0].score
  const exps = picks.map(p => Math.exp(p.score - maxS))
  const sum = exps.reduce((a, b) => a + b, 0)
  return picks.map((p, i) => ({ label: p.label, prob: exps[i] / sum }))
}

function buildVisionPredictions(vision: VisionSpec): FlowPrediction[] {
  if (vision.head_type === 'classifier') {
    return [
      { label: 'tabby cat', prob: 0.62 },
      { label: 'tiger cat', prob: 0.18 },
      { label: 'Egyptian cat', prob: 0.11 },
      { label: 'lynx', prob: 0.05 },
      { label: 'Siamese cat', prob: 0.04 },
    ]
  }
  if (vision.head_type === 'projection') {
    return [
      { label: 'a photo of a subject', prob: 0.48 },
      { label: 'close-up studio shot', prob: 0.23 },
      { label: 'natural daylight scene', prob: 0.14 },
      { label: 'textured foreground', prob: 0.09 },
      { label: 'high-contrast object', prob: 0.06 },
    ]
  }
  return [
    { label: '[CLS] global feature', prob: 0.51 },
    { label: 'salient foreground', prob: 0.22 },
    { label: 'spatial structure', prob: 0.13 },
    { label: 'texture descriptor', prob: 0.09 },
    { label: 'background context', prob: 0.05 },
  ]
}

function collectTreeIds(root: SemanticNode | null | undefined): Set<string> {
  const ids = new Set<string>()
  if (!root) return ids
  const stack: SemanticNode[] = [root]
  while (stack.length > 0) {
    const node = stack.pop()!
    ids.add(node.id)
    if (node.children) {
      for (const ch of node.children) stack.push(ch)
    }
  }
  return ids
}

interface IdResolver {
  pick: (candidates: string[], fallbacks?: string[]) => string[]
  has: (id: string) => boolean
}

function createIdResolver(tree: SemanticNode | null | undefined, layout: DiagramLayout | null | undefined): IdResolver {
  const treeIds = collectTreeIds(tree)
  const layoutIds = layout?.allNodes ? new Set(layout.allNodes.keys()) : new Set<string>()
  const hasLayout = layoutIds.size > 0

  const has = (id: string) => (hasLayout ? layoutIds.has(id) || treeIds.has(id) : treeIds.has(id))

  const pick = (candidates: string[], fallbacks: string[] = []): string[] => {
    if (hasLayout) {
      const inLayout = candidates.filter(id => layoutIds.has(id))
      if (inLayout.length > 0) return inLayout
      const fbLayout = fallbacks.filter(id => layoutIds.has(id))
      if (fbLayout.length > 0) return fbLayout
    }
    const inTree = candidates.filter(id => treeIds.has(id))
    if (inTree.length > 0) return inTree
    const fbTree = fallbacks.filter(id => treeIds.has(id))
    if (fbTree.length > 0) return fbTree
    return []
  }

  return { pick, has }
}

function projectorDesc(proj: ProjectorSpec, grid: VisionPatchGrid): { title: string; subtitle: string; formula: string } {
  const np = grid.numPatches
  const nm = grid.mergedTokens
  switch (proj.kind) {
    case 'qwen_spatial_merger':
      return {
        title: `${proj.spatial_merge_size}x${proj.spatial_merge_size} Spatial Merger`,
        subtitle: `Merges ${np} patches into ${nm} multimodal tokens`,
        formula: `MLP(RMSNorm(concat_${proj.spatial_merge_size}x${proj.spatial_merge_size}(Z_vis)))`,
      }
    case 'pixel_unshuffle_mlp':
      return {
        title: 'Pixel-Unshuffle + MLP Projector',
        subtitle: `Downsamples ${np} patches to ${nm} tokens (${proj.in_dim} -> ${proj.out_dim})`,
        formula: `Linear2(GELU(Linear1(LN(PixelUnshuffle(Z_vis)))))`,
      }
    case 'gemma3_avg_pool_proj':
      return {
        title: 'AvgPool2d + Linear Projector',
        subtitle: `Pools ${np} patches to ${nm} visual tokens`,
        formula: `RMSNorm(AvgPool2d(Z_vis)) · W_mm`,
      }
    case 'pixtral_patch_merger':
      return {
        title: 'Pixtral Patch Merger',
        subtitle: `Merges ${proj.spatial_merge_size}x${proj.spatial_merge_size} spatial blocks (${np} -> ${nm})`,
        formula: `W_merge · RMSNorm(concat(Z_vis))`,
      }
    case 'mlp2x_gelu':
      return {
        title: '2-Layer MLP Projector',
        subtitle: `Projects ${nm} visual tokens (${proj.in_dim} -> ${proj.out_dim})`,
        formula: `W_2 · GELU(W_1 · Z_vis + b_1) + b_2`,
      }
    default:
      return {
        title: 'Linear Multimodal Projector',
        subtitle: `Projects ${nm} visual tokens (${proj.in_dim} -> ${proj.out_dim})`,
        formula: `W_mm · Z_vis`,
      }
  }
}

function buildVisionStages(opts: {
  spec: ArchSpec
  vision: VisionSpec
  grid: VisionPatchGrid
  Lv: number
  isStandalone: boolean
  resolver: IdResolver
}): RawFlowStage[] {
  const { spec, vision, grid, Lv, isStandalone, resolver } = opts
  const Dv = vision.hidden_size
  const Iv = vision.intermediate_size
  const vHeads = vision.attention.num_heads
  const vHeadDim = vision.attention.head_dim
  const vQDim = vHeads * vHeadDim
  const vKvHeads = vision.attention.num_kv_heads
  const vKvDim = vKvHeads * vHeadDim
  const Np = grid.numPatches
  const Ntok = grid.totalVisionTokens

  const isFullWindowBlock =
    vision.attention.attention_mode === 'windowed_plus_full' &&
    Boolean(vision.attention.fullatt_block_indexes?.includes(Lv))
  const vMask: AttentionMaskKind =
    vision.attention.attention_mode === 'windowed_plus_full' && !isFullWindowBlock
      ? 'windowed'
      : 'bidirectional'

  const patchSize = grid.patchSize
  const patchLabels = Array.from({ length: Math.min(8, Ntok) }, (_, i) =>
    grid.hasCls && i === 0 ? '[CLS]' : `P${i}`
  )
  const visAttnMatrix = buildAttentionMatrix({
    size: patchLabels.length,
    mask: vMask,
    seed: fnv1a32(`${spec.name}:vis:${Lv}`),
    windowSize: vision.attention.window_size ? Math.max(2, Math.round(vision.attention.window_size / patchSize)) : null,
    rowLabels: patchLabels,
    colLabels: patchLabels,
  })

  const stages: RawFlowStage[] = []
  const imgShape =
    grid.temporalPatchSize != null
      ? `[1, ${grid.channels}, ${grid.temporalPatchSize}, ${grid.imageHeight}, ${grid.imageWidth}]`
      : `[1, ${grid.channels}, ${grid.imageHeight}, ${grid.imageWidth}]`

  stages.push({
    id: 'image_input',
    title: 'Input Image',
    subtitle: `${grid.imageWidth}x${grid.imageHeight} RGB (${grid.rows}x${grid.cols} patch grid)`,
    formula: `I in R^{${grid.channels} x ${grid.imageHeight} x ${grid.imageWidth}}`,
    role: 'input',
    targetNodeIds: resolver.pick(['image_input']),
    edgeFlowFromIds: [],
    edgeFlowToIds: resolver.pick(['vision_patch_embed']),
    tensorShape: imgShape,
    minPreset: 1,
  })

  const patchAfterIds = resolver.pick(
    ['vision_cls_reg', 'vision_pos_embed', 'vision_pre_norm', `vision_layer_${Lv}_norm1`],
    ['vision_layers_container']
  )
  stages.push({
    id: 'patch_embed',
    title: vision.patch_embed_kind === 'conv3d' ? 'Conv3d Patchify Sweep' : 'Conv2d Patchify Sweep',
    subtitle: `${grid.rows}x${grid.cols} = ${Np} patches (${patchSize}x${patchSize}px -> D_v=${Dv})`,
    formula:
      vision.patch_embed_kind === 'conv3d'
        ? `Conv3d(I, k=(${grid.temporalPatchSize ?? 2},${patchSize},${patchSize}), s=(${grid.temporalPatchSize ?? 2},${patchSize},${patchSize}))`
        : `Conv2d(I, k=${patchSize}x${patchSize}, s=${patchSize})`,
    role: 'vision',
    targetNodeIds: resolver.pick(['vision_patch_embed']),
    edgeFlowFromIds: resolver.pick(['image_input']),
    edgeFlowToIds: patchAfterIds,
    tensorShape: `[1, ${Np}, ${Dv}]`,
    minPreset: 1,
  })

  if (
    vision.has_cls_token ||
    vision.num_register_tokens > 0 ||
    vision.positional === 'learned_abs' ||
    vision.positional === 'gated_tile_learned'
  ) {
    const clsPosTargets = resolver.pick(['vision_cls_reg', 'vision_pos_embed'], ['vision_patch_embed'])
    const parts: string[] = []
    if (vision.has_cls_token) parts.push('[CLS]')
    if (vision.num_register_tokens > 0) parts.push(`${vision.num_register_tokens} Reg`)
    if (vision.positional === 'learned_abs' || vision.positional === 'gated_tile_learned') {
      parts.push('PosEmbed')
    }
    const hasLearnedPos =
      vision.positional === 'learned_abs' || vision.positional === 'gated_tile_learned'
    const baseSeq =
      vision.has_cls_token || vision.num_register_tokens > 0
        ? `[${vision.has_cls_token ? 'x_cls; ' : ''}${vision.num_register_tokens > 0 ? 'x_reg; ' : ''}P_1..P_${Np}]`
        : 'P'
    stages.push({
      id: 'cls_pos_embed',
      title: parts.join(' + '),
      subtitle: `${Ntok} vision tokens (${Np} patches${vision.has_cls_token ? ' + 1 CLS' : ''}${vision.num_register_tokens > 0 ? ` + ${vision.num_register_tokens} Reg` : ''})`,
      formula: hasLearnedPos ? `Z_0 = ${baseSeq} + E_pos` : `Z_0 = ${baseSeq}`,
      role: 'vision',
      targetNodeIds: clsPosTargets,
      edgeFlowFromIds: resolver.pick(['vision_patch_embed']),
      edgeFlowToIds: resolver.pick(['vision_pre_norm', `vision_layer_${Lv}_norm1`]),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: 1,
    })
  }

  if (vision.pre_norm) {
    stages.push({
      id: 'vision_pre_norm',
      title: `Vision Pre-${vision.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'}`,
      subtitle: `Normalizes ${Ntok} patch embeddings before encoder blocks`,
      formula: vision.norm_type === 'rmsnorm' ? 'Z_0 / RMS(Z_0) * gamma' : 'LN(Z_0)',
      role: 'aggregate',
      targetNodeIds: resolver.pick(['vision_pre_norm']),
      edgeFlowFromIds: resolver.pick(['vision_pos_embed', 'vision_cls_reg', 'vision_patch_embed']),
      edgeFlowToIds: resolver.pick([`vision_layer_${Lv}_norm1`]),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: isStandalone ? 1 : 2,
    })
  }

  const vAttnId = `vision_layer_${Lv}_attention`
  const vNorm1Id = `vision_layer_${Lv}_norm1`
  const vRes1Id = `vision_layer_${Lv}_res1`
  const vNorm2Id = `vision_layer_${Lv}_norm2`
  const vFfnId = `vision_layer_${Lv}_ffn`
  const vRes2Id = `vision_layer_${Lv}_res2`

  stages.push({
    id: 'vision_norm_1',
    title: `Vision ${vision.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'} 1 (Lv=${Lv})`,
    subtitle: `Pre-attention patch normalization [${Dv}]`,
    formula: vision.norm_type === 'rmsnorm' ? 'x / RMS(x) * gamma_1' : 'LN_1(x)',
    role: 'aggregate',
    targetNodeIds: resolver.pick([vNorm1Id]),
    edgeFlowFromIds: resolver.pick(['vision_pre_norm', 'vision_pos_embed', 'vision_cls_reg', 'vision_patch_embed']),
    edgeFlowToIds: resolver.pick([vAttnId]),
    tensorShape: `[1, ${Ntok}, ${Dv}]`,
    minPreset: isStandalone ? 1 : 2,
  })

  stages.push({
    id: 'vision_attention',
    title: isStandalone
      ? `Vision ${vMask === 'windowed' ? 'Windowed ' : ''}Bidirectional Attention`
      : `Vision Encoder (L=${vision.num_layers}, Lv=${Lv})`,
    subtitle: `${vHeads} heads, d=${vHeadDim} · ${vMask === 'windowed' ? `Windowed (${vision.attention.window_size}px)` : 'All-to-all bidirectional (no causal mask)'}`,
    formula: `Softmax((Q_v · K_v^T) / sqrt(${vHeadDim})) · V_v`,
    role: 'vision',
    targetNodeIds: resolver.pick([vAttnId], ['vision_layers_container']),
    edgeFlowFromIds: resolver.pick([vNorm1Id]),
    edgeFlowToIds: resolver.pick([vRes1Id]),
    tensorShape: `[1, ${Ntok}, ${Dv}]`,
    attentionMatrix: visAttnMatrix,
    minPreset: 1,
  })

  const visQkvIds = vision.attention.qkv_fused
    ? [`vision_layer_${Lv}_qkv_fused`]
    : [`vision_layer_${Lv}_q_proj`, `vision_layer_${Lv}_k_proj`, `vision_layer_${Lv}_v_proj`]

  stages.push({
    id: 'vision_qkv_proj',
    title: 'Vision Q, K, V Projections',
    subtitle: `${Dv} -> Q[${vQDim}], K[${vKvDim}], V[${vKvDim}]`,
    formula: 'Q_v, K_v, V_v = x · W_qkv',
    role: 'weights',
    targetNodeIds: resolver.pick(visQkvIds, [vAttnId]),
    edgeFlowFromIds: resolver.pick([vNorm1Id]),
    edgeFlowToIds: resolver.pick([
      `vision_layer_${Lv}_qk_norm`,
      `vision_layer_${Lv}_rope_2d`,
      `vision_layer_${Lv}_scores`,
      vAttnId,
    ]),
    tensorShape:
      vKvHeads !== vHeads
        ? `Q:[1,${vHeads},${Ntok},${vHeadDim}], KV:[1,${vKvHeads},${Ntok},${vHeadDim}]`
        : `[1, ${vHeads}, ${Ntok}, ${vHeadDim}]`,
    minPreset: 2,
  })

  if (vision.attention.qk_norm) {
    stages.push({
      id: 'vision_qk_norm',
      title: 'Vision QK-Norm',
      subtitle: `Normalizes vision Q & K [${Dv}]`,
      formula: 'Q_v = Norm(Q_v), K_v = Norm(K_v)',
      role: 'aggregate',
      targetNodeIds: resolver.pick([`vision_layer_${Lv}_qk_norm`], [vAttnId]),
      edgeFlowFromIds: resolver.pick(visQkvIds, [vAttnId]),
      edgeFlowToIds: resolver.pick([`vision_layer_${Lv}_rope_2d`, `vision_layer_${Lv}_scores`, vAttnId]),
      tensorShape: `[1, ${vHeads}, ${Ntok}, ${vHeadDim}]`,
      minPreset: 2,
    })
  }

  if (vision.positional === 'rope_2d') {
    stages.push({
      id: 'vision_rope_2d',
      title: '2D Spatial RoPE (Row, Col)',
      subtitle: `Rotates Q_v & K_v by (y, x) patch coords (theta=${vision.rope_theta ?? 10000})`,
      formula: 'R_2D(row, col) · [Q_v, K_v]',
      role: 'vision',
      targetNodeIds: resolver.pick([`vision_layer_${Lv}_rope_2d`], [vAttnId]),
      edgeFlowFromIds: resolver.pick([`vision_layer_${Lv}_qk_norm`, ...visQkvIds], [vAttnId]),
      edgeFlowToIds: resolver.pick([`vision_layer_${Lv}_scores`, vAttnId]),
      tensorShape: `[1, ${vHeads}, ${Ntok}, ${vHeadDim}]`,
      minPreset: 2,
    })
  }

  stages.push({
    id: 'vision_attn_scores_softmax',
    title: vMask === 'windowed' ? 'Windowed Bidirectional Softmax' : 'Bidirectional Attention Softmax',
    subtitle:
      vMask === 'windowed'
        ? `Windowed patch attention [${vHeads}, ${Ntok}, ${Ntok}] (W=${vision.attention.window_size ?? 'local'}px, no causal mask)`
        : `Full patch-to-patch matrix [${vHeads}, ${Ntok}, ${Ntok}] (no causal mask)`,
    formula:
      vMask === 'windowed'
        ? `A_vis = Softmax(Q_v · K_v^T / sqrt(${vHeadDim}) + M_win)`
        : `A_vis = Softmax(Q_v · K_v^T / sqrt(${vHeadDim}))`,
    role: 'aggregate',
    targetNodeIds: resolver.pick([`vision_layer_${Lv}_scores`, `vision_layer_${Lv}_softmax_bidir`], [vAttnId]),
    edgeFlowFromIds: resolver.pick([`vision_layer_${Lv}_rope_2d`, ...visQkvIds], [vAttnId]),
    edgeFlowToIds: resolver.pick([`vision_layer_${Lv}_ctx`, vAttnId]),
    tensorShape: `[1, ${vHeads}, ${Ntok}, ${Ntok}]`,
    attentionMatrix: visAttnMatrix,
    minPreset: 3,
  })

  stages.push({
    id: 'vision_attn_context',
    title: 'Patch Value Aggregation',
    subtitle: `Weighted sum over all visible patches [1, ${Ntok}, ${vQDim}]`,
    formula: 'Context_v = A_vis · V_v',
    role: 'vision',
    targetNodeIds: resolver.pick([`vision_layer_${Lv}_ctx`], [vAttnId]),
    edgeFlowFromIds: resolver.pick([`vision_layer_${Lv}_softmax_bidir`], [vAttnId]),
    edgeFlowToIds: resolver.pick([`vision_layer_${Lv}_o_proj`], [vAttnId]),
    tensorShape: `[1, ${Ntok}, ${vQDim}]`,
    minPreset: 3,
  })

  stages.push({
    id: 'vision_o_proj',
    title: 'Vision Output Projection',
    subtitle: `${vQDim} -> ${Dv}`,
    formula: 'O_v = Context_v · W_o',
    role: 'weights',
    targetNodeIds: resolver.pick([`vision_layer_${Lv}_o_proj`], [vAttnId]),
    edgeFlowFromIds: resolver.pick([`vision_layer_${Lv}_ctx`], [vAttnId]),
    edgeFlowToIds: resolver.pick([`vision_layer_${Lv}_ls1`, vRes1Id]),
    tensorShape: `[1, ${Ntok}, ${Dv}]`,
    minPreset: 2,
  })

  if (vision.layerscale) {
    stages.push({
      id: 'vision_layerscale_1',
      title: 'Vision LayerScale lambda_1',
      subtitle: `Per-channel residual scaling [${Dv}]`,
      formula: 'diag(lambda_1) · Attn_v(x)',
      role: 'aggregate',
      targetNodeIds: resolver.pick([`vision_layer_${Lv}_ls1`], [vRes1Id]),
      edgeFlowFromIds: resolver.pick([vAttnId]),
      edgeFlowToIds: resolver.pick([vRes1Id]),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: 2,
    })
  }

  stages.push({
    id: 'vision_residual_1',
    title: 'Vision Residual Add 1',
    subtitle: `Skip connection around bidirectional attention [1, ${Ntok}, ${Dv}]`,
    formula: 'h_v = Z_v + Attn_v(Norm1(Z_v))',
    role: 'activation',
    targetNodeIds: resolver.pick([vRes1Id]),
    edgeFlowFromIds: resolver.pick([`vision_layer_${Lv}_ls1`, vAttnId]),
    edgeFlowToIds: resolver.pick([vNorm2Id]),
    tensorShape: `[1, ${Ntok}, ${Dv}]`,
    minPreset: isStandalone ? 1 : 2,
  })

  stages.push({
    id: 'vision_norm_2',
    title: `Vision ${vision.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'} 2`,
    subtitle: `Pre-MLP patch normalization [${Dv}]`,
    formula: vision.norm_type === 'rmsnorm' ? 'h_v / RMS(h_v) * gamma_2' : 'LN_2(h_v)',
    role: 'aggregate',
    targetNodeIds: resolver.pick([vNorm2Id]),
    edgeFlowFromIds: resolver.pick([vRes1Id]),
    edgeFlowToIds: resolver.pick([vFfnId]),
    tensorShape: `[1, ${Ntok}, ${Dv}]`,
    minPreset: isStandalone ? 1 : 2,
  })

  const isVisSwiglu = vision.mlp_type === 'swiglu'
  stages.push({
    id: 'vision_mlp',
    title: isVisSwiglu ? 'Vision SwiGLU Feed-Forward' : 'Vision MLP Feed-Forward',
    subtitle: `${Dv} -> ${Iv} -> ${Dv} (${vision.activation.toUpperCase()})`,
    formula: isVisSwiglu ? 'W_down · (SiLU(W_gate · x) * (W_up · x))' : `W_fc2 · ${vision.activation.toUpperCase()}(W_fc1 · x)`,
    role: 'weights',
    targetNodeIds: resolver.pick([vFfnId]),
    edgeFlowFromIds: resolver.pick([vNorm2Id]),
    edgeFlowToIds: resolver.pick([`vision_layer_${Lv}_ls2`, vRes2Id]),
    tensorShape: `[1, ${Ntok}, ${Dv}]`,
    minPreset: isStandalone ? 1 : 2,
  })

  if (isVisSwiglu) {
    stages.push(
      {
        id: 'vision_ffn_gate_up',
        title: 'Vision Gate & Up Projections',
        subtitle: `Expands ${Dv} -> ${Iv}`,
        formula: 'g = x · W_gate, u = x · W_up',
        role: 'weights',
        targetNodeIds: resolver.pick([`vision_layer_${Lv}_gate_proj`, `vision_layer_${Lv}_up_proj`], [vFfnId]),
        edgeFlowFromIds: resolver.pick([vNorm2Id]),
        edgeFlowToIds: resolver.pick([`vision_layer_${Lv}_act`, `vision_layer_${Lv}_hadamard`], [vFfnId]),
        tensorShape: `[1, ${Ntok}, ${Iv}]`,
        minPreset: 3,
      },
      {
        id: 'vision_ffn_down',
        title: 'Vision Down Projection',
        subtitle: `Compresses ${Iv} -> ${Dv}`,
        formula: 'y = (SiLU(g) * u) · W_down',
        role: 'weights',
        targetNodeIds: resolver.pick([`vision_layer_${Lv}_down_proj`], [vFfnId]),
        edgeFlowFromIds: resolver.pick([`vision_layer_${Lv}_hadamard`], [vFfnId]),
        edgeFlowToIds: resolver.pick([vRes2Id]),
        tensorShape: `[1, ${Ntok}, ${Dv}]`,
        minPreset: 3,
      }
    )
  } else {
    stages.push(
      {
        id: 'vision_ffn_fc1',
        title: 'Vision MLP FC1 + Activation',
        subtitle: `Expands ${Dv} -> ${Iv} (${vision.activation.toUpperCase()})`,
        formula: `a = ${vision.activation.toUpperCase()}(x · W_fc1 + b_1)`,
        role: 'weights',
        targetNodeIds: resolver.pick([`vision_layer_${Lv}_fc1`, `vision_layer_${Lv}_act`], [vFfnId]),
        edgeFlowFromIds: resolver.pick([vNorm2Id]),
        edgeFlowToIds: resolver.pick([`vision_layer_${Lv}_fc2`], [vFfnId]),
        tensorShape: `[1, ${Ntok}, ${Iv}]`,
        minPreset: 3,
      },
      {
        id: 'vision_ffn_fc2',
        title: 'Vision MLP FC2',
        subtitle: `Projects ${Iv} -> ${Dv}`,
        formula: 'y = a · W_fc2 + b_2',
        role: 'weights',
        targetNodeIds: resolver.pick([`vision_layer_${Lv}_fc2`], [vFfnId]),
        edgeFlowFromIds: resolver.pick([`vision_layer_${Lv}_act`], [vFfnId]),
        edgeFlowToIds: resolver.pick([vRes2Id]),
        tensorShape: `[1, ${Ntok}, ${Dv}]`,
        minPreset: 3,
      }
    )
  }

  if (vision.layerscale) {
    stages.push({
      id: 'vision_layerscale_2',
      title: 'Vision LayerScale lambda_2',
      subtitle: `Per-channel MLP scaling [${Dv}]`,
      formula: 'diag(lambda_2) · MLP_v(h_v)',
      role: 'aggregate',
      targetNodeIds: resolver.pick([`vision_layer_${Lv}_ls2`], [vRes2Id]),
      edgeFlowFromIds: resolver.pick([vFfnId]),
      edgeFlowToIds: resolver.pick([vRes2Id]),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: 2,
    })
  }

  stages.push({
    id: 'vision_residual_2',
    title: 'Vision Residual Add 2',
    subtitle: `Completes vision encoder block ${Lv + 1}/${vision.num_layers} [1, ${Ntok}, ${Dv}]`,
    formula: 'Z_{Lv+1} = h_v + MLP_v(Norm2(h_v))',
    role: 'activation',
    targetNodeIds: resolver.pick([vRes2Id]),
    edgeFlowFromIds: resolver.pick([`vision_layer_${Lv}_ls2`, vFfnId]),
    edgeFlowToIds: resolver.pick(
      vision.num_global_layers > 0
        ? ['vision_global_layers_container']
        : vision.post_norm
          ? ['vision_post_norm']
          : isStandalone
            ? ['vision_head']
            : ['vision_projector']
    ),
    tensorShape: `[1, ${Ntok}, ${Dv}]`,
    minPreset: isStandalone ? 1 : 2,
  })

  if (vision.num_global_layers > 0) {
    stages.push({
      id: 'vision_global_encoder',
      title: `${vision.num_global_layers}x Global Gated Vision Blocks`,
      subtitle: `Cross-tile global attention across ${vision.max_num_tiles ?? 4} image tiles`,
      formula: 'Z_g = Z + tanh(g_attn) * GlobalAttn(Z)',
      role: 'vision',
      targetNodeIds: resolver.pick(['vision_global_layers_container'], [vRes2Id]),
      edgeFlowFromIds: resolver.pick([vRes2Id]),
      edgeFlowToIds: resolver.pick(['vision_post_norm', 'vision_projector']),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: 1,
    })
  }

  if (vision.post_norm) {
    stages.push({
      id: 'vision_post_norm',
      title: `Vision Post-${vision.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'}`,
      subtitle: `Final vision encoder normalization [${Dv}]`,
      formula: vision.norm_type === 'rmsnorm' ? 'Z_L / RMS(Z_L) * gamma' : 'LN_post(Z_L)',
      role: 'aggregate',
      targetNodeIds: resolver.pick(['vision_post_norm']),
      edgeFlowFromIds: resolver.pick(['vision_global_layers_container', vRes2Id]),
      edgeFlowToIds: resolver.pick(isStandalone ? ['vision_head'] : ['vision_projector']),
      tensorShape: `[1, ${Ntok}, ${Dv}]`,
      minPreset: 1,
    })
  }

  if (isStandalone) {
    const outDim = vision.num_labels ?? vision.projection_dim ?? Dv
    stages.push({
      id: 'vision_head',
      title:
        vision.head_type === 'classifier'
          ? 'Image Classifier Head'
          : vision.head_type === 'projection'
            ? 'Contrastive Projection Head'
            : vision.head_type === 'map_head'
              ? 'SigLIP MAP Attention Pool'
              : 'Vision Pooler Head',
      subtitle:
        vision.head_type === 'classifier'
          ? `Softmax over ${outDim} visual classes`
          : `Pools ${Ntok} visual tokens into [${outDim}]`,
      formula:
        vision.head_type === 'classifier'
          ? 'Softmax(W_cls · Pool(Z_L) + b)'
          : 'Head(Z_L)',
      role: 'output',
      targetNodeIds: resolver.pick(['vision_head'], ['vision_post_norm', vRes2Id]),
      edgeFlowFromIds: resolver.pick(['vision_post_norm', vRes2Id]),
      edgeFlowToIds: [],
      tensorShape: `[1, ${outDim}]`,
      topPredictions: buildVisionPredictions(vision),
      minPreset: 1,
    })
  }

  return stages
}

function buildTextStreamInputStages(opts: {
  spec: ArchSpec
  tokens: FlowToken[]
  prompt: string
  resolver: IdResolver
  afterEmbedTargets: string[]
}): RawFlowStage[] {
  const { spec, tokens, prompt, resolver, afterEmbedTargets } = opts
  const S = Math.max(1, tokens.length)
  const H = spec.hidden_size
  const tokTargets = resolver.pick(['tokens_io'], ['embed_tokens'])
  const embTargets = resolver.pick(['embed_tokens'])
  const vocabDisplay = spec.vocab_size != null ? spec.vocab_size.toLocaleString() : 'V'

  const stages: RawFlowStage[] = [
    {
      id: 'input_tokens',
      title: 'Input Prompt Stream',
      subtitle: `"${prompt}" (${S} token${S === 1 ? '' : 's'})`,
      formula: `text -> [${tokens.map(t => `"${t.text}"`).join(', ')}]`,
      role: 'input',
      targetNodeIds: tokTargets,
      edgeFlowFromIds: [],
      edgeFlowToIds: tokTargets,
      tensorShape: `[1, ${S}]`,
      minPreset: 1,
    },
    {
      id: 'tokenizer',
      title: 'Subword Tokenizer',
      subtitle: `Maps ${S} text piece${S === 1 ? '' : 's'} to vocab IDs (V=${vocabDisplay})`,
      formula: `ids = [${tokens.map(t => t.tokenId).join(', ')}]`,
      role: 'tokenizer',
      targetNodeIds: tokTargets,
      edgeFlowFromIds: tokTargets,
      edgeFlowToIds: embTargets,
      tensorShape: `[1, ${S}] (int32)`,
      minPreset: 1,
    },
    {
      id: 'embed_tokens',
      title: 'Token Embedding Lookup',
      subtitle: `Gathers ${S} rows from W_E [${vocabDisplay} x ${H}]`,
      formula: spec.positional === 'learned' ? 'X_0 = W_E[ids] + W_pos[0..S-1]' : 'X_0 = W_E[ids]',
      role: 'weights',
      targetNodeIds: resolver.pick(
        spec.positional === 'learned' ? ['embed_tokens', 'pos_embedding'] : ['embed_tokens']
      ),
      edgeFlowFromIds: tokTargets,
      edgeFlowToIds: afterEmbedTargets,
      tensorShape: `[1, ${S}, ${H}]`,
      minPreset: 1,
    },
  ]

  return stages
}

function buildDecoderLayerAndHeadStages(opts: {
  spec: ArchSpec
  tokens: FlowToken[]
  prompt: string
  L: number
  seqLen: number
  incomingNodeIds: string[]
  isVlmPrefixBidir: boolean
  prefixLen: number
  resolver: IdResolver
}): RawFlowStage[] {
  const { spec, tokens, prompt, L, seqLen: S, incomingNodeIds, isVlmPrefixBidir, prefixLen, resolver } = opts
  const H = spec.hidden_size
  const I = spec.intermediate_size
  const qHeads = spec.attention.num_heads
  const kvHeads = spec.attention.num_kv_heads
  const headDim = spec.attention.head_dim
  const qDim = qHeads * headDim
  const kvDim = kvHeads * headDim
  const normName = spec.norm_type === 'layernorm' ? 'LayerNorm' : 'RMSNorm'

  const norm1Id = `layer_${L}_norm1`
  const postAttnNormId = `layer_${L}_post_attn_norm`
  const isCrossLayer =
    spec.modality === 'vlm' &&
    spec.fusion?.strategy === 'cross_attention' &&
    spec.fusion.cross_attention_layers.includes(L)
  const attnId = isCrossLayer ? `layer_${L}_cross_attention` : `layer_${L}_attention`
  const res1Id = `layer_${L}_res1`
  const norm2Id = `layer_${L}_norm2`
  const postFfnNormId = `layer_${L}_post_ffn_norm`
  const isMoe = isLayerMoe(spec, L)
  const ffnId = isMoe ? `layer_${L}_moe` : `layer_${L}_ffn`
  const res2Id = `layer_${L}_res2`

  const isSlidingLlm = Boolean(
    spec.attention.sliding_window && (!spec.layer_types || spec.layer_types[L] === 'sliding_attention')
  )
  const maskKind: AttentionMaskKind = isCrossLayer
    ? 'cross_attention'
    : isVlmPrefixBidir
      ? 'prefix_bidirectional'
      : isSlidingLlm
        ? 'sliding_window'
        : 'causal'

  const tokLabels = Array.from({ length: Math.min(10, S) }, (_, idx) => {
    if (isVlmPrefixBidir && idx < prefixLen) return `V${idx}`
    const textIdx = isVlmPrefixBidir ? idx - prefixLen : idx
    return tokens[textIdx]?.text ?? `t${idx}`
  })

  const delta = deltaAt(spec, L)
  const attnMatrix = delta || spec.delta?.indexBudget ? undefined : buildAttentionMatrix({
    size: tokLabels.length,
    mask: maskKind,
    seed: fnv1a32(`${spec.name}:dec:${L}:${prompt}`),
    windowSize: spec.attention.sliding_window,
    prefixLen,
    rowLabels: tokLabels,
    colLabels: tokLabels,
  })

  const stages: RawFlowStage[] = []

  const norm1Stage: RawFlowStage = {
    id: 'norm_1',
    title: spec.norm_mode === 'post' ? `Post-Attn ${normName} (L=${L})` : `${normName} 1 (L=${L})`,
    subtitle: spec.norm_mode === 'post' ? `Normalizes attention output [${H}]` : `Normalizes residual stream [${H}]`,
    formula: spec.norm_type === 'layernorm' ? 'LN_1(x) = (x - mu)/sigma * gamma + beta' : 'RMSNorm(x) = x / sqrt(mean(x^2)+eps) * gamma',
    role: 'aggregate',
    targetNodeIds: resolver.pick([norm1Id]),
    edgeFlowFromIds: spec.norm_mode === 'post' ? resolver.pick([attnId]) : incomingNodeIds,
    edgeFlowToIds: spec.norm_mode === 'post' ? resolver.pick([res1Id]) : resolver.pick([attnId]),
    tensorShape: `[1, ${S}, ${H}]`,
    minPreset: 1,
  }

  const table = tableAt(spec, L)
  if (table) {
    const lookup = resolver.pick([`layer_${L}_ngram_table`])
    const update = resolver.pick([`layer_${L}_ple_update`])
    const heads = (table.order - 1) * table.headsPerOrder
    stages.push({
      id: 'ngram_table', title: 'N-gram table lookup', role: 'weights',
      subtitle: `${heads} hashed rows per token · ${table.width} features per row`,
      formula: 'E = concat(table[hash(token history) % head sizes + offsets])',
      targetNodeIds: lookup, edgeFlowFromIds: resolver.pick(['tokens_io']), edgeFlowToIds: update,
      tensorShape: `[1, ${S}, ${heads * table.width}]`, minPreset: 1,
    }, {
      id: 'ple_update', title: 'Gated n-gram injection', role: 'aggregate',
      subtitle: `Per-stream gates · causal kernel ${table.kernel} · dilation ${table.order}`,
      formula: 'G = gate(X, K(E)) ⊙ V(E), X ← X + G + SiLU(Conv1d(RMSNorm(G)))',
      targetNodeIds: update, edgeFlowFromIds: [...incomingNodeIds, ...lookup], edgeFlowToIds: resolver.pick([norm1Id]),
      tensorShape: `[1, ${S}, ${(spec.delta?.streams ?? 1) * H}]`, minPreset: 1,
    })
    norm1Stage.edgeFlowFromIds = update
  }

  const attnMacroStage: RawFlowStage = {
    id: 'attention',
    title: isCrossLayer
      ? `Cross-Attention (L=${L})`
      : spec.attention.kind === 'MLA'
        ? `Multi-Head Latent Attention (L=${L})`
        : `${spec.attention.kind} Self-Attention (L=${L})`,
    subtitle: isCrossLayer
      ? `${qHeads} Q_text heads attending to K_vis, V_vis`
      : `${qHeads} Q heads, ${kvHeads} KV groups, d=${headDim}${
          isVlmPrefixBidir
            ? isSlidingLlm
              ? ` · Prefix-Bidir + Sliding (W=${spec.attention.sliding_window})`
              : ' · Prefix-Bidir + Full Causal'
            : maskKind === 'sliding_window'
              ? ` · Sliding Window (W=${spec.attention.sliding_window})`
              : ' · Causal'
        }`,
    formula:
      spec.attention.kind === 'MLA'
        ? 'Softmax((Q_nope·K_nope^T + Q_rope·K_rope^T) / sqrt(d_qk) + M) · V'
        : isVlmPrefixBidir
          ? `Softmax(Q·K^T / sqrt(${headDim}) + M_prefix_bidir) · V`
          : maskKind === 'sliding_window'
            ? `Softmax(Q·K^T / sqrt(${headDim}) + M_sliding) · V`
            : `Softmax(Q·K^T / sqrt(${headDim}) + M_causal) · V`,
    role: 'activation',
    targetNodeIds: resolver.pick([attnId]),
    edgeFlowFromIds: spec.norm_mode === 'post' ? incomingNodeIds : resolver.pick([norm1Id]),
    edgeFlowToIds: resolver.pick(
      spec.norm_mode === 'sandwich'
        ? [postAttnNormId]
        : spec.norm_mode === 'post'
          ? [norm1Id]
          : spec.norm_mode === 'parallel'
            ? [res2Id]
            : [res1Id]
    ),
    tensorShape: `[1, ${S}, ${H}]`,
    attentionMatrix: attnMatrix,
    minPreset: 1,
  }

  const attnDetailStages: RawFlowStage[] = []
  if (spec.delta?.streams) {
    norm1Stage.title = 'Attention hyper-connection'
    norm1Stage.subtitle = `Mix ${spec.delta.streams} residual streams`
    norm1Stage.formula = 'X = mix(residual streams)'
  }
  if (!delta && spec.delta?.indexBudget) {
    attnMacroStage.title = `Indexed GQA (L=${L})`
    attnMacroStage.subtitle = `Sparse attention · index budget ${spec.delta.indexBudget} tokens`
    attnMacroStage.formula = 'Softmax(Q · Kᵀ / √d + indexed causal mask) · V'
  }
  if (delta) {
    attnMacroStage.title = `Gated DeltaNet (L=${L})`
    attnMacroStage.subtitle = `${delta.keyHeads} key heads · ${delta.valueHeads} value heads`
    attnMacroStage.formula = 'Causal convolution → recurrent delta update → gated output'
    const steps = deltaSteps(delta, H)
    const target = (i: number) => resolver.pick([`layer_${L}_${steps[i].id}`], [attnId])
    steps.forEach(({ id, title, subtitle, formula, width }, i) => {
      attnDetailStages.push({
        id, title, subtitle, formula, role: 'activation', minPreset: 2,
        targetNodeIds: target(i), edgeFlowFromIds: i ? target(i - 1) : resolver.pick([norm1Id]),
        edgeFlowToIds: i + 1 < steps.length ? target(i + 1) : resolver.pick([res1Id]),
        tensorShape: id === 'delta_state' ? `[1, ${delta.valueHeads}, ${delta.keyDim}, ${delta.valueDim}]` : `[1, ${S}, ${width}]`,
      })
    })
  } else if (spec.attention.kind === 'MLA' && spec.attention.mla && !isCrossLayer) {
    const m = spec.attention.mla
    const qkDim = m.qk_nope_head_dim + m.qk_rope_head_dim
    attnDetailStages.push(
      {
        id: 'mla_latent_proj',
        title: 'MLA Low-Rank Latent Compression',
        subtitle: `Compresses KV to c_KV[${m.kv_lora_rank}] + k_rope[${m.qk_rope_head_dim}]`,
        formula: 'c_KV, k_rope = kv_a_proj(x); c_Q = q_a_proj(x)',
        role: 'weights',
        targetNodeIds: resolver.pick([`layer_${L}_qa`, `layer_${L}_qa_norm`, `layer_${L}_kva`, `layer_${L}_kva_norm`], [attnId]),
        edgeFlowFromIds: spec.norm_mode === 'post' ? incomingNodeIds : resolver.pick([norm1Id]),
        edgeFlowToIds: resolver.pick([`layer_${L}_qb`, `layer_${L}_kvb`, attnId]),
        tensorShape: `[1, ${S}, ${m.kv_lora_rank + m.qk_rope_head_dim}]`,
        minPreset: 2,
      },
      {
        id: 'mla_up_proj',
        title: 'MLA Head Up-Projection',
        subtitle: `Expands latents into ${qHeads} heads (d_nope=${m.qk_nope_head_dim}, d_v=${m.v_head_dim})`,
        formula: 'Q = q_b_proj(Norm(c_Q)), [K_nope, V] = kv_b_proj(Norm(c_KV))',
        role: 'weights',
        targetNodeIds: resolver.pick([`layer_${L}_qb`, `layer_${L}_kvb`], [attnId]),
        edgeFlowFromIds: resolver.pick([`layer_${L}_qa_norm`, `layer_${L}_kva_norm`], [attnId]),
        edgeFlowToIds: resolver.pick([`layer_${L}_decoupled_rope`, `layer_${L}_attn_scores`, attnId]),
        tensorShape: `[1, ${qHeads}, ${S}, ${qkDim}]`,
        minPreset: 2,
      },
      {
        id: 'rope',
        title: 'Decoupled RoPE (q_rope, k_rope)',
        subtitle: `Rotates d_rope=${m.qk_rope_head_dim} (theta=${spec.rope_theta ?? 10000})`,
        formula: 'q_rope = R(m) · q_rope, k_rope = R(m) · k_rope',
        role: 'activation',
        targetNodeIds: resolver.pick([`layer_${L}_decoupled_rope`], [attnId]),
        edgeFlowFromIds: resolver.pick([`layer_${L}_qb`, `layer_${L}_kva`], [attnId]),
        edgeFlowToIds: resolver.pick([`layer_${L}_attn_scores`, attnId]),
        tensorShape: `[1, ${qHeads}, ${S}, ${m.qk_rope_head_dim}]`,
        minPreset: 2,
      },
      {
        id: 'attn_scores_softmax',
        title: 'Causal Mask + Softmax',
        subtitle: `Upper triangle masked to 0 [${qHeads}, ${S}, ${S}]`,
        formula: `Softmax((Q·K^T) / sqrt(${qkDim}) + M_causal)`,
        role: 'aggregate',
        targetNodeIds: resolver.pick([`layer_${L}_attn_scores`, `layer_${L}_softmax`], [attnId]),
        edgeFlowFromIds: resolver.pick([`layer_${L}_decoupled_rope`], [attnId]),
        edgeFlowToIds: resolver.pick([`layer_${L}_attn_ctx`, attnId]),
        tensorShape: `[1, ${qHeads}, ${S}, ${S}]`,
        attentionMatrix: attnMatrix,
        minPreset: 3,
      },
      {
        id: 'attn_context',
        title: 'MLA Value Aggregation',
        subtitle: `Weighted sum over ${qHeads} V heads`,
        formula: 'Context = Softmax_scores · V',
        role: 'activation',
        targetNodeIds: resolver.pick([`layer_${L}_attn_ctx`], [attnId]),
        edgeFlowFromIds: resolver.pick([`layer_${L}_softmax`], [attnId]),
        edgeFlowToIds: resolver.pick([`layer_${L}_o_proj`, attnId]),
        tensorShape: `[1, ${S}, ${qHeads * m.v_head_dim}]`,
        minPreset: 3,
      },
      {
        id: 'o_proj',
        title: 'Output Projection (o_proj)',
        subtitle: `${qHeads * m.v_head_dim} -> ${H}`,
        formula: 'O = Context · W_o',
        role: 'weights',
        targetNodeIds: resolver.pick([`layer_${L}_o_proj`], [attnId]),
        edgeFlowFromIds: resolver.pick([`layer_${L}_attn_ctx`], [attnId]),
        edgeFlowToIds: resolver.pick([res1Id]),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 2,
      }
    )
  } else {
    const qkvTargets = isCrossLayer
      ? [`layer_${L}_cross_q_proj`, `layer_${L}_cross_k_proj`, `layer_${L}_cross_v_proj`]
      : spec.attention.qkv_fused
        ? [`layer_${L}_qkv_proj`]
        : [`layer_${L}_q_proj`, `layer_${L}_k_proj`, `layer_${L}_v_proj`]
    const qkNormId = isCrossLayer ? `layer_${L}_cross_qk_norm` : `layer_${L}_qk_norm`
    const ropeId = `layer_${L}_rope`
    const scoresId = isCrossLayer ? `layer_${L}_cross_scores` : `layer_${L}_attn_scores`
    const softmaxId = isCrossLayer ? `layer_${L}_cross_softmax` : `layer_${L}_softmax`
    const ctxId = isCrossLayer ? `layer_${L}_cross_ctx` : `layer_${L}_attn_ctx`
    const oProjId = isCrossLayer ? `layer_${L}_cross_o_proj` : `layer_${L}_o_proj`

    attnDetailStages.push({
      id: 'qkv_proj',
      title: isCrossLayer ? 'Cross-Attn Q_text, K_vis, V_vis Projections' : 'Q, K, V Projections',
      subtitle: spec.delta ? `${H} → Q + gate [2 × ${qDim}], K/V [${kvDim} each]` : `${H} -> Q[${qDim}], K[${kvDim}], V[${kvDim}]`,
      formula: spec.delta ? '[Q, gate] = split(X · W_q), K = X · W_k, V = X · W_v' : isCrossLayer ? 'Q = X_txt·W_q, K = Z_vis·W_k, V = Z_vis·W_v' : 'Q = x·W_q, K = x·W_k, V = x·W_v',
      role: 'weights',
      targetNodeIds: resolver.pick(qkvTargets, [attnId]),
      edgeFlowFromIds: spec.norm_mode === 'post' ? incomingNodeIds : resolver.pick([norm1Id]),
      edgeFlowToIds: resolver.pick([qkNormId, ropeId, scoresId, attnId]),
      tensorShape: isCrossLayer
        ? `Q:[1,${qHeads},${S},${headDim}], KV:[1,${kvHeads},N_vis,${headDim}]`
        : kvHeads !== qHeads
          ? `Q:[1,${qHeads},${S},${headDim}], KV:[1,${kvHeads},${S},${headDim}]`
          : `[1, ${qHeads}, ${S}, ${headDim}]`,
      minPreset: 2,
    })

    if (spec.attention.qk_norm || isCrossLayer) {
      attnDetailStages.push({
        id: 'qk_norm',
        title: 'QK-Norm (RMSNorm on Q & K)',
        subtitle: spec.attention.qk_norm_per_head === false
          ? `Before splitting heads: Q[${qDim}], K[${kvDim}]`
          : `Per-head stabilization [${headDim}]`,
        formula: 'Q = RMSNorm(Q), K = RMSNorm(K)',
        role: 'aggregate',
        targetNodeIds: resolver.pick([qkNormId], [attnId]),
        edgeFlowFromIds: resolver.pick(qkvTargets, [attnId]),
        edgeFlowToIds: resolver.pick([ropeId, scoresId, attnId]),
        tensorShape: `[1, ${qHeads}, ${S}, ${headDim}]`,
        minPreset: 2,
      })
    }

    if (!isCrossLayer && (usesRope(spec, L) || spec.fusion?.mrope_section)) {
      const isMrope = Boolean(spec.modality === 'vlm' && spec.fusion?.mrope_section)
      attnDetailStages.push({
        id: 'rope',
        title: isMrope ? '3D M-RoPE (T, H, W)' : 'Rotary Position Embedding (RoPE)',
        subtitle: isMrope
          ? `Sections [${spec.fusion!.mrope_section!.join(', ')}] · theta=${spec.rope_theta ?? 1000000}`
          : `Rotates Q, K by token index (theta=${spec.rope_theta ?? 10000})`,
        formula: isMrope ? 'R_3D(t, h, w) · [Q, K]' : 'R(m, theta) · [Q, K]',
        role: 'activation',
        targetNodeIds: resolver.pick([ropeId], [attnId]),
        edgeFlowFromIds: resolver.pick([qkNormId, ...qkvTargets], [attnId]),
        edgeFlowToIds: resolver.pick([scoresId, attnId]),
        tensorShape: `[1, ${qHeads}, ${S}, ${headDim}]`,
        minPreset: 2,
      })
    }

    attnDetailStages.push(
      {
        id: 'attn_scores_softmax',
        title: spec.delta?.indexBudget ? 'Indexed causal mask + softmax' : isCrossLayer
          ? 'Cross-Attention Softmax'
          : isVlmPrefixBidir
            ? 'Prefix-Bidirectional + Causal Softmax'
            : maskKind === 'sliding_window'
              ? `Sliding Window Causal (W=${spec.attention.sliding_window}) + Softmax`
              : 'Causal Mask + Softmax',
        subtitle: spec.delta?.indexBudget ? `Input-dependent selection · budget ${spec.delta.indexBudget}` : isCrossLayer
          ? `Full attention over visual keys [${qHeads}, ${S}, N_vis]`
          : isVlmPrefixBidir
            ? `Bidirectional on image prefix, causal on text [${qHeads}, ${S}, ${S}]`
            : maskKind === 'sliding_window'
              ? `Banded lower-triangular i - ${spec.attention.sliding_window} < j <= i [${qHeads}, ${S}, ${S}]`
              : `Lower-triangular causal mask (upper triangle = 0) [${qHeads}, ${S}, ${S}]`,
        formula: spec.delta?.indexBudget ? 'Softmax(Q · Kᵀ / √d + indexed causal mask)' : isCrossLayer
          ? `Softmax(Q_txt · K_vis^T / sqrt(${headDim}))`
          : isVlmPrefixBidir
            ? `Softmax(Q · K^T / sqrt(${headDim}) + M_prefix_bidir)`
            : maskKind === 'sliding_window'
              ? `Softmax(Q · K^T / sqrt(${headDim}) + M_sliding)`
              : `Softmax(Q · K^T / sqrt(${headDim}) + M_causal)`,
        role: 'aggregate',
        targetNodeIds: resolver.pick([scoresId, softmaxId], [attnId]),
        edgeFlowFromIds: resolver.pick([ropeId, qkNormId, ...qkvTargets], [attnId]),
        edgeFlowToIds: resolver.pick([ctxId, attnId]),
        tensorShape: `[1, ${qHeads}, ${S}, ${S}]`,
        attentionMatrix: attnMatrix,
        minPreset: 3,
      },
      {
        id: 'attn_context',
        title: 'Attention Context (Scores · V)',
        subtitle: `Aggregates V vectors across ${qHeads} heads [1, ${S}, ${qDim}]`,
        formula: 'Context = P_attn · V',
        role: 'activation',
        targetNodeIds: resolver.pick([ctxId], [attnId]),
        edgeFlowFromIds: resolver.pick([softmaxId], [attnId]),
        edgeFlowToIds: resolver.pick([oProjId], [attnId]),
        tensorShape: `[1, ${S}, ${qDim}]`,
        minPreset: 3,
      },
      {
        id: 'o_proj',
        title: 'Output Projection (o_proj)',
        subtitle: `${qDim} -> ${H}`,
        formula: spec.delta ? 'O = (Context ⊙ sigmoid(gate)) · W_o' : isCrossLayer ? 'O = tanh(gate) * (Context · W_o)' : 'O = Context · W_o',
        role: 'weights',
        targetNodeIds: resolver.pick(
          isCrossLayer ? [oProjId, `layer_${L}_cross_gate`] : [oProjId],
          [attnId]
        ),
        edgeFlowFromIds: resolver.pick([ctxId], [attnId]),
        edgeFlowToIds: spec.norm_mode === 'post' ? resolver.pick([norm1Id]) : resolver.pick([postAttnNormId, res1Id]),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 2,
      }
    )
  }

  if (spec.norm_mode === 'post') {
    stages.push(attnMacroStage, ...attnDetailStages, norm1Stage)
  } else {
    stages.push(norm1Stage, attnMacroStage, ...attnDetailStages)
  }

  if (spec.norm_mode === 'sandwich') {
    stages.push({
      id: 'post_attn_norm',
      title: `Post-Attn ${normName} (L=${L})`,
      subtitle: `Sandwich norm before residual add [${H}]`,
      formula: 'RMSNorm_post_attn(O)',
      role: 'aggregate',
      targetNodeIds: resolver.pick([postAttnNormId]),
      edgeFlowFromIds: resolver.pick([attnId]),
      edgeFlowToIds: resolver.pick([res1Id]),
      tensorShape: `[1, ${S}, ${H}]`,
      minPreset: 2,
    })
  }

  if (spec.norm_mode !== 'parallel') {
    stages.push({
      id: 'residual_1',
      title: 'Residual Add 1',
      subtitle: `Adds attention output to residual stream [1, ${S}, ${H}]`,
      formula: 'x_mid = x + Attn_out',
      role: 'activation',
      targetNodeIds: resolver.pick([res1Id]),
      edgeFlowFromIds: resolver.pick([postAttnNormId, norm1Id, attnId]),
      edgeFlowToIds: resolver.pick([norm2Id, ffnId]),
      tensorShape: `[1, ${S}, ${H}]`,
      minPreset: 1,
    })
  }

  const norm2Stage: RawFlowStage = {
    id: 'norm_2',
    title: spec.delta?.streams ? 'MLP hyper-connection' : spec.norm_mode === 'post' ? `Post-FFN ${normName} (L=${L})` : `${normName} 2 (L=${L})`,
    subtitle: spec.delta?.streams ? `Mix ${spec.delta.streams} residual streams` : spec.norm_mode === 'post' ? `Normalizes FFN output [${H}]` : `Normalizes activations before ${isMoe ? 'MoE' : 'FFN'} [${H}]`,
    formula: spec.delta?.streams ? 'X = mix(residual streams)' : spec.norm_mode === 'post' ? 'RMSNorm_2(FFN(x_mid))' : spec.norm_type === 'layernorm' ? 'LN_2(x_mid)' : 'RMSNorm_2(x_mid)',
    role: 'aggregate',
    targetNodeIds: resolver.pick([norm2Id]),
    edgeFlowFromIds: spec.norm_mode === 'post' ? resolver.pick([ffnId]) : resolver.pick([res1Id]),
    edgeFlowToIds: spec.norm_mode === 'post' ? resolver.pick([res2Id]) : resolver.pick([ffnId]),
    tensorShape: `[1, ${S}, ${H}]`,
    minPreset: 1,
  }

  const moeRouting = buildMoeRouting(spec, L, prompt)
  const actLabel = (spec.activation || 'silu').toUpperCase()
  const isGated = spec.is_gated_mlp !== false

  const ffnMacroStage: RawFlowStage = isMoe && moeRouting
    ? {
        id: 'ffn_or_moe',
        title: `Sparse MoE (Top-${moeRouting.expertsPerTok} of ${moeRouting.numExperts})`,
        subtitle: `Routes each token to ${moeRouting.expertsPerTok} active experts${spec.moe?.shared_experts ? ` + ${spec.moe.shared_experts} shared` : ''}`,
        formula: `sum_{e in TopK} g_e(x) · Expert_e(x)${spec.moe?.shared_experts ? ' + Shared(x)' : ''}`,
        role: 'weights',
        targetNodeIds: resolver.pick([ffnId]),
        edgeFlowFromIds: spec.norm_mode === 'post' ? resolver.pick([res1Id]) : resolver.pick([norm2Id, res1Id]),
        edgeFlowToIds: spec.norm_mode === 'post' ? resolver.pick([norm2Id]) : resolver.pick([postFfnNormId, res2Id]),
        tensorShape: `[1, ${S}, ${H}]`,
        moeRouting,
        minPreset: 1,
      }
    : {
        id: 'ffn_or_moe',
        title: isGated ? `${actLabel === 'SILU' ? 'SwiGLU' : actLabel} Feed-Forward` : '2-Layer MLP Feed-Forward',
        subtitle: `${H} -> ${I} -> ${H}`,
        formula: isGated
          ? `W_down · (${actLabel}(W_gate · x) * (W_up · x))`
          : `W_fc2 · ${actLabel}(W_fc1 · x)`,
        role: 'weights',
        targetNodeIds: resolver.pick([ffnId]),
        edgeFlowFromIds: spec.norm_mode === 'post' ? resolver.pick([res1Id]) : resolver.pick([norm2Id, res1Id]),
        edgeFlowToIds: spec.norm_mode === 'post' ? resolver.pick([norm2Id]) : resolver.pick([postFfnNormId, res2Id]),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 1,
      }

  const ffnDetailStages: RawFlowStage[] = []
  if (isMoe && moeRouting) {
    ffnDetailStages.push(
      {
        id: 'moe_router',
        title: `MoE Router Gating (Top-${moeRouting.expertsPerTok})`,
        subtitle: `Softmax scores over ${moeRouting.numExperts} experts -> active [${moeRouting.activeExperts.join(', ')}]`,
        formula: `g = Softmax(TopK(x · W_router, k=${moeRouting.expertsPerTok}))`,
        role: 'aggregate',
        targetNodeIds: resolver.pick([`layer_${L}_router`], [ffnId]),
        edgeFlowFromIds: resolver.pick([norm2Id]),
        edgeFlowToIds: resolver.pick([`layer_${L}_routed_experts`, `layer_${L}_shared_experts`], [ffnId]),
        tensorShape: `[1, ${S}, ${moeRouting.numExperts}]`,
        moeRouting,
        minPreset: 2,
      },
      {
        id: 'moe_experts',
        title: 'Active Routed & Shared Experts',
        subtitle: `${moeRouting.expertsPerTok} active expert FFNs [I=${spec.moe!.moe_intermediate_size}]`,
        formula: `sum_{e in [${moeRouting.activeExperts.slice(0, 4).join(',')}]} g_e · FFN_e(x)`,
        role: 'weights',
        targetNodeIds: resolver.pick([`layer_${L}_routed_experts`, `layer_${L}_shared_experts`], [ffnId]),
        edgeFlowFromIds: resolver.pick([`layer_${L}_router`], [ffnId]),
        edgeFlowToIds: resolver.pick([res2Id]),
        tensorShape: `[1, ${S}, ${moeRouting.expertsPerTok}, ${spec.moe!.moe_intermediate_size}] -> [1, ${S}, ${H}]`,
        moeRouting,
        minPreset: 2,
      }
    )
  } else if (isGated) {
    const hasFused = resolver.has(`layer_${L}_gate_up_fused`)
    ffnDetailStages.push(
      {
        id: 'ffn_gate_up',
        title: hasFused ? 'Fused Gate+Up Projection' : 'Gate & Up Projections',
        subtitle: `Expands ${H} -> ${I}`,
        formula: hasFused ? '[g, u] = x · W_gate_up' : 'g = x · W_gate, u = x · W_up',
        role: 'weights',
        targetNodeIds: resolver.pick(
          hasFused ? [`layer_${L}_gate_up_fused`] : [`layer_${L}_gate_proj`, `layer_${L}_up_proj`],
          [ffnId]
        ),
        edgeFlowFromIds: spec.norm_mode === 'post' ? resolver.pick([res1Id]) : resolver.pick([norm2Id, res1Id]),
        edgeFlowToIds: resolver.pick([`layer_${L}_act`, `layer_${L}_hadamard`], [ffnId]),
        tensorShape: `[1, ${S}, ${I}]`,
        minPreset: 2,
      },
      {
        id: 'ffn_activation',
        title: `${actLabel}(Gate) * Up`,
        subtitle: `Gated elementwise product [1, ${S}, ${I}]`,
        formula: `h_ffn = ${actLabel}(g) * u`,
        role: 'activation',
        targetNodeIds: resolver.pick([`layer_${L}_act`, `layer_${L}_hadamard`], [ffnId]),
        edgeFlowFromIds: resolver.pick(
          hasFused ? [`layer_${L}_gate_up_fused`] : [`layer_${L}_gate_proj`, `layer_${L}_up_proj`],
          [ffnId]
        ),
        edgeFlowToIds: resolver.pick([`layer_${L}_down_proj`], [ffnId]),
        tensorShape: `[1, ${S}, ${I}]`,
        minPreset: 3,
      },
      {
        id: 'ffn_down',
        title: 'Down Projection (down_proj)',
        subtitle: `Projects ${I} -> ${H}`,
        formula: 'y_ffn = h_ffn · W_down',
        role: 'weights',
        targetNodeIds: resolver.pick([`layer_${L}_down_proj`], [ffnId]),
        edgeFlowFromIds: resolver.pick([`layer_${L}_hadamard`], [ffnId]),
        edgeFlowToIds: spec.norm_mode === 'post' ? resolver.pick([norm2Id]) : resolver.pick([postFfnNormId, res2Id]),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 2,
      }
    )
  } else {
    ffnDetailStages.push(
      {
        id: 'ffn_fc1',
        title: 'MLP Up Projection (fc1)',
        subtitle: `Expands ${H} -> ${I}`,
        formula: 'h_1 = x · W_fc1 + b_1',
        role: 'weights',
        targetNodeIds: resolver.pick([`layer_${L}_fc1`], [ffnId]),
        edgeFlowFromIds: spec.norm_mode === 'post' ? resolver.pick([res1Id]) : resolver.pick([norm2Id, res1Id]),
        edgeFlowToIds: resolver.pick([`layer_${L}_act`], [ffnId]),
        tensorShape: `[1, ${S}, ${I}]`,
        minPreset: 2,
      },
      {
        id: 'ffn_activation',
        title: `${actLabel} Activation`,
        subtitle: `Elementwise non-linearity [1, ${S}, ${I}]`,
        formula: `h_act = ${actLabel}(h_1)`,
        role: 'activation',
        targetNodeIds: resolver.pick([`layer_${L}_act`], [ffnId]),
        edgeFlowFromIds: resolver.pick([`layer_${L}_fc1`], [ffnId]),
        edgeFlowToIds: resolver.pick([`layer_${L}_fc2`], [ffnId]),
        tensorShape: `[1, ${S}, ${I}]`,
        minPreset: 3,
      },
      {
        id: 'ffn_fc2',
        title: 'MLP Down Projection (fc2)',
        subtitle: `Projects ${I} -> ${H}`,
        formula: 'y_ffn = h_act · W_fc2 + b_2',
        role: 'weights',
        targetNodeIds: resolver.pick([`layer_${L}_fc2`], [ffnId]),
        edgeFlowFromIds: resolver.pick([`layer_${L}_act`], [ffnId]),
        edgeFlowToIds: spec.norm_mode === 'post' ? resolver.pick([norm2Id]) : resolver.pick([postFfnNormId, res2Id]),
        tensorShape: `[1, ${S}, ${H}]`,
        minPreset: 2,
      }
    )
  }

  if (spec.norm_mode === 'parallel') {
    stages.push(ffnMacroStage, ...ffnDetailStages)
  } else if (spec.norm_mode === 'post') {
    stages.push(ffnMacroStage, ...ffnDetailStages, norm2Stage)
  } else {
    stages.push(norm2Stage, ffnMacroStage, ...ffnDetailStages)
  }

  if (spec.norm_mode === 'sandwich') {
    stages.push({
      id: 'post_ffn_norm',
      title: `Post-FFN ${normName} (L=${L})`,
      subtitle: `Sandwich norm before residual add [${H}]`,
      formula: 'RMSNorm_post_ffn(y_ffn)',
      role: 'aggregate',
      targetNodeIds: resolver.pick([postFfnNormId]),
      edgeFlowFromIds: resolver.pick([ffnId]),
      edgeFlowToIds: resolver.pick([res2Id]),
      tensorShape: `[1, ${S}, ${H}]`,
      minPreset: 2,
    })
  }

  stages.push({
    id: 'residual_2',
    title: 'Residual Add 2',
    subtitle: `Completes transformer block ${L + 1}/${spec.num_layers} [1, ${S}, ${H}]`,
    formula: 'x_out = x_mid + FFN_out',
    role: 'activation',
    targetNodeIds: resolver.pick([res2Id]),
    edgeFlowFromIds: resolver.pick([postFfnNormId, norm2Id, ffnId]),
    edgeFlowToIds: resolver.pick(['final_norm']),
    tensorShape: `[1, ${S}, ${H}]`,
    minPreset: 1,
  })

  const vocabLabel = spec.vocab_size != null ? spec.vocab_size.toLocaleString() : 'vocab'
  const vocabShape = spec.vocab_size != null ? String(spec.vocab_size) : 'V'
  stages.push(
    {
      id: 'final_norm',
      title: `Final ${normName}`,
      subtitle: `Normalizes final layer output after ${spec.num_layers} layers [${H}]`,
      formula: spec.norm_type === 'layernorm' ? 'LN_final(X_L)' : 'RMSNorm_final(X_L)',
      role: 'aggregate',
      targetNodeIds: resolver.pick(['final_norm']),
      edgeFlowFromIds: resolver.pick([res2Id]),
      edgeFlowToIds: resolver.pick(['lm_head']),
      tensorShape: `[1, ${S}, ${H}]`,
      minPreset: 1,
    },
    {
      id: 'lm_head',
      title: spec.tied_embeddings ? 'LM Head (Tied to Embed)' : 'LM Head Unembedding',
      subtitle: `Projects ${H} -> ${vocabLabel} vocabulary logits`,
      formula: 'logits = h_final · W_lm_head^T',
      role: 'weights',
      targetNodeIds: resolver.pick(['lm_head']),
      edgeFlowFromIds: resolver.pick(['final_norm']),
      edgeFlowToIds: resolver.pick(['lm_head']),
      tensorShape: `[1, ${S}, ${vocabShape}]`,
      minPreset: 1,
    },
    {
      id: 'output_logits',
      title: 'Next-Token Probabilities',
      subtitle: `Softmax over last-position logits [1, ${vocabLabel}]`,
      formula: 'P(x_{t+1} | x_{<=t}) = Softmax(logits[-1])',
      role: 'output',
      targetNodeIds: resolver.pick(['lm_head']),
      edgeFlowFromIds: resolver.pick(['lm_head']),
      edgeFlowToIds: [],
      tensorShape: `[1, ${vocabShape}]`,
      topPredictions: buildTextPredictions(prompt, spec),
      minPreset: 1,
    }
  )

  return stages
}

const STAGE_ANIMATION_KIND_MAP: Record<string, FlowAnimationKind> = {
  input_tokens: 'tokens',
  tokenizer: 'tokens',
  embed_tokens: 'embed',
  ngram_table: 'embed',
  image_input: 'patchify',
  patch_embed: 'patchify',
  cls_pos_embed: 'patchify',
  vision_global_encoder: 'patchify',
  vision_pre_norm: 'norm',
  vision_norm_1: 'norm',
  vision_norm_2: 'norm',
  vision_qk_norm: 'norm',
  vision_layerscale_1: 'norm',
  vision_layerscale_2: 'norm',
  vision_post_norm: 'norm',
  norm_1: 'norm',
  qk_norm: 'norm',
  post_attn_norm: 'norm',
  norm_2: 'norm',
  post_ffn_norm: 'norm',
  final_norm: 'norm',
  vision_qkv_proj: 'qkv',
  vision_o_proj: 'qkv',
  mla_latent_proj: 'qkv',
  mla_up_proj: 'qkv',
  qkv_proj: 'qkv',
  o_proj: 'qkv',
  vision_rope_2d: 'rope',
  rope: 'rope',
  vision_attention: 'softmax',
  vision_attn_scores_softmax: 'softmax',
  vision_attn_context: 'softmax',
  attention: 'softmax',
  attn_scores_softmax: 'softmax',
  attn_context: 'softmax',
  cross_attention: 'softmax',
  vision_residual_1: 'residual',
  vision_residual_2: 'residual',
  residual_1: 'residual',
  residual_2: 'residual',
  moe_router: 'moe',
  moe_experts: 'moe',
  vision_mlp: 'swiglu',
  vision_ffn_gate_up: 'swiglu',
  vision_ffn_down: 'swiglu',
  vision_ffn_fc1: 'swiglu',
  vision_ffn_fc2: 'swiglu',
  ffn_gate_up: 'swiglu',
  ffn_activation: 'swiglu',
  ffn_down: 'swiglu',
  ffn_fc1: 'swiglu',
  ffn_fc2: 'swiglu',
  projector_merger: 'merger',
  proj_spatial_merge: 'merger',
  proj_pixel_unshuffle: 'merger',
  proj_avg_pool: 'merger',
  proj_mlp: 'merger',
  proj_linear: 'merger',
  mm_fusion: 'merger',
  lm_head: 'logits',
  output_logits: 'logits',
  vision_head: 'logits',
}

function resolveAnimationKind(stage: RawFlowStage): FlowAnimationKind {
  if (stage.id === 'ffn_or_moe') {
    return stage.moeRouting ? 'moe' : 'swiglu'
  }
  return STAGE_ANIMATION_KIND_MAP[stage.id] ?? 'residual'
}

/**
 * Build a preset-filtered phase-by-phase forward-pass timeline for LLM, Vision, or VLM models.
 */
export function buildFlowTimeline(
  spec: ArchSpec,
  tree: SemanticNode | null | undefined,
  layout: DiagramLayout | null | undefined,
  options: FlowTimelineOptions
): FlowStage[] {
  const preset = options.preset ?? 2
  const prompt = resolveEffectivePrompt(options.prompt)
  const tokens = tokenizePrompt(prompt, spec)
  const L = Math.max(0, Math.min(Math.max(0, spec.num_layers - 1), options.selectedLayer || 0))
  const Lv = spec.vision
    ? Math.max(0, Math.min(Math.max(0, spec.vision.num_layers - 1), options.selectedVisionLayer || 0))
    : 0
  const resolver = createIdResolver(tree, layout)

  let allStages: RawFlowStage[] = []

  if (spec.modality === 'vision' && spec.vision) {
    const grid = buildVisionPatches(spec, options.imagePreset)
    allStages = buildVisionStages({
      spec,
      vision: spec.vision,
      grid,
      Lv,
      isStandalone: true,
      resolver,
    })
  } else if (spec.modality === 'vlm' && spec.vision && spec.fusion) {
    const grid = buildVisionPatches(spec, options.imagePreset)
    const visionStages = buildVisionStages({
      spec,
      vision: spec.vision,
      grid,
      Lv,
      isStandalone: false,
      resolver,
    })

    const projStages: RawFlowStage[] = []
    if (spec.projector) {
      const p = spec.projector
      const pInfo = projectorDesc(p, grid)
      const projAfter =
        spec.fusion.strategy === 'cross_attention'
          ? resolver.pick([`layer_${L}_cross_attention`, `layer_${L}_attention`])
          : resolver.pick(['mm_fusion'])

      projStages.push({
        id: 'projector_merger',
        title: pInfo.title,
        subtitle: pInfo.subtitle,
        formula: pInfo.formula,
        role: 'adapter',
        targetNodeIds: resolver.pick(['vision_projector']),
        edgeFlowFromIds: resolver.pick(['vision_post_norm', `vision_layer_${Lv}_res2`]),
        edgeFlowToIds: projAfter,
        tensorShape: `[1, ${grid.mergedTokens}, ${p.out_dim}]`,
        minPreset: 1,
      })

      if (p.kind === 'qwen_spatial_merger' || p.kind === 'pixtral_patch_merger') {
        projStages.push({
          id: 'proj_spatial_merge',
          title: `Spatial Merge (${p.spatial_merge_size}x${p.spatial_merge_size})`,
          subtitle: `${grid.numPatches} patches -> ${grid.mergedTokens} tokens (${spec.vision.hidden_size} -> ${p.in_dim})`,
          formula: `reshape([B, H/${p.spatial_merge_size}, W/${p.spatial_merge_size}, ${p.in_dim}])`,
          role: 'adapter',
          targetNodeIds: resolver.pick(['proj_spatial_merge', 'proj_norm'], ['vision_projector']),
          edgeFlowFromIds: resolver.pick(['vision_post_norm', `vision_layer_${Lv}_res2`]),
          edgeFlowToIds: resolver.pick(['proj_fc1', 'proj_linear'], ['vision_projector']),
          tensorShape: `[1, ${grid.mergedTokens}, ${p.in_dim}]`,
          minPreset: 2,
        })
      } else if (p.kind === 'pixel_unshuffle_mlp') {
        projStages.push({
          id: 'proj_pixel_unshuffle',
          title: '2x2 Pixel-Unshuffle',
          subtitle: `${grid.numPatches} -> ${grid.mergedTokens} tokens (${spec.vision.hidden_size} -> ${p.in_dim})`,
          formula: 'PixelUnshuffle(Z_vis, r=0.5)',
          role: 'adapter',
          targetNodeIds: resolver.pick(['proj_pixel_unshuffle', 'proj_norm'], ['vision_projector']),
          edgeFlowFromIds: resolver.pick(['vision_post_norm', `vision_layer_${Lv}_res2`]),
          edgeFlowToIds: resolver.pick(['proj_fc1'], ['vision_projector']),
          tensorShape: `[1, ${grid.mergedTokens}, ${p.in_dim}]`,
          minPreset: 2,
        })
      } else if (p.kind === 'gemma3_avg_pool_proj') {
        projStages.push({
          id: 'proj_avg_pool',
          title: `AvgPool2d (${p.spatial_merge_size}x${p.spatial_merge_size})`,
          subtitle: `${grid.numPatches} -> ${grid.mergedTokens} visual tokens`,
          formula: `AvgPool2d(Z_vis, k=${p.spatial_merge_size})`,
          role: 'adapter',
          targetNodeIds: resolver.pick(['proj_avg_pool', 'proj_norm'], ['vision_projector']),
          edgeFlowFromIds: resolver.pick(['vision_post_norm', `vision_layer_${Lv}_res2`]),
          edgeFlowToIds: resolver.pick(['proj_linear'], ['vision_projector']),
          tensorShape: `[1, ${grid.mergedTokens}, ${p.in_dim}]`,
          minPreset: 2,
        })
      }

      if (p.kind === 'qwen_spatial_merger' || p.kind === 'pixel_unshuffle_mlp' || p.kind === 'mlp2x_gelu') {
        projStages.push({
          id: 'proj_mlp',
          title: 'Projector 2-Layer MLP',
          subtitle: `${p.in_dim} -> ${p.hidden_dim ?? p.out_dim} -> ${p.out_dim}`,
          formula: 'W_2 · GELU(W_1 · Z_merged)',
          role: 'adapter',
          targetNodeIds: resolver.pick(['proj_fc1', 'proj_act', 'proj_fc2'], ['vision_projector']),
          edgeFlowFromIds: resolver.pick(['proj_spatial_merge', 'proj_pixel_unshuffle'], ['vision_projector']),
          edgeFlowToIds: projAfter,
          tensorShape: `[1, ${grid.mergedTokens}, ${p.out_dim}]`,
          minPreset: 2,
        })
      } else {
        projStages.push({
          id: 'proj_linear',
          title: 'Projector Linear Alignment',
          subtitle: `${p.in_dim} -> ${p.out_dim}`,
          formula: 'W_mm · Z_merged',
          role: 'adapter',
          targetNodeIds: resolver.pick(['proj_linear'], ['vision_projector']),
          edgeFlowFromIds: resolver.pick(['proj_avg_pool', 'proj_spatial_merge'], ['vision_projector']),
          edgeFlowToIds: projAfter,
          tensorShape: `[1, ${grid.mergedTokens}, ${p.out_dim}]`,
          minPreset: 2,
        })
      }
    }

    const isCrossAttn = spec.fusion.strategy === 'cross_attention'
    const textAfterEmbed = isCrossAttn
      ? resolver.pick([`layer_${L}_norm1`])
      : resolver.pick(['mm_fusion'])
    const textInputStages = buildTextStreamInputStages({
      spec,
      tokens,
      prompt,
      resolver,
      afterEmbedTargets: textAfterEmbed,
    })

    const fusionStages: RawFlowStage[] = []
    if (isCrossAttn) {
      const crossLayerIdx = spec.fusion.cross_attention_layers.includes(L)
        ? L
        : (spec.fusion.cross_attention_layers[0] ?? L)
      const crossTargets = resolver.pick(
        [`layer_${L}_cross_attention`, 'vision_projector'],
        [`layer_${L}_attention`, 'vision_projector']
      )
      const crossLabelsRow = tokens.slice(0, 6).map(t => t.text)
      const crossLabelsCol = Array.from({ length: crossLabelsRow.length }, (_, i) => `V${i}`)
      const crossMatrix = buildAttentionMatrix({
        size: Math.max(2, crossLabelsRow.length),
        mask: 'cross_attention',
        seed: fnv1a32(`${spec.name}:cross:${crossLayerIdx}:${prompt}`),
        rowLabels: crossLabelsRow.length >= 2 ? crossLabelsRow : ['t0', 't1'],
        colLabels: crossLabelsCol.length >= 2 ? crossLabelsCol : ['V0', 'V1'],
      })

      fusionStages.push({
        id: 'cross_attention',
        title: `Cross-Attention Bus (${spec.fusion.cross_attention_layers.length} layers)`,
        subtitle: `Injects ${grid.mergedTokens} visual K,V tokens into decoder layers [${spec.fusion.cross_attention_layers.join(', ')}]`,
        formula: 'X_txt + tanh(gate) · Softmax(Q_txt · K_vis^T / sqrt(d)) · V_vis',
        role: 'adapter',
        targetNodeIds: crossTargets,
        edgeFlowFromIds: resolver.pick(['vision_projector', 'embed_tokens']),
        edgeFlowToIds: resolver.pick([`layer_${L}_norm1`, `layer_${L}_attention`]),
        tensorShape: `[1, ${tokens.length}, ${spec.hidden_size}] <- [1, ${grid.mergedTokens}, ${spec.hidden_size}]`,
        attentionMatrix: crossMatrix,
        minPreset: 1,
      })
    } else {
      fusionStages.push({
        id: 'mm_fusion',
        title: 'Multimodal Token Fusion',
        subtitle: `Combines ${grid.mergedTokens} visual + ${tokens.length} text tokens = ${grid.mergedTokens + tokens.length} sequence`,
        formula: spec.fusion.image_token_bidirectional
          ? 'H_0 = Scatter(Z_vis_prefix_bidir, E_txt)'
          : 'H_0 = Scatter(Z_vis, E_txt[<image>])',
        role: 'adapter',
        targetNodeIds: resolver.pick(['mm_fusion']),
        edgeFlowFromIds: resolver.pick(['vision_projector', 'embed_tokens']),
        edgeFlowToIds: resolver.pick([`layer_${L}_norm1`]),
        tensorShape: `[1, ${grid.mergedTokens + tokens.length}, ${spec.hidden_size}]`,
        minPreset: 1,
      })
    }

    const totalSeqLen = isCrossAttn ? Math.max(1, tokens.length) : grid.mergedTokens + tokens.length
    const prefixLen = Math.min(6, Math.max(2, Math.floor(Math.min(10, totalSeqLen) / 2)))
    const decoderStages = buildDecoderLayerAndHeadStages({
      spec,
      tokens,
      prompt,
      L,
      seqLen: totalSeqLen,
      incomingNodeIds: isCrossAttn ? resolver.pick(['embed_tokens', 'vision_projector']) : resolver.pick(['mm_fusion']),
      isVlmPrefixBidir: Boolean(spec.fusion.image_token_bidirectional),
      prefixLen,
      resolver,
    })

    allStages = [...visionStages, ...projStages, ...textInputStages, ...fusionStages, ...decoderStages]
  } else {
    // Standard LLM
    const textInputStages = buildTextStreamInputStages({
      spec,
      tokens,
      prompt,
      resolver,
      afterEmbedTargets: resolver.pick([`layer_${L}_norm1`, `layer_${L}_attention`]),
    })
    const decoderStages = buildDecoderLayerAndHeadStages({
      spec,
      tokens,
      prompt,
      L,
      seqLen: Math.max(1, tokens.length),
      incomingNodeIds: resolver.pick(['embed_tokens']),
      isVlmPrefixBidir: false,
      prefixLen: 0,
      resolver,
    })
    allStages = [...textInputStages, ...decoderStages]
  }

  allStages = insertLayerStackStages(allStages, spec, L, Lv, resolver)

  return allStages
    .filter(stage => stage.minPreset <= preset)
    .map(stage => ({
      ...stage,
      animationKind: resolveAnimationKind(stage),
    }))
}

/**
 * The opened layer is animated op by op; every other layer has the same structure with its own
 * weights. Without explicit steps for them the tour would jump from layer L straight to the output,
 * so insert one step for the layers before L and one for the layers after it (text and vision).
 */
function insertLayerStackStages(
  stages: RawFlowStage[],
  spec: ArchSpec,
  L: number,
  Lv: number,
  resolver: IdResolver,
): RawFlowStage[] {
  const out = [...stages]
  const add = (opts: {
    prefix: '' | 'vision_'
    count: number
    selected: number
    container: string
    firstIds: string[]
    lastId: string
    width: number
    word: string
  }) => {
    const { prefix, count, selected, container, firstIds, lastId, width, word } = opts
    if (count <= 1) return
    const ref = out.find(s => s.id === lastId)
    const shape = ref?.tensorShape ?? `[1, S, ${width}]`
    const dwellFor = (n: number) => Math.max(1.4, Math.min(5.5, 1.0 + n * 0.14))
    const firstIdx = out.findIndex(s => firstIds.includes(s.id))
    const stack = (from: number, to: number, where: 'before' | 'after'): RawFlowStage => {
      const n = to - from + 1
      return {
        id: `${prefix}layer_stack_${where}`,
        title: n === 1 ? `${word} ${from}` : `${word}s ${from}-${to}`,
        subtitle: `${n} ${n === 1 ? word.toLowerCase() : `${word.toLowerCase()}s`} with the same structure as ${word.toLowerCase()} ${selected}, each with its own weights ${shape}`,
        formula: n === 1 ? `x_${to + 1} = Block_${from}(x_${from})` : `x_{l+1} = Block_l(x_l),  l = ${from}..${to}`,
        role: prefix ? 'vision' : 'activation',
        targetNodeIds: resolver.pick([container], ref?.targetNodeIds ?? []),
        edgeFlowFromIds: [],
        edgeFlowToIds: [],
        tensorShape: shape,
        minPreset: 1,
        dwell: dwellFor(n),
        layerRange: [from, to],
      }
    }
    if (selected > 0 && firstIdx >= 0) out.splice(firstIdx, 0, stack(0, selected - 1, 'before'))
    const lastIdx = out.findIndex(s => s.id === lastId)
    if (selected < count - 1 && lastIdx >= 0) out.splice(lastIdx + 1, 0, stack(selected + 1, count - 1, 'after'))
  }
  if (spec.vision && spec.modality !== 'llm') {
    add({
      prefix: 'vision_',
      count: spec.vision.num_layers,
      selected: Lv,
      container: 'vision_layers_container',
      firstIds: ['vision_norm_1', 'vision_attention'],
      lastId: 'vision_residual_2',
      width: spec.vision.hidden_size,
      word: 'Vision layer',
    })
  }
  if (spec.modality !== 'vision') {
    add({
      prefix: '',
      count: spec.num_layers,
      selected: L,
      container: 'layers_container',
      firstIds: ['ngram_table', 'norm_1', 'attention'],
      lastId: 'residual_2',
      width: spec.hidden_size,
      word: 'Layer',
    })
  }
  return out
}

function candidateStageIdsForNode(nodeId: string): string[] {
  if (nodeId === 'tokens_io') return ['input_tokens', 'tokenizer']
  if (nodeId === 'embed_tokens' || nodeId === 'pos_embedding') return ['embed_tokens']
  if (nodeId === 'image_input') return ['image_input']
  if (nodeId === 'vision_patch_embed') return ['patch_embed']
  if (nodeId === 'vision_cls_reg' || nodeId === 'vision_pos_embed') return ['cls_pos_embed', 'patch_embed']
  if (nodeId === 'vision_pre_norm') return ['vision_pre_norm', 'vision_norm_1', 'vision_attention']
  if (nodeId === 'vision_layers_container') return ['vision_attention']
  if (nodeId === 'vision_global_layers_container') return ['vision_global_encoder', 'vision_post_norm']
  if (nodeId === 'vision_post_norm') return ['vision_post_norm', 'projector_merger', 'vision_head']
  if (nodeId === 'vision_head') return ['vision_head']
  if (nodeId === 'vision_projector' || nodeId.startsWith('proj_')) {
    if (nodeId === 'proj_spatial_merge') return ['proj_spatial_merge', 'projector_merger']
    if (nodeId === 'proj_pixel_unshuffle') return ['proj_pixel_unshuffle', 'projector_merger']
    if (nodeId === 'proj_avg_pool') return ['proj_avg_pool', 'projector_merger']
    if (nodeId === 'proj_fc1' || nodeId === 'proj_act' || nodeId === 'proj_fc2') return ['proj_mlp', 'projector_merger']
    if (nodeId === 'proj_linear') return ['proj_linear', 'projector_merger']
    return ['projector_merger', 'proj_spatial_merge', 'proj_mlp', 'proj_linear']
  }
  if (nodeId === 'mm_fusion') return ['mm_fusion']
  if (nodeId === 'layers_container') return ['attention', 'norm_1']
  if (nodeId === 'final_norm') return ['final_norm']
  if (nodeId === 'lm_head') return ['lm_head', 'output_logits']

  if (nodeId.startsWith('vision_layer_')) {
    if (nodeId.endsWith('_norm1') || nodeId.endsWith('_ls1')) return ['vision_norm_1', 'vision_attention']
    if (nodeId.endsWith('_qkv_fused') || nodeId.endsWith('_q_proj') || nodeId.endsWith('_k_proj') || nodeId.endsWith('_v_proj')) {
      return ['vision_qkv_proj', 'vision_attention']
    }
    if (nodeId.endsWith('_qk_norm')) return ['vision_qk_norm', 'vision_attention']
    if (nodeId.endsWith('_rope_2d')) return ['vision_rope_2d', 'vision_attention']
    if (nodeId.endsWith('_scores') || nodeId.endsWith('_softmax_bidir')) return ['vision_attn_scores_softmax', 'vision_attention']
    if (nodeId.endsWith('_ctx')) return ['vision_attn_context', 'vision_attention']
    if (nodeId.endsWith('_o_proj')) return ['vision_o_proj', 'vision_attention']
    if (nodeId.endsWith('_attention')) return ['vision_attention']
    if (nodeId.endsWith('_res1')) return ['vision_residual_1', 'vision_attention']
    if (nodeId.endsWith('_norm2') || nodeId.endsWith('_ls2')) return ['vision_norm_2', 'vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_gate_proj') || nodeId.endsWith('_up_proj')) return ['vision_ffn_gate_up', 'vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_down_proj')) return ['vision_ffn_down', 'vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_fc1') || nodeId.endsWith('_act')) return ['vision_ffn_fc1', 'vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_fc2')) return ['vision_ffn_fc2', 'vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_hadamard') || nodeId.endsWith('_ffn')) return ['vision_mlp', 'vision_attention']
    if (nodeId.endsWith('_res2')) return ['vision_residual_2', 'vision_mlp', 'vision_attention']
    return ['vision_attention', 'vision_mlp']
  }

  if (nodeId.startsWith('layer_')) {
    if (nodeId.endsWith('_ngram_table')) return ['ngram_table']
    if (nodeId.endsWith('_ple_update')) return ['ple_update']
    if (nodeId.endsWith('_norm1')) return ['norm_1']
    if (nodeId.endsWith('_post_attn_norm')) return ['post_attn_norm', 'residual_1']
    if (nodeId.endsWith('_res1')) return ['residual_1']
    if (nodeId.endsWith('_norm2')) return ['norm_2']
    if (nodeId.endsWith('_post_ffn_norm')) return ['post_ffn_norm', 'residual_2']
    if (nodeId.endsWith('_res2')) return ['residual_2']
    if (nodeId.includes('_cross_')) {
      if (nodeId.endsWith('_cross_q_proj') || nodeId.endsWith('_cross_k_proj') || nodeId.endsWith('_cross_v_proj')) {
        return ['qkv_proj', 'cross_attention', 'attention']
      }
      if (nodeId.endsWith('_cross_qk_norm')) return ['qk_norm', 'cross_attention', 'attention']
      if (nodeId.endsWith('_cross_scores') || nodeId.endsWith('_cross_softmax')) {
        return ['attn_scores_softmax', 'cross_attention', 'attention']
      }
      if (nodeId.endsWith('_cross_ctx')) return ['attn_context', 'cross_attention', 'attention']
      if (nodeId.endsWith('_cross_o_proj') || nodeId.endsWith('_cross_gate')) {
        return ['o_proj', 'cross_attention', 'attention']
      }
      return ['cross_attention', 'attention']
    }
    const deltaStep = nodeId.match(/_(delta_(?:qkv|conv|state|gate))$/)
    if (deltaStep) return [deltaStep[1], 'attention']
    if (nodeId.endsWith('_qa') || nodeId.endsWith('_qa_norm') || nodeId.endsWith('_kva') || nodeId.endsWith('_kva_norm')) {
      return ['mla_latent_proj', 'attention']
    }
    if (nodeId.endsWith('_qb') || nodeId.endsWith('_kvb')) return ['mla_up_proj', 'attention']
    if (nodeId.endsWith('_decoupled_rope') || nodeId.endsWith('_rope')) return ['rope', 'attention']
    if (nodeId.endsWith('_qkv_proj') || nodeId.endsWith('_q_proj') || nodeId.endsWith('_k_proj') || nodeId.endsWith('_v_proj')) {
      return ['qkv_proj', 'attention']
    }
    if (nodeId.endsWith('_qk_norm')) return ['qk_norm', 'attention']
    if (nodeId.endsWith('_attn_scores') || nodeId.endsWith('_softmax')) return ['attn_scores_softmax', 'attention']
    if (nodeId.endsWith('_attn_ctx')) return ['attn_context', 'attention']
    if (nodeId.endsWith('_o_proj')) return ['o_proj', 'attention']
    if (nodeId.endsWith('_attention')) return ['attention']
    if (nodeId.endsWith('_router')) return ['moe_router', 'ffn_or_moe']
    if (nodeId.endsWith('_routed_experts') || nodeId.endsWith('_shared_experts')) return ['moe_experts', 'ffn_or_moe']
    if (nodeId.endsWith('_gate_proj') || nodeId.endsWith('_up_proj') || nodeId.endsWith('_gate_up_fused')) {
      return ['ffn_gate_up', 'ffn_or_moe']
    }
    if (nodeId.endsWith('_fc1')) return ['ffn_fc1', 'ffn_or_moe']
    if (nodeId.endsWith('_act') || nodeId.endsWith('_hadamard')) return ['ffn_activation', 'ffn_or_moe']
    if (nodeId.endsWith('_down_proj')) return ['ffn_down', 'ffn_or_moe']
    if (nodeId.endsWith('_fc2')) return ['ffn_fc2', 'ffn_or_moe']
    if (nodeId.endsWith('_ffn') || nodeId.endsWith('_moe')) return ['ffn_or_moe']
  }

  return []
}

/**
 * Find the matching FlowStage index for a SemanticNode / Inspector walkthrough ID.
 */
export function findFlowStageIndexForNode(timeline: FlowStage[], nodeId: string | null): number {
  if (!nodeId || timeline.length === 0) return -1

  const exactIdx = timeline.findIndex(stage => stage.targetNodeIds.includes(nodeId))
  if (exactIdx >= 0) return exactIdx

  const candidates = candidateStageIdsForNode(nodeId)
  for (const stageId of candidates) {
    const idx = timeline.findIndex(stage => stage.id === stageId)
    if (idx >= 0) return idx
  }

  return -1
}
