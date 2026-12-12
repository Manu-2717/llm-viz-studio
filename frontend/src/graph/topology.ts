import { completeTable, tableAt, deltaAt, usesRope } from '../engine/spec'
import type {
  ArchGraph,
  GraphNode,
  GraphEdge,
  GraphLevel,
  NodeKind,
  ConfidenceLevel,
  ModelComponent,
  TensorInfo,
  TensorRef,
  MetadataCoverage,
  ModelHierarchyItem,
} from './types'
import { annotate } from './mapping'
import { indexTensors, type TensorIndex } from './tensors'
import { isLayerMoe, verifySpecAgainstTensors, type ArchSpec } from '../engine/spec'

const MOE_TYPES = new Set([
  'deepseek_v3',
  'deepseek_v2',
  'qwen3_moe',
  'qwen3_next',
  'mixtral',
  'glm4_moe',
  'dbrx',
  'arctic',
])

function tref(t: TensorInfo): TensorRef {
  return {
    name: t.name,
    shape: t.shape,
    dtype: t.dtype,
    numel: t.numel,
    bytes: t.bytes,
    shard: t.shard,
  }
}

function sumParams(ts: TensorInfo[]): number | null {
  if (ts.length === 0) return null
  let total = 0
  let hasVerified = false
  for (const t of ts) {
    if (t.category === 'quant_scale') continue
    if (t.is_verified_shape && t.numel !== null && t.numel !== undefined) {
      total += t.numel
      hasVerified = true
    }
  }
  return hasVerified ? total : null
}

function getShapeStr(shape?: number[] | null): string | null {
  if (!shape || shape.length === 0) return null
  return `[${shape.join(' × ')}]`
}

function formatImageShape(spec: ArchSpec): string {
  const v = spec.vision
  if (!v) return '[B, 3, H, W]'
  const c = v.num_channels
  if (v.image_size === null) {
    return v.patch_embed_kind === 'conv3d' ? `[B, ${c}, T, H, W (dynamic)]` : `[B, ${c}, H, W (dynamic)]`
  }
  const [h, w] = Array.isArray(v.image_size) ? v.image_size : [v.image_size, v.image_size]
  return v.patch_embed_kind === 'conv3d' ? `[B, ${c}, T, ${h}, ${w}]` : `[B, ${c}, ${h}, ${w}]`
}

/**
 * Build the full model hierarchy tree for the Left Panel (O(N + L) using TensorIndex)
 */
export function buildHierarchy(
  spec: ArchSpec,
  tensors: TensorInfo[],
  isMoe?: boolean,
  firstMoeLayer = 0
): ModelHierarchyItem[] {
  const root: ModelHierarchyItem[] = []
  const idx = indexTensors(tensors)
  const effectiveIsMoe = isMoe ?? Boolean(spec.moe)

  // Vision Tower (Pure Vision or VLM)
  if (spec.vision) {
    const v = spec.vision
    const patchTs = idx.find(null, 'vision_patch_embed', 'vision')
    const clsTs = idx.find(null, 'vision_cls_token', 'vision')
    const regTs = idx.find(null, 'vision_reg_tokens', 'vision')
    const posTs = idx.find(null, 'vision_pos_embed', 'vision')
    root.push({
      id: 'tree_vision_embed',
      label: 'Vision Patch & Positional Embed',
      kind: 'vision_embed',
      level: 0,
      component: 'vision',
      nodeId: 'vision_patch_embed',
      params: sumParams([...patchTs, ...clsTs, ...regTs, ...posTs]),
    })

    const vLayerItems: ModelHierarchyItem[] = []
    for (let l = 0; l < v.num_layers; l++) {
      const lAttn = idx.find(l, 'vision_attention', 'vision')
      const lMlp = idx.find(l, 'vision_mlp', 'vision')
      const lNorm = idx.find(l, 'vision_norm', 'vision')
      vLayerItems.push({
        id: `tree_vision_layer_${l}`,
        label: `Vision Layer ${l} (Bidirectional)`,
        kind: 'vision_block',
        level: 1,
        component: 'vision',
        layer: l,
        nodeId: `v_layer_${l}`,
        params: sumParams([...lAttn, ...lMlp, ...lNorm]),
      })
    }
    root.push({
      id: 'tree_vision_layers',
      label: `Vision Encoder Layers (${v.num_layers})`,
      kind: 'vision_group',
      level: 0,
      component: 'vision',
      nodeId: 'vision_layers_all',
      children: vLayerItems,
    })

    const vPostTs = idx.find(null, 'vision_post_norm', 'vision')
    if (v.post_norm || vPostTs.length > 0) {
      root.push({
        id: 'tree_vision_post_norm',
        label: 'Vision Post-Norm',
        kind: 'norm',
        level: 0,
        component: 'vision',
        nodeId: 'vision_post_norm',
        params: sumParams(vPostTs),
      })
    }

    if (spec.modality === 'vision') {
      const vHeadTs = idx.find(null, 'vision_head', 'vision')
      if (v.head_type !== 'none' || vHeadTs.length > 0) {
        root.push({
          id: 'tree_vision_head',
          label: `Vision Head (${v.head_type})`,
          kind: 'vision_head',
          level: 0,
          component: 'vision',
          nodeId: 'vision_head',
          params: sumParams(vHeadTs),
        })
      }
      return root
    }
  }

  // Projector (VLM)
  if (spec.modality === 'vlm' && spec.projector && spec.projector.kind !== 'none') {
    const projTs = idx.find(null, 'projector', 'projector')
    root.push({
      id: 'tree_projector',
      label: `Multimodal Projector (${spec.projector.kind})`,
      kind: 'projector',
      level: 0,
      component: 'projector',
      nodeId: 'projector',
      params: sumParams(projTs),
    })
  }

  // Text Embeddings
  const embTensors = idx.find(null, 'embedding')
  root.push({
    id: 'tree_embed',
    label: 'Token Embeddings',
    kind: 'embedding',
    level: 0,
    component: 'text',
    nodeId: 'embed',
    params: sumParams(embTensors),
  })

  // Text Transformer Layers
  const layerItems: ModelHierarchyItem[] = []
  for (let l = 0; l < spec.num_layers; l++) {
    const isLayerMoE = spec.moe
      ? isLayerMoe(spec, l)
      : effectiveIsMoe && l >= firstMoeLayer
    const table = tableAt(spec, l)
    const ple = idx.find(l, 'ple', 'text')
    const lAttn = idx.find(l, deltaAt(spec, l) ? 'linear_attn' : 'attention', 'text')
    const lCross = idx.find(l, 'cross_attention', 'text')
    const lMlp = idx.find(l, 'mlp', 'text')
    const lMoe = idx.find(l, 'moe', 'text')
    const lNorm = idx.find(l, 'norm', 'text')
    const layerTotal = sumParams([...lAttn, ...lCross, ...lMlp, ...lMoe, ...lNorm, ...ple])
    const mlpLabel = isLayerMoE
      ? 'MoE Router & Experts'
      : spec.is_gated_mlp === false
        ? 'Feed-Forward (2-Layer MLP)'
        : 'Feed-Forward (SwiGLU)'

    layerItems.push({
      id: `tree_layer_${l}`,
      label: `Layer ${l} (${isLayerMoE ? 'MoE' : 'Dense'})`,
      kind: isLayerMoE ? 'moe_block' : 'layer_block',
      level: 1,
      component: 'text',
      layer: l,
      nodeId: `layer_${l}`,
      params: layerTotal,
      children: [
        ...(table ? [{
          id: `tree_layer_${l}_ple`, label: 'N-gram table and injection', kind: 'embedding' as const,
          level: 2 as const, component: 'text' as const, layer: l, nodeId: `l${l}_ngram_table`, params: sumParams(ple),
        }] : []),
        {
          id: `tree_layer_${l}_norm1`,
          label: spec.norm_mode === 'post' ? 'Post-Attention Norm' : 'Pre-Attention Norm',
          kind: 'norm',
          level: 2,
          component: 'text',
          layer: l,
          nodeId: 'norm_1',
          params: sumParams(idx.find(l, 'input_layernorm', 'text')),
        },
        {
          id: `tree_layer_${l}_attn`,
          label: deltaAt(spec, l) ? 'Gated DeltaNet' : `${spec.attention?.kind || 'Self'}-Attention`,
          kind: 'attention_block',
          level: 2,
          component: 'text',
          layer: l,
          nodeId: 'attn_block',
          params: sumParams(lAttn),
        },
        {
          id: `tree_layer_${l}_norm2`,
          label: spec.norm_mode === 'post' ? 'Post-FFN Norm' : 'Pre-FFN Norm',
          kind: 'norm',
          level: 2,
          component: 'text',
          layer: l,
          nodeId: 'norm_2',
          params: sumParams(idx.find(l, 'post_attention_layernorm', 'text')),
        },
        {
          id: `tree_layer_${l}_ffn`,
          label: mlpLabel,
          kind: isLayerMoE ? 'moe_block' : 'ffn_block',
          level: 2,
          component: 'text',
          layer: l,
          nodeId: 'ffn_block',
          params: sumParams(isLayerMoE ? lMoe : lMlp),
        },
      ],
    })
  }

  root.push({
    id: 'tree_layers',
    label: `Transformer Layers (${spec.num_layers})`,
    kind: 'layer_group',
    level: 0,
    component: 'text',
    nodeId: 'layers_all',
    children: layerItems,
  })

  // Final Norm
  const fnTensors = idx.find(null, 'final_norm', 'text')
  root.push({
    id: 'tree_final_norm',
    label: 'Final Normalization',
    kind: 'norm',
    level: 0,
    component: 'text',
    nodeId: 'final_norm',
    params: sumParams(fnTensors),
  })

  // LM Head
  const headTensors = idx.find(null, 'lm_head')
  root.push({
    id: 'tree_lm_head',
    label: spec.tied_embeddings ? 'LM Head (Tied)' : 'LM Head',
    kind: 'head',
    level: 0,
    component: 'head',
    nodeId: 'lm_head',
    params: sumParams(headTensors),
  })

  return root
}

/**
 * Reconstruct accurate computational dataflow topology for any requested granularity Level (0, 1, 2, 3)
 */
export function buildGraph(
  modelId: string,
  spec: ArchSpec,
  rawTensors: TensorInfo[],
  available: boolean,
  note?: string | null,
  activeLayer?: number | null,
  level: GraphLevel = 0,
  coverage?: MetadataCoverage
): ArchGraph {
  const tensors = annotate(rawTensors)
  const idx: TensorIndex = indexTensors(tensors)
  const verification = tensors.length > 0 ? verifySpecAgainstTensors(spec, tensors, coverage) : null

  const mt = (spec.model_type || '').toLowerCase()
  const isMoe = Boolean(spec.moe) || MOE_TYPES.has(mt)

  // Identify first MoE layer
  let firstMoeLayer = 0
  if (isMoe) {
    const moeTensorLayers: number[] = []
    for (const t of tensors) {
      if (t.layer !== null && t.component !== 'vision' && (t.module.includes('moe') || t.category === 'moe')) {
        moeTensorLayers.push(t.layer)
      }
    }
    if (moeTensorLayers.length > 0) {
      firstMoeLayer = Math.min(...moeTensorLayers)
    } else if (spec.moe?.dense_layers) {
      firstMoeLayer = spec.moe.dense_layers
    }
  }

  // Determine available text & vision layers
  const textLayerSet = new Set<number>()
  const visionLayerSet = new Set<number>()
  for (const t of tensors) {
    if (t.layer !== null && t.layer !== undefined) {
      if (t.component === 'vision') visionLayerSet.add(t.layer)
      else textLayerSet.add(t.layer)
    }
  }
  const layers =
    spec.modality === 'vision'
      ? visionLayerSet.size > 0
        ? Array.from(visionLayerSet).sort((a, b) => a - b)
        : Array.from({ length: spec.num_layers }, (_, i) => i)
      : textLayerSet.size > 0
        ? Array.from(textLayerSet).sort((a, b) => a - b)
        : Array.from({ length: spec.num_layers }, (_, i) => i)
  const visionLayers = spec.vision
    ? visionLayerSet.size > 0
      ? Array.from(visionLayerSet).sort((a, b) => a - b)
      : Array.from({ length: spec.vision.num_layers }, (_, i) => i)
    : undefined

  const currentLayer =
    activeLayer !== undefined && activeLayer !== null && activeLayer >= 0
      ? activeLayer
      : isMoe && firstMoeLayer < layers.length
        ? firstMoeLayer
        : (layers[0] ?? 0)

  const isCurrentLayerMoe = spec.moe
    ? isLayerMoe(spec, currentLayer)
    : isMoe && currentLayer >= firstMoeLayer

  const verifiedParams = verification?.verified_params ?? null

  const g: ArchGraph = {
    model_id: modelId,
    model_type: spec.model_type,
    architecture: spec.architecture,
    modality: spec.modality,
    param_source: available ? (spec.param_source ?? 'safetensors') : 'config_estimate',
    level,
    active_layer: currentLayer,
    confidence: available ? (coverage?.confidence ?? 'verified') : 'config',
    metadata_source: available ? 'safetensors' : 'config_only',
    metadata_note: note ?? spec.metadata_note ?? null,
    coverage,
    total_params: spec.total_params,
    verified_params: verifiedParams,
    estimated_params: spec.estimated_params ?? spec.total_params,
    verification,
    tied_note:
      spec.modality !== 'vision' && available && !idx.find(null, 'lm_head').length
        ? 'lm_head absent from checkpoint (tied embeddings) — verified parameter total excludes it'
        : null,
    nodes: [],
    edges: [],
    layers,
    vision_layers: visionLayers,
    unknowns: Array.from(new Set(tensors.filter(t => t.module === 'unknown').map(t => t.name))).slice(0, 50),
  }

  function addNode(
    id: string,
    label: string,
    kind: NodeKind,
    opts: {
      component?: ModelComponent
      parent?: string | null
      layer?: number | null
      module?: string
      submodule?: string
      ts?: TensorInfo[]
      est_params?: number | null
      conf?: ConfidenceLevel
      ev?: string
      in_dim?: number | string | null
      out_dim?: number | string | null
      shape_str?: string | null
      collapsed_count?: number | null
      details?: Record<string, any>
    } = {}
  ): GraphNode {
    const ts = opts.ts || []
    const nodeVerified = sumParams(ts)
    const nodeDtype = ts.length > 0 && ts[0].dtype ? ts[0].dtype : null

    const node: GraphNode = {
      id,
      label,
      kind,
      level,
      component: opts.component,
      parent: opts.parent ?? null,
      layer: opts.layer ?? null,
      module: opts.module,
      submodule: opts.submodule,
      params: nodeVerified,
      verified_params: nodeVerified,
      estimated_params: opts.est_params ?? null,
      dtype: nodeDtype,
      in_dim: opts.in_dim ?? null,
      out_dim: opts.out_dim ?? null,
      shape_str: opts.shape_str ?? (ts.length > 0 ? getShapeStr(ts[0].shape) : null),
      confidence:
        opts.conf ??
        (ts.length > 0 && ts.some(t => t.is_verified_shape)
          ? 'verified'
          : available
            ? 'inferred'
            : 'config'),
      evidence:
        opts.ev ??
        (ts.length > 0 ? ts[0].name : available ? 'Inferred from architecture config' : 'Config only'),
      tensors: ts.slice(0, 30).map(tref),
      collapsed_count: opts.collapsed_count ?? null,
      details: opts.details,
    }
    g.nodes.push(node)
    return node
  }

  function addEdge(
    src: string,
    dst: string,
    kind: 'data' | 'residual' | 'weight' | 'control' = 'data',
    label?: string,
    conf: ConfidenceLevel = 'verified'
  ): GraphEdge {
    const id = `e_${src}_${dst}_${kind}`
    const edge: GraphEdge = { id, src, dst, kind, label, confidence: conf }
    g.edges.push(edge)
    return edge
  }

  // =========================================================================
  // PURE VISION GRAPH (Levels 0..3)
  // =========================================================================
  if (spec.modality === 'vision' && spec.vision) {
    const v = spec.vision
    const Dv = v.hidden_size
    const Iv = v.intermediate_size
    const vh = v.attention.num_heads
    const vkv = v.attention.num_kv_heads
    const vhd = v.attention.head_dim

    if (level === 0) {
      addNode('in_image', 'Input Image', 'io', {
        component: 'vision',
        shape_str: formatImageShape(spec),
        ev: 'Raw image tensor [B, C, H, W]',
        conf: 'verified',
      })

      const patchTs = [
        ...idx.find(null, 'vision_patch_embed', 'vision'),
        ...idx.find(null, 'vision_cls_token', 'vision'),
        ...idx.find(null, 'vision_reg_tokens', 'vision'),
        ...idx.find(null, 'vision_pos_embed', 'vision'),
      ]
      addNode('vision_patch_embed', `Patchify + Embeddings (${v.patch_embed_kind})`, 'vision_embed', {
        component: 'vision',
        ts: patchTs,
        in_dim: v.patch_size ? `${v.num_channels}×${v.patch_size}×${v.patch_size}` : v.num_channels,
        out_dim: Dv,
        shape_str: `[B, ${v.num_vision_tokens ?? 'N_tok'}, ${Dv}]`,
        ev: patchTs[0]?.name ?? `Patch size ${v.patch_size ?? '?'}, pos=${v.positional}`,
        conf: patchTs.length > 0 ? 'verified' : 'config',
      })
      addEdge('in_image', 'vision_patch_embed')

      let prevId = 'vision_patch_embed'
      const preNormTs = idx.find(null, 'vision_pre_norm', 'vision')
      if (v.pre_norm || preNormTs.length > 0) {
        addNode('vision_pre_norm', 'Vision Pre-Norm', 'norm', {
          component: 'vision',
          ts: preNormTs,
          in_dim: Dv,
          out_dim: Dv,
          shape_str: `[${Dv}]`,
        })
        addEdge(prevId, 'vision_pre_norm')
        prevId = 'vision_pre_norm'
      }

      addNode('vision_layers_all', `${v.num_layers}× Vision Encoder Layers (Bidirectional)`, 'vision_group', {
        component: 'vision',
        collapsed_count: v.num_layers,
        in_dim: Dv,
        out_dim: Dv,
        shape_str: `[B, ${v.num_vision_tokens ?? 'N_tok'}, ${Dv}]`,
        ev: `${v.num_layers} bidirectional transformer encoder blocks (${v.attention.attention_mode})`,
        conf: available ? 'verified' : 'config',
      })
      addEdge(prevId, 'vision_layers_all')
      prevId = 'vision_layers_all'

      const postNormTs = idx.find(null, 'vision_post_norm', 'vision')
      if (v.post_norm || postNormTs.length > 0) {
        addNode('vision_post_norm', `Vision Post-${v.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'}`, 'norm', {
          component: 'vision',
          ts: postNormTs,
          in_dim: Dv,
          out_dim: Dv,
          shape_str: `[${Dv}]`,
        })
        addEdge(prevId, 'vision_post_norm')
        prevId = 'vision_post_norm'
      }

      const headTs = idx.find(null, 'vision_head', 'vision')
      if (v.head_type !== 'none' || headTs.length > 0) {
        const headOut =
          v.head_type === 'classifier'
            ? (v.num_labels ?? 'num_labels')
            : v.head_type === 'projection'
              ? (v.projection_dim ?? Dv)
              : Dv
        addNode('vision_head', `Vision Head (${v.head_type})`, 'vision_head', {
          component: 'vision',
          ts: headTs,
          in_dim: Dv,
          out_dim: headOut,
          shape_str: `[${Dv} × ${headOut}]`,
        })
        addEdge(prevId, 'vision_head')
        prevId = 'vision_head'
      }

      addNode('out_features', v.head_type === 'classifier' ? 'Class Logits' : 'Vision Representation', 'io', {
        component: 'vision',
        shape_str:
          v.head_type === 'classifier'
            ? `[B, ${v.num_labels ?? 'num_labels'}]`
            : v.head_type === 'projection'
              ? `[B, ${v.projection_dim ?? Dv}]`
              : `[B, ${v.num_vision_tokens ?? 'N_tok'}, ${Dv}]`,
        ev: 'Bidirectional vision encoder output (no causal mask)',
        conf: 'verified',
      })
      addEdge(prevId, 'out_features')
    } else {
      const L = currentLayer
      const nTok = v.num_vision_tokens ?? 'N_tok'
      const normName = v.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'

      addNode(`l${L}_in`, `Vision Layer ${L} Input`, 'io', {
        component: 'vision',
        layer: L,
        shape_str: `[B, ${nTok}, ${Dv}]`,
      })

      const norm1Ts = idx.find(L, 'vision_norm1', 'vision')
      addNode(`l${L}_v_norm1`, `${normName} 1`, 'norm', {
        component: 'vision',
        layer: L,
        ts: norm1Ts,
        in_dim: Dv,
        out_dim: Dv,
        shape_str: `[${Dv}]`,
      })
      addEdge(`l${L}_in`, `l${L}_v_norm1`)

      if (level === 1) {
        const vAttnTs = idx.find(L, 'vision_attention', 'vision')
        addNode(`l${L}_v_attn`, `Bidirectional ${v.attention.kind} Self-Attention`, 'attention_block', {
          component: 'vision',
          layer: L,
          ts: vAttnTs,
          in_dim: Dv,
          out_dim: Dv,
          ev: `Bidirectional (no causal mask): ${vh} heads, head_dim=${vhd}, mode=${v.attention.attention_mode}`,
          collapsed_count: 4,
        })
        addEdge(`l${L}_v_norm1`, `l${L}_v_attn`)
        addNode(`l${L}_res1`, '⊕ Residual Add 1', 'residual', { component: 'vision', layer: L, shape_str: `[B, ${nTok}, ${Dv}]` })
        addEdge(`l${L}_v_attn`, `l${L}_res1`, 'data')
        addEdge(`l${L}_in`, `l${L}_res1`, 'residual', 'skip connection')
      } else {
        const qkvFusedTs = idx.find(L, 'vision_qkv_fused', 'vision')
        const qTs = idx.find(L, 'vision_q_proj', 'vision')
        const kTs = idx.find(L, 'vision_k_proj', 'vision')
        const vTs = idx.find(L, 'vision_v_proj', 'vision')
        const oTs = idx.find(L, 'vision_o_proj', 'vision')

        let qSrc: string
        let kSrc: string
        let vSrc: string
        if (qkvFusedTs.length > 0 || (qTs.length === 0 && v.attention.qkv_fused)) {
          addNode(`l${L}_v_qkv`, 'Fused QKV Projection', 'linear', {
            component: 'vision',
            layer: L,
            ts: qkvFusedTs,
            in_dim: Dv,
            out_dim: 3 * Dv,
            shape_str: `[${3 * Dv} × ${Dv}]`,
          })
          addEdge(`l${L}_v_norm1`, `l${L}_v_qkv`)
          qSrc = kSrc = vSrc = `l${L}_v_qkv`
        } else {
          addNode(`l${L}_v_q`, 'Vision Q Proj', 'linear', { component: 'vision', layer: L, ts: qTs, in_dim: Dv, out_dim: vh * vhd })
          addNode(`l${L}_v_k`, 'Vision K Proj', 'linear', { component: 'vision', layer: L, ts: kTs, in_dim: Dv, out_dim: vkv * vhd })
          addNode(`l${L}_v_v`, 'Vision V Proj', 'linear', { component: 'vision', layer: L, ts: vTs, in_dim: Dv, out_dim: vkv * vhd })
          addEdge(`l${L}_v_norm1`, `l${L}_v_q`)
          addEdge(`l${L}_v_norm1`, `l${L}_v_k`)
          addEdge(`l${L}_v_norm1`, `l${L}_v_v`)
          qSrc = `l${L}_v_q`
          kSrc = `l${L}_v_k`
          vSrc = `l${L}_v_v`
        }

        if (v.positional === 'rope_2d') {
          addNode(`l${L}_v_rope2d`, '2D RoPE (H, W)', 'attention_op', { component: 'vision', layer: L, shape_str: `[${vh}, ${nTok}, ${vhd}]` })
          addEdge(qSrc, `l${L}_v_rope2d`)
          addEdge(kSrc, `l${L}_v_rope2d`)
          qSrc = `l${L}_v_rope2d`
          kSrc = `l${L}_v_rope2d`
        }

        addNode(`l${L}_v_scores`, 'Bidirectional Scores (Q · Kᵀ / √d)', 'math_op', { component: 'vision', layer: L, shape_str: `[${vh}, ${nTok}, ${nTok}]` })
        addEdge(qSrc, `l${L}_v_scores`)
        if (kSrc !== qSrc) addEdge(kSrc, `l${L}_v_scores`)

        addNode(`l${L}_v_softmax`, 'Full Softmax (Bidirectional — No Causal Mask)', 'math_op', {
          component: 'vision',
          layer: L,
          shape_str: `[${vh}, ${nTok}, ${nTok}]`,
          ev: 'Full unmasked bidirectional attention over patch tokens',
        })
        addEdge(`l${L}_v_scores`, `l${L}_v_softmax`)

        addNode(`l${L}_v_ctx`, 'Value Aggregation (Scores · V)', 'math_op', { component: 'vision', layer: L, shape_str: `[B, ${nTok}, ${Dv}]` })
        addEdge(`l${L}_v_softmax`, `l${L}_v_ctx`)
        addEdge(vSrc, `l${L}_v_ctx`)

        addNode(`l${L}_v_o`, 'Vision O Proj', 'linear', { component: 'vision', layer: L, ts: oTs, in_dim: Dv, out_dim: Dv })
        addEdge(`l${L}_v_ctx`, `l${L}_v_o`)

        let postAttn = `l${L}_v_o`
        const ls1Ts = idx.find(L, 'vision_ls1', 'vision')
        if (v.layerscale || ls1Ts.length > 0) {
          addNode(`l${L}_v_ls1`, 'LayerScale λ₁', 'norm', { component: 'vision', layer: L, ts: ls1Ts, shape_str: `[${Dv}]` })
          addEdge(postAttn, `l${L}_v_ls1`)
          postAttn = `l${L}_v_ls1`
        }

        addNode(`l${L}_res1`, '⊕ Residual Add 1', 'residual', { component: 'vision', layer: L, shape_str: `[B, ${nTok}, ${Dv}]` })
        addEdge(postAttn, `l${L}_res1`, 'data')
        addEdge(`l${L}_in`, `l${L}_res1`, 'residual', 'skip connection')
      }

      const norm2Ts = idx.find(L, 'vision_norm2', 'vision')
      addNode(`l${L}_v_norm2`, `${normName} 2`, 'norm', {
        component: 'vision',
        layer: L,
        ts: norm2Ts,
        in_dim: Dv,
        out_dim: Dv,
        shape_str: `[${Dv}]`,
      })
      addEdge(`l${L}_res1`, `l${L}_v_norm2`)

      if (level === 1) {
        const vMlpTs = idx.find(L, 'vision_mlp', 'vision')
        addNode(`l${L}_v_mlp`, v.mlp_type === 'swiglu' ? 'Vision SwiGLU MLP' : `Vision MLP (${v.activation})`, 'ffn_block', {
          component: 'vision',
          layer: L,
          ts: vMlpTs,
          in_dim: Dv,
          out_dim: Dv,
          shape_str: `[${Dv} → ${Iv} → ${Dv}]`,
        })
        addEdge(`l${L}_v_norm2`, `l${L}_v_mlp`)
        addNode(`l${L}_res2`, '⊕ Residual Add 2', 'residual', { component: 'vision', layer: L, shape_str: `[B, ${nTok}, ${Dv}]` })
        addEdge(`l${L}_v_mlp`, `l${L}_res2`, 'data')
        addEdge(`l${L}_res1`, `l${L}_res2`, 'residual', 'skip connection')
      } else if (v.mlp_type === 'swiglu') {
        const vgTs = idx.find(L, 'vision_gate_proj', 'vision')
        const vuTs = idx.find(L, 'vision_up_proj', 'vision')
        const vdTs = idx.find(L, 'vision_down_proj', 'vision')
        addNode(`l${L}_v_gate`, 'Vision Gate Proj', 'linear', { component: 'vision', layer: L, ts: vgTs, in_dim: Dv, out_dim: Iv })
        addNode(`l${L}_v_up`, 'Vision Up Proj', 'linear', { component: 'vision', layer: L, ts: vuTs, in_dim: Dv, out_dim: Iv })
        addEdge(`l${L}_v_norm2`, `l${L}_v_gate`)
        addEdge(`l${L}_v_norm2`, `l${L}_v_up`)
        addNode(`l${L}_v_act`, `${v.activation.toUpperCase()} Activation`, 'math_op', { component: 'vision', layer: L })
        addEdge(`l${L}_v_gate`, `l${L}_v_act`)
        addNode(`l${L}_v_mul`, '⊗ Hadamard (Gate ⊗ Up)', 'math_op', { component: 'vision', layer: L })
        addEdge(`l${L}_v_act`, `l${L}_v_mul`)
        addEdge(`l${L}_v_up`, `l${L}_v_mul`)
        addNode(`l${L}_v_down`, 'Vision Down Proj', 'linear', { component: 'vision', layer: L, ts: vdTs, in_dim: Iv, out_dim: Dv })
        addEdge(`l${L}_v_mul`, `l${L}_v_down`)
        addNode(`l${L}_res2`, '⊕ Residual Add 2', 'residual', { component: 'vision', layer: L, shape_str: `[B, ${nTok}, ${Dv}]` })
        addEdge(`l${L}_v_down`, `l${L}_res2`, 'data')
        addEdge(`l${L}_res1`, `l${L}_res2`, 'residual', 'skip connection')
      } else {
        const fc1Ts = idx.find(L, 'vision_fc1', 'vision')
        const fc2Ts = idx.find(L, 'vision_fc2', 'vision')
        addNode(`l${L}_v_fc1`, 'Vision FC1', 'linear', { component: 'vision', layer: L, ts: fc1Ts, in_dim: Dv, out_dim: Iv })
        addEdge(`l${L}_v_norm2`, `l${L}_v_fc1`)
        addNode(`l${L}_v_act`, `${v.activation.toUpperCase()} Activation`, 'math_op', { component: 'vision', layer: L })
        addEdge(`l${L}_v_fc1`, `l${L}_v_act`)
        addNode(`l${L}_v_fc2`, 'Vision FC2', 'linear', { component: 'vision', layer: L, ts: fc2Ts, in_dim: Iv, out_dim: Dv })
        addEdge(`l${L}_v_act`, `l${L}_v_fc2`)
        addNode(`l${L}_res2`, '⊕ Residual Add 2', 'residual', { component: 'vision', layer: L, shape_str: `[B, ${nTok}, ${Dv}]` })
        addEdge(`l${L}_v_fc2`, `l${L}_res2`, 'data')
        addEdge(`l${L}_res1`, `l${L}_res2`, 'residual', 'skip connection')
      }

      addNode(`l${L}_out`, `Vision Layer ${L} Output`, 'io', { component: 'vision', layer: L, shape_str: `[B, ${nTok}, ${Dv}]` })
      addEdge(`l${L}_res2`, `l${L}_out`)
    }

    const nodeIds = new Set(g.nodes.map(n => n.id))
    g.edges = g.edges.filter(e => nodeIds.has(e.src) && nodeIds.has(e.dst))
    return g
  }

  // =========================================================================
  // LLM & VLM GRAPH
  // =========================================================================
  const h = spec.hidden_size
  const v = spec.vocab_size
  const headDim = spec.attention?.head_dim || (spec.attention?.num_heads ? Math.floor(h / spec.attention.num_heads) : 128)
  const qHeads = spec.attention?.num_heads || 32
  const kvHeads = spec.attention?.num_kv_heads || qHeads
  const intermediate = spec.intermediate_size
  const isGatedMlp = spec.is_gated_mlp !== false
  const isSandwich = spec.norm_mode === 'sandwich'
  const isPostNorm = spec.norm_mode === 'post'

  function addTable(layer: number) {
    const input = `l${layer}_in`
    const table = tableAt(spec, layer)
    if (!table) return input
    const ts = idx.find(layer, 'ple', 'text')
    const weights = ts.filter(t => t.name.includes('.ngram_embedding.') && t.name.endsWith('.weight'))
    const lookup = `l${layer}_ngram_table`
    const update = `l${layer}_ple_update`
    addNode(lookup, 'N-gram table', 'embedding', {
      component: 'text', layer, ts: weights, est_params: table.rows * table.width,
      shape_str: `[${table.rows}, ${table.width}]`, ev: 'Hashed token history',
      conf: completeTable(table, weights) ? 'verified' : weights.length ? 'partial' : 'config',
    })
    addNode(update, 'Gated n-gram injection', 'residual', {
      component: 'text', layer, ts: ts.filter(t => !t.name.includes('.ple_embedding.')), conf: 'config',
      ev: `Gated values + causal convolution, kernel ${table.kernel}, dilation ${table.order}`,
    })
    addEdge(lookup, update, 'data', 'Gather rows', 'config')
    addEdge(input, update, 'residual', 'Stream queries and residual', 'config')
    return update
  }

  // =========================================================================
  // LEVEL 0: WHOLE MODEL MACRO DATAFLOW
  // =========================================================================
  if (level === 0) {
    // 1. Input tokens + Token Embedding
    addNode('in_tokens', 'Input Tokens', 'io', {
      component: 'text',
      shape_str: '[batch_size, seq_len]',
      ev: 'Input token IDs [int64]',
      conf: 'verified',
    })

    const embTs = idx.find(null, 'embedding')
    addNode('embed', 'Token Embeddings', 'embedding', {
      component: 'text',
      ts: embTs,
      in_dim: v,
      out_dim: h,
      shape_str: `[${v ?? '?'} × ${h}]`,
      ev: embTs.length > 0 ? embTs[0].name : 'model.embed_tokens.weight',
      conf: embTs.length > 0 ? 'verified' : 'config',
    })
    addEdge('in_tokens', 'embed')

    let lastTextNodeId = 'embed'

    // VLM Dual Branch: Vision Tower + Projector + Fusion
    if (spec.modality === 'vlm' && spec.vision) {
      const vis = spec.vision
      const proj = spec.projector
      const fusion = spec.fusion

      addNode('in_image', 'Input Image', 'io', {
        component: 'vision',
        shape_str: formatImageShape(spec),
        ev: 'Multimodal image input',
        conf: 'verified',
      })

      const vPatchTs = [
        ...idx.find(null, 'vision_patch_embed', 'vision'),
        ...idx.find(null, 'vision_cls_token', 'vision'),
        ...idx.find(null, 'vision_pos_embed', 'vision'),
      ]
      addNode('vision_patch_embed', `Vision Patch Embed (${vis.patch_embed_kind})`, 'vision_embed', {
        component: 'vision',
        ts: vPatchTs,
        in_dim: vis.patch_size ? `${vis.num_channels}×${vis.patch_size}×${vis.patch_size}` : vis.num_channels,
        out_dim: vis.hidden_size,
        shape_str: `[B, ${vis.num_vision_tokens ?? 'N_vis'}, ${vis.hidden_size}]`,
      })
      addEdge('in_image', 'vision_patch_embed')

      addNode('vision_layers_all', `${vis.num_layers}× Vision Encoder (Bidirectional)`, 'vision_group', {
        component: 'vision',
        collapsed_count: vis.num_layers,
        in_dim: vis.hidden_size,
        out_dim: vis.hidden_size,
        shape_str: `[B, ${vis.num_vision_tokens ?? 'N_vis'}, ${vis.hidden_size}]`,
        ev: `Bidirectional vision encoder (${vis.attention.attention_mode})`,
        conf: available ? 'verified' : 'config',
      })
      addEdge('vision_patch_embed', 'vision_layers_all')

      let visEndId = 'vision_layers_all'
      if (vis.num_global_layers > 0) {
        addNode('vision_global_layers', `${vis.num_global_layers}× Global Vision Layers`, 'vision_group', {
          component: 'vision',
          collapsed_count: vis.num_global_layers,
          in_dim: vis.hidden_size,
          out_dim: vis.vision_output_dim ?? vis.hidden_size,
        })
        addEdge(visEndId, 'vision_global_layers')
        visEndId = 'vision_global_layers'
      }

      const projTs = idx.find(null, 'projector', 'projector')
      const projLabel = proj ? `Projector (${proj.kind})` : 'Multimodal Projector'
      addNode('projector', projLabel, 'projector', {
        component: 'projector',
        ts: projTs,
        in_dim: proj?.in_dim ?? vis.hidden_size,
        out_dim: proj?.out_dim ?? h,
        shape_str: proj ? `[${proj.in_dim} → ${proj.out_dim}]` : `[${vis.hidden_size} → ${h}]`,
        ev: projTs[0]?.name ?? `spatial_merge=${proj?.spatial_merge_size ?? 1}`,
      })
      addEdge(visEndId, 'projector')

      if (fusion?.strategy === 'cross_attention') {
        // Cross-attention VLM: vision branch feeds decoder layers via cross-attention side bus
        // Keep lastTextNodeId = 'embed', connect projector -> decoder below
      } else {
        addNode('mm_fusion', '⊕ Multimodal Token Fusion', 'fusion', {
          component: 'text',
          shape_str: `[B, S_text + ${proj?.tokens_per_image ?? 'N_img'}, ${h}]`,
          ev: fusion?.image_token_bidirectional
            ? 'Prefix-bidirectional image tokens + causal text tokens'
            : 'Scatter projected image tokens into <image> placeholders',
          conf: 'verified',
        })
        addEdge('projector', 'mm_fusion')
        addEdge('embed', 'mm_fusion')
        lastTextNodeId = 'mm_fusion'
      }
    }

    // 3. Repeated Layer Blocks
    if (isMoe && firstMoeLayer > 0) {
      addNode('layers_dense', `Dense Transformer Layers (0..${firstMoeLayer - 1})`, 'layer_group', {
        component: 'text',
        collapsed_count: firstMoeLayer,
        ev: `${firstMoeLayer} dense decoder blocks`,
        conf: available ? 'verified' : 'config',
      })
      addEdge(lastTextNodeId, 'layers_dense')
      lastTextNodeId = 'layers_dense'

      const moeCount = spec.num_layers - firstMoeLayer
      addNode('layers_moe', `MoE Transformer Layers (${firstMoeLayer}..${spec.num_layers - 1})`, 'layer_group', {
        component: 'text',
        collapsed_count: moeCount,
        ev: `${moeCount} Mixture-of-Experts decoder blocks (${spec.moe?.num_experts || 64} experts, top-${spec.moe?.experts_per_tok || 8})`,
        conf: available ? 'verified' : 'config',
      })
      addEdge(lastTextNodeId, 'layers_moe')
      lastTextNodeId = 'layers_moe'
    } else {
      addNode('layers_all', `${spec.num_layers}× Transformer Layers (0..${spec.num_layers - 1})`, 'layer_group', {
        component: 'text',
        collapsed_count: spec.num_layers,
        ev: `${spec.num_layers} sequential decoder blocks`,
        conf: available ? 'verified' : 'config',
      })
      addEdge(lastTextNodeId, 'layers_all')
      lastTextNodeId = 'layers_all'
    }

    if (spec.modality === 'vlm' && spec.fusion?.strategy === 'cross_attention') {
      const targetLayerGroup = g.nodes.some(n => n.id === 'layers_dense') ? 'layers_dense' : 'layers_all'
      addEdge(
        'projector',
        targetLayerGroup,
        'control',
        `Cross-Attn (${spec.fusion.cross_attention_layers.length} layers)`
      )
    }

    // 4. Final Normalization
    const finTs = idx.find(null, 'final_norm', 'text')
    addNode('final_norm', `${spec.norm_type || 'RMSNorm'} (Final)`, 'norm', {
      component: 'text',
      ts: finTs,
      in_dim: h,
      out_dim: h,
      shape_str: `[${h}]`,
      ev: finTs.length > 0 ? finTs[0].name : 'model.norm.weight',
      conf: finTs.length > 0 ? 'verified' : 'config',
    })
    addEdge(lastTextNodeId, 'final_norm')

    // 5. LM Head
    const headTs = idx.find(null, 'lm_head')
    addNode('lm_head', spec.tied_embeddings ? 'LM Head (Tied to Embeddings)' : 'LM Head (Logits Projection)', 'head', {
      component: 'head',
      ts: headTs,
      in_dim: h,
      out_dim: v,
      shape_str: `[${h} × ${v ?? '?'}]`,
      ev: headTs.length > 0 ? headTs[0].name : spec.tied_embeddings ? 'Tied with embed_tokens' : 'lm_head.weight',
      conf: headTs.length > 0 ? 'verified' : 'inferred',
    })
    addEdge('final_norm', 'lm_head')

    // 6. Output Logits
    addNode('out_logits', 'Output Logits', 'io', {
      component: 'head',
      shape_str: `[batch_size, seq_len, ${v ?? '?'}]`,
      ev: 'Vocabulary probability distribution before sampling',
      conf: 'verified',
    })
    addEdge('lm_head', 'out_logits')
  }

  // =========================================================================
  // LEVEL 1: LAYER OVERVIEW (MACRO COMPUTATIONAL FLOW)
  // =========================================================================
  else if (level === 1) {
    const L = currentLayer
    const normLabel = spec.norm_type === 'layernorm' ? 'LayerNorm' : 'RMSNorm'

    addNode(`l${L}_in`, `Layer ${L} Input`, 'io', {
      component: 'text',
      layer: L,
      shape_str: `[batch, seq, ${h}]`,
      ev: L === 0 ? 'From Token Embeddings' : `From Layer ${L - 1} Output`,
    })

    const isCrossOnlyLayer = Boolean(
      spec.fusion?.strategy === 'cross_attention' && spec.fusion.cross_attention_layers.includes(L)
    )
    const input = addTable(L)
    const norm1Ts = idx.find(L, spec.delta?.streams ? 'attn_hyper' : isPostNorm ? 'post_attention_layernorm' : 'input_layernorm', 'text')
    const delta = deltaAt(spec, L)
    const attnTs = idx.find(L, delta ? 'linear_attn' : 'attention', 'text')

    let preRes1Node: string
    if (isCrossOnlyLayer) {
      const crossTs = idx.find(L, 'cross_attention', 'text')
      addNode(`l${L}_norm1`, `${normLabel} 1 (Pre-Cross-Attention)`, 'norm', {
        component: 'text',
        layer: L,
        ts: norm1Ts,
        in_dim: h,
        out_dim: h,
        shape_str: `[${h}]`,
      })
      addEdge(input, `l${L}_norm1`)
      addNode(`l${L}_cross_attn`, 'Gated Cross-Attention (Image ↔ Text)', 'cross_attention', {
        component: 'text',
        layer: L,
        ts: crossTs,
        in_dim: h,
        out_dim: h,
        ev: 'Q from text stream; K, V from Vision Projector (replaces self-attn, gated by tanh)',
      })
      addEdge(`l${L}_norm1`, `l${L}_cross_attn`)
      preRes1Node = `l${L}_cross_attn`
    } else if (isPostNorm) {
      addNode(`l${L}_attn`, delta ? 'Gated DeltaNet' : `${spec.attention?.kind || 'GQA'} Attention Block`, 'attention_block', {
        component: 'text',
        layer: L,
        ts: attnTs,
        in_dim: h,
        out_dim: h,
        ev: delta ? 'Linear attention with recurrent state' : `Self-Attention: ${qHeads} Q heads, ${kvHeads} KV heads, head_dim ${headDim}`,
        collapsed_count: 6,
      })
      addEdge(`l${L}_in`, `l${L}_attn`)
      addNode(`l${L}_norm1`, `${normLabel} 1 (Post-Attention)`, 'norm', {
        component: 'text',
        layer: L,
        ts: norm1Ts,
        in_dim: h,
        out_dim: h,
        shape_str: `[${h}]`,
      })
      addEdge(`l${L}_attn`, `l${L}_norm1`)
      preRes1Node = `l${L}_norm1`
    } else {
      addNode(`l${L}_norm1`, `${normLabel} 1 (Pre-Attention)`, 'norm', {
        component: 'text',
        layer: L,
        ts: norm1Ts,
        in_dim: h,
        out_dim: h,
        shape_str: `[${h}]`,
        ev: norm1Ts.length > 0 ? norm1Ts[0].name : isPostNorm ? 'model.layers.N.post_attention_layernorm.weight' : 'model.layers.N.input_layernorm.weight',
      })
      addEdge(input, `l${L}_norm1`)
      addNode(`l${L}_attn`, delta ? 'Gated DeltaNet' : `${spec.attention?.kind || 'GQA'} Attention Block`, 'attention_block', {
        component: 'text',
        layer: L,
        ts: attnTs,
        in_dim: h,
        out_dim: h,
        ev: delta ? 'Linear attention with recurrent state' : `Self-Attention: ${qHeads} Q heads, ${kvHeads} KV heads, head_dim ${headDim}`,
        collapsed_count: 6,
      })
      addEdge(`l${L}_norm1`, `l${L}_attn`)
      preRes1Node = `l${L}_attn`
      if (isSandwich) {
        const postAttnNormTs = idx.find(L, 'post_attention_layernorm', 'text')
        addNode(`l${L}_post_attn_norm`, `${normLabel} (Post-Attention)`, 'norm', {
          component: 'text',
          layer: L,
          ts: postAttnNormTs,
          in_dim: h,
          out_dim: h,
          shape_str: `[${h}]`,
        })
        addEdge(preRes1Node, `l${L}_post_attn_norm`)
        preRes1Node = `l${L}_post_attn_norm`
      }
    }

    addNode(`l${L}_res1`, '⊕ Residual Add 1', 'residual', {
      component: 'text',
      layer: L,
      shape_str: `[batch, seq, ${h}]`,
      ev: isCrossOnlyLayer
        ? 'Elementwise sum: Layer Input + Gated Cross-Attention Output'
        : 'Elementwise sum: Layer Input + Attention Output',
    })
    addEdge(preRes1Node, `l${L}_res1`, 'data')
    addEdge(input, `l${L}_res1`, 'residual', 'skip connection')

    const ffnInputSource = `l${L}_res1`

    const norm2Ts = isSandwich
      ? idx.find(L, 'pre_feedforward_layernorm', 'text')
      : idx.find(L, spec.delta?.streams ? 'mlp_hyper' : isPostNorm ? 'post_feedforward_layernorm' : 'post_attention_layernorm', 'text')

    const buildFfnBlockNode = (inNodeId: string): string => {
      if (isCurrentLayerMoe) {
        const moeTs = idx.find(L, 'moe', 'text')
        const numExp = spec.moe?.num_experts || 64
        const topK = spec.moe?.experts_per_tok || 8
        addNode(`l${L}_ffn`, `MoE Block (${numExp} Experts, Top-${topK})`, 'moe_block', {
          component: 'text',
          layer: L,
          ts: moeTs,
          in_dim: h,
          out_dim: h,
          ev: `Mixture-of-Experts: router + ${numExp} routed experts + shared experts`,
          collapsed_count: numExp,
        })
        addEdge(inNodeId, `l${L}_ffn`)
      } else {
        const mlpTs = idx.find(L, 'mlp', 'text')
        addNode(
          `l${L}_ffn`,
          isGatedMlp ? 'SwiGLU Feed-Forward Block' : '2-Layer MLP Block',
          'ffn_block',
          {
            component: 'text',
            layer: L,
            ts: mlpTs,
            in_dim: h,
            out_dim: h,
            shape_str: `[${h} → ${intermediate} → ${h}]`,
            ev: isGatedMlp
              ? `Gated FFN: gate_proj ⊗ up_proj -> act(${spec.activation || 'silu'}) -> down_proj`
              : `Standard MLP: fc1 -> ${spec.activation || 'gelu'} -> fc2`,
            collapsed_count: isGatedMlp ? 3 : 2,
          }
        )
        addEdge(inNodeId, `l${L}_ffn`)
      }
      return `l${L}_ffn`
    }

    let preRes2Node: string
    if (isPostNorm) {
      const ffnOut = buildFfnBlockNode(ffnInputSource)
      addNode(`l${L}_norm2`, `${normLabel} 2 (Post-FFN)`, 'norm', {
        component: 'text',
        layer: L,
        ts: norm2Ts,
        in_dim: h,
        out_dim: h,
        shape_str: `[${h}]`,
      })
      addEdge(ffnOut, `l${L}_norm2`)
      preRes2Node = `l${L}_norm2`
    } else {
      addNode(`l${L}_norm2`, `${normLabel} 2 (Pre-FFN)`, 'norm', {
        component: 'text',
        layer: L,
        ts: norm2Ts,
        in_dim: h,
        out_dim: h,
        shape_str: `[${h}]`,
      })
      addEdge(ffnInputSource, `l${L}_norm2`)
      preRes2Node = buildFfnBlockNode(`l${L}_norm2`)
      if (isSandwich) {
        const postFfnTs = idx.find(L, 'post_feedforward_layernorm', 'text')
        addNode(`l${L}_post_ffn_norm`, `${normLabel} (Post-FFN)`, 'norm', {
          component: 'text',
          layer: L,
          ts: postFfnTs,
          in_dim: h,
          out_dim: h,
          shape_str: `[${h}]`,
        })
        addEdge(preRes2Node, `l${L}_post_ffn_norm`)
        preRes2Node = `l${L}_post_ffn_norm`
      }
    }

    addNode(`l${L}_res2`, '⊕ Residual Add 2', 'residual', {
      component: 'text',
      layer: L,
      shape_str: `[batch, seq, ${h}]`,
      ev: 'Elementwise sum: Residual Add 1 + FFN Output',
    })
    addEdge(preRes2Node, `l${L}_res2`, 'data')
    addEdge(`l${L}_res1`, `l${L}_res2`, 'residual', 'skip connection')

    addNode(`l${L}_out`, `Layer ${L} Output`, 'io', {
      component: 'text',
      layer: L,
      shape_str: `[batch, seq, ${h}]`,
      ev: L === spec.num_layers - 1 ? 'To Final Normalization' : `To Layer ${L + 1} Input`,
    })
    addEdge(`l${L}_res2`, `l${L}_out`)
  }

  // =========================================================================
  // LEVEL 2 & LEVEL 3: MODULE INTERNALS / OPERATORS & TENSORS
  // =========================================================================
  else if (level === 2 || level === 3) {
    const L = currentLayer
    const isL3 = level === 3
    const normLabel = spec.norm_type === 'layernorm' ? 'LayerNorm' : 'RMSNorm'

    addNode(`l${L}_in`, isL3 ? `Layer ${L} Input Vector` : `Layer ${L} Input`, 'io', {
      component: 'text',
      layer: L,
      shape_str: `[batch, seq, ${h}]`,
    })

    const input = addTable(L)
    const norm1Ts = idx.find(L, spec.delta?.streams ? 'attn_hyper' : isPostNorm ? 'post_attention_layernorm' : 'input_layernorm', 'text')
    addNode(`l${L}_norm1`, `${normLabel} 1${isL3 ? ' Weight' : ''}`, 'norm', {
      component: 'text',
      layer: L,
      ts: norm1Ts,
      in_dim: h,
      out_dim: h,
      shape_str: `[${h}]`,
      ev: norm1Ts.length > 0 ? norm1Ts[0].name : isPostNorm ? 'model.layers.N.post_attention_layernorm.weight' : 'model.layers.N.input_layernorm.weight',
    })

    const attnInputId = isPostNorm ? `l${L}_in` : `l${L}_norm1`
    if (!isPostNorm) {
      addEdge(input, `l${L}_norm1`)
    }

    // Attention Internals (Cross-Attn Only vs MLA vs Fused QKV vs Standard Q/K/V)
    const isCrossOnlyLayer = Boolean(
      spec.fusion?.strategy === 'cross_attention' && spec.fusion.cross_attention_layers.includes(L)
    )
    const mla = spec.attention?.mla
    const isMLA = !isCrossOnlyLayer && (spec.attention?.kind === 'MLA' || idx.find(L, 'attention_q_a', 'text').length > 0)
    const qNormTs = idx.find(L, 'q_norm', 'text')
    const kNormTs = idx.find(L, 'k_norm', 'text')
    const qkvFusedTs = idx.find(L, 'attention_qkv_fused', 'text')

    let attnOutNodeId: string
    if (deltaAt(spec, L)) {
      attnOutNodeId = `l${L}_linear_attn`
      addNode(attnOutNodeId, 'Gated DeltaNet', 'attention_block', {
        component: 'text', layer: L, ts: idx.find(L, 'linear_attn', 'text'), in_dim: h, out_dim: h,
        ev: 'Depthwise convolution and recurrent state update',
      })
      addEdge(attnInputId, attnOutNodeId)
    } else if (isCrossOnlyLayer) {
      const cqTs = idx.find(L, 'cross_q_proj', 'text')
      const ckTs = idx.find(L, 'cross_k_proj', 'text')
      const cvTs = idx.find(L, 'cross_v_proj', 'text')
      const coTs = idx.find(L, 'cross_o_proj', 'text')
      const cqNormTs = idx.find(L, 'cross_q_norm', 'text')
      const ckNormTs = idx.find(L, 'cross_k_norm', 'text')
      const cGateTs = idx.find(L, 'cross_attn_gate', 'text')

      addNode(`l${L}_cross_q`, 'Cross-Attn Q Proj', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: cqTs,
        in_dim: h,
        out_dim: qHeads * headDim,
        shape_str: cqTs[0]?.shape ? getShapeStr(cqTs[0].shape) : `[${qHeads * headDim} × ${h}]`,
      })
      addNode(`l${L}_cross_k`, 'Cross-Attn K Proj (Vision)', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: ckTs,
        in_dim: h,
        out_dim: kvHeads * headDim,
        shape_str: ckTs[0]?.shape ? getShapeStr(ckTs[0].shape) : `[${kvHeads * headDim} × ${h}]`,
      })
      addNode(`l${L}_cross_v`, 'Cross-Attn V Proj (Vision)', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: cvTs,
        in_dim: h,
        out_dim: kvHeads * headDim,
        shape_str: cvTs[0]?.shape ? getShapeStr(cvTs[0].shape) : `[${kvHeads * headDim} × ${h}]`,
      })
      addEdge(attnInputId, `l${L}_cross_q`)

      let crossQIn = `l${L}_cross_q`
      let crossKIn = `l${L}_cross_k`
      if (cqNormTs.length > 0 || ckNormTs.length > 0) {
        addNode(`l${L}_cross_q_norm`, 'Cross-Attn Q RMSNorm', 'norm', {
          component: 'text',
          layer: L,
          ts: cqNormTs,
          shape_str: cqNormTs[0]?.shape ? getShapeStr(cqNormTs[0].shape) : `[${headDim}]`,
        })
        addNode(`l${L}_cross_k_norm`, 'Cross-Attn K RMSNorm', 'norm', {
          component: 'text',
          layer: L,
          ts: ckNormTs,
          shape_str: ckNormTs[0]?.shape ? getShapeStr(ckNormTs[0].shape) : `[${headDim}]`,
        })
        addEdge(`l${L}_cross_q`, `l${L}_cross_q_norm`)
        addEdge(`l${L}_cross_k`, `l${L}_cross_k_norm`)
        crossQIn = `l${L}_cross_q_norm`
        crossKIn = `l${L}_cross_k_norm`
      }

      addNode(`l${L}_cross_scores`, 'Cross-Attn (Q_text · K_visᵀ / √d)', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[${qHeads}, S_text, N_vis]`,
      })
      addEdge(crossQIn, `l${L}_cross_scores`)
      addEdge(crossKIn, `l${L}_cross_scores`)

      addNode(`l${L}_cross_softmax`, 'Cross-Attn Softmax (No Causal Mask)', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[${qHeads}, S_text, N_vis]`,
      })
      addEdge(`l${L}_cross_scores`, `l${L}_cross_softmax`)

      addNode(`l${L}_cross_ctx`, 'Cross-Attn Scores · V_vis', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[batch, S_text, ${qHeads * headDim}]`,
      })
      addEdge(`l${L}_cross_softmax`, `l${L}_cross_ctx`)
      addEdge(`l${L}_cross_v`, `l${L}_cross_ctx`)

      addNode(`l${L}_cross_o`, 'Cross-Attn O Proj', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: coTs,
        in_dim: qHeads * headDim,
        out_dim: h,
        shape_str: coTs[0]?.shape ? getShapeStr(coTs[0].shape) : `[${h} × ${qHeads * headDim}]`,
      })
      addEdge(`l${L}_cross_ctx`, `l${L}_cross_o`)

      addNode(`l${L}_cross_gate`, '× tanh(cross_attn_attn_gate)', 'cross_attention', {
        component: 'text',
        layer: L,
        ts: cGateTs,
      })
      addEdge(`l${L}_cross_o`, `l${L}_cross_gate`)
      attnOutNodeId = `l${L}_cross_gate`
    } else if (isMLA) {
      const qaAllTs = idx.find(L, 'attention_q_a', 'text')
      const qaProjTs = qaAllTs.filter(t => !t.name.includes('layernorm'))
      const qaNormTs = qaAllTs.filter(t => t.name.includes('layernorm'))
      const qbTs = idx.find(L, 'attention_q_b', 'text')
      const kvaAllTs = idx.find(L, 'attention_kv_a', 'text')
      const kvaProjTs = kvaAllTs.filter(t => !t.name.includes('layernorm'))
      const kvaNormTs = kvaAllTs.filter(t => t.name.includes('layernorm'))
      const kvbTs = idx.find(L, 'attention_kv_b', 'text')
      const oTs = idx.find(L, 'o_proj', 'text')

      const qkDim = mla ? mla.qk_nope_head_dim + mla.qk_rope_head_dim : headDim
      const kvOutDim = mla ? mla.qk_nope_head_dim + mla.v_head_dim : headDim * 2
      const vHeadDim = mla ? mla.v_head_dim : headDim
      const qLora = mla?.q_lora_rank ?? null
      const kvLora = mla?.kv_lora_rank ?? null
      const qOutTotal = qHeads * qkDim
      const kvOutTotal = qHeads * kvOutDim
      const oInDim = qHeads * vHeadDim

      const qaId = isL3 ? `l${L}_qa_w` : `l${L}_qa`
      const qbId = isL3 ? `l${L}_qb_w` : `l${L}_qb`
      const kvaId = isL3 ? `l${L}_kva_w` : `l${L}_kva`
      const kvbId = isL3 ? `l${L}_kvb_w` : `l${L}_kvb`
      const scoresId = isL3 ? `l${L}_scores` : `l${L}_attn_scores`
      const ctxId = isL3 ? `l${L}_ctx` : `l${L}_attn_ctx`
      const oId = isL3 ? `l${L}_o_weight` : `l${L}_o_proj`

      let qReadyId: string
      if (qLora !== null || qaProjTs.length > 0) {
        addNode(qaId, isL3 ? 'q_a_proj.weight' : 'Q Latent ↓ (q_a_proj)', isL3 ? 'tensor' : 'linear', {
          component: 'text',
          layer: L,
          ts: qaProjTs,
          in_dim: h,
          out_dim: qLora,
          shape_str: qaProjTs[0]?.shape ? getShapeStr(qaProjTs[0].shape) : qLora ? `[${qLora} × ${h}]` : null,
          ev: 'Compress Q to latent dim',
        })
        addEdge(attnInputId, qaId)
        let qaOutId = qaId
        if (qaNormTs.length > 0) {
          addNode(`l${L}_q_a_norm`, 'Q Latent RMSNorm', 'norm', {
            component: 'text',
            layer: L,
            ts: qaNormTs,
            shape_str: qaNormTs[0]?.shape ? getShapeStr(qaNormTs[0].shape) : qLora ? `[${qLora}]` : null,
          })
          addEdge(qaId, `l${L}_q_a_norm`)
          qaOutId = `l${L}_q_a_norm`
        }
        addNode(qbId, isL3 ? 'q_b_proj.weight' : 'Q Restore ↑ (q_b_proj)', isL3 ? 'tensor' : 'linear', {
          component: 'text',
          layer: L,
          ts: qbTs,
          in_dim: qLora,
          out_dim: qOutTotal,
          shape_str: qbTs[0]?.shape ? getShapeStr(qbTs[0].shape) : qLora ? `[${qOutTotal} × ${qLora}]` : null,
          ev: `Restore ${qHeads} Q heads (${qkDim} = nope + rope)`,
        })
        addEdge(qaOutId, qbId)
        qReadyId = qbId
      } else {
        const qDirectTs = idx.find(L, 'q_proj', 'text')
        addNode(qbId, isL3 ? 'q_proj.weight' : 'Q Projection (q_proj)', isL3 ? 'tensor' : 'linear', {
          component: 'text',
          layer: L,
          ts: qDirectTs,
          in_dim: h,
          out_dim: qOutTotal,
          shape_str: `[${qOutTotal} × ${h}]`,
        })
        addEdge(attnInputId, qbId)
        qReadyId = qbId
      }

      const kvLatentPlusRope = kvLora !== null && mla ? kvLora + mla.qk_rope_head_dim : null
      addNode(kvaId, isL3 ? 'kv_a_proj_with_mqa.weight' : 'KV Latent ↓ (kv_a_proj)', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: kvaProjTs,
        in_dim: h,
        out_dim: kvLatentPlusRope,
        shape_str: kvaProjTs[0]?.shape ? getShapeStr(kvaProjTs[0].shape) : kvLatentPlusRope ? `[${kvLatentPlusRope} × ${h}]` : null,
        ev: 'Compress KV cache (kv_lora_rank + qk_rope_head_dim)',
      })
      addEdge(attnInputId, kvaId)
      let kvaOutId = kvaId
      if (kvaNormTs.length > 0) {
        addNode(`l${L}_kv_a_norm`, 'KV Latent RMSNorm', 'norm', {
          component: 'text',
          layer: L,
          ts: kvaNormTs,
          shape_str: kvaNormTs[0]?.shape ? getShapeStr(kvaNormTs[0].shape) : kvLora ? `[${kvLora}]` : null,
        })
        addEdge(kvaId, `l${L}_kv_a_norm`)
        kvaOutId = `l${L}_kv_a_norm`
      }
      addNode(kvbId, isL3 ? 'kv_b_proj.weight' : 'KV Restore ↑ (kv_b_proj)', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: kvbTs,
        in_dim: kvLora,
        out_dim: kvOutTotal,
        shape_str: kvbTs[0]?.shape ? getShapeStr(kvbTs[0].shape) : kvLora ? `[${kvOutTotal} × ${kvLora}]` : null,
        ev: `Restore ${qHeads} heads (${kvOutDim} = qk_nope + v_head_dim)`,
      })
      addEdge(kvaOutId, kvbId)

      addNode(scoresId, isL3 ? 'Scaled Q·Kᵀ MatMul' : 'MatMul (Q · Kᵀ / √d)', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[${qHeads}, seq, seq]`,
      })
      addEdge(qReadyId, scoresId)
      addEdge(kvbId, scoresId)

      addNode(`l${L}_softmax`, 'Softmax + Causal Mask', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[${qHeads}, seq, seq]`,
      })
      addEdge(scoresId, `l${L}_softmax`)

      addNode(ctxId, isL3 ? 'Scores · V Context MatMul' : 'MatMul (Scores · V)', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[${qHeads}, seq, ${vHeadDim}]`,
      })
      addEdge(`l${L}_softmax`, ctxId)
      addEdge(kvbId, ctxId)

      addNode(oId, isL3 ? 'o_proj.weight' : 'O Projection (o_proj)', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: oTs,
        in_dim: oInDim,
        out_dim: h,
        shape_str: oTs[0]?.shape ? getShapeStr(oTs[0].shape) : `[${h} × ${oInDim}]`,
      })
      addEdge(ctxId, oId)
      attnOutNodeId = oId
    } else if (qkvFusedTs.length > 0 || (idx.find(L, 'q_proj', 'text').length === 0 && spec.attention.qkv_fused)) {
      const oTs = idx.find(L, 'o_proj', 'text')
      const qkvOut = (qHeads + 2 * kvHeads) * headDim
      const qkvId = isL3 ? `l${L}_qkv_weight` : `l${L}_qkv_proj`
      const scoresId = isL3 ? `l${L}_scores` : `l${L}_attn_scores`
      const ctxId = isL3 ? `l${L}_ctx` : `l${L}_attn_ctx`
      const oId = isL3 ? `l${L}_o_weight` : `l${L}_o_proj`

      addNode(qkvId, isL3 ? 'qkv_proj / c_attn.weight' : 'Fused QKV Projection', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: qkvFusedTs,
        in_dim: h,
        out_dim: qkvOut,
        shape_str: qkvFusedTs[0]?.shape ? getShapeStr(qkvFusedTs[0].shape) : `[${qkvOut} × ${h}]`,
      })
      addEdge(attnInputId, qkvId)

      let qkInId = qkvId
      if (usesRope(spec, L)) {
        addNode(`l${L}_rope_q`, 'RoPE (Q, K)', 'attention_op', {
          component: 'text',
          layer: L,
          ev: `Rotary embedding (θ=${spec.rope_theta || 10000})`,
        })
        addEdge(qkvId, `l${L}_rope_q`)
        qkInId = `l${L}_rope_q`
      }

      addNode(scoresId, isL3 ? 'Scaled Q·Kᵀ MatMul' : 'Attention Scores (Q · Kᵀ / √d)', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[${qHeads}, seq, seq]`,
      })
      addEdge(qkInId, scoresId)

      addNode(`l${L}_softmax`, 'Softmax + Causal Mask', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[${qHeads}, seq, seq]`,
      })
      addEdge(scoresId, `l${L}_softmax`)

      addNode(ctxId, isL3 ? 'Scores · V Context MatMul' : 'Value Aggregation (Scores · V)', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[batch, seq, ${qHeads * headDim}]`,
      })
      addEdge(`l${L}_softmax`, ctxId)
      addEdge(qkvId, ctxId)

      addNode(oId, isL3 ? 'o_proj / c_proj.weight' : 'Output Projection (o_proj)', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: oTs,
        in_dim: qHeads * headDim,
        out_dim: h,
        shape_str: oTs[0]?.shape ? getShapeStr(oTs[0].shape) : `[${h} × ${qHeads * headDim}]`,
      })
      addEdge(ctxId, oId)
      attnOutNodeId = oId
    } else {
      // Standard GQA / MHA / MQA Attention
      const qTs = idx.find(L, 'q_proj', 'text')
      const kTs = idx.find(L, 'k_proj', 'text')
      const vTs = idx.find(L, 'v_proj', 'text')
      const oTs = idx.find(L, 'o_proj', 'text')

      const qId = isL3 ? `l${L}_q_weight` : `l${L}_q_proj`
      const kId = isL3 ? `l${L}_k_weight` : `l${L}_k_proj`
      const vId = isL3 ? `l${L}_v_weight` : `l${L}_v_proj`
      const scoresId = isL3 ? `l${L}_scores` : `l${L}_attn_scores`
      const ctxId = isL3 ? `l${L}_ctx` : `l${L}_attn_ctx`
      const oId = isL3 ? `l${L}_o_weight` : `l${L}_o_proj`

      const queryWidth = qHeads * headDim * (spec.delta ? 2 : 1)
      addNode(qId, isL3 ? 'q_proj.weight' : spec.delta ? 'Query + output gate' : 'Q Projection (q_proj)', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: qTs,
        in_dim: h,
        out_dim: queryWidth,
        shape_str: qTs[0]?.shape ? getShapeStr(qTs[0].shape) : `[${queryWidth} × ${h}]`,
        ev: qTs.length > 0 ? `${qTs[0].name} (${qTs[0].dtype || '?'})` : 'Weight tensor',
      })
      addNode(kId, isL3 ? 'k_proj.weight' : 'K Projection (k_proj)', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: kTs,
        in_dim: h,
        out_dim: kvHeads * headDim,
        shape_str: kTs[0]?.shape ? getShapeStr(kTs[0].shape) : `[${kvHeads * headDim} × ${h}]`,
        ev: kTs.length > 0 ? `${kTs[0].name} (${kTs[0].dtype || '?'})` : 'Weight tensor',
      })
      addNode(vId, isL3 ? 'v_proj.weight' : 'V Projection (v_proj)', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: vTs,
        in_dim: h,
        out_dim: kvHeads * headDim,
        shape_str: vTs[0]?.shape ? getShapeStr(vTs[0].shape) : `[${kvHeads * headDim} × ${h}]`,
        ev: vTs.length > 0 ? `${vTs[0].name} (${vTs[0].dtype || '?'})` : 'Weight tensor',
      })

      addEdge(attnInputId, qId)
      addEdge(attnInputId, kId)
      addEdge(attnInputId, vId)

      let qAfterNode = qId
      let kAfterNode = kId

      if (spec.attention.qk_norm || qNormTs.length > 0 || kNormTs.length > 0) {
        const qNormDim = spec.attention.qk_norm_per_head === false ? qHeads * headDim : headDim
        const kNormDim = spec.attention.qk_norm_per_head === false ? kvHeads * headDim : headDim
        addNode(`l${L}_q_norm`, 'Q RMSNorm', 'norm', {
          component: 'text',
          layer: L,
          ts: qNormTs,
          shape_str: qNormTs[0]?.shape ? getShapeStr(qNormTs[0].shape) : `[${qNormDim}]`,
        })
        addNode(`l${L}_k_norm`, 'K RMSNorm', 'norm', {
          component: 'text',
          layer: L,
          ts: kNormTs,
          shape_str: kNormTs[0]?.shape ? getShapeStr(kNormTs[0].shape) : `[${kNormDim}]`,
        })
        addEdge(qId, `l${L}_q_norm`)
        addEdge(kId, `l${L}_k_norm`)
        qAfterNode = `l${L}_q_norm`
        kAfterNode = `l${L}_k_norm`
      }

      if (usesRope(spec, L)) {
        addNode(`l${L}_rope_q`, isL3 ? 'RoPE (Query Positional)' : 'RoPE (Query)', 'attention_op', {
          component: 'text',
          layer: L,
          shape_str: isL3 ? `[${qHeads}, seq, ${headDim}]` : undefined,
          ev: `Rotary embedding (θ=${spec.rope_theta || 10000})`,
        })
        addNode(`l${L}_rope_k`, isL3 ? 'RoPE (Key Positional)' : 'RoPE (Key)', 'attention_op', {
          component: 'text',
          layer: L,
          shape_str: isL3 ? `[${kvHeads}, seq, ${headDim}]` : undefined,
          ev: `Rotary embedding (θ=${spec.rope_theta || 10000})`,
        })
        addEdge(qAfterNode, `l${L}_rope_q`)
        addEdge(kAfterNode, `l${L}_rope_k`)
        qAfterNode = `l${L}_rope_q`
        kAfterNode = `l${L}_rope_k`
      }

      addNode(scoresId, isL3 ? 'Scaled Q·Kᵀ MatMul' : 'Attention Scores (Q · Kᵀ / √d)', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[${qHeads}, seq, seq]`,
        ev: `Scaled dot-product (head_dim=${headDim})`,
      })
      addEdge(qAfterNode, scoresId)
      addEdge(kAfterNode, scoresId)

      addNode(`l${L}_softmax`, 'Softmax + Causal Mask', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[${qHeads}, seq, seq]`,
        ev: 'Row-wise softmax probability distribution',
      })
      addEdge(scoresId, `l${L}_softmax`)

      addNode(ctxId, isL3 ? 'Scores · V Context MatMul' : 'Value Aggregation (Scores · V)', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[batch, seq, ${qHeads * headDim}]`,
        ev: 'Weighted sum of value vectors',
      })
      addEdge(`l${L}_softmax`, ctxId)
      addEdge(vId, ctxId)

      addNode(oId, isL3 ? 'o_proj.weight' : 'Output Projection (o_proj)', isL3 ? 'tensor' : 'linear', {
        component: 'text',
        layer: L,
        ts: oTs,
        in_dim: qHeads * headDim,
        out_dim: h,
        shape_str: oTs[0]?.shape ? getShapeStr(oTs[0].shape) : `[${h} × ${qHeads * headDim}]`,
        ev: oTs.length > 0 ? `${oTs[0].name} (${oTs[0].dtype || '?'})` : 'Weight tensor',
      })
      addEdge(ctxId, oId)
      attnOutNodeId = oId
    }

    let preRes1 = attnOutNodeId
    if (isPostNorm) {
      addEdge(attnOutNodeId, `l${L}_norm1`)
      preRes1 = `l${L}_norm1`
    } else if (isSandwich) {
      const postAttnNormTs = idx.find(L, 'post_attention_layernorm', 'text')
      addNode(`l${L}_post_attn_norm`, `${normLabel} (Post-Attn)`, 'norm', {
        component: 'text',
        layer: L,
        ts: postAttnNormTs,
        in_dim: h,
        out_dim: h,
        shape_str: `[${h}]`,
      })
      addEdge(attnOutNodeId, `l${L}_post_attn_norm`)
      preRes1 = `l${L}_post_attn_norm`
    }

    // Residual Add 1
    addNode(`l${L}_res1`, '⊕ Residual Add 1', 'residual', {
      component: 'text',
      layer: L,
      shape_str: `[batch, seq, ${h}]`,
    })
    addEdge(preRes1, `l${L}_res1`, 'data')
    addEdge(input, `l${L}_res1`, 'residual', 'skip connection')

    const ffnInput = `l${L}_res1`

    const norm2Ts = isSandwich
      ? idx.find(L, 'pre_feedforward_layernorm', 'text')
      : idx.find(L, spec.delta?.streams ? 'mlp_hyper' : isPostNorm ? 'post_feedforward_layernorm' : 'post_attention_layernorm', 'text')
    addNode(`l${L}_norm2`, `${normLabel} 2${isL3 ? ' Weight' : ''}`, 'norm', {
      component: 'text',
      layer: L,
      ts: norm2Ts,
      in_dim: h,
      out_dim: h,
      shape_str: `[${h}]`,
    })
    if (!isPostNorm) {
      addEdge(ffnInput, `l${L}_norm2`)
    }
    const ffnStartId = isPostNorm ? ffnInput : `l${L}_norm2`

    // FFN / MoE Internals
    let ffnOutNodeId: string
    if (isCurrentLayerMoe) {
      const numExp = spec.moe?.num_experts || 64
      const topK = spec.moe?.experts_per_tok || 8
      const routerTs = idx.find(L, 'moe_router', 'text')
      const sharedGateTs = idx.find(L, 'moe_shared_gate', 'text')
      const sharedUpTs = idx.find(L, 'moe_shared_up', 'text')
      const sharedDownTs = idx.find(L, 'moe_shared_down', 'text')

      const routerId = isL3 ? `l${L}_router_w` : `l${L}_router`
      addNode(routerId, isL3 ? 'mlp.gate.weight (Router)' : `MoE Gating Router (Top-${topK} of ${numExp})`, 'router', {
        component: 'text',
        layer: L,
        ts: routerTs,
        in_dim: h,
        out_dim: numExp,
        shape_str: routerTs[0]?.shape ? getShapeStr(routerTs[0].shape) : `[${numExp} × ${h}]`,
        ev: `Gating router selects ${topK} active experts per token`,
      })
      addEdge(ffnStartId, routerId)

      const moeAllTs = idx.find(L, 'moe', 'text')
      const expertTs = moeAllTs.filter(
        t => t.expert !== null || t.module === 'moe_expert_gate_up_fused' || t.module === 'moe_expert_down'
      )
      const expNodeId = isL3 ? `l${L}_expert_tensors` : `l${L}_routed_experts`
      addNode(expNodeId, isL3 ? `Routed Experts Tensors (×${numExp})` : `${numExp} Routed Experts (${topK} Active)`, 'expert', {
        component: 'text',
        layer: L,
        ts: expertTs,
        in_dim: h,
        out_dim: h,
        collapsed_count: numExp,
        ev: `Each expert: Gate/Up (${spec.moe?.moe_intermediate_size || intermediate}) → SiLU → Down (${h})`,
      })
      addEdge(routerId, expNodeId, 'control', isL3 ? `Top-${topK}` : 'dispatch tokens')
      addEdge(ffnStartId, expNodeId, 'data')

      const sharedAll = [...sharedGateTs, ...sharedUpTs, ...sharedDownTs]
      const hasShared = sharedAll.length > 0 || (spec.moe?.shared_experts ?? 0) > 0
      if (hasShared) {
        addNode(`l${L}_shared_experts`, 'Shared Experts (Always Active)', 'expert', {
          component: 'text',
          layer: L,
          ts: sharedAll,
          in_dim: h,
          out_dim: h,
          ev: 'Shared FFN pathways processing all tokens in parallel with routed experts',
        })
        addEdge(ffnStartId, `l${L}_shared_experts`, 'data')
      }

      const combineId = isL3 ? `l${L}_combine` : `l${L}_moe_combine`
      addNode(combineId, isL3 ? 'Expert Accumulator' : 'MoE Weighted Combination', 'math_op', {
        component: 'text',
        layer: L,
        shape_str: `[batch, seq, ${h}]`,
        ev: 'Weighted sum of expert outputs by softmax router probabilities',
      })
      addEdge(expNodeId, combineId)
      if (hasShared) {
        addEdge(`l${L}_shared_experts`, combineId)
      }
      ffnOutNodeId = combineId
    } else {
      const gateTs = idx.find(L, 'gate_proj', 'text')
      const upTs = idx.find(L, 'up_proj', 'text')
      const downTs = idx.find(L, 'down_proj', 'text')
      const gateUpTs = idx.find(L, 'mlp_gate_up_fused', 'text')
      const fc1Ts = idx.find(L, 'fc1', 'text')
      const fc2Ts = idx.find(L, 'fc2', 'text')

      if (!isGatedMlp || ((fc1Ts.length > 0 || fc2Ts.length > 0) && gateTs.length === 0 && gateUpTs.length === 0)) {
        const fc1Id = isL3 ? `l${L}_fc1_w` : `l${L}_fc1`
        const fc2Id = isL3 ? `l${L}_fc2_w` : `l${L}_fc2`
        const actId = isL3 ? `l${L}_act` : `l${L}_silu`

        addNode(fc1Id, isL3 ? 'fc1 / c_fc.weight' : 'Up / FC1 Projection', isL3 ? 'tensor' : 'linear', {
          component: 'text',
          layer: L,
          ts: fc1Ts,
          in_dim: h,
          out_dim: intermediate,
          shape_str: fc1Ts[0]?.shape ? getShapeStr(fc1Ts[0].shape) : `[${intermediate} × ${h}]`,
        })
        addEdge(ffnStartId, fc1Id)

        addNode(actId, `${(spec.activation || 'gelu').toUpperCase()} Activation`, 'math_op', {
          component: 'text',
          layer: L,
          shape_str: `[batch, seq, ${intermediate}]`,
        })
        addEdge(fc1Id, actId)

        addNode(fc2Id, isL3 ? 'fc2 / c_proj.weight' : 'Down / FC2 Projection', isL3 ? 'tensor' : 'linear', {
          component: 'text',
          layer: L,
          ts: fc2Ts,
          in_dim: intermediate,
          out_dim: h,
          shape_str: fc2Ts[0]?.shape ? getShapeStr(fc2Ts[0].shape) : `[${h} × ${intermediate}]`,
        })
        addEdge(actId, fc2Id)
        ffnOutNodeId = fc2Id
      } else if (gateUpTs.length > 0 && gateTs.length === 0) {
        const guId = isL3 ? `l${L}_gate_up_w` : `l${L}_gate_up_proj`
        const downId = isL3 ? `l${L}_down_w` : `l${L}_down_proj`
        const actId = isL3 ? `l${L}_act` : `l${L}_silu`

        addNode(guId, isL3 ? 'gate_up_proj.weight' : 'Fused Gate-Up (gate_up_proj)', isL3 ? 'tensor' : 'linear', {
          component: 'text',
          layer: L,
          ts: gateUpTs,
          in_dim: h,
          out_dim: 2 * intermediate,
          shape_str: gateUpTs[0]?.shape ? getShapeStr(gateUpTs[0].shape) : `[${2 * intermediate} × ${h}]`,
        })
        addEdge(ffnStartId, guId)

        addNode(actId, `${(spec.activation || 'silu').toUpperCase()} ⊗ Up`, 'math_op', {
          component: 'text',
          layer: L,
          shape_str: `[batch, seq, ${intermediate}]`,
        })
        addEdge(guId, actId)

        addNode(downId, isL3 ? 'down_proj.weight' : 'Down Projection (down_proj)', isL3 ? 'tensor' : 'linear', {
          component: 'text',
          layer: L,
          ts: downTs,
          in_dim: intermediate,
          out_dim: h,
          shape_str: downTs[0]?.shape ? getShapeStr(downTs[0].shape) : `[${h} × ${intermediate}]`,
        })
        addEdge(actId, downId)
        ffnOutNodeId = downId
      } else {
        const gateId = isL3 ? `l${L}_gate_w` : `l${L}_gate_proj`
        const upId = isL3 ? `l${L}_up_w` : `l${L}_up_proj`
        const actId = isL3 ? `l${L}_act` : `l${L}_silu`
        const mulId = isL3 ? `l${L}_mul` : `l${L}_hadamard`
        const downId = isL3 ? `l${L}_down_w` : `l${L}_down_proj`

        addNode(gateId, isL3 ? 'gate_proj.weight' : 'Gate Projection (gate_proj)', isL3 ? 'tensor' : 'linear', {
          component: 'text',
          layer: L,
          ts: gateTs,
          in_dim: h,
          out_dim: intermediate,
          shape_str: gateTs[0]?.shape ? getShapeStr(gateTs[0].shape) : `[${intermediate} × ${h}]`,
        })
        addNode(upId, isL3 ? 'up_proj.weight' : 'Up Projection (up_proj)', isL3 ? 'tensor' : 'linear', {
          component: 'text',
          layer: L,
          ts: upTs,
          in_dim: h,
          out_dim: intermediate,
          shape_str: upTs[0]?.shape ? getShapeStr(upTs[0].shape) : `[${intermediate} × ${h}]`,
        })
        addEdge(ffnStartId, gateId)
        addEdge(ffnStartId, upId)

        addNode(actId, `${(spec.activation || 'silu').toUpperCase()} Activation`, 'math_op', {
          component: 'text',
          layer: L,
          shape_str: `[batch, seq, ${intermediate}]`,
          ev: 'Non-linear gating function',
        })
        addEdge(gateId, actId)

        addNode(mulId, isL3 ? '⊗ Elementwise Multiply' : 'Hadamard Product (Gate ⊗ Up)', 'math_op', {
          component: 'text',
          layer: L,
          shape_str: `[batch, seq, ${intermediate}]`,
          ev: 'Elementwise multiplication of activated gate and up projection',
        })
        addEdge(actId, mulId)
        addEdge(upId, mulId)

        addNode(downId, isL3 ? 'down_proj.weight' : 'Down Projection (down_proj)', isL3 ? 'tensor' : 'linear', {
          component: 'text',
          layer: L,
          ts: downTs,
          in_dim: intermediate,
          out_dim: h,
          shape_str: downTs[0]?.shape ? getShapeStr(downTs[0].shape) : `[${h} × ${intermediate}]`,
        })
        addEdge(mulId, downId)
        ffnOutNodeId = downId
      }
    }

    let preRes2 = ffnOutNodeId
    if (isPostNorm) {
      addEdge(ffnOutNodeId, `l${L}_norm2`)
      preRes2 = `l${L}_norm2`
    } else if (isSandwich) {
      const postFfnTs = idx.find(L, 'post_feedforward_layernorm', 'text')
      addNode(`l${L}_post_ffn_norm`, `${normLabel} (Post-FFN)`, 'norm', {
        component: 'text',
        layer: L,
        ts: postFfnTs,
        in_dim: h,
        out_dim: h,
        shape_str: `[${h}]`,
      })
      addEdge(ffnOutNodeId, `l${L}_post_ffn_norm`)
      preRes2 = `l${L}_post_ffn_norm`
    }

    addNode(`l${L}_res2`, '⊕ Residual Add 2', 'residual', {
      component: 'text',
      layer: L,
      shape_str: `[batch, seq, ${h}]`,
    })
    addEdge(preRes2, `l${L}_res2`, 'data')
    addEdge(`l${L}_res1`, `l${L}_res2`, 'residual', 'skip connection')

    addNode(`l${L}_out`, isL3 ? `Layer ${L} Output Vector` : `Layer ${L} Output`, 'io', {
      component: 'text',
      layer: L,
      shape_str: `[batch, seq, ${h}]`,
    })
    addEdge(`l${L}_res2`, `l${L}_out`)
  }

  // Safety check: ensure no dangling edges
  const nodeIds = new Set(g.nodes.map(n => n.id))
  g.edges = g.edges.filter(e => nodeIds.has(e.src) && nodeIds.has(e.dst))

  return g
}
