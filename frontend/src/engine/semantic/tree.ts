import { deltaSteps } from './delta'
import { completeTable, tableAt, deltaAt, deltaParams, usesRope } from '../spec'
import type { ArchSpec, FusionSpec, ProjectorSpec, VisionSpec, ParamSource } from '../spec'
import { isLayerMoe } from '../spec'
import type { ModelComponent, TensorInfo, TensorRef } from '../../graph/types'
import { annotate } from '../../graph/mapping'
import { indexTensors, type TensorIndex } from '../../graph/tensors'
import type { SemanticNode } from './types'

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

function sumVerifiedParams(ts: TensorInfo[]): number | null {
  if (ts.length === 0) return null
  let total = 0
  let hasVerified = false
  for (const t of ts) {
    if (t.category === 'quant_scale') continue
    if (t.is_verified_shape !== false && t.numel !== null && t.numel !== undefined) {
      total += t.numel
      hasVerified = true
    }
  }
  return hasVerified ? total : null
}

function resolveParamInfo(
  ts: TensorInfo[],
  estimated: number | null
): {
  params: number | null
  verified_params: number | null
  estimated_params: number | null
  param_source: ParamSource
} {
  const verified = sumVerifiedParams(ts)
  const hasUnverified = ts.some(t => t.category !== 'quant_scale' && (!t.is_verified_shape || t.numel == null))
  let param_source: ParamSource = 'unknown'
  if (verified !== null) {
    param_source = hasUnverified ? 'partial' : 'safetensors'
  } else if (estimated !== null) {
    param_source = 'config_estimate'
  }
  return {
    params: verified !== null ? verified : estimated,
    verified_params: verified,
    estimated_params: estimated,
    param_source,
  }
}

function getShapeStr(shape?: number[] | null): string | null {
  if (!shape || shape.length === 0) return null
  return `[${shape.join(' × ')}]`
}

function linearShapeStr(
  ts: TensorInfo[],
  inDim: number | null,
  outDim: number | null,
  transposedConv1D = false
): string | null {
  const w = ts.find(t => t.name.endsWith('.weight') && t.shape?.length) ?? ts.find(t => t.shape?.length)
  if (w?.shape) return getShapeStr(w.shape)
  if (inDim == null || outDim == null) return null
  return transposedConv1D ? `[${inDim} × ${outDim}] (Conv1D)` : `[${outDim} × ${inDim}]`
}

function findAny(idx: TensorIndex, layer: number | null, moduleOrCat: string, component?: ModelComponent): TensorInfo[] {
  const scoped = component ? idx.find(layer, moduleOrCat, component) : []
  if (scoped.length > 0) return scoped
  return idx.find(layer, moduleOrCat)
}

function buildNormNode(opts: {
  id: string
  kind: SemanticNode['kind']
  label: string
  sublabel: string
  h: number
  normType: string
  layerIndex?: number
  component: ModelComponent
  ts: TensorInfo[]
  fallbackEvidence: string
  description: string
}): SemanticNode {
  const mult = opts.normType === 'layernorm' ? 2 : 1
  const est = opts.h > 0 ? mult * opts.h : null
  const p = resolveParamInfo(opts.ts, est)
  return {
    id: opts.id,
    kind: opts.kind,
    label: opts.label,
    sublabel: opts.sublabel,
    badge: 'NORM',
    layerIndex: opts.layerIndex,
    component: opts.component,
    tensors: opts.ts.map(tref),
    ...p,
    in_dim: opts.h,
    out_dim: opts.h,
    shape_str: opts.ts[0]?.shape ? getShapeStr(opts.ts[0].shape) : `[${opts.h}]`,
    dtype: opts.ts[0]?.dtype || null,
    is_expandable: false,
    default_detail_level: 1,
    description: opts.description,
    evidence: opts.ts[0]?.name || opts.fallbackEvidence,
  }
}

/**
 * Build the Attention (or Cross-Attention) semantic subtree for a text decoder layer.
 */
function buildTextAttentionNode(
  spec: ArchSpec,
  idx: TensorIndex,
  L: number
): SemanticNode {
  const h = spec.hidden_size
  const qHeads = spec.attention?.num_heads || 32
  const headDim = spec.attention?.head_dim || Math.floor(h / qHeads)
  const kvHeads = spec.attention?.num_kv_heads || qHeads
  const isGpt2 = spec.model_type.toLowerCase() === 'gpt2'
  const isMLA = spec.attention?.kind === 'MLA' && spec.attention.mla !== null
  const isCrossLayer =
    spec.modality === 'vlm' &&
    spec.fusion?.strategy === 'cross_attention' &&
    spec.fusion.cross_attention_layers.includes(L)

  const delta = deltaAt(spec, L)
  if (delta) {
    const ts = findAny(idx, L, 'linear_attn', 'text')
    const children = deltaSteps(delta, h).map((step): SemanticNode => {
      const weights = ts.filter(t => step.weights.test(t.name))
      return {
        id: `layer_${L}_${step.id}`, kind: 'attention_internals', label: step.title,
        sublabel: step.subtitle, description: step.formula, layerIndex: L, component: 'text',
        is_expandable: false, default_detail_level: 2, tensors: weights.map(tref),
        ...resolveParamInfo(weights, null),
      }
    })
    return {
      id: `layer_${L}_attention`, kind: 'attention', label: 'Gated DeltaNet',
      sublabel: `${delta.keyHeads} key heads · ${delta.valueHeads} value heads`,
      component: 'text', layerIndex: L, is_causal: true, is_expandable: true,
      default_detail_level: 1, children, tensors: ts.map(tref), ...resolveParamInfo(ts, deltaParams(delta, h)),
      description: 'Updates a recurrent state for each value head using a causal convolution and learned gates.',
      evidence: ts[0]?.name ?? `layer_types[${L}] = linear_attention`,
    }
  }

  // Cross-Attention Layer (Llama-3.2-Vision / Mllama)
  if (isCrossLayer) {
    const cqTs = findAny(idx, L, 'cross_q_proj', 'text')
    const ckTs = findAny(idx, L, 'cross_k_proj', 'text')
    const cvTs = findAny(idx, L, 'cross_v_proj', 'text')
    const coTs = findAny(idx, L, 'cross_o_proj', 'text')
    const cqnTs = findAny(idx, L, 'cross_q_norm', 'text')
    const cknTs = findAny(idx, L, 'cross_k_norm', 'text')
    const cGateTs = findAny(idx, L, 'cross_attn_gate', 'text')
    const allCrossTs = [...cqTs, ...ckTs, ...cvTs, ...coTs, ...cqnTs, ...cknTs, ...cGateTs]
    const qDim = qHeads * headDim
    const kvDim = kvHeads * headDim

    const children: SemanticNode[] = [
      {
        id: `layer_${L}_cross_q_proj`,
        kind: 'q_proj',
        label: 'Cross-Attn Query (Q_text)',
        sublabel: `Text ${h} → ${qDim} (${qHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: cqTs.map(tref),
        ...resolveParamInfo(cqTs, h * qDim),
        in_dim: h,
        out_dim: qDim,
        shape_str: linearShapeStr(cqTs, h, qDim),
        dtype: cqTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects text decoder hidden states into query vectors.',
        evidence: cqTs[0]?.name || `model.layers.${L}.cross_attn.q_proj.weight`,
      },
      {
        id: `layer_${L}_cross_k_proj`,
        kind: 'k_proj',
        label: 'Cross-Attn Key (K_vis)',
        sublabel: `Vision ${h} → ${kvDim} (${kvHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: ckTs.map(tref),
        ...resolveParamInfo(ckTs, h * kvDim),
        in_dim: h,
        out_dim: kvDim,
        shape_str: linearShapeStr(ckTs, h, kvDim),
        dtype: ckTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects projected vision features into cross-attention keys.',
        evidence: ckTs[0]?.name || `model.layers.${L}.cross_attn.k_proj.weight`,
      },
      {
        id: `layer_${L}_cross_v_proj`,
        kind: 'v_proj',
        label: 'Cross-Attn Value (V_vis)',
        sublabel: `Vision ${h} → ${kvDim} (${kvHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: cvTs.map(tref),
        ...resolveParamInfo(cvTs, h * kvDim),
        in_dim: h,
        out_dim: kvDim,
        shape_str: linearShapeStr(cvTs, h, kvDim),
        dtype: cvTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects projected vision features into cross-attention values.',
        evidence: cvTs[0]?.name || `model.layers.${L}.cross_attn.v_proj.weight`,
      },
      {
        id: `layer_${L}_cross_qk_norm`,
        kind: 'qk_norm',
        label: 'Cross-Attn QK-Norm',
        sublabel: `RMSNorm [${headDim}] on Q_text & K_vis`,
        badge: 'NORM',
        layerIndex: L,
        component: 'text',
        tensors: [...cqnTs, ...cknTs].map(tref),
        ...resolveParamInfo([...cqnTs, ...cknTs], 2 * headDim),
        shape_str: cqnTs[0]?.shape ? getShapeStr(cqnTs[0].shape) : `[${headDim}]`,
        dtype: cqnTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Normalizes text queries and vision keys before cross-attention scoring.',
        evidence: cqnTs[0]?.name || `model.layers.${L}.cross_attn.q_norm.weight`,
      },
      {
        id: `layer_${L}_cross_scores`,
        kind: 'attn_scores',
        label: 'Cross-Attn Dot-Product (Q_text · K_visᵀ / √d)',
        sublabel: `Non-square [${qHeads}, S_text, N_vis]`,
        badge: 'MATMUL',
        layerIndex: L,
        component: 'text',
        shape_str: `[${qHeads}, S_text, N_vis]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Computes similarity between every text token and every projected visual token.',
      },
      {
        id: `layer_${L}_cross_softmax`,
        kind: 'softmax_bidir_op',
        label: 'Cross-Attention Softmax (Full Vision)',
        sublabel: 'every image token',
        badge: 'SOFTMAX',
        layerIndex: L,
        is_causal: false,
        component: 'text',
        shape_str: `[${qHeads}, S_text, N_vis]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Normalizes cross-attention scores across all vision tokens without a causal mask.',
      },
      {
        id: `layer_${L}_cross_ctx`,
        kind: 'attn_context',
        label: 'Visual Context (Scores · V_vis)',
        sublabel: `[B, S_text, ${qDim}]`,
        badge: 'MATMUL',
        layerIndex: L,
        component: 'text',
        shape_str: `[B, S_text, ${qDim}]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Aggregates visual values into text token representations.',
      },
      {
        id: `layer_${L}_cross_o_proj`,
        kind: 'o_proj',
        label: 'Cross-Attn Output (o_proj)',
        sublabel: `${qDim} → ${h}`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: coTs.map(tref),
        ...resolveParamInfo(coTs, qDim * h),
        in_dim: qDim,
        out_dim: h,
        shape_str: linearShapeStr(coTs, qDim, h),
        dtype: coTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects cross-attention output back into the LLM hidden dimension.',
        evidence: coTs[0]?.name || `model.layers.${L}.cross_attn.o_proj.weight`,
      },
      {
        id: `layer_${L}_cross_gate`,
        kind: 'cross_gate',
        label: 'tanh(cross_attn_attn_gate)',
        sublabel: 'Learnable gated visual injection [1]',
        badge: 'GATE',
        layerIndex: L,
        component: 'text',
        tensors: cGateTs.map(tref),
        ...resolveParamInfo(cGateTs, 1),
        shape_str: cGateTs[0]?.shape ? getShapeStr(cGateTs[0].shape) : '[1]',
        dtype: cGateTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Scales cross-attention residual contribution via tanh(gate) initialized near 0.',
        evidence: cGateTs[0]?.name || `model.layers.${L}.cross_attn_attn_gate`,
      },
    ]

    const crossEst = h * qDim + 2 * h * kvDim + qDim * h + 2 * headDim + 1
    return {
      id: `layer_${L}_cross_attention`,
      kind: 'cross_attention',
      label: 'Cross-Attention (Q_text · K_visᵀ)',
      sublabel: `${qHeads} Q_text heads · ${kvHeads} K,V_vis groups + tanh(gate)`,
      badge: 'CROSS-ATTN',
      layerIndex: L,
      is_causal: false,
      component: 'text',
      tensors: allCrossTs.map(tref),
      ...resolveParamInfo(allCrossTs, crossEst),
      is_expandable: true,
      default_detail_level: 1,
      children,
      description: 'Gated cross-attention injecting projected vision features into the text decoder residual stream.',
      evidence: allCrossTs[0]?.name || `model.layers.${L}.cross_attn`,
    }
  }

  // Standard / MLA Self-Attention
  const qTs = findAny(idx, L, 'q_proj', 'text')
  const kTs = findAny(idx, L, 'k_proj', 'text')
  const vTs = findAny(idx, L, 'v_proj', 'text')
  const oTs = findAny(idx, L, 'o_proj', 'text')
  const qkvFusedTs = findAny(idx, L, 'attention_qkv_fused', 'text')
  const qNormTs = findAny(idx, L, 'q_norm', 'text')
  const kNormTs = findAny(idx, L, 'k_norm', 'text')

  const attnChildren: SemanticNode[] = []
  let attnAllTs: TensorInfo[] = []
  let attnEstParams: number | null = null

  if (isMLA) {
    const m = spec.attention.mla!
    const qaTs = findAny(idx, L, 'attention_q_a', 'text')
    const qbTs = findAny(idx, L, 'attention_q_b', 'text')
    const kvaAllTs = findAny(idx, L, 'attention_kv_a', 'text')
    const qaNormTs = kvaAllTs.filter(t => t.name.includes('q_a_layernorm'))
    const kvaNormTs = kvaAllTs.filter(t => t.name.includes('kv_a_layernorm'))
    const kvaTs = kvaAllTs.filter(t => !t.name.includes('layernorm'))
    const kvbTs = findAny(idx, L, 'attention_kv_b', 'text')

    const qkDim = m.qk_nope_head_dim + m.qk_rope_head_dim
    const qOutDim = qHeads * qkDim
    const kvOutDim = qHeads * (m.qk_nope_head_dim + m.v_head_dim)
    const oInDim = qHeads * m.v_head_dim

    if (m.q_lora_rank) {
      attnChildren.push(
        {
          id: `layer_${L}_qa`,
          kind: 'mla_latent',
          label: 'Q Latent Down-Proj (q_a_proj)',
          sublabel: `${h} → ${m.q_lora_rank}`,
          badge: 'LINEAR',
          layerIndex: L,
          component: 'text',
          tensors: qaTs.map(tref),
          ...resolveParamInfo(qaTs, h * m.q_lora_rank),
          in_dim: h,
          out_dim: m.q_lora_rank,
          shape_str: linearShapeStr(qaTs, h, m.q_lora_rank),
          dtype: qaTs[0]?.dtype || null,
          is_expandable: false,
          default_detail_level: 2,
          description: 'Compresses queries into low-rank latent q_c.',
          evidence: qaTs[0]?.name || `model.layers.${L}.self_attn.q_a_proj.weight`,
        },
        {
          id: `layer_${L}_qa_norm`,
          kind: 'mla_norm',
          label: 'Q Latent RMSNorm (q_a_layernorm)',
          sublabel: `[${m.q_lora_rank}]`,
          badge: 'NORM',
          layerIndex: L,
          component: 'text',
          tensors: qaNormTs.map(tref),
          ...resolveParamInfo(qaNormTs, m.q_lora_rank),
          in_dim: m.q_lora_rank,
          out_dim: m.q_lora_rank,
          shape_str: qaNormTs[0]?.shape ? getShapeStr(qaNormTs[0].shape) : `[${m.q_lora_rank}]`,
          dtype: qaNormTs[0]?.dtype || null,
          is_expandable: false,
          default_detail_level: 2,
          description: 'Normalizes compressed query latent before up-projection.',
          evidence: qaNormTs[0]?.name || `model.layers.${L}.self_attn.q_a_layernorm.weight`,
        }
      )
    }

    const qbInDim = m.q_lora_rank ?? h
    attnChildren.push(
      {
        id: `layer_${L}_qb`,
        kind: 'q_proj',
        label: 'Q Latent Up-Proj (q_b_proj)',
        sublabel: `${qbInDim} → ${qOutDim} (${qHeads}×(${m.qk_nope_head_dim}+${m.qk_rope_head_dim}))`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: qbTs.map(tref),
        ...resolveParamInfo(qbTs, qbInDim * qOutDim),
        in_dim: qbInDim,
        out_dim: qOutDim,
        shape_str: linearShapeStr(qbTs, qbInDim, qOutDim),
        dtype: qbTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Up-projects latent query into per-head nope and decoupled RoPE query parts.',
        evidence: qbTs[0]?.name || `model.layers.${L}.self_attn.q_b_proj.weight`,
      },
      {
        id: `layer_${L}_kva`,
        kind: 'mla_latent',
        label: 'KV Latent Down-Proj (kv_a_proj)',
        sublabel: `${h} → ${m.kv_lora_rank} + ${m.qk_rope_head_dim} (c_KV + k_rope)`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: kvaTs.map(tref),
        ...resolveParamInfo(kvaTs, h * (m.kv_lora_rank + m.qk_rope_head_dim)),
        in_dim: h,
        out_dim: m.kv_lora_rank + m.qk_rope_head_dim,
        shape_str: linearShapeStr(kvaTs, h, m.kv_lora_rank + m.qk_rope_head_dim),
        dtype: kvaTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Compresses KV cache into shared latent c_KV plus decoupled MQA RoPE key.',
        evidence: kvaTs[0]?.name || `model.layers.${L}.self_attn.kv_a_proj_with_mqa.weight`,
      },
      {
        id: `layer_${L}_kva_norm`,
        kind: 'mla_norm',
        label: 'KV Latent RMSNorm (kv_a_layernorm)',
        sublabel: `[${m.kv_lora_rank}]`,
        badge: 'NORM',
        layerIndex: L,
        component: 'text',
        tensors: kvaNormTs.map(tref),
        ...resolveParamInfo(kvaNormTs, m.kv_lora_rank),
        in_dim: m.kv_lora_rank,
        out_dim: m.kv_lora_rank,
        shape_str: kvaNormTs[0]?.shape ? getShapeStr(kvaNormTs[0].shape) : `[${m.kv_lora_rank}]`,
        dtype: kvaNormTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Normalizes compressed KV latent c_KV cached per token.',
        evidence: kvaNormTs[0]?.name || `model.layers.${L}.self_attn.kv_a_layernorm.weight`,
      },
      {
        id: `layer_${L}_kvb`,
        kind: 'v_proj',
        label: 'KV Latent Up-Proj (kv_b_proj)',
        sublabel: `${m.kv_lora_rank} → ${kvOutDim} (${qHeads}×(${m.qk_nope_head_dim}+${m.v_head_dim}))`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: kvbTs.map(tref),
        ...resolveParamInfo(kvbTs, m.kv_lora_rank * kvOutDim),
        in_dim: m.kv_lora_rank,
        out_dim: kvOutDim,
        shape_str: linearShapeStr(kvbTs, m.kv_lora_rank, kvOutDim),
        dtype: kvbTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Up-projects compressed c_KV into per-head K_nope and V heads.',
        evidence: kvbTs[0]?.name || `model.layers.${L}.self_attn.kv_b_proj.weight`,
      },
      {
        id: `layer_${L}_decoupled_rope`,
        kind: 'decoupled_rope',
        label: 'Decoupled RoPE (q_rope, k_rope)',
        sublabel: `d_rope = ${m.qk_rope_head_dim} · θ = ${spec.rope_theta || 10000}`,
        badge: 'ROTARY',
        layerIndex: L,
        component: 'text',
        shape_str: `[${qHeads}, S, ${m.qk_rope_head_dim}]`,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Applies rotary embeddings strictly to the decoupled RoPE slices of Q and K.',
      },
      {
        id: `layer_${L}_attn_scores`,
        kind: 'attn_scores',
        label: 'MLA Dot-Product (Q·Kᵀ / √(d_nope+d_rope))',
        sublabel: `[${qHeads}, S, S] · d_qk=${qkDim}`,
        badge: 'MATMUL',
        layerIndex: L,
        component: 'text',
        shape_str: `[${qHeads}, seq, seq]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Combines nope and decoupled RoPE dot products for attention scores.',
      },
      {
        id: `layer_${L}_softmax`,
        kind: 'softmax_op',
        label: 'Causal Mask + Softmax',
        sublabel: 'causal, rows sum to 1',
        badge: 'SOFTMAX',
        layerIndex: L,
        is_causal: true,
        component: 'text',
        shape_str: `[${qHeads}, seq, seq]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Applies causal mask and row-wise softmax over MLA attention scores.',
      },
      {
        id: `layer_${L}_attn_ctx`,
        kind: 'attn_context',
        label: 'Value Aggregation (Scores · V)',
        sublabel: `[B, S, ${oInDim}] (${qHeads} × ${m.v_head_dim})`,
        badge: 'MATMUL',
        layerIndex: L,
        component: 'text',
        shape_str: `[B, seq, ${oInDim}]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Aggregates MLA V heads into context tensor.',
      },
      {
        id: `layer_${L}_o_proj`,
        kind: 'o_proj',
        label: 'Output Projection (o_proj)',
        sublabel: `${oInDim} → ${h}`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: oTs.map(tref),
        ...resolveParamInfo(oTs, oInDim * h),
        in_dim: oInDim,
        out_dim: h,
        shape_str: linearShapeStr(oTs, oInDim, h),
        dtype: oTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects MLA head outputs back to residual stream dimension.',
        evidence: oTs[0]?.name || `model.layers.${L}.self_attn.o_proj.weight`,
      }
    )

    attnAllTs = [...qaTs, ...qbTs, ...kvaAllTs, ...kvbTs, ...oTs]
    attnEstParams =
      (m.q_lora_rank ? h * m.q_lora_rank + m.q_lora_rank + m.q_lora_rank * qOutDim : h * qOutDim) +
      h * (m.kv_lora_rank + m.qk_rope_head_dim) +
      m.kv_lora_rank +
      m.kv_lora_rank * kvOutDim +
      oInDim * h
  } else {
    const qDim = qHeads * headDim
    const qWidth = spec.delta ? qDim * 2 : qDim
    const kvDim = kvHeads * headDim
    const useFusedQkv = Boolean(spec.attention?.qkv_fused || (qkvFusedTs.length > 0 && qTs.length === 0))

    if (useFusedQkv) {
      const fusedOut = qDim + 2 * kvDim
      const fusedBias = spec.attention?.attention_bias ? fusedOut : 0
      attnChildren.push({
        id: `layer_${L}_qkv_proj`,
        kind: 'qkv_fused',
        label: isGpt2 ? 'Fused QKV (c_attn)' : 'Fused QKV Projection (qkv_proj)',
        sublabel: `${h} → ${fusedOut} (Q:${qDim} + K:${kvDim} + V:${kvDim})`,
        badge: 'FUSED QKV',
        layerIndex: L,
        component: 'text',
        tensors: qkvFusedTs.map(tref),
        ...resolveParamInfo(qkvFusedTs, h * fusedOut + fusedBias),
        in_dim: h,
        out_dim: fusedOut,
        shape_str: linearShapeStr(qkvFusedTs, h, fusedOut, isGpt2),
        dtype: qkvFusedTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Computes Q, K, and V projections in a single fused linear transformation.',
        evidence: qkvFusedTs[0]?.name || (isGpt2 ? `transformer.h.${L}.attn.c_attn.weight` : `model.layers.${L}.self_attn.qkv_proj.weight`),
      })
      attnAllTs = [...qkvFusedTs, ...qNormTs, ...kNormTs, ...oTs]
    } else {
      const qBias = spec.attention?.attention_bias ? qDim : 0
      const kvBias = spec.attention?.attention_bias ? kvDim : 0
      attnChildren.push(
        {
          id: `layer_${L}_q_proj`,
          kind: 'q_proj',
          label: spec.delta ? 'Query + output gate' : 'Query Projection (q_proj)',
          sublabel: spec.delta ? `${h} → 2 × ${qDim}` : `${h} → ${qDim} (${qHeads} heads × ${headDim})`,
          badge: 'LINEAR',
          layerIndex: L,
          component: 'text',
          tensors: qTs.map(tref),
          ...resolveParamInfo(qTs, h * qWidth + qBias),
          in_dim: h,
          out_dim: qWidth,
          shape_str: linearShapeStr(qTs, h, qWidth),
          dtype: qTs[0]?.dtype || null,
          is_expandable: true,
          default_detail_level: 2,
          description: 'Projects normalized token representations into query vectors for attention routing.',
          evidence: qTs[0]?.name || `model.layers.${L}.self_attn.q_proj.weight`,
        },
        {
          id: `layer_${L}_k_proj`,
          kind: 'k_proj',
          label: 'Key Projection (k_proj)',
          sublabel: `${h} → ${kvDim} (${kvHeads} KV groups × ${headDim})`,
          badge: 'LINEAR',
          layerIndex: L,
          component: 'text',
          tensors: kTs.map(tref),
          ...resolveParamInfo(kTs, h * kvDim + kvBias),
          in_dim: h,
          out_dim: kvDim,
          shape_str: linearShapeStr(kTs, h, kvDim),
          dtype: kTs[0]?.dtype || null,
          is_expandable: true,
          default_detail_level: 2,
          description: 'Projects normalized token representations into key vectors used for dot-product matching.',
          evidence: kTs[0]?.name || `model.layers.${L}.self_attn.k_proj.weight`,
        },
        {
          id: `layer_${L}_v_proj`,
          kind: 'v_proj',
          label: 'Value Projection (v_proj)',
          sublabel: `${h} → ${kvDim} (${kvHeads} KV groups × ${headDim})`,
          badge: 'LINEAR',
          layerIndex: L,
          component: 'text',
          tensors: vTs.map(tref),
          ...resolveParamInfo(vTs, h * kvDim + kvBias),
          in_dim: h,
          out_dim: kvDim,
          shape_str: linearShapeStr(vTs, h, kvDim),
          dtype: vTs[0]?.dtype || null,
          is_expandable: true,
          default_detail_level: 2,
          description: 'Projects token representations into value vectors aggregated by attention weights.',
          evidence: vTs[0]?.name || `model.layers.${L}.self_attn.v_proj.weight`,
        }
      )
      attnAllTs = [...qTs, ...kTs, ...vTs, ...qNormTs, ...kNormTs, ...oTs]
    }

    const hasQkNorm = Boolean(spec.attention?.qk_norm || qNormTs.length > 0 || kNormTs.length > 0)
    if (hasQkNorm) {
      const perHead = spec.attention?.qk_norm_per_head !== false
      const qkNormEst = perHead ? 2 * headDim : qDim + kvDim
      attnChildren.push({
        id: `layer_${L}_qk_norm`,
        kind: 'qk_norm',
        label: 'Query & Key RMSNorm (QK-Norm)',
        sublabel: perHead ? `Per-head [${headDim}]` : `Full Q[${qDim}] / K[${kvDim}]`,
        badge: 'NORM',
        layerIndex: L,
        component: 'text',
        tensors: [...qNormTs, ...kNormTs].map(tref),
        ...resolveParamInfo([...qNormTs, ...kNormTs], qkNormEst),
        shape_str: qNormTs[0]?.shape ? getShapeStr(qNormTs[0].shape) : `[${perHead ? headDim : qDim}]`,
        dtype: qNormTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Normalizes query and key vectors before RoPE to stabilize attention logits.',
        evidence: qNormTs[0]?.name || `model.layers.${L}.self_attn.q_norm.weight`,
      })
    }

    if (spec.modality === 'vlm' && spec.fusion?.mrope_section) {
      attnChildren.push({
        id: `layer_${L}_rope`,
        kind: 'mrope_op',
        label: '3D M-RoPE (T, H, W)',
        sublabel: `Sections [${spec.fusion.mrope_section.join(', ')}] · θ = ${spec.rope_theta || 1000000}`,
        badge: 'M-ROPE',
        layerIndex: L,
        component: 'text',
        is_expandable: false,
        default_detail_level: 2,
        description: 'Multimodal 3D Rotary Position Embedding partitioning head dims across temporal, height, and width coordinates.',
      })
    } else if (usesRope(spec, L)) {
      attnChildren.push({
        id: `layer_${L}_rope`,
        kind: 'rope_op',
        label: 'Rotary Position Embedding (RoPE)',
        sublabel: `Base θ = ${spec.rope_theta || 10000}`,
        badge: 'ROTARY',
        layerIndex: L,
        component: 'text',
        is_expandable: false,
        default_detail_level: 2,
        description: 'Rotates query and key vectors in 2D subspaces according to token position.',
      })
    }

    const layerType = spec.layer_types?.[L]
    const isPrefixBidir = Boolean(spec.modality === 'vlm' && spec.fusion?.image_token_bidirectional)
    const isSliding = Boolean(
      spec.attention?.sliding_window && (!spec.layer_types || layerType === 'sliding_attention')
    )
    const maskLabel = isPrefixBidir
      ? isSliding
        ? `Prefix-Bidirectional (Image) + Sliding (W=${spec.attention.sliding_window})`
        : spec.layer_types
          ? 'Prefix-Bidirectional (Image) + Full Causal'
          : 'Prefix-Bidirectional (Image) + Causal (Text) + Softmax'
      : isSliding
        ? `Sliding Window Causal (W=${spec.attention.sliding_window}) + Softmax`
        : 'Causal Mask + Softmax'
    const maskSublabel = isPrefixBidir
      ? isSliding
        ? `image bidir, text W=${spec.attention.sliding_window} causal`
        : 'image bidir, text causal'
      : isSliding
        ? `window ${spec.attention.sliding_window}, causal`
        : 'causal, rows sum to 1'

    attnChildren.push(
      {
        id: `layer_${L}_attn_scores`,
        kind: 'attn_scores',
        label: 'Scaled Dot-Product (Q · Kᵀ / √d)',
        sublabel:
          kvHeads < qHeads
            ? `÷√${headDim}, K shared ×${Math.round(qHeads / kvHeads)}`
            : `scaled by 1/√${headDim}`,
        badge: 'MATMUL',
        layerIndex: L,
        component: 'text',
        shape_str: `[${qHeads}, seq, seq]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Computes pairwise attention compatibility scores between queries and keys.',
      },
      {
        id: `layer_${L}_softmax`,
        kind: 'softmax_op',
        label: maskLabel,
        sublabel: maskSublabel,
        badge: 'SOFTMAX',
        layerIndex: L,
        is_causal: true,
        component: 'text',
        shape_str: `[${qHeads}, seq, seq]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Applies attention mask and normalizes scores into attention probabilities.',
      },
      {
        id: `layer_${L}_attn_ctx`,
        kind: 'attn_context',
        label: 'Value Aggregation (Scores · V)',
        sublabel: `${qHeads} heads × ${headDim} concatenated`,
        badge: 'MATMUL',
        layerIndex: L,
        component: 'text',
        shape_str: `[B, seq, ${qDim}]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Multiplies attention probabilities by value vectors.',
      }
    )

    const oBias = spec.attention?.o_proj_bias ? h : 0
    attnChildren.push({
      id: `layer_${L}_o_proj`,
      kind: 'o_proj',
      label: isGpt2 ? 'Output Projection (c_proj)' : 'Output Projection (o_proj)',
      sublabel: `${qDim} → ${h}`,
      badge: 'LINEAR',
      layerIndex: L,
      component: 'text',
      tensors: oTs.map(tref),
      ...resolveParamInfo(oTs, qDim * h + oBias),
      in_dim: qDim,
      out_dim: h,
      shape_str: linearShapeStr(oTs, qDim, h, isGpt2),
      dtype: oTs[0]?.dtype || null,
      is_expandable: true,
      default_detail_level: 2,
      description: 'Combines multi-head attention outputs back into the residual stream dimension.',
      evidence: oTs[0]?.name || (isGpt2 ? `transformer.h.${L}.attn.c_proj.weight` : `model.layers.${L}.self_attn.o_proj.weight`),
    })

    attnEstParams =
      h * qWidth +
      2 * h * kvDim +
      qDim * h +
      (spec.attention?.attention_bias ? qDim + 2 * kvDim + oBias : 0) +
      (hasQkNorm ? (spec.attention?.qk_norm_per_head !== false ? 2 * headDim : qDim + kvDim) : 0)
  }

  const attnKindLabel = spec.delta?.indexBudget ? 'Indexed grouped-query attention' : isMLA
    ? 'Multi-head Latent Attention'
    : spec.attention?.kind === 'GQA'
      ? 'Masked grouped-query attention'
      : spec.attention?.kind === 'MQA'
        ? 'Masked multi-query attention'
        : 'Masked multi-head attention'

  const layerTypeTag = spec.layer_types?.[L]
  const modeHint =
    spec.modality === 'vlm' && spec.fusion?.image_token_bidirectional
      ? ' · Prefix-Bidir + Causal'
      : layerTypeTag === 'sliding_attention' && spec.attention.sliding_window
        ? ` · Sliding ${spec.attention.sliding_window}`
        : layerTypeTag === 'full_attention'
          ? spec.delta?.indexBudget ? ` · Index budget ${spec.delta.indexBudget}` : ' · Full Global'
          : ''

  return {
    id: `layer_${L}_attention`,
    kind: 'attention',
    label: attnKindLabel,
    sublabel: `${qHeads} heads, ${kvHeads} KV groups, head_dim ${headDim}${modeHint}`,
    badge: 'ATTENTION',
    layerIndex: L,
    is_causal: true,
    component: 'text',
    tensors: attnAllTs.map(tref),
    ...resolveParamInfo(attnAllTs, attnEstParams),
    is_expandable: true,
    default_detail_level: 1,
    children: attnChildren,
    description: `Causal self-attention with ${qHeads} query heads and ${kvHeads} KV groups.`,
    evidence: attnAllTs[0]?.name || `model.layers.${L}.self_attn`,
  }
}

/**
 * Build the Dense FFN or Sparse MoE node for a text decoder layer.
 */
function buildTextFfnNode(
  spec: ArchSpec,
  idx: TensorIndex,
  L: number
): SemanticNode {
  const h = spec.hidden_size
  const intermediate = spec.intermediate_size
  const isGpt2 = spec.model_type.toLowerCase() === 'gpt2'

  if (isLayerMoe(spec, L)) {
    const m = spec.moe!
    const routerTs = findAny(idx, L, 'moe_router', 'text')
    const layerMoeTs = idx.byLayer(L, 'text').filter(t => t.category === 'moe')
    const expertTs = layerMoeTs.filter(t => t.expert !== null || t.module.startsWith('moe_expert'))
    const sharedTs = layerMoeTs.filter(t => t.module.startsWith('moe_shared'))
    const numExperts = m.num_experts
    const topK = m.experts_per_tok
    const moeI = m.moe_intermediate_size
    const isGated = spec.is_gated_mlp !== false
    const perExpertEst = isGated ? 3 * h * moeI : 2 * h * moeI
    const sharedInter = m.shared_expert_intermediate_size
      ? m.shared_expert_intermediate_size
      : m.shared_experts
        ? moeI * m.shared_experts
        : 0
    const sharedEst = sharedInter > 0 ? (isGated ? 3 * h * sharedInter : 2 * h * sharedInter) : 0

    const moeChildren: SemanticNode[] = [
      {
        id: `layer_${L}_router`,
        kind: 'moe_router',
        label: `Gating Router (Top-${topK} of ${numExperts})`,
        sublabel: `${h} → ${numExperts} Softmax routing`,
        badge: 'ROUTER',
        layerIndex: L,
        component: 'text',
        tensors: routerTs.map(tref),
        ...resolveParamInfo(routerTs, h * numExperts),
        in_dim: h,
        out_dim: numExperts,
        shape_str: linearShapeStr(routerTs, h, numExperts),
        dtype: routerTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Computes gating scores to route each token to top-k active experts.',
        evidence: routerTs[0]?.name || `model.layers.${L}.mlp.gate.weight`,
      },
      {
        id: `layer_${L}_routed_experts`,
        kind: 'moe_expert_group',
        label: `${numExperts} Routed Experts`,
        sublabel: `${topK} active per token · ${isGated ? 'SwiGLU' : 'MLP'} [${moeI}]`,
        badge: 'EXPERTS',
        layerIndex: L,
        component: 'text',
        tensors: expertTs.map(tref),
        ...resolveParamInfo(expertTs, numExperts * perExpertEst),
        in_dim: h,
        out_dim: moeI,
        shape_str: expertTs[0]?.shape ? getShapeStr(expertTs[0].shape) : `[${numExperts} × ${moeI} × ${h}]`,
        is_expandable: true,
        default_detail_level: 2,
        description: 'Sparse pool of routed experts; only top-k execute per token.',
      },
    ]

    if (m.shared_experts > 0 || sharedTs.length > 0) {
      moeChildren.push({
        id: `layer_${L}_shared_experts`,
        kind: 'moe_shared',
        label: 'Shared Experts (Always Active)',
        sublabel: sharedInter > 0 ? `Dense pathway [I=${sharedInter}]` : 'Processes all tokens in parallel',
        badge: 'SHARED',
        layerIndex: L,
        component: 'text',
        tensors: sharedTs.map(tref),
        ...resolveParamInfo(sharedTs, sharedEst || null),
        shape_str: sharedTs[0]?.shape ? getShapeStr(sharedTs[0].shape) : sharedInter > 0 ? `[${sharedInter} × ${h}]` : null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Always-active shared expert branch running alongside sparse routed experts.',
        evidence: sharedTs[0]?.name || `model.layers.${L}.mlp.shared_experts`,
      })
    }

    const allMoeTs = [...routerTs, ...expertTs, ...sharedTs]
    const totalMoeEst = h * numExperts + numExperts * perExpertEst + sharedEst
    return {
      id: `layer_${L}_moe`,
      kind: 'moe',
      label: 'MoE',
      sublabel: `${numExperts} experts (top-${topK} active)`,
      badge: 'MOE',
      layerIndex: L,
      component: 'text',
      tensors: allMoeTs.map(tref),
      ...resolveParamInfo(allMoeTs, totalMoeEst),
      is_expandable: true,
      default_detail_level: 1,
      children: moeChildren,
      description: `Sparse Mixture-of-Experts layer (${numExperts} routed, top-${topK}${m.shared_experts ? `, +${m.shared_experts} shared` : ''}).`,
      evidence: routerTs[0]?.name || `model.layers.${L}.mlp`,
    }
  }

  // Dense FFN (Fused Gate-Up | Gated SwiGLU/GeGLU | Standard 2-layer MLP)
  const gateTs = findAny(idx, L, 'gate_proj', 'text')
  const upTs = findAny(idx, L, 'up_proj', 'text')
  const downTs = findAny(idx, L, 'down_proj', 'text')
  const fusedGateUpTs = findAny(idx, L, 'mlp_gate_up_fused', 'text')
  const fc1Ts = findAny(idx, L, 'fc1', 'text')
  const fc2Ts = findAny(idx, L, 'fc2', 'text')

  const isGated = spec.is_gated_mlp !== false
  const actLabel = prettyActivation(spec.activation || (isGated ? 'silu' : 'gelu'))

  if (!isGated || (fc1Ts.length > 0 && gateTs.length === 0 && fusedGateUpTs.length === 0)) {
    const mlpTs = [...fc1Ts, ...fc2Ts]
    const bias1 = spec.mlp_bias ? intermediate : 0
    const bias2 = spec.mlp_bias ? h : 0
    const ffnChildren: SemanticNode[] = [
      {
        id: `layer_${L}_fc1`,
        kind: 'fc1',
        label: isGpt2 ? 'MLP Up Projection (c_fc)' : 'MLP FC1 Projection',
        sublabel: `${h} → ${intermediate}`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: fc1Ts.map(tref),
        ...resolveParamInfo(fc1Ts, h * intermediate + bias1),
        in_dim: h,
        out_dim: intermediate,
        shape_str: linearShapeStr(fc1Ts, h, intermediate, isGpt2),
        dtype: fc1Ts[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Expands hidden states to intermediate MLP width.',
        evidence: fc1Ts[0]?.name || (isGpt2 ? `transformer.h.${L}.mlp.c_fc.weight` : `model.layers.${L}.mlp.fc1.weight`),
      },
      {
        id: `layer_${L}_act`,
        kind: 'act_op',
        label: `${actLabel} Activation`,
        sublabel: `Elementwise ${actLabel} [B, S, ${intermediate}]`,
        badge: 'ACTIVATION',
        layerIndex: L,
        component: 'text',
        shape_str: `[B, seq, ${intermediate}]`,
        is_expandable: false,
        default_detail_level: 3,
        description: `Applies ${actLabel} non-linearity without gating.`,
      },
      {
        id: `layer_${L}_fc2`,
        kind: 'fc2',
        label: isGpt2 ? 'MLP Down Projection (c_proj)' : 'MLP FC2 Projection',
        sublabel: `${intermediate} → ${h}`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: fc2Ts.map(tref),
        ...resolveParamInfo(fc2Ts, intermediate * h + bias2),
        in_dim: intermediate,
        out_dim: h,
        shape_str: linearShapeStr(fc2Ts, intermediate, h, isGpt2),
        dtype: fc2Ts[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects intermediate MLP activations back to hidden dimension.',
        evidence: fc2Ts[0]?.name || (isGpt2 ? `transformer.h.${L}.mlp.c_proj.weight` : `model.layers.${L}.mlp.fc2.weight`),
      },
    ]

    return {
      id: `layer_${L}_ffn`,
      kind: 'ffn',
      label: 'Feed forward',
      sublabel: `2-Layer MLP (${actLabel}): ${h} → ${intermediate} → ${h}`,
      badge: 'MLP',
      layerIndex: L,
      component: 'text',
      tensors: mlpTs.map(tref),
      ...resolveParamInfo(mlpTs, 2 * h * intermediate + bias1 + bias2),
      is_expandable: true,
      default_detail_level: 1,
      children: ffnChildren,
      description: `Standard 2-layer feed-forward network (fc1 → ${actLabel} → fc2).`,
      evidence: fc1Ts[0]?.name || `model.layers.${L}.mlp`,
    }
  }

  if (fusedGateUpTs.length > 0 && gateTs.length === 0) {
    const mlpTs = [...fusedGateUpTs, ...downTs]
    const ffnChildren: SemanticNode[] = [
      {
        id: `layer_${L}_gate_up_fused`,
        kind: 'gate_up_fused',
        label: 'Fused Gate+Up (gate_up_proj)',
        sublabel: `${h} → 2 × ${intermediate}`,
        badge: 'FUSED MLP',
        layerIndex: L,
        component: 'text',
        tensors: fusedGateUpTs.map(tref),
        ...resolveParamInfo(fusedGateUpTs, 2 * h * intermediate),
        in_dim: h,
        out_dim: 2 * intermediate,
        shape_str: linearShapeStr(fusedGateUpTs, h, 2 * intermediate),
        dtype: fusedGateUpTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Fused linear projection outputting both gate and up chunks.',
        evidence: fusedGateUpTs[0]?.name || `model.layers.${L}.mlp.gate_up_proj.weight`,
      },
      {
        id: `layer_${L}_hadamard`,
        kind: 'hadamard_op',
        label: `Split + ${actLabel}(Gate) ⊗ Up`,
        sublabel: `[B, S, ${intermediate}]`,
        badge: 'GATED ACT',
        layerIndex: L,
        component: 'text',
        shape_str: `[B, seq, ${intermediate}]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Splits fused output into gate and up halves and computes gated elementwise product.',
      },
      {
        id: `layer_${L}_down_proj`,
        kind: 'down_proj',
        label: 'Down Projection (down_proj)',
        sublabel: `${intermediate} → ${h}`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: downTs.map(tref),
        ...resolveParamInfo(downTs, intermediate * h),
        in_dim: intermediate,
        out_dim: h,
        shape_str: linearShapeStr(downTs, intermediate, h),
        dtype: downTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects gated activations back down to residual stream dimension.',
        evidence: downTs[0]?.name || `model.layers.${L}.mlp.down_proj.weight`,
      },
    ]

    return {
      id: `layer_${L}_ffn`,
      kind: 'ffn',
      label: 'Feed forward',
      sublabel: `Fused SwiGLU: ${h} → ${intermediate} → ${h}`,
      badge: 'FFN',
      layerIndex: L,
      component: 'text',
      tensors: mlpTs.map(tref),
      ...resolveParamInfo(mlpTs, 3 * h * intermediate),
      is_expandable: true,
      default_detail_level: 1,
      children: ffnChildren,
      description: 'Fused gated feed-forward network (gate_up_proj → SwiGLU → down_proj).',
      evidence: fusedGateUpTs[0]?.name || `model.layers.${L}.mlp`,
    }
  }

  // Standard 3-matrix Gated FFN (SwiGLU / GeGLU / ReGLU)
  const mlpTs = [...gateTs, ...upTs, ...downTs]
  const gateBias = spec.mlp_bias ? intermediate : 0
  const downBias = spec.mlp_bias ? h : 0
  const ffnChildren: SemanticNode[] = [
    {
      id: `layer_${L}_gate_proj`,
      kind: 'gate_proj',
      label: 'Gate Projection (gate_proj)',
      sublabel: `${h} → ${intermediate}`,
      badge: 'LINEAR',
      layerIndex: L,
      component: 'text',
      tensors: gateTs.map(tref),
      ...resolveParamInfo(gateTs, h * intermediate + gateBias),
      in_dim: h,
      out_dim: intermediate,
      shape_str: linearShapeStr(gateTs, h, intermediate),
      dtype: gateTs[0]?.dtype || null,
      is_expandable: true,
      default_detail_level: 2,
      description: 'Projects hidden dimension to intermediate size for gating.',
      evidence: gateTs[0]?.name || `model.layers.${L}.mlp.gate_proj.weight`,
    },
    {
      id: `layer_${L}_act`,
      kind: 'act_op',
      label: `${actLabel} Non-Linearity`,
      badge: 'ACTIVATION',
      layerIndex: L,
      component: 'text',
      shape_str: `[B, seq, ${intermediate}]`,
      is_expandable: false,
      default_detail_level: 3,
      description: `Applies ${actLabel} non-linearity to gate_proj output.`,
    },
    {
      id: `layer_${L}_up_proj`,
      kind: 'up_proj',
      label: 'Up Projection (up_proj)',
      sublabel: `${h} → ${intermediate}`,
      badge: 'LINEAR',
      layerIndex: L,
      component: 'text',
      tensors: upTs.map(tref),
      ...resolveParamInfo(upTs, h * intermediate + gateBias),
      in_dim: h,
      out_dim: intermediate,
      shape_str: linearShapeStr(upTs, h, intermediate),
      dtype: upTs[0]?.dtype || null,
      is_expandable: true,
      default_detail_level: 2,
      description: 'Projects hidden dimension into the expanded feed-forward channel.',
      evidence: upTs[0]?.name || `model.layers.${L}.mlp.up_proj.weight`,
    },
    {
      id: `layer_${L}_hadamard`,
      kind: 'hadamard_op',
      label: 'Elementwise Product (Gate ⊗ Up)',
      badge: 'MULTIPLY',
      layerIndex: L,
      component: 'text',
      shape_str: `[B, seq, ${intermediate}]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Multiplies activated gate output with up_proj output point-by-point.',
    },
    {
      id: `layer_${L}_down_proj`,
      kind: 'down_proj',
      label: 'Down Projection (down_proj)',
      sublabel: `${intermediate} → ${h}`,
      badge: 'LINEAR',
      layerIndex: L,
      component: 'text',
      tensors: downTs.map(tref),
      ...resolveParamInfo(downTs, intermediate * h + downBias),
      in_dim: intermediate,
      out_dim: h,
      shape_str: linearShapeStr(downTs, intermediate, h),
      dtype: downTs[0]?.dtype || null,
      is_expandable: true,
      default_detail_level: 2,
      description: 'Projects intermediate representation back to residual stream dimension.',
      evidence: downTs[0]?.name || `model.layers.${L}.mlp.down_proj.weight`,
    },
  ]

  return {
    id: `layer_${L}_ffn`,
    kind: 'ffn',
    label: 'Feed forward',
    sublabel: `Gated (${actLabel}): ${h} → ${intermediate} → ${h}`,
    badge: 'FFN',
    layerIndex: L,
    component: 'text',
    tensors: mlpTs.map(tref),
    ...resolveParamInfo(mlpTs, 3 * h * intermediate + 2 * gateBias + downBias),
    is_expandable: true,
    default_detail_level: 1,
    children: ffnChildren,
    description: `Gated feed-forward network (${actLabel}(gate) ⊗ up → down).`,
    evidence: gateTs[0]?.name || `model.layers.${L}.mlp`,
  }
}

/**
 * Build a full Text Decoder block (supporting Pre-LN, Post-LN, Sandwich 4-norm, Parallel, and Cross-Attn).
 */
function buildTextDecoderNodes(
  spec: ArchSpec,
  idx: TensorIndex,
  L: number
): {
  embNode: SemanticNode
  posEmbNode?: SemanticNode
  layersContainer: SemanticNode
  finNormNode: SemanticNode
  lmHeadNode: SemanticNode
} {
  const h = spec.hidden_size
  const v = spec.vocab_size
  const isGpt2 = spec.model_type.toLowerCase() === 'gpt2'

  // 1. Token Embeddings
  const embTs = findAny(idx, null, 'embedding', 'text')
  const embEst = v != null ? v * h : null
  const embNode: SemanticNode = {
    id: 'embed_tokens',
    kind: 'embedding',
    label: 'Token embedding layer',
    sublabel: v != null ? `Vocabulary: ${v.toLocaleString()} tokens → ${h} hidden` : `Vocabulary: unknown → ${h} hidden`,
    badge: 'EMBED',
    component: 'text',
    tensors: embTs.map(tref),
    ...resolveParamInfo(embTs, embEst),
    in_dim: v,
    out_dim: h,
    shape_str: embTs[0]?.shape ? getShapeStr(embTs[0].shape) : v != null ? `[${v} × ${h}]` : null,
    dtype: embTs[0]?.dtype || null,
    is_expandable: true,
    default_detail_level: 1,
    description: 'Maps discrete input token IDs to dense hidden vectors.',
    evidence: embTs[0]?.name || (isGpt2 ? 'transformer.wte.weight' : 'model.embed_tokens.weight'),
  }

  let posEmbNode: SemanticNode | undefined
  if (spec.positional === 'learned') {
    const posTs = findAny(idx, null, 'pos_embedding', 'text')
    const ctx = spec.context_length || null
    const posEst = ctx ? ctx * h : null
    posEmbNode = {
      id: 'pos_embedding',
      kind: 'pos_embedding',
      label: 'Learned Pos Embed (wpe)',
      sublabel: ctx ? `Positions 0..${ctx - 1} → ${h}` : `Learned positional table → ${h}`,
      badge: 'POS EMBED',
      component: 'text',
      tensors: posTs.map(tref),
      ...resolveParamInfo(posTs, posEst),
      in_dim: ctx,
      out_dim: h,
      shape_str: posTs[0]?.shape ? getShapeStr(posTs[0].shape) : ctx ? `[${ctx} × ${h}]` : null,
      dtype: posTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 1,
      description: 'Adds learned absolute position vectors to token embeddings.',
      evidence: posTs[0]?.name || 'transformer.wpe.weight',
    }
  }

  // 2. Active Text Layer Block
  const normLabelBase = spec.norm_type === 'layernorm' ? 'LayerNorm' : 'RMSNorm'
  const norm1Ts = findAny(idx, L, spec.delta?.streams ? 'attn_hyper' : 'input_layernorm', 'text')
  const norm2Ts = findAny(idx, L, spec.delta?.streams ? 'mlp_hyper' : 'post_attention_layernorm', 'text')
  const preFfnNormTs = findAny(idx, L, 'pre_feedforward_layernorm', 'text')
  const postFfnNormTs = findAny(idx, L, 'post_feedforward_layernorm', 'text')

  const attnNode = buildTextAttentionNode(spec, idx, L)
  const ffnNode = buildTextFfnNode(spec, idx, L)

  const res1Node: SemanticNode = {
    id: `layer_${L}_res1`,
    kind: 'residual_add_1',
    label: '⊕ Residual Connection 1',
    sublabel: 'Input added to Attention output',
    badge: 'RESIDUAL',
    layerIndex: L,
    component: 'text',
    shape_str: `[B, seq, ${h}]`,
    is_expandable: false,
    default_detail_level: 1,
    description: 'Preserves residual identity highway around attention.',
  }

  const res2Node: SemanticNode = {
    id: `layer_${L}_res2`,
    kind: 'residual_add_2',
    label: '⊕ Residual Connection 2',
    sublabel: 'Residual 1 added to FFN output',
    badge: 'RESIDUAL',
    layerIndex: L,
    component: 'text',
    shape_str: `[B, seq, ${h}]`,
    is_expandable: false,
    default_detail_level: 1,
    description: 'Preserves residual identity highway around feed-forward block.',
  }

  const blockChildren: SemanticNode[] = []
  let blockOrderLabel = 'Norm1 → Attention → Res1 → Norm2 → FFN → Res2'

  if (spec.norm_mode === 'sandwich') {
    const preAttnNorm = buildNormNode({
      id: `layer_${L}_norm1`,
      kind: 'norm_1',
      label: `Pre-Attn ${normLabelBase}`,
      sublabel: `input_layernorm [${h}]`,
      h,
      normType: spec.norm_type,
      layerIndex: L,
      component: 'text',
      ts: norm1Ts,
      fallbackEvidence: `model.layers.${L}.input_layernorm.weight`,
      description: 'Pre-attention normalization (Sandwich Norm 1/4).',
    })
    const postAttnNorm = buildNormNode({
      id: `layer_${L}_post_attn_norm`,
      kind: 'post_attn_norm',
      label: `Post-Attn ${normLabelBase}`,
      sublabel: `post_attention_layernorm [${h}]`,
      h,
      normType: spec.norm_type,
      layerIndex: L,
      component: 'text',
      ts: norm2Ts,
      fallbackEvidence: `model.layers.${L}.post_attention_layernorm.weight`,
      description: 'Post-attention normalization before residual add (Sandwich Norm 2/4).',
    })
    const preFfnNorm = buildNormNode({
      id: `layer_${L}_norm2`,
      kind: 'norm_2',
      label: `Pre-FFN ${normLabelBase}`,
      sublabel: `pre_feedforward_layernorm [${h}]`,
      h,
      normType: spec.norm_type,
      layerIndex: L,
      component: 'text',
      ts: preFfnNormTs,
      fallbackEvidence: `model.layers.${L}.pre_feedforward_layernorm.weight`,
      description: 'Pre-FFN normalization (Sandwich Norm 3/4).',
    })
    const postFfnNorm = buildNormNode({
      id: `layer_${L}_post_ffn_norm`,
      kind: 'post_ffn_norm',
      label: `Post-FFN ${normLabelBase}`,
      sublabel: `post_feedforward_layernorm [${h}]`,
      h,
      normType: spec.norm_type,
      layerIndex: L,
      component: 'text',
      ts: postFfnNormTs,
      fallbackEvidence: `model.layers.${L}.post_feedforward_layernorm.weight`,
      description: 'Post-FFN normalization before residual add (Sandwich Norm 4/4).',
    })
    blockChildren.push(preAttnNorm, attnNode, postAttnNorm, res1Node, preFfnNorm, ffnNode, postFfnNorm, res2Node)
    blockOrderLabel = 'Pre-Attn Norm → Attn → Post-Attn Norm → Res1 → Pre-FFN Norm → FFN → Post-FFN Norm → Res2'
  } else if (spec.norm_mode === 'post') {
    const postAttnNorm = buildNormNode({
      id: `layer_${L}_norm1`,
      kind: 'norm_1',
      label: `Post-Attn ${normLabelBase}`,
      sublabel: `Post-Attention Normalization [${h}]`,
      h,
      normType: spec.norm_type,
      layerIndex: L,
      component: 'text',
      ts: norm2Ts.length > 0 ? norm2Ts : norm1Ts,
      fallbackEvidence: `model.layers.${L}.post_attention_layernorm.weight`,
      description: 'Post-LN: normalizes attention output before residual add.',
    })
    const postFfnNorm = buildNormNode({
      id: `layer_${L}_norm2`,
      kind: 'norm_2',
      label: `Post-FFN ${normLabelBase}`,
      sublabel: `Post-FFN Normalization [${h}]`,
      h,
      normType: spec.norm_type,
      layerIndex: L,
      component: 'text',
      ts: postFfnNormTs.length > 0 ? postFfnNormTs : norm2Ts,
      fallbackEvidence: `model.layers.${L}.post_feedforward_layernorm.weight`,
      description: 'Post-LN: normalizes FFN output before residual add.',
    })
    blockChildren.push(attnNode, postAttnNorm, res1Node, ffnNode, postFfnNorm, res2Node)
    blockOrderLabel = 'Attention → Post-Attn Norm → Res1 → FFN → Post-FFN Norm → Res2'
  } else if (spec.norm_mode === 'parallel') {
    const norm1 = buildNormNode({
      id: `layer_${L}_norm1`,
      kind: 'norm_1',
      label: spec.parallel_norms === 2 ? `2 x ${normLabelBase} (Attn / FFN)` : `Shared ${normLabelBase}`,
      sublabel: spec.parallel_norms === 2 ? `Two norms of the same input [${h}]` : `Parallel Block Normalization [${h}]`,
      h,
      normType: spec.norm_type,
      layerIndex: L,
      component: 'text',
      ts: norm1Ts,
      fallbackEvidence: `model.layers.${L}.input_layernorm.weight`,
      description:
        spec.parallel_norms === 2
          ? 'Two separate norms of the same block input: one feeds Attention, the other feeds the FFN; both run in parallel.'
          : 'Shared input normalization feeding both Attention and FFN in parallel.',
    })
    blockChildren.push(norm1, attnNode, ffnNode, res2Node)
    blockOrderLabel = 'Norm → (Attention || FFN) → Res'
  } else {
    // Standard Pre-Norm
    const norm1 = buildNormNode({
      id: `layer_${L}_norm1`,
      kind: 'norm_1',
      label: `${normLabelBase} 1`,
      sublabel: `Pre-Attention Normalization [${h}]`,
      h,
      normType: spec.norm_type,
      layerIndex: L,
      component: 'text',
      ts: norm1Ts,
      fallbackEvidence: isGpt2 ? `transformer.h.${L}.ln_1.weight` : `model.layers.${L}.input_layernorm.weight`,
      description: 'Normalizes input activation variance before the attention block (Pre-LN).',
    })
    const norm2 = buildNormNode({
      id: `layer_${L}_norm2`,
      kind: 'norm_2',
      label: `${normLabelBase} 2`,
      sublabel: `Pre-FFN Normalization [${h}]`,
      h,
      normType: spec.norm_type,
      layerIndex: L,
      component: 'text',
      ts: norm2Ts,
      fallbackEvidence: isGpt2 ? `transformer.h.${L}.ln_2.weight` : `model.layers.${L}.post_attention_layernorm.weight`,
      description: 'Normalizes activations before the feed-forward or Mixture-of-Experts block.',
    })
    if (spec.delta?.streams) {
      for (const [i, node] of [norm1, norm2].entries()) {
        node.label = i === 0 ? 'Attention hyper-connection' : 'MLP hyper-connection'
        node.sublabel = `${spec.delta.streams} residual streams`
        node.description = 'Normalizes and mixes residual streams before the branch, then gates its contribution back into each stream.'
        node.evidence = node.tensors?.[0]?.name ?? 'hc_count'
        node.shape_str = null
        Object.assign(node, resolveParamInfo(i === 0 ? norm1Ts : norm2Ts, null))
      }
    }
    blockChildren.push(norm1, attnNode, res1Node, norm2, ffnNode, res2Node)
  }

  const table = tableAt(spec, L)
  if (table) {
    const ts = findAny(idx, L, 'ple', 'text')
    const weights = ts.filter(t => t.name.includes('.ngram_embedding.') && t.name.endsWith('.weight'))
    const update = ts.filter(t => !t.name.includes('.ple_embedding.'))
    const common = { component: 'text' as const, layerIndex: L, is_expandable: false, default_detail_level: 1 as const }
    blockChildren.unshift({
      ...common, id: `layer_${L}_ngram_table`, kind: 'ngram_table', label: `N-gram table · L${L}`,
      sublabel: `${table.rows.toLocaleString('en-US')} × ${table.width}`,
      shape_str: `[${table.rows}, ${table.width}]`, evidence: weights[0]?.name ?? 'ple_layer_ids',
      description: `Hash token IDs for orders 2 through ${table.order} with ${table.headsPerOrder} heads per order. Concatenate the retrieved rows.`,
      tensors: weights.map(tref), ...resolveParamInfo(completeTable(table, weights) ? weights : [], table.rows * table.width),
    }, {
      ...common, id: `layer_${L}_ple_update`, kind: 'ple_update', label: 'Gated n-gram injection',
      sublabel: `Conv1d kernel ${table.kernel} · dilation ${table.order}`,
      description: 'Gate projected values with normalized stream queries and keys. Add the gated values and their causal convolution to the residual streams.',
      tensors: update.map(tref), ...resolveParamInfo(update, null),
    })
  }

  const layerBlockNode: SemanticNode = {
    id: `layer_${L}_block`,
    kind: 'layer_block',
    label: `Transformer Block (Layer ${L})`,
    sublabel: blockOrderLabel,
    badge: 'BLOCK',
    layerIndex: L,
    component: 'text',
    is_expandable: true,
    default_detail_level: 1,
    children: blockChildren,
  }

  const layersContainer: SemanticNode = {
    id: 'layers_container',
    kind: 'layers_container',
    label: `${spec.num_layers} × Repeated Transformer Blocks`,
    badge: `×${spec.num_layers}`,
    component: 'text',
    is_expandable: true,
    default_detail_level: 1,
    children: [layerBlockNode],
    description: `Sequence of ${spec.num_layers} Transformer decoder layers.`,
  }

  // Final Norm
  const finTs = findAny(idx, null, 'final_norm', 'text')
  const finNormNode = buildNormNode({
    id: 'final_norm',
    kind: 'final_norm',
    label: `Final ${normLabelBase}`,
    sublabel: `Final Output Normalization [${h}]`,
    h,
    normType: spec.norm_type,
    component: 'text',
    ts: finTs,
    fallbackEvidence: isGpt2 ? 'transformer.ln_f.weight' : 'model.norm.weight',
    description: 'Final normalization applied before the language model unembedding head.',
  })

  // LM Head (NEVER fabricate h*v for tied embeddings or missing vocab!)
  const headTs = findAny(idx, null, 'lm_head', 'head')
  const isTied = Boolean(spec.tied_embeddings && headTs.length === 0)
  const headEst = isTied ? 0 : v != null ? h * v : null
  const headP = isTied
    ? { params: 0, verified_params: null, estimated_params: 0, param_source: 'config_estimate' as ParamSource }
    : resolveParamInfo(headTs, headEst)

  const lmHeadNode: SemanticNode = {
    id: 'lm_head',
    kind: 'lm_head',
    label: isTied ? 'Linear output layer (tied)' : 'Linear output layer',
    sublabel: isTied
      ? v != null
        ? `Tied to embed_tokens (${h} → ${v.toLocaleString()}, 0 unique params)`
        : 'Tied to embed_tokens (0 unique params)'
      : v != null
        ? `Unembeds ${h} → ${v.toLocaleString()} logits`
        : `Unembeds ${h} → unknown vocab logits`,
    badge: isTied ? 'TIED HEAD' : 'HEAD',
    component: 'head',
    tensors: headTs.map(tref),
    ...headP,
    in_dim: h,
    out_dim: v,
    shape_str: headTs[0]?.shape
      ? getShapeStr(headTs[0].shape)
      : v != null
        ? `[${v} × ${h}]${isTied ? ' (tied)' : ''}`
        : null,
    dtype: headTs[0]?.dtype || embTs[0]?.dtype || null,
    is_expandable: true,
    default_detail_level: 1,
    description: isTied
      ? 'Weight-tied to embed_tokens (0 additional trainable parameters); projects final hidden states to vocabulary logits.'
      : 'Projects final hidden representations into vocabulary logits.',
    evidence: headTs[0]?.name || (isTied ? 'Tied with embed_tokens (tie_word_embeddings=true)' : 'lm_head.weight'),
  }

  return { embNode, posEmbNode, layersContainer, finNormNode, lmHeadNode }
}

/**
 * Build Vision Encoder subtree (used for both pure Vision models and VLMs).
 */
function buildVisionNodes(
  vision: VisionSpec,
  idx: TensorIndex,
  Lv: number,
  isStandalone: boolean
): SemanticNode[] {
  const Dv = vision.hidden_size
  const Iv = vision.intermediate_size
  const P = vision.patch_size
  const C = vision.num_channels
  const qHeads = vision.attention.num_heads
  const kvHeads = vision.attention.num_kv_heads
  const headDim = vision.attention.head_dim

  const imgDims =
    typeof vision.image_size === 'number'
      ? `${vision.image_size} × ${vision.image_size}`
      : Array.isArray(vision.image_size)
        ? `${vision.image_size[0]} × ${vision.image_size[1]}`
        : 'H × W (dynamic)'
  const imgShapeStr =
    typeof vision.image_size === 'number'
      ? `[B, ${C}, ${vision.image_size}, ${vision.image_size}]`
      : Array.isArray(vision.image_size)
        ? `[B, ${C}, ${vision.image_size[0]}, ${vision.image_size[1]}]`
        : vision.patch_embed_kind === 'conv3d'
          ? `[B, ${C}, T, H, W]`
          : `[B, ${C}, H, W]`

  const imageInputNode: SemanticNode = {
    id: 'image_input',
    kind: 'image_input',
    label: 'Input Image',
    sublabel: `${imgDims} · ${C} channels`,
    badge: 'IMAGE',
    component: 'vision',
    shape_str: imgShapeStr,
    is_expandable: false,
    default_detail_level: 1,
    description: 'Raw input image (or video frames) before patch tokenization.',
  }

  // Patch Embedding
  const patchTs = findAny(idx, null, 'vision_patch_embed', 'vision')
  const patchEst =
    P != null
      ? vision.patch_embed_kind === 'conv3d'
        ? Dv * C * (vision.temporal_patch_size ?? 2) * P * P
        : Dv * C * P * P
      : null
  const patchFallbackShape =
    P != null
      ? vision.patch_embed_kind === 'conv3d'
        ? `[${Dv} × ${C} × ${vision.temporal_patch_size ?? 2} × ${P} × ${P}]`
        : `[${Dv} × ${C} × ${P} × ${P}]`
      : null
  const npStr = vision.num_patches != null ? String(vision.num_patches) : 'N_p'

  const patchEmbedNode: SemanticNode = {
    id: 'vision_patch_embed',
    kind: 'patch_embed',
    label: vision.patch_embed_kind === 'conv3d' ? 'Patchify (Conv3d)' : 'Patchify (Conv2d)',
    sublabel: P != null
      ? `Patch ${P}×${P}${vision.temporal_patch_size ? `×${vision.temporal_patch_size}` : ''} → [B, ${npStr}, ${Dv}]`
      : `Patchify → [B, ${npStr}, ${Dv}]`,
    badge: vision.patch_embed_kind === 'conv3d' ? 'CONV3D' : 'CONV2D',
    component: 'vision',
    tensors: patchTs.map(tref),
    ...resolveParamInfo(patchTs, patchEst),
    in_dim: C,
    out_dim: Dv,
    shape_str: patchTs[0]?.shape ? getShapeStr(patchTs[0].shape) : patchFallbackShape,
    dtype: patchTs[0]?.dtype || null,
    is_expandable: false,
    default_detail_level: 1,
    description: 'Splits image into non-overlapping patches and projects each patch into D_v.',
    evidence: patchTs[0]?.name || 'vision_model.embeddings.patch_embedding.weight',
  }

  const visionNodes: SemanticNode[] = [imageInputNode, patchEmbedNode]

  // Optional [CLS] and/or Register tokens
  const clsTs = findAny(idx, null, 'vision_cls_token', 'vision')
  const regTs = findAny(idx, null, 'vision_reg_tokens', 'vision')
  if (vision.has_cls_token || vision.num_register_tokens > 0 || clsTs.length > 0 || regTs.length > 0) {
    const clsRegTs = [...clsTs, ...regTs]
    const clsRegEst = (vision.has_cls_token ? 1 : 0) * Dv + vision.num_register_tokens * Dv
    const tokenParts: string[] = []
    if (vision.has_cls_token || clsTs.length > 0) tokenParts.push('[CLS]')
    if (vision.num_register_tokens > 0 || regTs.length > 0) tokenParts.push(`${vision.num_register_tokens || 4} Registers`)
    visionNodes.push({
      id: 'vision_cls_reg',
      kind: 'vision_cls_reg',
      label: `Prepend ${tokenParts.join(' + ')}`,
      sublabel: `[B, ${vision.num_vision_tokens ?? 'N_tok'}, ${Dv}]`,
      badge: 'TOKENS',
      component: 'vision',
      tensors: clsRegTs.map(tref),
      ...resolveParamInfo(clsRegTs, clsRegEst),
      shape_str: clsRegTs[0]?.shape ? getShapeStr(clsRegTs[0].shape) : `[1, ${(vision.has_cls_token ? 1 : 0) + vision.num_register_tokens}, ${Dv}]`,
      dtype: clsRegTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 1,
      description: 'Prepends learnable classification and/or register tokens to the patch sequence.',
      evidence: clsRegTs[0]?.name || 'embeddings.class_embedding',
    })
  }

  // Optional Learned Positional Embedding
  const visPosTs = findAny(idx, null, 'vision_pos_embed', 'vision')
  if (vision.positional === 'learned_abs' || vision.positional === 'gated_tile_learned' || visPosTs.length > 0) {
    const posEst = vision.num_vision_tokens != null ? vision.num_vision_tokens * Dv : null
    visionNodes.push({
      id: 'vision_pos_embed',
      kind: 'vision_pos_embed',
      label: vision.positional === 'gated_tile_learned' ? 'Gated Tile Pos Embed' : 'Vision Pos Embed',
      sublabel: vision.num_vision_tokens != null ? `[${vision.num_vision_tokens} × ${Dv}]` : `[N_tok × ${Dv}]`,
      badge: 'POS EMBED',
      component: 'vision',
      tensors: visPosTs.map(tref),
      ...resolveParamInfo(visPosTs, posEst),
      shape_str: visPosTs[0]?.shape ? getShapeStr(visPosTs[0].shape) : vision.num_vision_tokens != null ? `[${vision.num_vision_tokens} × ${Dv}]` : null,
      dtype: visPosTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 1,
      description: 'Adds spatial positional embeddings to patch tokens.',
      evidence: visPosTs[0]?.name || 'embeddings.position_embedding.weight',
    })
  }

  // Optional Vision Pre-Norm (CLIP, Pixtral, Mllama)
  const visPreNormTs = findAny(idx, null, 'vision_pre_norm', 'vision')
  if (vision.pre_norm || visPreNormTs.length > 0) {
    visionNodes.push(
      buildNormNode({
        id: 'vision_pre_norm',
        kind: 'vision_pre_norm',
        label: vision.norm_type === 'rmsnorm' ? 'Vision Pre-RMSNorm' : 'Vision Pre-LayerNorm',
        sublabel: `Pre-Encoder Norm [${Dv}]`,
        h: Dv,
        normType: vision.norm_type,
        component: 'vision',
        ts: visPreNormTs,
        fallbackEvidence: 'vision_model.pre_layrnorm.weight',
        description: 'Normalizes patch embeddings before entering the vision transformer blocks.',
      })
    )
  }

  // Active Vision Encoder Layer Block (NEVER causal!)
  const vNormLabel = vision.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'
  const vNorm1Ts = findAny(idx, Lv, 'vision_norm1', 'vision')
  const vNorm2Ts = findAny(idx, Lv, 'vision_norm2', 'vision')
  const vQkvFusedTs = findAny(idx, Lv, 'vision_qkv_fused', 'vision')
  const vQTs = findAny(idx, Lv, 'vision_q_proj', 'vision')
  const vKTs = findAny(idx, Lv, 'vision_k_proj', 'vision')
  const vVTs = findAny(idx, Lv, 'vision_v_proj', 'vision')
  const vOTs = findAny(idx, Lv, 'vision_o_proj', 'vision')
  const vQNormTs = findAny(idx, Lv, 'vision_q_norm', 'vision')
  const vKNormTs = findAny(idx, Lv, 'vision_k_norm', 'vision')
  const vLs1Ts = findAny(idx, Lv, 'vision_ls1', 'vision')
  const vLs2Ts = findAny(idx, Lv, 'vision_ls2', 'vision')

  const isFullWindowBlock =
    vision.attention.attention_mode === 'windowed_plus_full' &&
    Boolean(vision.attention.fullatt_block_indexes?.includes(Lv))

  const visAttnTitle =
    vision.attention.attention_mode === 'windowed_plus_full'
      ? isFullWindowBlock
        ? 'Bidirectional Full Self-Attention'
        : `Bidirectional Windowed Attention (W=${vision.attention.window_size})`
      : vision.attention.attention_mode === 'block_diagonal'
        ? 'Bidirectional Block-Diagonal Attention'
        : 'Bidirectional Self-Attention'

  const vAttnChildren: SemanticNode[] = []
  const qDimV = qHeads * headDim
  const kvDimV = kvHeads * headDim
  const useVisFused = Boolean(vision.attention.qkv_fused || (vQkvFusedTs.length > 0 && vQTs.length === 0))

  if (useVisFused) {
    const fusedOut = qDimV + 2 * kvDimV
    vAttnChildren.push({
      id: `vision_layer_${Lv}_qkv_fused`,
      kind: 'vision_qkv_fused',
      label: 'Vision Fused QKV (attn.qkv)',
      sublabel: `${Dv} → ${fusedOut} (Q+K+V)`,
      badge: 'FUSED QKV',
      layerIndex: Lv,
      component: 'vision',
      tensors: vQkvFusedTs.map(tref),
      ...resolveParamInfo(vQkvFusedTs, Dv * fusedOut + (vision.attention.bias ? fusedOut : 0)),
      in_dim: Dv,
      out_dim: fusedOut,
      shape_str: linearShapeStr(vQkvFusedTs, Dv, fusedOut),
      dtype: vQkvFusedTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Fused query, key, value linear projection for vision patches.',
      evidence: vQkvFusedTs[0]?.name || `visual.blocks.${Lv}.attn.qkv.weight`,
    })
  } else {
    const qBias = vision.attention.bias ? qDimV : 0
    const kvBias = vision.attention.bias ? kvDimV : 0
    vAttnChildren.push(
      {
        id: `vision_layer_${Lv}_q_proj`,
        kind: 'q_proj',
        label: 'Vision Query (q_proj)',
        sublabel: `${Dv} → ${qDimV} (${qHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vQTs.map(tref),
        ...resolveParamInfo(vQTs, Dv * qDimV + qBias),
        in_dim: Dv,
        out_dim: qDimV,
        shape_str: linearShapeStr(vQTs, Dv, qDimV),
        dtype: vQTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects vision patch embeddings to queries.',
        evidence: vQTs[0]?.name || `vision_model.encoder.layers.${Lv}.self_attn.q_proj.weight`,
      },
      {
        id: `vision_layer_${Lv}_k_proj`,
        kind: 'k_proj',
        label: 'Vision Key (k_proj)',
        sublabel: `${Dv} → ${kvDimV} (${kvHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vKTs.map(tref),
        ...resolveParamInfo(vKTs, Dv * kvDimV + kvBias),
        in_dim: Dv,
        out_dim: kvDimV,
        shape_str: linearShapeStr(vKTs, Dv, kvDimV),
        dtype: vKTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects vision patch embeddings to keys.',
        evidence: vKTs[0]?.name || `vision_model.encoder.layers.${Lv}.self_attn.k_proj.weight`,
      },
      {
        id: `vision_layer_${Lv}_v_proj`,
        kind: 'v_proj',
        label: 'Vision Value (v_proj)',
        sublabel: `${Dv} → ${kvDimV} (${kvHeads} × ${headDim})`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vVTs.map(tref),
        ...resolveParamInfo(vVTs, Dv * kvDimV + kvBias),
        in_dim: Dv,
        out_dim: kvDimV,
        shape_str: linearShapeStr(vVTs, Dv, kvDimV),
        dtype: vVTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects vision patch embeddings to values.',
        evidence: vVTs[0]?.name || `vision_model.encoder.layers.${Lv}.self_attn.v_proj.weight`,
      }
    )
  }

  if (vision.attention.qk_norm || vQNormTs.length > 0) {
    vAttnChildren.push({
      id: `vision_layer_${Lv}_qk_norm`,
      kind: 'qk_norm',
      label: 'Vision QK-Norm',
      sublabel: `[${Dv}]`,
      badge: 'NORM',
      layerIndex: Lv,
      component: 'vision',
      tensors: [...vQNormTs, ...vKNormTs].map(tref),
      ...resolveParamInfo([...vQNormTs, ...vKNormTs], 2 * Dv),
      shape_str: vQNormTs[0]?.shape ? getShapeStr(vQNormTs[0].shape) : `[${Dv}]`,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Normalizes vision queries and keys before attention scoring.',
    })
  }

  if (vision.positional === 'rope_2d') {
    vAttnChildren.push({
      id: `vision_layer_${Lv}_rope_2d`,
      kind: 'rope_2d_op',
      label: '2D RoPE (Row, Col)',
      sublabel: `Spatial 2D rotary · θ = ${vision.rope_theta || 10000}`,
      badge: '2D ROPE',
      layerIndex: Lv,
      component: 'vision',
      is_expandable: false,
      default_detail_level: 2,
      description: 'Applies 2D rotary position embeddings over (height, width) patch coordinates.',
    })
  }

  const bidirSoftmaxSub =
    vision.attention.attention_mode === 'windowed_plus_full' && !isFullWindowBlock
      ? `${vision.attention.window_size}px windows, bidir`
      : vision.attention.attention_mode === 'block_diagonal'
        ? 'per image, bidirectional'
        : 'all-to-all patches'

  vAttnChildren.push(
    {
      id: `vision_layer_${Lv}_scores`,
      kind: 'attn_scores',
      label: 'Scaled Dot-Product (Q · Kᵀ / √d_v)',
      sublabel: `[${qHeads}, N_tok, N_tok]`,
      badge: 'MATMUL',
      layerIndex: Lv,
      component: 'vision',
      shape_str: `[${qHeads}, N_tok, N_tok]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Computes pairwise patch-to-patch similarity scores.',
    },
    {
      id: `vision_layer_${Lv}_softmax_bidir`,
      kind: 'softmax_bidir_op',
      label: 'Bidirectional Softmax (All-to-All)',
      sublabel: bidirSoftmaxSub,
      badge: 'BIDIR',
      layerIndex: Lv,
      is_causal: false,
      component: 'vision',
      shape_str: `[${qHeads}, N_tok, N_tok]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Full bidirectional softmax allowing every patch token to attend to all other patches.',
    },
    {
      id: `vision_layer_${Lv}_ctx`,
      kind: 'attn_context',
      label: 'Patch Value Aggregation (Scores · V)',
      sublabel: `[B, N_tok, ${qDimV}]`,
      badge: 'MATMUL',
      layerIndex: Lv,
      component: 'vision',
      shape_str: `[B, N_tok, ${qDimV}]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Aggregates patch value vectors using bidirectional attention weights.',
    },
    {
      id: `vision_layer_${Lv}_o_proj`,
      kind: 'o_proj',
      label: 'Vision Output Proj (o_proj)',
      sublabel: `${qDimV} → ${Dv}`,
      badge: 'LINEAR',
      layerIndex: Lv,
      component: 'vision',
      tensors: vOTs.map(tref),
      ...resolveParamInfo(vOTs, qDimV * Dv + (vision.attention.bias ? Dv : 0)),
      in_dim: qDimV,
      out_dim: Dv,
      shape_str: linearShapeStr(vOTs, qDimV, Dv),
      dtype: vOTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Projects vision multi-head output back into D_v.',
      evidence: vOTs[0]?.name || `vision_model.encoder.layers.${Lv}.self_attn.out_proj.weight`,
    }
  )

  const vAttnTs = [...vQkvFusedTs, ...vQTs, ...vKTs, ...vVTs, ...vOTs, ...vQNormTs, ...vKNormTs]
  const vAttnEst =
    Dv * qDimV +
    2 * Dv * kvDimV +
    qDimV * Dv +
    (vision.attention.bias ? qDimV + 2 * kvDimV + Dv : 0) +
    (vision.attention.qk_norm ? 2 * Dv : 0)

  const visAttnNode: SemanticNode = {
    id: `vision_layer_${Lv}_attention`,
    kind: 'vision_attention',
    label: visAttnTitle,
    sublabel: `${qHeads} heads, head_dim ${headDim} · Bidirectional`,
    badge: 'BIDIR ATTN',
    layerIndex: Lv,
    is_causal: false,
    component: 'vision',
    tensors: vAttnTs.map(tref),
    ...resolveParamInfo(vAttnTs, vAttnEst),
    is_expandable: true,
    default_detail_level: 1,
    children: vAttnChildren,
    description: 'Bidirectional multi-head self-attention across image patches (no causal mask).',
    evidence: vAttnTs[0]?.name || `vision_model.encoder.layers.${Lv}.self_attn`,
  }

  // Vision FFN (MLP or SwiGLU)
  const vGateTs = findAny(idx, Lv, 'vision_gate_proj', 'vision')
  const vUpTs = findAny(idx, Lv, 'vision_up_proj', 'vision')
  const vDownTs = findAny(idx, Lv, 'vision_down_proj', 'vision')
  const vFc1Ts = findAny(idx, Lv, 'vision_fc1', 'vision')
  const vFc2Ts = findAny(idx, Lv, 'vision_fc2', 'vision')

  const isVisSwiglu = vision.mlp_type === 'swiglu' || vGateTs.length > 0
  const vActLabel = prettyActivation(vision.activation || 'gelu')
  const vFfnChildren: SemanticNode[] = []
  let vFfnTs: TensorInfo[] = []
  let vFfnEst: number | null = null

  if (isVisSwiglu) {
    vFfnTs = [...vGateTs, ...vUpTs, ...vDownTs]
    vFfnEst = 3 * Dv * Iv
    vFfnChildren.push(
      {
        id: `vision_layer_${Lv}_gate_proj`,
        kind: 'gate_proj',
        label: 'Vision Gate (gate_proj)',
        sublabel: `${Dv} → ${Iv}`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vGateTs.map(tref),
        ...resolveParamInfo(vGateTs, Dv * Iv),
        in_dim: Dv,
        out_dim: Iv,
        shape_str: linearShapeStr(vGateTs, Dv, Iv),
        dtype: vGateTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: `vision_layer_${Lv}_act`,
        kind: 'act_op',
        label: `${vActLabel} Non-Linearity`,
        badge: 'ACTIVATION',
        layerIndex: Lv,
        component: 'vision',
        shape_str: `[B, N_tok, ${Iv}]`,
        is_expandable: false,
        default_detail_level: 3,
      },
      {
        id: `vision_layer_${Lv}_up_proj`,
        kind: 'up_proj',
        label: 'Vision Up (up_proj)',
        sublabel: `${Dv} → ${Iv}`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vUpTs.map(tref),
        ...resolveParamInfo(vUpTs, Dv * Iv),
        in_dim: Dv,
        out_dim: Iv,
        shape_str: linearShapeStr(vUpTs, Dv, Iv),
        dtype: vUpTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: `vision_layer_${Lv}_hadamard`,
        kind: 'hadamard_op',
        label: 'Gate ⊗ Up',
        badge: 'MULTIPLY',
        layerIndex: Lv,
        component: 'vision',
        shape_str: `[B, N_tok, ${Iv}]`,
        is_expandable: false,
        default_detail_level: 3,
      },
      {
        id: `vision_layer_${Lv}_down_proj`,
        kind: 'down_proj',
        label: 'Vision Down (down_proj)',
        sublabel: `${Iv} → ${Dv}`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vDownTs.map(tref),
        ...resolveParamInfo(vDownTs, Iv * Dv),
        in_dim: Iv,
        out_dim: Dv,
        shape_str: linearShapeStr(vDownTs, Iv, Dv),
        dtype: vDownTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
      }
    )
  } else {
    const vMlpBias1 = vision.attention.bias ? Iv : 0
    const vMlpBias2 = vision.attention.bias ? Dv : 0
    vFfnTs = [...vFc1Ts, ...vFc2Ts]
    vFfnEst = 2 * Dv * Iv + vMlpBias1 + vMlpBias2
    vFfnChildren.push(
      {
        id: `vision_layer_${Lv}_fc1`,
        kind: 'fc1',
        label: 'Vision MLP FC1',
        sublabel: `${Dv} → ${Iv}`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vFc1Ts.map(tref),
        ...resolveParamInfo(vFc1Ts, Dv * Iv + vMlpBias1),
        in_dim: Dv,
        out_dim: Iv,
        shape_str: linearShapeStr(vFc1Ts, Dv, Iv),
        dtype: vFc1Ts[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        evidence: vFc1Ts[0]?.name || `vision_model.encoder.layers.${Lv}.mlp.fc1.weight`,
      },
      {
        id: `vision_layer_${Lv}_act`,
        kind: 'act_op',
        label: `${vActLabel} Activation`,
        sublabel: `[B, N_tok, ${Iv}]`,
        badge: 'ACTIVATION',
        layerIndex: Lv,
        component: 'vision',
        shape_str: `[B, N_tok, ${Iv}]`,
        is_expandable: false,
        default_detail_level: 3,
      },
      {
        id: `vision_layer_${Lv}_fc2`,
        kind: 'fc2',
        label: 'Vision MLP FC2',
        sublabel: `${Iv} → ${Dv}`,
        badge: 'LINEAR',
        layerIndex: Lv,
        component: 'vision',
        tensors: vFc2Ts.map(tref),
        ...resolveParamInfo(vFc2Ts, Iv * Dv + vMlpBias2),
        in_dim: Iv,
        out_dim: Dv,
        shape_str: linearShapeStr(vFc2Ts, Iv, Dv),
        dtype: vFc2Ts[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        evidence: vFc2Ts[0]?.name || `vision_model.encoder.layers.${Lv}.mlp.fc2.weight`,
      }
    )
  }

  const visFfnNode: SemanticNode = {
    id: `vision_layer_${Lv}_ffn`,
    kind: 'vision_ffn',
    label: isVisSwiglu ? 'Vision SwiGLU' : 'Vision MLP',
    sublabel: isVisSwiglu ? `SwiGLU: ${Dv} → ${Iv} → ${Dv}` : `MLP (${vActLabel}): ${Dv} → ${Iv} → ${Dv}`,
    badge: isVisSwiglu ? 'SWIGLU' : 'MLP',
    layerIndex: Lv,
    component: 'vision',
    tensors: vFfnTs.map(tref),
    ...resolveParamInfo(vFfnTs, vFfnEst),
    is_expandable: true,
    default_detail_level: 1,
    children: vFfnChildren,
    description: isVisSwiglu
      ? 'Gated SwiGLU feed-forward block inside Vision Encoder.'
      : `2-layer Vision MLP (fc1 → ${vActLabel} → fc2).`,
    evidence: vFfnTs[0]?.name || `vision_model.encoder.layers.${Lv}.mlp`,
  }

  const visBlockChildren: SemanticNode[] = [
    buildNormNode({
      id: `vision_layer_${Lv}_norm1`,
      kind: 'vision_norm_1',
      label: `Vision ${vNormLabel} 1`,
      sublabel: `Pre-Attention Norm [${Dv}]`,
      h: Dv,
      normType: vision.norm_type,
      layerIndex: Lv,
      component: 'vision',
      ts: vNorm1Ts,
      fallbackEvidence: `vision_model.encoder.layers.${Lv}.layer_norm1.weight`,
      description: 'Normalizes patch representations prior to bidirectional self-attention.',
    }),
    visAttnNode,
  ]

  if (vision.layerscale || vLs1Ts.length > 0) {
    visBlockChildren.push({
      id: `vision_layer_${Lv}_ls1`,
      kind: 'vision_layerscale',
      label: 'LayerScale λ₁',
      sublabel: `Per-channel scale [${Dv}]`,
      badge: 'SCALE',
      layerIndex: Lv,
      component: 'vision',
      tensors: vLs1Ts.map(tref),
      ...resolveParamInfo(vLs1Ts, Dv),
      shape_str: vLs1Ts[0]?.shape ? getShapeStr(vLs1Ts[0].shape) : `[${Dv}]`,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Learnable diagonal LayerScale multiplier λ₁ stabilizing deep ViTs.',
      evidence: vLs1Ts[0]?.name || `encoder.layer.${Lv}.layer_scale1.lambda1`,
    })
  }

  visBlockChildren.push(
    {
      id: `vision_layer_${Lv}_res1`,
      kind: 'residual_add_1',
      label: '⊕ Vision Residual 1',
      badge: 'RESIDUAL',
      layerIndex: Lv,
      component: 'vision',
      shape_str: `[B, N_tok, ${Dv}]`,
      is_expandable: false,
      default_detail_level: 1,
    },
    buildNormNode({
      id: `vision_layer_${Lv}_norm2`,
      kind: 'vision_norm_2',
      label: `Vision ${vNormLabel} 2`,
      sublabel: `Pre-MLP Norm [${Dv}]`,
      h: Dv,
      normType: vision.norm_type,
      layerIndex: Lv,
      component: 'vision',
      ts: vNorm2Ts,
      fallbackEvidence: `vision_model.encoder.layers.${Lv}.layer_norm2.weight`,
      description: 'Normalizes patch representations prior to the Vision MLP.',
    }),
    visFfnNode
  )

  if (vision.layerscale || vLs2Ts.length > 0) {
    visBlockChildren.push({
      id: `vision_layer_${Lv}_ls2`,
      kind: 'vision_layerscale',
      label: 'LayerScale λ₂',
      sublabel: `Per-channel scale [${Dv}]`,
      badge: 'SCALE',
      layerIndex: Lv,
      component: 'vision',
      tensors: vLs2Ts.map(tref),
      ...resolveParamInfo(vLs2Ts, Dv),
      shape_str: vLs2Ts[0]?.shape ? getShapeStr(vLs2Ts[0].shape) : `[${Dv}]`,
      is_expandable: false,
      default_detail_level: 2,
      description: 'Learnable diagonal LayerScale multiplier λ₂ after Vision MLP.',
      evidence: vLs2Ts[0]?.name || `encoder.layer.${Lv}.layer_scale2.lambda1`,
    })
  }

  visBlockChildren.push({
    id: `vision_layer_${Lv}_res2`,
    kind: 'residual_add_2',
    label: '⊕ Vision Residual 2',
    badge: 'RESIDUAL',
    layerIndex: Lv,
    component: 'vision',
    shape_str: `[B, N_tok, ${Dv}]`,
    is_expandable: false,
    default_detail_level: 1,
  })

  const visBlockNode: SemanticNode = {
    id: `vision_layer_${Lv}_block`,
    kind: 'vision_layer_block',
    label: `Vision Block (Layer ${Lv})`,
    sublabel: 'Norm1 → Bidirectional Attn → Res1 → Norm2 → MLP → Res2',
    badge: 'VISION BLOCK',
    layerIndex: Lv,
    is_causal: false,
    component: 'vision',
    is_expandable: true,
    default_detail_level: 1,
    children: visBlockChildren,
  }

  visionNodes.push({
    id: 'vision_layers_container',
    kind: 'vision_layers_container',
    label: `${vision.num_layers} × Bidirectional Vision Blocks`,
    badge: `×${vision.num_layers}`,
    is_causal: false,
    component: 'vision',
    is_expandable: true,
    default_detail_level: 1,
    children: [visBlockNode],
    description: `Stack of ${vision.num_layers} bidirectional Vision Transformer encoder blocks.`,
  })

  if (vision.num_global_layers > 0) {
    visionNodes.push({
      id: 'vision_global_layers_container',
      kind: 'vision_global_layers_container',
      label: `${vision.num_global_layers} × Global Gated Vision Blocks`,
      sublabel: 'Cross-tile global attention with tanh gates',
      badge: `×${vision.num_global_layers} GLOBAL`,
      is_causal: false,
      component: 'vision',
      is_expandable: false,
      default_detail_level: 1,
      description: 'Global vision transformer layers attending across image tiles (Mllama).',
    })
  }

  const visPostNormTs = findAny(idx, null, 'vision_post_norm', 'vision')
  if (vision.post_norm || visPostNormTs.length > 0) {
    visionNodes.push(
      buildNormNode({
        id: 'vision_post_norm',
        kind: 'vision_post_norm',
        label: vision.norm_type === 'rmsnorm' ? 'Vision Post-RMSNorm' : 'Vision Post-LayerNorm',
        sublabel: `Post-Encoder Norm [${Dv}]`,
        h: Dv,
        normType: vision.norm_type,
        component: 'vision',
        ts: visPostNormTs,
        fallbackEvidence: 'vision_model.post_layernorm.weight',
        description: 'Final normalization applied to encoded visual patch tokens.',
      })
    )
  }

  if (isStandalone) {
    const poolTs = findAny(idx, null, 'vision_pooler', 'vision')
    const clsHeadTs = findAny(idx, null, 'vision_classifier', 'vision')
    const projHeadTs = findAny(idx, null, 'vision_projection', 'vision')
    const mapHeadTs = findAny(idx, null, 'vision_map_head', 'vision')

    let headLabel = 'Vision Features Output'
    let headSub = `[B, ${vision.num_vision_tokens ?? 'N_tok'}, ${Dv}]`
    let headBadge = 'FEATURES'
    let headTs: TensorInfo[] = []
    let headEst: number | null = null
    let headShape: string | null = `[B, N_tok, ${Dv}]`

    if (vision.head_type === 'classifier') {
      headLabel = 'Image Classifier Head'
      headSub = `${Dv} → ${vision.num_labels ?? '?'} classes`
      headBadge = 'CLASSIFIER'
      headTs = clsHeadTs
      headEst = vision.num_labels ? Dv * vision.num_labels + vision.num_labels : null
      headShape = linearShapeStr(headTs, Dv, vision.num_labels)
    } else if (vision.head_type === 'projection') {
      headLabel = 'Visual Projection Head'
      headSub = `${Dv} → ${vision.projection_dim ?? '?'} contrastive embed`
      headBadge = 'PROJECTION'
      headTs = projHeadTs
      headEst = vision.projection_dim ? Dv * vision.projection_dim : null
      headShape = linearShapeStr(headTs, Dv, vision.projection_dim)
    } else if (vision.head_type === 'map_head') {
      headLabel = 'SigLIP MAP Attention Pool'
      headSub = `Multihead Attention Pooling [B, ${Dv}]`
      headBadge = 'MAP HEAD'
      headTs = mapHeadTs
      headEst = Dv + 4 * Dv * Dv + 4 * Dv + 2 * Dv + 2 * Dv * Iv + Iv + Dv
      headShape = `[B, ${Dv}]`
    } else if (vision.head_type === 'pooler') {
      headLabel = 'Vision Pooler ([CLS])'
      headSub = `[CLS] → Linear(${Dv} → ${Dv}) + tanh`
      headBadge = 'POOLER'
      headTs = poolTs
      headEst = Dv * Dv + Dv
      headShape = linearShapeStr(headTs, Dv, Dv)
    }

    visionNodes.push({
      id: 'vision_head',
      kind: 'vision_head',
      label: headLabel,
      sublabel: headSub,
      badge: headBadge,
      component: 'vision',
      tensors: headTs.map(tref),
      ...resolveParamInfo(headTs, headEst),
      in_dim: Dv,
      out_dim: vision.num_labels ?? vision.projection_dim ?? Dv,
      shape_str: headShape,
      dtype: headTs[0]?.dtype || null,
      is_expandable: false,
      default_detail_level: 1,
      description: 'Standalone Vision Encoder output / pooling / classification head.',
      evidence: headTs[0]?.name || `vision_head (${vision.head_type})`,
    })
  }

  return visionNodes
}

/**
 * Build Multimodal Projector / Spatial Merger node with stage-2/3 children.
 */
function buildProjectorNode(
  proj: ProjectorSpec,
  vision: VisionSpec,
  idx: TensorIndex
): SemanticNode {
  const normTs = findAny(idx, null, 'projector_norm', 'projector')
  const l1Ts = findAny(idx, null, 'projector_linear1', 'projector')
  const l2Ts = findAny(idx, null, 'projector_linear2', 'projector')
  const linTs = findAny(idx, null, 'projector_linear', 'projector')
  const mergerTs = findAny(idx, null, 'projector_merger', 'projector')
  const allProjTs = [...normTs, ...l1Ts, ...l2Ts, ...linTs, ...mergerTs]

  const children: SemanticNode[] = []
  let label = 'Multimodal Projector'
  let badge = 'PROJECTOR'
  const tokStr = proj.tokens_per_image != null ? `${proj.tokens_per_image} tokens` : 'N_merged'

  if (proj.kind === 'qwen_spatial_merger') {
    label = `${proj.spatial_merge_size}×${proj.spatial_merge_size} Spatial Merger`
    badge = 'MERGER'
    children.push(
      {
        id: 'proj_spatial_merge',
        kind: 'spatial_merge',
        label: `Concat ${proj.spatial_merge_size}×${proj.spatial_merge_size} Patches`,
        sublabel: `[N_p, ${vision.hidden_size}] → [N_p/${proj.spatial_merge_size ** 2}, ${proj.in_dim}]`,
        badge: 'RESHAPE',
        component: 'projector',
        shape_str: `[B, N_p/${proj.spatial_merge_size ** 2}, ${proj.in_dim}]`,
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: 'proj_norm',
        kind: 'norm_1',
        label: 'Merger RMSNorm (ln_q)',
        sublabel: `[${vision.hidden_size}]`,
        badge: 'NORM',
        component: 'projector',
        tensors: normTs.map(tref),
        ...resolveParamInfo(normTs, vision.hidden_size),
        shape_str: normTs[0]?.shape ? getShapeStr(normTs[0].shape) : `[${vision.hidden_size}]`,
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: 'proj_fc1',
        kind: 'fc1',
        label: 'Merger MLP 1 (mlp.0)',
        sublabel: `${proj.in_dim} → ${proj.hidden_dim ?? proj.in_dim}`,
        badge: 'LINEAR',
        component: 'projector',
        tensors: l1Ts.map(tref),
        ...resolveParamInfo(l1Ts, proj.in_dim * (proj.hidden_dim ?? proj.in_dim)),
        shape_str: linearShapeStr(l1Ts, proj.in_dim, proj.hidden_dim ?? proj.in_dim),
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: 'proj_act',
        kind: 'act_op',
        label: 'GELU Activation',
        badge: 'ACTIVATION',
        component: 'projector',
        shape_str: `[B, N_merged, ${proj.hidden_dim ?? proj.in_dim}]`,
        is_expandable: false,
        default_detail_level: 3,
      },
      {
        id: 'proj_fc2',
        kind: 'fc2',
        label: 'Merger MLP 2 (mlp.2)',
        sublabel: `${proj.hidden_dim ?? proj.in_dim} → ${proj.out_dim}`,
        badge: 'LINEAR',
        component: 'projector',
        tensors: l2Ts.map(tref),
        ...resolveParamInfo(l2Ts, (proj.hidden_dim ?? proj.in_dim) * proj.out_dim),
        shape_str: linearShapeStr(l2Ts, proj.hidden_dim ?? proj.in_dim, proj.out_dim),
        is_expandable: false,
        default_detail_level: 2,
      }
    )
  } else if (proj.kind === 'pixel_unshuffle_mlp') {
    label = `Pixel-Unshuffle (${proj.downsample_ratio ?? 0.5}) + MLP1`
    badge = 'UNSHUFFLE'
    children.push(
      {
        id: 'proj_pixel_unshuffle',
        kind: 'pixel_unshuffle',
        label: `2×2 Pixel-Unshuffle`,
        sublabel: `${vision.hidden_size} → ${proj.in_dim} (${tokStr})`,
        badge: 'RESHAPE',
        component: 'projector',
        shape_str: `[B, ${tokStr}, ${proj.in_dim}]`,
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: 'proj_norm',
        kind: 'norm_1',
        label: 'Projector LayerNorm (mlp1.0)',
        sublabel: `[${proj.in_dim}]`,
        badge: 'NORM',
        component: 'projector',
        tensors: normTs.map(tref),
        ...resolveParamInfo(normTs, 2 * proj.in_dim),
        shape_str: normTs[0]?.shape ? getShapeStr(normTs[0].shape) : `[${proj.in_dim}]`,
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: 'proj_fc1',
        kind: 'fc1',
        label: 'Projector Linear 1 (mlp1.1)',
        sublabel: `${proj.in_dim} → ${proj.hidden_dim ?? proj.out_dim}`,
        badge: 'LINEAR',
        component: 'projector',
        tensors: l1Ts.map(tref),
        ...resolveParamInfo(l1Ts, proj.in_dim * (proj.hidden_dim ?? proj.out_dim)),
        shape_str: linearShapeStr(l1Ts, proj.in_dim, proj.hidden_dim ?? proj.out_dim),
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: 'proj_act',
        kind: 'act_op',
        label: 'GELU Activation',
        badge: 'ACTIVATION',
        component: 'projector',
        is_expandable: false,
        default_detail_level: 3,
      },
      {
        id: 'proj_fc2',
        kind: 'fc2',
        label: 'Projector Linear 2 (mlp1.3)',
        sublabel: `${proj.hidden_dim ?? proj.out_dim} → ${proj.out_dim}`,
        badge: 'LINEAR',
        component: 'projector',
        tensors: l2Ts.map(tref),
        ...resolveParamInfo(l2Ts, (proj.hidden_dim ?? proj.out_dim) * proj.out_dim),
        shape_str: linearShapeStr(l2Ts, proj.hidden_dim ?? proj.out_dim, proj.out_dim),
        is_expandable: false,
        default_detail_level: 2,
      }
    )
  } else if (proj.kind === 'gemma3_avg_pool_proj') {
    label = `AvgPool2d + Linear (${tokStr})`
    badge = 'POOL+PROJ'
    children.push(
      {
        id: 'proj_avg_pool',
        kind: 'avg_pool_2d',
        label: `AvgPool2d (${proj.spatial_merge_size}×${proj.spatial_merge_size})`,
        sublabel: `${vision.num_patches ?? 'N_p'} → ${tokStr}`,
        badge: 'POOL',
        component: 'projector',
        shape_str: `[B, ${tokStr}, ${proj.in_dim}]`,
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: 'proj_norm',
        kind: 'norm_1',
        label: 'mm_soft_emb_norm',
        sublabel: `[${proj.in_dim}]`,
        badge: 'NORM',
        component: 'projector',
        tensors: normTs.map(tref),
        ...resolveParamInfo(normTs, proj.in_dim),
        shape_str: normTs[0]?.shape ? getShapeStr(normTs[0].shape) : `[${proj.in_dim}]`,
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: 'proj_linear',
        kind: 'fc1',
        label: 'mm_input_projection',
        sublabel: `${proj.in_dim} → ${proj.out_dim}`,
        badge: 'LINEAR',
        component: 'projector',
        tensors: linTs.map(tref),
        ...resolveParamInfo(linTs, proj.in_dim * proj.out_dim),
        shape_str: linearShapeStr(linTs, proj.in_dim, proj.out_dim),
        is_expandable: false,
        default_detail_level: 2,
      }
    )
  } else if (proj.kind === 'pixtral_patch_merger') {
    label = `Pixtral Patch Merger (${proj.spatial_merge_size}×${proj.spatial_merge_size})`
    badge = 'MERGER'
    const hasMlp = l1Ts.length > 0 || l2Ts.length > 0
    const mergerOutDim = hasMlp ? vision.hidden_size : proj.out_dim
    if (normTs.length > 0) {
      children.push({
        id: 'proj_norm',
        kind: 'norm_1',
        label: 'Projector RMSNorm',
        sublabel: `[${vision.hidden_size}]`,
        badge: 'NORM',
        component: 'projector',
        tensors: normTs.map(tref),
        ...resolveParamInfo(normTs, vision.hidden_size),
        shape_str: normTs[0]?.shape ? getShapeStr(normTs[0].shape) : `[${vision.hidden_size}]`,
        is_expandable: false,
        default_detail_level: 2,
      })
    }
    children.push(
      {
        id: 'proj_spatial_merge',
        kind: 'spatial_merge',
        label: `Patch Merge (${proj.spatial_merge_size}×${proj.spatial_merge_size})`,
        sublabel: `${vision.hidden_size} → ${proj.in_dim}`,
        badge: 'RESHAPE',
        component: 'projector',
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: 'proj_linear',
        kind: 'fc1',
        label: 'Merging Projection',
        sublabel: `${proj.in_dim} → ${mergerOutDim}`,
        badge: 'LINEAR',
        component: 'projector',
        tensors: mergerTs.map(tref),
        ...resolveParamInfo(mergerTs, proj.in_dim * mergerOutDim),
        shape_str: linearShapeStr(mergerTs, proj.in_dim, mergerOutDim),
        is_expandable: false,
        default_detail_level: 2,
      }
    )
    if (l1Ts.length > 0) {
      children.push({
        id: 'proj_fc1',
        kind: 'fc1',
        label: 'Projector Linear 1',
        sublabel: `${vision.hidden_size} → ${proj.out_dim}`,
        badge: 'LINEAR',
        component: 'projector',
        tensors: l1Ts.map(tref),
        ...resolveParamInfo(l1Ts, vision.hidden_size * proj.out_dim),
        shape_str: linearShapeStr(l1Ts, vision.hidden_size, proj.out_dim),
        is_expandable: false,
        default_detail_level: 2,
      })
    }
    if (l1Ts.length > 0 && l2Ts.length > 0) {
      children.push({
        id: 'proj_act',
        kind: 'act_op',
        label: 'GELU Activation',
        badge: 'ACTIVATION',
        component: 'projector',
        is_expandable: false,
        default_detail_level: 3,
      })
    }
    if (l2Ts.length > 0) {
      children.push({
        id: 'proj_fc2',
        kind: 'fc2',
        label: 'Projector Linear 2',
        sublabel: `${proj.out_dim} → ${proj.out_dim}`,
        badge: 'LINEAR',
        component: 'projector',
        tensors: l2Ts.map(tref),
        ...resolveParamInfo(l2Ts, proj.out_dim * proj.out_dim),
        shape_str: linearShapeStr(l2Ts, proj.out_dim, proj.out_dim),
        is_expandable: false,
        default_detail_level: 2,
      })
    }
  } else if (proj.kind === 'mlp2x_gelu') {
    label = '2-Layer MLP Projector'
    badge = 'MLP PROJ'
    const hProj = proj.hidden_dim ?? proj.out_dim
    children.push(
      {
        id: 'proj_fc1',
        kind: 'fc1',
        label: 'Projector Linear 1',
        sublabel: `${proj.in_dim} → ${hProj}`,
        badge: 'LINEAR',
        component: 'projector',
        tensors: l1Ts.map(tref),
        ...resolveParamInfo(l1Ts, proj.in_dim * hProj),
        shape_str: linearShapeStr(l1Ts, proj.in_dim, hProj),
        is_expandable: false,
        default_detail_level: 2,
      },
      {
        id: 'proj_act',
        kind: 'act_op',
        label: `${(proj.activation || 'gelu').toUpperCase()} Activation`,
        badge: 'ACTIVATION',
        component: 'projector',
        is_expandable: false,
        default_detail_level: 3,
      },
      {
        id: 'proj_fc2',
        kind: 'fc2',
        label: 'Projector Linear 2',
        sublabel: `${hProj} → ${proj.out_dim}`,
        badge: 'LINEAR',
        component: 'projector',
        tensors: l2Ts.map(tref),
        ...resolveParamInfo(l2Ts, hProj * proj.out_dim),
        shape_str: linearShapeStr(l2Ts, hProj, proj.out_dim),
        is_expandable: false,
        default_detail_level: 2,
      }
    )
  } else {
    label = vision.intermediate_layers_indices?.length ? 'Multi-Layer Concat + Linear' : 'Linear Projector'
    badge = 'PROJECTOR'
    if (vision.intermediate_layers_indices?.length) {
      children.push({
        id: 'proj_multilayer_concat',
        kind: 'spatial_merge',
        label: `Concat Layers [${vision.intermediate_layers_indices.join(',')}]`,
        sublabel: `${vision.hidden_size} × ${1 + vision.intermediate_layers_indices.length} = ${proj.in_dim}`,
        badge: 'CONCAT',
        component: 'projector',
        shape_str: `[B, N_tiles·N_tok, ${proj.in_dim}]`,
        is_expandable: false,
        default_detail_level: 2,
      })
    }
    children.push({
      id: 'proj_linear',
      kind: 'fc1',
      label: 'Linear Projection',
      sublabel: `${proj.in_dim} → ${proj.out_dim}`,
      badge: 'LINEAR',
      component: 'projector',
      tensors: linTs.map(tref),
      ...resolveParamInfo(linTs, proj.in_dim * proj.out_dim),
      shape_str: linearShapeStr(linTs, proj.in_dim, proj.out_dim),
      is_expandable: false,
      default_detail_level: 2,
    })
  }

  return {
    id: 'vision_projector',
    kind: 'projector',
    label,
    sublabel: `${proj.in_dim} → ${proj.out_dim} (${tokStr})`,
    badge,
    component: 'projector',
    tensors: allProjTs.map(tref),
    ...resolveParamInfo(allProjTs, proj.estimated_params),
    in_dim: proj.in_dim,
    out_dim: proj.out_dim,
    shape_str: `[B, ${tokStr}, ${proj.out_dim}]`,
    dtype: allProjTs[0]?.dtype || null,
    is_expandable: children.length > 0,
    default_detail_level: 1,
    children,
    description: `Projects and aligns visual features (${proj.kind}) into the LLM hidden dimension ${proj.out_dim}.`,
    evidence: allProjTs[0]?.name || `projector (${proj.kind})`,
  }
}

function buildMmFusionNode(spec: ArchSpec, fusion: FusionSpec, proj: ProjectorSpec | null): SemanticNode {
  const tokStr = proj?.tokens_per_image != null ? `${proj.tokens_per_image}` : 'N_img'
  return {
    id: 'mm_fusion',
    kind: 'mm_fusion',
    label: '⊕ Multimodal Token Fusion',
    sublabel: fusion.image_token_bidirectional
      ? `Scatter ${tokStr} image tokens (prefix-bidir) + text [B, S_total, ${spec.hidden_size}]`
      : `Scatter ${tokStr} visual tokens into <image> slots [B, S_total, ${spec.hidden_size}]`,
    badge: 'FUSION',
    component: 'projector',
    in_dim: spec.hidden_size,
    out_dim: spec.hidden_size,
    shape_str: `[B, S_text + ${tokStr}, ${spec.hidden_size}]`,
    is_expandable: false,
    default_detail_level: 1,
    description: 'Replaces <image> placeholder embeddings in the text stream with projected visual tokens.',
  }
}

/**
 * Build the complete semantic architecture tree for LLM, Pure Vision, or VLM models.
 */

/** Activation names as papers write them (SiLU, GELU (tanh), QuickGELU, ...) instead of SILU. */
export function prettyActivation(raw: string): string {
  const a = raw.toLowerCase()
  if (a === 'silu' || a === 'swish' || a === 'swiglu') return 'SiLU'
  if (a === 'gelu_pytorch_tanh' || a === 'gelu_new' || a === 'gelu_fast' || a === 'gelu_tanh' || a === 'geglu') return 'GELU (tanh)'
  if (a === 'quick_gelu') return 'QuickGELU'
  if (a.startsWith('gelu')) return 'GELU'
  if (a === 'relu2' || a === 'squared_relu') return 'ReLU²'
  if (a === 'relu') return 'ReLU'
  if (a === 'tanh') return 'Tanh'
  return raw.toUpperCase()
}

export function buildSemanticTree(
  spec: ArchSpec,
  rawTensors: TensorInfo[] = [],
  selectedLayer = 0,
  selectedVisionLayer = 0
): SemanticNode {
  const needsAnnotate = rawTensors.length > 0 && rawTensors.some(t => t.component === undefined)
  const tensors = needsAnnotate ? annotate(rawTensors) : rawTensors
  const idx = indexTensors(tensors)

  // 1. Pure Vision Encoder
  if (spec.modality === 'vision' && spec.vision) {
    const visionChildren = buildVisionNodes(spec.vision, idx, selectedVisionLayer, true)
    return {
      id: 'model_root',
      kind: 'model',
      label: spec.name,
      badge: spec.architecture,
      is_causal: false,
      component: 'vision',
      is_expandable: true,
      default_detail_level: 1,
      children: visionChildren,
      details: {
        modality: 'vision',
        total_params: spec.total_params,
        verified_params: spec.verified_params,
        estimated_params: spec.estimated_params,
        vision: spec.vision,
      },
    }
  }

  // 2. VLM (Composite Vision + Projector + Text Decoder)
  if (spec.modality === 'vlm' && spec.vision && spec.fusion) {
    const visionChildren = buildVisionNodes(spec.vision, idx, selectedVisionLayer, false)
    const projNode = spec.projector ? buildProjectorNode(spec.projector, spec.vision, idx) : null
    const { embNode, posEmbNode, layersContainer, finNormNode, lmHeadNode } = buildTextDecoderNodes(
      spec,
      idx,
      selectedLayer
    )

    const rootChildren: SemanticNode[] = [...visionChildren]
    if (projNode) rootChildren.push(projNode)
    rootChildren.push(embNode)
    if (posEmbNode) rootChildren.push(posEmbNode)
    if (spec.fusion.strategy === 'token_concat') {
      rootChildren.push(buildMmFusionNode(spec, spec.fusion, spec.projector))
    }
    rootChildren.push(layersContainer, finNormNode, lmHeadNode)

    return {
      id: 'model_root',
      kind: 'model',
      label: spec.name,
      badge: spec.architecture,
      is_expandable: true,
      default_detail_level: 1,
      children: rootChildren,
      details: {
        modality: 'vlm',
        total_params: spec.total_params,
        active_params: spec.active_params,
        verified_params: spec.verified_params,
        estimated_params: spec.estimated_params,
        num_layers: spec.num_layers,
        hidden_size: spec.hidden_size,
        vocab_size: spec.vocab_size,
        context_length: spec.context_length,
        attention: spec.attention,
        moe: spec.moe,
        vision: spec.vision,
        projector: spec.projector,
        fusion: spec.fusion,
      },
    }
  }

  // 3. Standard LLM Decoder
  const { embNode, posEmbNode, layersContainer, finNormNode, lmHeadNode } = buildTextDecoderNodes(
    spec,
    idx,
    selectedLayer
  )
  const children: SemanticNode[] = [embNode]
  if (posEmbNode) children.push(posEmbNode)
  children.push(layersContainer, finNormNode, lmHeadNode)

  return {
    id: 'model_root',
    kind: 'model',
    label: spec.name,
    badge: spec.architecture,
    is_expandable: true,
    default_detail_level: 1,
    children,
    details: {
      modality: 'llm',
      total_params: spec.total_params,
      active_params: spec.active_params,
      verified_params: spec.verified_params,
      estimated_params: spec.estimated_params,
      num_layers: spec.num_layers,
      hidden_size: spec.hidden_size,
      vocab_size: spec.vocab_size,
      context_length: spec.context_length,
      attention: spec.attention,
      moe: spec.moe,
    },
  }
}
