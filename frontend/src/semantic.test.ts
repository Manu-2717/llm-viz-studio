import { describe, it, expect } from 'vitest'
import qwen4 from '../../backend/tests/fixtures/qwen4_35b_a3b.json'
import { parseConfig } from './engine/spec'
import { buildSemanticTree } from './engine/semantic/tree'
import { computeDiagramLayout } from './engine/semantic/layout'
import { renderSemanticDiagram } from './engine/semantic/render'
import type { SemanticNode, WorkspaceState, LayoutedNode } from './engine/semantic/types'
import type { TensorInfo } from './graph/types'

function makeRawTensor(name: string, shape: number[], dtype = 'BF16', shard = 'model.safetensors'): TensorInfo {
  const numel = shape.reduce((a, b) => a * b, 1)
  return {
    name,
    shape,
    dtype,
    numel,
    bytes: numel * 2,
    shard,
    module: 'unknown',
    category: 'unknown',
    layer: null,
    expert: null,
    is_verified_shape: true,
  }
}

function baseState(overrides: Partial<WorkspaceState> = {}): WorkspaceState {
  return {
    preset: 1,
    expandedIds: new Set(),
    collapsedIds: new Set(),
    selectedLayer: 0,
    selectedVisionLayer: 0,
    selectedNodeId: null,
    focusedNodeId: null,
    ...overrides,
  }
}

function findNode(root: SemanticNode, idOrPredicate: string | ((n: SemanticNode) => boolean)): SemanticNode | undefined {
  const pred = typeof idOrPredicate === 'string' ? (n: SemanticNode) => n.id === idOrPredicate : idOrPredicate
  if (pred(root)) return root
  for (const ch of root.children || []) {
    const hit = findNode(ch, pred)
    if (hit) return hit
  }
  return undefined
}

function boxesOverlap(a: LayoutedNode, b: LayoutedNode, pad = 0): boolean {
  return !(
    a.rightX + pad <= b.leftX ||
    b.rightX + pad <= a.leftX ||
    a.bottomY + pad <= b.topY ||
    b.bottomY + pad <= a.topY
  )
}

function assertNoInsetOverlap(insets: NonNullable<ReturnType<typeof computeDiagramLayout>['magnifiedInsets']>) {
  for (let i = 0; i < insets.length; i++) {
    for (let j = i + 1; j < insets.length; j++) {
      const a = insets[i]
      const b = insets[j]
      const vertOverlap = !(a.y + a.height <= b.y || b.y + b.height <= a.y)
      const horizOverlap = !(a.x + a.width <= b.x || b.x + b.width <= a.x)
      expect(vertOverlap && horizOverlap).toBe(false)
    }
    for (let x = 0; x < insets[i].children.length; x++) {
      for (let y = x + 1; y < insets[i].children.length; y++) {
        expect(boxesOverlap(insets[i].children[x], insets[i].children[y])).toBe(false)
      }
    }
  }
}

const qwenDenseFixture = {
  architectures: ['Qwen2ForCausalLM'],
  model_type: 'qwen2',
  hidden_size: 1024,
  num_hidden_layers: 24,
  num_attention_heads: 16,
  num_key_value_heads: 8,
  intermediate_size: 2816,
  vocab_size: 151936,
  max_position_embeddings: 32768,
  hidden_act: 'silu',
  rope_theta: 1000000.0,
}

const qwen25Fixture = {
  architectures: ['Qwen2ForCausalLM'],
  model_type: 'qwen2_5',
  hidden_size: 1536,
  num_hidden_layers: 28,
  num_attention_heads: 12,
  num_key_value_heads: 2,
  intermediate_size: 8960,
  vocab_size: 151936,
  max_position_embeddings: 32768,
  hidden_act: 'silu',
  rope_theta: 1000000.0,
}

const qwen3Fixture = {
  architectures: ['Qwen3ForCausalLM'],
  model_type: 'qwen3',
  hidden_size: 1024,
  num_hidden_layers: 28,
  num_attention_heads: 16,
  num_key_value_heads: 8,
  head_dim: 128,
  intermediate_size: 3072,
  vocab_size: 151936,
  max_position_embeddings: 40960,
  hidden_act: 'silu',
  rope_theta: 1000000.0,
  tie_word_embeddings: true,
}

const deepseekV3Fixture = {
  architectures: ['DeepseekV3ForCausalLM'],
  model_type: 'deepseek_v3',
  hidden_size: 7168,
  num_hidden_layers: 61,
  num_attention_heads: 128,
  num_key_value_heads: 128,
  intermediate_size: 18432,
  moe_intermediate_size: 2048,
  n_routed_experts: 256,
  num_experts_per_tok: 8,
  n_shared_experts: 1,
  first_k_dense_replace: 3,
  q_lora_rank: 1536,
  kv_lora_rank: 512,
  qk_nope_head_dim: 128,
  qk_rope_head_dim: 64,
  v_head_dim: 128,
  vocab_size: 129280,
  max_position_embeddings: 163840,
  hidden_act: 'silu',
  rope_theta: 10000.0,
  tie_word_embeddings: false,
}

const gemma3VlmFixture = {
  architectures: ['Gemma3ForConditionalGeneration'],
  model_type: 'gemma3',
  mm_tokens_per_image: 256,
  vision_config: {
    model_type: 'siglip_vision_model',
    hidden_size: 1152,
    num_hidden_layers: 27,
    num_attention_heads: 16,
    intermediate_size: 4304,
    image_size: 896,
    patch_size: 14,
  },
  text_config: {
    model_type: 'gemma3_text',
    hidden_size: 2560,
    num_hidden_layers: 34,
    num_attention_heads: 8,
    num_key_value_heads: 4,
    head_dim: 256,
    intermediate_size: 10240,
    vocab_size: 262208,
    max_position_embeddings: 131072,
    sliding_window: 1024,
    rope_theta: 1000000,
    hidden_act: 'gelu_pytorch_tanh',
  },
}

const vitFixture = {
  architectures: ['ViTForImageClassification'],
  model_type: 'vit',
  hidden_size: 768,
  num_hidden_layers: 12,
  num_attention_heads: 12,
  intermediate_size: 3072,
  image_size: 224,
  patch_size: 16,
  num_channels: 3,
  hidden_act: 'gelu',
  layer_norm_eps: 1e-12,
  id2label: { '0': 'cat', '1': 'dog', '2': 'bird' },
}

const siglipFixture = {
  architectures: ['SiglipModel'],
  model_type: 'siglip',
  vision_config: {
    model_type: 'siglip_vision_model',
    hidden_size: 1152,
    num_hidden_layers: 27,
    num_attention_heads: 16,
    intermediate_size: 4304,
    image_size: 384,
    patch_size: 14,
    hidden_act: 'gelu_pytorch_tanh',
  },
}

const dinov2RegFixture = {
  architectures: ['Dinov2WithRegistersModel'],
  model_type: 'dinov2_with_registers',
  hidden_size: 1024,
  num_hidden_layers: 24,
  num_attention_heads: 16,
  intermediate_size: 4096,
  image_size: 518,
  patch_size: 14,
  num_register_tokens: 4,
  layerscale_value: 1e-5,
  hidden_act: 'gelu',
}

const qwen25VlFixture = {
  architectures: ['Qwen2_5_VLForConditionalGeneration'],
  model_type: 'qwen2_5_vl',
  hidden_size: 3584,
  num_hidden_layers: 28,
  num_attention_heads: 28,
  num_key_value_heads: 4,
  intermediate_size: 18944,
  vocab_size: 152064,
  max_position_embeddings: 128000,
  hidden_act: 'silu',
  rope_theta: 1000000.0,
  rope_scaling: { type: 'mrope', mrope_section: [16, 24, 24] },
  vision_config: {
    model_type: 'qwen2_5_vl',
    depth: 32,
    hidden_size: 1280,
    intermediate_size: 3420,
    num_heads: 16,
    patch_size: 14,
    temporal_patch_size: 2,
    spatial_merge_size: 2,
    window_size: 112,
    fullatt_block_indexes: [7, 15, 23, 31],
    hidden_act: 'silu',
    out_hidden_size: 3584,
  },
}

const llama32VisionFixture = {
  architectures: ['MllamaForConditionalGeneration'],
  model_type: 'mllama',
  vision_config: {
    model_type: 'mllama_vision_model',
    hidden_size: 1280,
    intermediate_size: 5120,
    num_hidden_layers: 32,
    num_global_layers: 8,
    num_attention_heads: 16,
    image_size: 560,
    patch_size: 14,
    intermediate_layers_indices: [3, 7, 15, 23, 30],
    vision_output_dim: 7680,
    max_num_tiles: 4,
  },
  text_config: {
    model_type: 'mllama',
    hidden_size: 4096,
    num_hidden_layers: 40,
    num_attention_heads: 32,
    num_key_value_heads: 8,
    intermediate_size: 14336,
    vocab_size: 128256,
    max_position_embeddings: 131072,
    cross_attention_layers: [3, 8, 13, 18, 23, 28, 33, 38],
    rope_theta: 500000.0,
  },
}

const gpt2Fixture = {
  architectures: ['GPT2LMHeadModel'],
  model_type: 'gpt2',
  n_embd: 768,
  n_layer: 12,
  n_head: 12,
  n_positions: 1024,
  vocab_size: 50257,
  activation_function: 'gelu_new',
  layer_norm_epsilon: 1e-5,
}

const olmo2Fixture = {
  architectures: ['Olmo2ForCausalLM'],
  model_type: 'olmo2',
  hidden_size: 4096,
  num_hidden_layers: 32,
  num_attention_heads: 32,
  num_key_value_heads: 32,
  intermediate_size: 11008,
  vocab_size: 100352,
  max_position_embeddings: 4096,
  hidden_act: 'silu',
  rope_theta: 500000,
}

const phi3Fixture = {
  architectures: ['Phi3ForCausalLM'],
  model_type: 'phi3',
  hidden_size: 3072,
  num_hidden_layers: 32,
  num_attention_heads: 32,
  num_key_value_heads: 32,
  intermediate_size: 8192,
  vocab_size: 32064,
  max_position_embeddings: 4096,
  hidden_act: 'silu',
  rope_theta: 10000,
}

describe('Semantic Architecture Diagram Engine', () => {
  it('builds a semantic tree for dense model with all components', () => {
    const spec = parseConfig(qwenDenseFixture, 'qwen-test')
    const tree = buildSemanticTree(spec, [])

    expect(tree.id).toBe('model_root')
    const childKinds = tree.children?.map(c => c.kind)
    expect(childKinds).toContain('embedding')
    expect(childKinds).toContain('layers_container')
    expect(childKinds).toContain('final_norm')
    expect(childKinds).toContain('lm_head')

    const layersContainer = tree.children?.find(c => c.kind === 'layers_container')
    const block = layersContainer?.children?.[0]
    expect(block?.kind).toBe('layer_block')

    const blockKinds = block?.children?.map(c => c.kind)
    expect(blockKinds).toContain('norm_1')
    expect(blockKinds).toContain('attention')
    expect(blockKinds).toContain('residual_add_1')
    expect(blockKinds).toContain('norm_2')
    expect(blockKinds).toContain('ffn')
    expect(blockKinds).toContain('residual_add_2')
  })

  it('renders Preset 1 (Overview) SVG preserving Raschka design tokens', () => {
    const spec = parseConfig(qwenDenseFixture, 'qwen-test')
    const tree = buildSemanticTree(spec, [])
    const state = baseState({ preset: 1 })
    const layout = computeDiagramLayout(tree, spec, state)
    const svg = renderSemanticDiagram(layout, spec, state)

    expect(svg).toContain('<svg')
    expect(svg).toContain('grouped-query')
    expect(svg).toContain('Feed forward')
    expect(svg).toContain('RMSNorm 1')
    expect(svg).toContain('Linear output layer')
    expect(svg).toContain('Token embedding layer')
    expect(svg).toContain('24 ×')
  })

  it('dynamically expands Attention in Preset 2 without overlapping other nodes', () => {
    const spec = parseConfig(qwenDenseFixture, 'qwen-test')
    const tree = buildSemanticTree(spec, [])
    const state = baseState({ preset: 2 })
    const layout = computeDiagramLayout(tree, spec, state)
    const svg = renderSemanticDiagram(layout, spec, state)

    expect(svg).toContain('Self-Attention Mechanism (Expanded)')
    expect(svg).toContain('Query Projection')
    expect(svg).toContain('Key Projection')
    expect(svg).toContain('Value Projection')
    expect(svg).toContain('Output Projection')

    const p1Layout = computeDiagramLayout(tree, spec, baseState({ preset: 1 }))
    expect(layout.height).toBeGreaterThan(p1Layout.height)
  })

  it('supports Focus Mode on Attention subsystem', () => {
    const spec = parseConfig(qwenDenseFixture, 'qwen-test')
    const tree = buildSemanticTree(spec, [])
    const state = baseState({ preset: 2, focusedNodeId: 'layer_0_attention' })
    const layout = computeDiagramLayout(tree, spec, state)
    const svg = renderSemanticDiagram(layout, spec, state)

    expect(svg).toContain('Isolated Component View')
    expect(svg).toContain('Query Projection')
    expect(layout.width).toBe(900)
  })

  it('renders Preset 3 (Deep operations & computational dataflow edges)', () => {
    const spec = parseConfig(qwenDenseFixture, 'qwen-test')
    const tree = buildSemanticTree(spec, [])
    const state = baseState({ preset: 3 })
    const layout = computeDiagramLayout(tree, spec, state)
    const svg = renderSemanticDiagram(layout, spec, state)

    expect(layout.internalEdges).toBeDefined()
    expect(layout.internalEdges!.length).toBeGreaterThan(0)
    expect(svg).toContain('Scaled Dot-Product')
    expect(svg).toContain('Causal Mask + Softmax')
    expect(svg).toContain('Value Aggregation')
    expect(svg).toContain('Elementwise Product')
    expect(svg).toContain('SiLU Non-Linearity')
  })

  it('computes magnified side insets with projection rays and non-overlapping layout', () => {
    const spec = parseConfig(qwenDenseFixture, 'qwen-test')
    const tree = buildSemanticTree(spec, [])
    const state = baseState({ preset: 2 })
    const layout = computeDiagramLayout(tree, spec, state)

    expect(layout.magnifiedInsets).toBeDefined()
    expect(layout.magnifiedInsets!.length).toBe(2)

    const attnInset = layout.magnifiedInsets!.find(i => i.kind === 'attention')
    const ffnInset = layout.magnifiedInsets!.find(i => i.kind === 'ffn')
    expect(attnInset).toBeDefined()
    expect(ffnInset).toBeDefined()

    const qNode = attnInset!.children.find(c => c.kind === 'q_proj')
    const kNode = attnInset!.children.find(c => c.kind === 'k_proj')
    const vNode = attnInset!.children.find(c => c.kind === 'v_proj')
    // Q right edge must be strictly less than K left edge (zero horizontal overlap)
    expect(qNode!.rightX).toBeLessThan(kNode!.leftX)
    // K right edge must be strictly less than V left edge (zero horizontal overlap)
    expect(kNode!.rightX).toBeLessThan(vNode!.leftX)

    // SwiGLU Gate/Up -> Down edge gap must give clear vertical whitespace (>= 40px)
    const downNode = ffnInset!.children.find(c => c.kind === 'down_proj')!
    const gateNode = ffnInset!.children.find(c => c.kind === 'gate_proj')!
    expect(gateNode.topY - downNode.bottomY).toBeGreaterThanOrEqual(40)

    // SVG must render magnifying rays, translucent projection cone, and non-overlapping MAG pill
    const svg = renderSemanticDiagram(layout, spec, state)
    expect(svg).toContain('<polygon points=')
    expect(svg).toContain('class="leader"')
    expect(svg).toContain('class="inset-accent"')
    // Expanded FFN label must be offset left of the DETAIL ▶ pill rather than centered at cx=470
    expect(svg).toContain('DETAIL ▶')
    expect(svg).not.toMatch(/<text x="470"[^>]*>Feed forward<\/text>/)
    expect(layout.width).toBe(1600)
  })
})

describe('Accuracy Fixes: SafeTensors Annotation, Provenance, Tied Head, QK-Norm+RoPE, MLA, MoE, Norm & MLP Variants', () => {
  it('annotates unannotated SafeTensors in buildSemanticTree, separates verified vs estimated params, and respects tied lm_head', () => {
    const spec = parseConfig(qwen3Fixture, 'Qwen/Qwen3-0.6B')
    const rawTensors: TensorInfo[] = [
      makeRawTensor('model.embed_tokens.weight', [151936, 1024]),
      makeRawTensor('model.layers.0.self_attn.q_proj.weight', [2048, 1024]),
      makeRawTensor('model.layers.0.self_attn.q_norm.weight', [128]),
      makeRawTensor('model.layers.0.self_attn.k_norm.weight', [128]),
    ]

    const tree = buildSemanticTree(spec, rawTensors, 0)
    const emb = findNode(tree, 'embed_tokens')!
    const qProj = findNode(tree, 'layer_0_q_proj')!
    const kProj = findNode(tree, 'layer_0_k_proj')!
    const qkNorm = findNode(tree, 'layer_0_qk_norm')!
    const lmHead = findNode(tree, 'lm_head')!

    expect(emb.verified_params).toBe(151936 * 1024)
    expect(emb.param_source).toBe('safetensors')
    expect(emb.shape_str).toBe('[151936 × 1024]')

    expect(qProj.verified_params).toBe(2048 * 1024)
    expect(qProj.shape_str).toBe('[2048 × 1024]')
    expect(qProj.sublabel).toContain('1024 → 2048')

    // Unprovided k_proj has null verified_params and config_estimate param_source
    expect(kProj.verified_params).toBeNull()
    expect(kProj.estimated_params).toBe(1024 * (8 * 128))
    expect(kProj.param_source).toBe('config_estimate')

    expect(qkNorm.verified_params).toBe(256)
    // Tied lm_head must have 0 unique params, never h*v!
    expect(lmHead.params).toBe(0)
    expect(lmHead.verified_params).toBeNull()
    expect(lmHead.evidence).toContain('Tied with embed_tokens')
  })

  it('renders BOTH QK-Norm and RoPE sequentially in Qwen3 (Preset 2, 3, Focus) and omits QK-Norm in Qwen2.5', () => {
    const qwen3Spec = parseConfig(qwen3Fixture, 'Qwen/Qwen3-0.6B')
    const qwen3Tree = buildSemanticTree(qwen3Spec, [])

    for (const preset of [2, 3] as const) {
      const state = baseState({ preset })
      const layout = computeDiagramLayout(qwen3Tree, qwen3Spec, state)
      const attnInset = layout.magnifiedInsets!.find(i => i.kind === 'attention')!
      const qkNormLn = attnInset.children.find(c => c.kind === 'qk_norm')
      const ropeLn = attnInset.children.find(c => c.kind === 'rope_op')

      expect(qkNormLn).toBeDefined()
      expect(ropeLn).toBeDefined()
      // Data flows upward: Q, K -> QK-Norm -> RoPE, so RoPE sits above QK-Norm without overlap
      expect(ropeLn!.bottomY).toBeLessThan(qkNormLn!.topY)
      assertNoInsetOverlap(layout.magnifiedInsets!)
    }

    const focusLayout = computeDiagramLayout(qwen3Tree, qwen3Spec, baseState({ preset: 3, focusedNodeId: 'layer_0_attention' }))
    expect(focusLayout.allNodes.get('layer_0_qk_norm')).toBeDefined()
    expect(focusLayout.allNodes.get('layer_0_rope')).toBeDefined()

    const qwen25Spec = parseConfig(qwen25Fixture, 'Qwen/Qwen2.5-1.5B')
    const qwen25Tree = buildSemanticTree(qwen25Spec, [])
    const qwen25Layout = computeDiagramLayout(qwen25Tree, qwen25Spec, baseState({ preset: 3 }))
    expect(qwen25Layout.allNodes.get('layer_0_qk_norm')).toBeUndefined()
    expect(qwen25Layout.allNodes.get('layer_0_rope')).toBeDefined()
  })

  it('handles DeepSeek-V3 dense prefix layer 0 vs MoE layer 3, full 11-node MLA, MoE inset & legible router export CSS', () => {
    const spec = parseConfig(deepseekV3Fixture, 'deepseek-ai/DeepSeek-V3')

    // Layer 0 is dense (first_k_dense_replace: 3)
    const treeL0 = buildSemanticTree(spec, [], 0)
    expect(findNode(treeL0, 'layer_0_ffn')).toBeDefined()
    expect(findNode(treeL0, 'layer_0_moe')).toBeUndefined()
    const svgL0 = renderSemanticDiagram(computeDiagramLayout(treeL0, spec, baseState({ preset: 1, selectedLayer: 0 })), spec, baseState({ preset: 1, selectedLayer: 0 }))
    expect(svgL0).toContain('Feed forward')
    expect(svgL0).not.toContain('MoE Gating Router')

    // Layer 3 is MoE with shared experts + full MLA
    const mlaTensors: TensorInfo[] = [
      makeRawTensor('model.layers.3.self_attn.q_a_proj.weight', [1536, 7168]),
      makeRawTensor('model.layers.3.self_attn.q_a_layernorm.weight', [1536]),
      makeRawTensor('model.layers.3.self_attn.q_b_proj.weight', [24576, 1536]),
      makeRawTensor('model.layers.3.self_attn.kv_a_proj_with_mqa.weight', [576, 7168]),
      makeRawTensor('model.layers.3.self_attn.kv_a_layernorm.weight', [512]),
      makeRawTensor('model.layers.3.self_attn.kv_b_proj.weight', [32768, 512]),
      makeRawTensor('model.layers.3.self_attn.o_proj.weight', [7168, 16384]),
      makeRawTensor('model.layers.3.mlp.gate.weight', [256, 7168]),
      makeRawTensor('model.layers.3.mlp.shared_experts.gate_proj.weight', [2048, 7168]),
    ]
    const treeL3 = buildSemanticTree(spec, mlaTensors, 3)
    expect(findNode(treeL3, 'layer_3_moe')).toBeDefined()
    expect(findNode(treeL3, 'layer_3_shared_experts')).toBeDefined()

    // Full MLA nodes verified
    const expectedMlaIds = [
      'layer_3_qa',
      'layer_3_qa_norm',
      'layer_3_qb',
      'layer_3_kva',
      'layer_3_kva_norm',
      'layer_3_kvb',
      'layer_3_decoupled_rope',
      'layer_3_attn_scores',
      'layer_3_softmax',
      'layer_3_attn_ctx',
      'layer_3_o_proj',
    ]
    for (const id of expectedMlaIds) {
      expect(findNode(treeL3, id)).toBeDefined()
    }
    expect(findNode(treeL3, 'layer_3_qb')!.out_dim).toBe(128 * (128 + 64))
    expect(findNode(treeL3, 'layer_3_kvb')!.out_dim).toBe(128 * (128 + 128))
    expect(findNode(treeL3, 'layer_3_o_proj')!.in_dim).toBe(128 * 128)
    expect(findNode(treeL3, 'layer_3_qa_norm')!.verified_params).toBe(1536)
    expect(findNode(treeL3, 'layer_3_kva_norm')!.verified_params).toBe(512)

    // Preset 1 MoE inset + unified spine arrows + non-interactive legible .router CSS
    const p1State = baseState({ preset: 1, selectedLayer: 3 })
    const p1Layout = computeDiagramLayout(treeL3, spec, p1State)
    const p1ExportSvg = renderSemanticDiagram(p1Layout, spec, p1State, { interactive: false })
    expect(p1ExportSvg).toContain('MoE: 256 Experts (Top-8)')
    expect(p1ExportSvg).toContain('MoE Gating Router')
    expect(p1ExportSvg).toContain('+ 1 Shared Expert (Always Active)')
    // Router fill must NOT be #ffffff in non-interactive stylesheet
    expect(p1ExportSvg).toContain('.router { fill: #5e5e5e;')

    // Preset 2, 3, Focus on MLA
    for (const preset of [2, 3] as const) {
      const l = computeDiagramLayout(treeL3, spec, baseState({ preset, selectedLayer: 3 }))
      assertNoInsetOverlap(l.magnifiedInsets!)
      const s = renderSemanticDiagram(l, spec, baseState({ preset, selectedLayer: 3 }))
      expect(s).toContain('q_a_proj')
      expect(s).toContain('o_proj')
    }
    const focusMla = computeDiagramLayout(treeL3, spec, baseState({ preset: 3, selectedLayer: 3, focusedNodeId: 'layer_3_attention' }))
    expect(focusMla.allNodes.get('layer_3_decoupled_rope')).toBeDefined()
    expect(focusMla.allNodes.get('layer_3_o_proj')).toBeDefined()
  })

  it('supports Gemma 3 4-norm sandwich, OLMo2 post-norm, GPT-2 learned pos + 2-layer MLP, and Phi-3 fused QKV/gate_up', () => {
    // OLMo2 post-norm
    const olmoSpec = parseConfig(olmo2Fixture, 'allenai/OLMo-2')
    const olmoTree = buildSemanticTree(olmoSpec, [])
    const olmoLayout = computeDiagramLayout(olmoTree, olmoSpec, baseState({ preset: 1 }))
    expect(olmoLayout.allNodes.get('layer_0_norm1')!.topY).toBeLessThan(olmoLayout.allNodes.get('layer_0_attention')!.topY)
    expect(olmoLayout.allNodes.get('layer_0_norm2')!.topY).toBeLessThan(olmoLayout.allNodes.get('layer_0_ffn')!.topY)

    // GPT-2 learned wpe + 2-layer MLP (NO gate_proj or Hadamard!)
    const gpt2Spec = parseConfig(gpt2Fixture, 'openai-community/gpt2')
    const gpt2Tree = buildSemanticTree(gpt2Spec, [])
    expect(findNode(gpt2Tree, 'pos_embedding')).toBeDefined()
    expect(findNode(gpt2Tree, 'layer_0_fc1')).toBeDefined()
    expect(findNode(gpt2Tree, 'layer_0_fc2')).toBeDefined()
    expect(findNode(gpt2Tree, 'layer_0_gate_proj')).toBeUndefined()
    expect(findNode(gpt2Tree, 'layer_0_hadamard')).toBeUndefined()
    const gpt2P3Layout = computeDiagramLayout(gpt2Tree, gpt2Spec, baseState({ preset: 3 }))
    assertNoInsetOverlap(gpt2P3Layout.magnifiedInsets!)
    const gpt2P3Svg = renderSemanticDiagram(gpt2P3Layout, gpt2Spec, baseState({ preset: 3 }))
    expect(gpt2P3Svg).toContain('Learned Pos Embed (wpe)')
    expect(gpt2P3Svg).not.toContain('Gate Projection')

    // Phi-3 fused qkv_proj + gate_up_proj
    const phi3Spec = parseConfig(phi3Fixture, 'microsoft/Phi-3-mini')
    const phi3Tensors = [
      makeRawTensor('model.layers.0.self_attn.qkv_proj.weight', [9216, 3072]),
      makeRawTensor('model.layers.0.mlp.gate_up_proj.weight', [16384, 3072]),
      makeRawTensor('model.layers.0.mlp.down_proj.weight', [3072, 8192]),
    ]
    const phi3Tree = buildSemanticTree(phi3Spec, phi3Tensors, 0)
    expect(findNode(phi3Tree, 'layer_0_qkv_proj')!.verified_params).toBe(9216 * 3072)
    expect(findNode(phi3Tree, 'layer_0_gate_up_fused')!.verified_params).toBe(16384 * 3072)
    const phi3Layout = computeDiagramLayout(phi3Tree, phi3Spec, baseState({ preset: 3 }))
    assertNoInsetOverlap(phi3Layout.magnifiedInsets!)
  })
})

describe('Pure Vision Encoders (ViT, SigLIP, DINOv2) across Presets 1/2/3 & Focus Mode', () => {
  it('renders ViT, SigLIP, and DINOv2-with-registers with Bidirectional attention and ZERO Causal/Masked labels', () => {
    for (const [name, fixture] of [
      ['google/vit-base-patch16-224', vitFixture],
      ['google/siglip-so400m-patch14-384', siglipFixture],
      ['facebook/dinov2-with-registers-large', dinov2RegFixture],
    ] as const) {
      const spec = parseConfig(fixture, name)
      expect(spec.modality).toBe('vision')
      expect(spec.vocab_size).toBeNull()

      const tree = buildSemanticTree(spec, [], 0, 0)
      expect(findNode(tree, 'image_input')).toBeDefined()
      expect(findNode(tree, 'vision_patch_embed')).toBeDefined()
      expect(findNode(tree, 'vision_head')).toBeDefined()
      expect(findNode(tree, 'lm_head')).toBeUndefined()

      for (const preset of [1, 2, 3] as const) {
        const state = baseState({ preset, selectedVisionLayer: 0 })
        const layout = computeDiagramLayout(tree, spec, state)
        const svg = renderSemanticDiagram(layout, spec, state)

        expect(svg).toContain('<svg')
        expect(svg).toContain('Bidirectional')
        expect(svg).not.toMatch(/causal|masked/i)
        expect(svg).not.toContain('Sample input text')
        expect(svg).not.toContain('Output logits')
        if (layout.magnifiedInsets) assertNoInsetOverlap(layout.magnifiedInsets)
      }

      const focusLayout = computeDiagramLayout(
        tree,
        spec,
        baseState({ preset: 3, focusedNodeId: 'vision_layer_0_attention' })
      )
      const focusSvg = renderSemanticDiagram(
        focusLayout,
        spec,
        baseState({ preset: 3, focusedNodeId: 'vision_layer_0_attention' })
      )
      expect(focusSvg).toContain('Isolated Component View')
      expect(focusSvg).toContain('Bidirectional Softmax')
      expect(focusSvg).not.toMatch(/causal|masked/i)
    }

    // DINOv2 specific: Register tokens + LayerScale
    const dinoSpec = parseConfig(dinov2RegFixture, 'dinov2-reg')
    const dinoTree = buildSemanticTree(dinoSpec, [])
    expect(findNode(dinoTree, 'vision_cls_reg')!.label).toContain('4 Registers')
    expect(findNode(dinoTree, 'vision_layer_0_ls1')).toBeDefined()
    expect(findNode(dinoTree, 'vision_layer_0_ls2')).toBeDefined()
  })
})

describe('Multimodal VLMs (Gemma 3, Qwen2.5-VL, Llama-3.2-Vision) across Presets 1/2/3 & Focus Mode', () => {
  it('renders Gemma 3 VLM with AvgPool2d projector, Prefix-Bidirectional mask, and 4-norm sandwich LLM', () => {
    const spec = parseConfig(gemma3VlmFixture, 'google/gemma-3-4b-it')
    const tree = buildSemanticTree(spec, [], 0, 0)

    expect(findNode(tree, 'vision_projector')!.label).toContain('AvgPool2d')
    expect(findNode(tree, 'mm_fusion')).toBeDefined()
    expect(findNode(tree, 'layer_0_norm1')).toBeDefined()
    expect(findNode(tree, 'layer_0_post_attn_norm')).toBeDefined()
    expect(findNode(tree, 'layer_0_norm2')).toBeDefined()
    expect(findNode(tree, 'layer_0_post_ffn_norm')).toBeDefined()
    expect(findNode(tree, 'layer_0_softmax')!.label).toContain('Prefix-Bidirectional')

    for (const preset of [1, 2, 3] as const) {
      const state = baseState({ preset })
      const layout = computeDiagramLayout(tree, spec, state)
      const svg = renderSemanticDiagram(layout, spec, state)
      expect(svg).toContain('Multimodal Token Fusion')
      expect(svg).toContain('Pre-Attn RMSNorm')
      expect(svg).toContain('Post-FFN RMSNorm')
      if (layout.magnifiedInsets) assertNoInsetOverlap(layout.magnifiedInsets)
    }
  })

  it('renders Qwen2.5-VL with Conv3d patch embed, 2x2 Spatial Merger, 3D M-RoPE, and stage-aware insets', () => {
    const spec = parseConfig(qwen25VlFixture, 'Qwen/Qwen2.5-VL-7B-Instruct')
    // Layer 7 is a full attention block in vision (fullatt_block_indexes: [7, 15, 23, 31]), layer 0 is windowed
    const treeWin = buildSemanticTree(spec, [], 0, 0)
    const treeFull = buildSemanticTree(spec, [], 0, 7)

    expect(findNode(treeWin, 'vision_patch_embed')!.label).toContain('Conv3d')
    expect(findNode(treeWin, 'vision_projector')!.label).toContain('2×2 Spatial Merger')
    expect(findNode(treeWin, 'layer_0_rope')!.label).toContain('3D M-RoPE')
    expect(findNode(treeWin, 'vision_layer_0_attention')!.label).toContain('Windowed')
    expect(findNode(treeFull, 'vision_layer_7_attention')!.label).toContain('Full Self-Attention')

    for (const preset of [1, 2, 3] as const) {
      const layout = computeDiagramLayout(treeWin, spec, baseState({ preset, activeStage: 'all' }))
      const svg = renderSemanticDiagram(layout, spec, baseState({ preset, activeStage: 'all' }))
      expect(svg).toContain('Spatial Merger')
      expect(svg).toContain('Multimodal Token Fusion')
      if (preset >= 2) {
        expect(layout.magnifiedInsets!.some(i => i.kind === 'projector')).toBe(true)
        expect(layout.magnifiedInsets!.some(i => i.kind === 'attention')).toBe(true)
        expect(layout.magnifiedInsets!.some(i => i.kind === 'vision_attention')).toBe(true)
        assertNoInsetOverlap(layout.magnifiedInsets!)
      }
    }

    // Stage-filtered Projector Focus Mode
    const projFocus = computeDiagramLayout(treeWin, spec, baseState({ preset: 3, focusedNodeId: 'vision_projector' }))
    const projSvg = renderSemanticDiagram(projFocus, spec, baseState({ preset: 3, focusedNodeId: 'vision_projector' }))
    expect(projSvg).toContain('Concat 2×2 Patches')
    expect(projSvg).toContain('Merger RMSNorm')
  })

  it('renders Llama-3.2-Vision (Mllama) with Local+Global vision tower and Cross-Attention layers + bus', () => {
    const spec = parseConfig(llama32VisionFixture, 'meta-llama/Llama-3.2-11B-Vision-Instruct')

    // Layer 3 is a cross-attention layer
    const treeCross = buildSemanticTree(spec, [], 3, 0)
    expect(findNode(treeCross, 'vision_global_layers_container')).toBeDefined()
    expect(findNode(treeCross, 'mm_fusion')).toBeUndefined()
    expect(findNode(treeCross, 'layer_3_cross_attention')).toBeDefined()
    expect(findNode(treeCross, 'layer_3_cross_gate')).toBeDefined()
    expect(findNode(treeCross, 'layer_3_attention')).toBeUndefined()

    // Layer 0 is a standard self-attention layer
    const treeSelf = buildSemanticTree(spec, [], 0, 0)
    expect(findNode(treeSelf, 'layer_0_attention')).toBeDefined()
    expect(findNode(treeSelf, 'layer_0_cross_attention')).toBeUndefined()

    for (const preset of [1, 2, 3] as const) {
      const state = baseState({ preset, selectedLayer: 3 })
      const layout = computeDiagramLayout(treeCross, spec, state)
      const svg = renderSemanticDiagram(layout, spec, state)

      expect(svg).toContain('Cross-Attention')
      expect(svg).toContain('Cross-Attn Bus')
      expect(svg).toContain('Global Gated Vision')
      // Ensure Vision Outer Container and LLM Outer Container do NOT overlap horizontally
      expect(layout.visionOuterContainer!.x + layout.visionOuterContainer!.w).toBeLessThan(layout.outerContainer!.x)
      if (preset >= 2) {
        expect(layout.magnifiedInsets!.some(i => i.kind === 'cross_attention')).toBe(true)
        assertNoInsetOverlap(layout.magnifiedInsets!)
      }
    }

    const crossFocus = computeDiagramLayout(
      treeCross,
      spec,
      baseState({ preset: 3, selectedLayer: 3, focusedNodeId: 'layer_3_cross_attention' })
    )
    const crossFocusSvg = renderSemanticDiagram(
      crossFocus,
      spec,
      baseState({ preset: 3, selectedLayer: 3, focusedNodeId: 'layer_3_cross_attention' })
    )
    expect(crossFocusSvg).toContain('Isolated Component View')
    expect(crossFocusSvg).toContain('Cross-Attention Softmax (Full Vision)')
    expect(crossFocusSvg).toContain('tanh(cross_attn_attn_gate)')
  })

  it('renders Mistral3 pixtral_patch_merger norm, merging_layer, linear_1, and linear_2 without overlap', () => {
    const spec = parseConfig({
      architectures: ['Mistral3ForConditionalGeneration'],
      model_type: 'mistral3',
      spatial_merge_size: 2,
      vision_config: {
        model_type: 'pixtral',
        hidden_size: 1024,
        num_hidden_layers: 24,
        num_attention_heads: 16,
        image_size: 1540,
        patch_size: 14,
      },
      text_config: {
        model_type: 'mistral',
        hidden_size: 5120,
        num_hidden_layers: 40,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        intermediate_size: 14336,
        vocab_size: 131072,
      },
    }, 'mistralai/Mistral-Small-3.1-24B-Instruct-2503')

    const tensors = [
      makeRawTensor('multi_modal_projector.norm.weight', [1024]),
      makeRawTensor('multi_modal_projector.patch_merger.merging_layer.weight', [1024, 4096]),
      makeRawTensor('multi_modal_projector.linear_1.weight', [5120, 1024]),
      makeRawTensor('multi_modal_projector.linear_2.weight', [5120, 5120]),
    ]
    const tree = buildSemanticTree(spec, tensors, 0, 0)
    const proj = findNode(tree, 'vision_projector')!
    const childIds = (proj.children ?? []).map(c => c.id)
    expect(childIds).toEqual([
      'proj_norm',
      'proj_spatial_merge',
      'proj_linear',
      'proj_fc1',
      'proj_act',
      'proj_fc2',
    ])
    expect(findNode(proj, 'proj_norm')!.verified_params).toBe(1024)
    expect(findNode(proj, 'proj_linear')!.verified_params).toBe(1024 * 4096)
    expect(findNode(proj, 'proj_fc1')!.verified_params).toBe(5120 * 1024)
    expect(findNode(proj, 'proj_fc2')!.verified_params).toBe(5120 * 5120)

    const layout = computeDiagramLayout(tree, spec, baseState({ preset: 3, activeStage: 'projector' }))
    const svg = renderSemanticDiagram(layout, spec, baseState({ preset: 3, activeStage: 'projector' }))
    expect(svg).toContain('Projector RMSNorm')
    expect(svg).toContain('Projector Linear 1')
    expect(svg).toContain('Projector Linear 2')
    if (layout.magnifiedInsets) assertNoInsetOverlap(layout.magnifiedInsets)
  })

  it('distinguishes Gemma 3 global vs sliding layers when sliding_window_pattern is specified', () => {
    const gemmaTextSpec = parseConfig({
      architectures: ['Gemma3ForCausalLM'],
      model_type: 'gemma3_text',
      hidden_size: 2560,
      num_hidden_layers: 12,
      num_attention_heads: 8,
      num_key_value_heads: 4,
      head_dim: 256,
      intermediate_size: 10240,
      vocab_size: 262208,
      sliding_window: 1024,
      sliding_window_pattern: 6,
    }, 'google/gemma-3-4b-pt-text')

    const slidingTree = buildSemanticTree(gemmaTextSpec, [], 0, 0)
    const globalTree = buildSemanticTree(gemmaTextSpec, [], 5, 0)
    expect(findNode(slidingTree, 'layer_0_attention')!.sublabel).toContain('Sliding 1024')
    expect(findNode(slidingTree, 'layer_0_softmax')!.label).toContain('Sliding Window Causal')
    expect(findNode(globalTree, 'layer_5_attention')!.sublabel).toContain('Full Global')
    expect(findNode(globalTree, 'layer_5_softmax')!.label).toBe('Causal Mask + Softmax')

    // 2D SVG includes norm-mode & hybrid recipe callouts + pill sublabels
    const layout = computeDiagramLayout(slidingTree, gemmaTextSpec, baseState({ preset: 2 }))
    const svg = renderSemanticDiagram(layout, gemmaTextSpec, baseState({ preset: 2 }))
    expect(svg).toContain('4-Norm Sandwich')
    expect(svg).toContain('Hybrid Sliding/Full')
    expect(svg).toContain('Sliding')
    expect(svg).toContain('W=1024')
    expect(svg).toContain('class="brace"')
    expect(svg).toContain('pill-norm')
    expect(svg).toContain('pill-attn-core')
    expect(svg).toContain('pill-act')
  })

  it('renders MoE active-vs-total summary and routes VLM left-tower insets cleanly around the text tower', () => {
    const moeSpec = parseConfig({
      architectures: ['MixtralForCausalLM'],
      model_type: 'mixtral',
      hidden_size: 4096,
      num_hidden_layers: 32,
      num_attention_heads: 32,
      num_key_value_heads: 8,
      intermediate_size: 14336,
      num_local_experts: 8,
      num_experts_per_tok: 2,
      vocab_size: 32000,
    }, 'mistralai/Mixtral-8x7B-v0.1')
    const moeTree = buildSemanticTree(moeSpec, [], 0, 0)
    const moeLayout = computeDiagramLayout(moeTree, moeSpec, baseState({ preset: 1 }))
    const moeSvg = renderSemanticDiagram(moeLayout, moeSpec, baseState({ preset: 1 }))
    expect(moeSvg).toContain('MoE: 8 Experts (Top-2)')
    expect(moeSvg).toContain('routed')
    expect(moeSvg).toContain('class="brace"')

    const vlmSpec = parseConfig({
      architectures: ['Qwen2_5_VLForConditionalGeneration'],
      model_type: 'qwen2_5_vl',
      text_config: {
        hidden_size: 2048,
        num_hidden_layers: 36,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        intermediate_size: 11008,
        vocab_size: 151936,
      },
      vision_config: {
        hidden_size: 1280,
        depth: 32,
        num_heads: 16,
        intermediate_size: 3420,
        patch_size: 14,
      },
    }, 'Qwen/Qwen2.5-VL-3B-Instruct')
    const vlmTree = buildSemanticTree(vlmSpec, [], 0, 0)
    const vlmLayout = computeDiagramLayout(vlmTree, vlmSpec, baseState({ preset: 2, activeStage: 'vision' }))
    const vlmSvg = renderSemanticDiagram(vlmLayout, vlmSpec, baseState({ preset: 2, activeStage: 'vision' }))
    expect(vlmSvg).toContain('<circle cx=')
    expect(vlmSvg).not.toContain('Self-\n')
  })
})

it('keeps token lookup separate from the incoming Qwen 4 residual stream', () => {
  const spec = parseConfig(qwen4, 'Qwen/Qwen4-35B-A3B')
  const shard = makeRawTensor('model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight', [1250028, 128])
  const tree = buildSemanticTree(spec, [shard], 1)
  const layout = computeDiagramLayout(tree, spec, baseState({ preset: 3, selectedLayer: 1 }))
  expect(layout.allNodes.get('layer_1_ngram_table')).toMatchObject({
    estimated_params: 20480458752, verified_params: null, tensors: [{ name: shard.name }],
  })
  const inputs = layout.spineEdges?.filter(e => e.toId === 'layer_1_ple_update').map(e => e.fromId)
  expect(inputs).toEqual(expect.arrayContaining(['layer_1_ngram_table', 'mm_fusion']))
})
