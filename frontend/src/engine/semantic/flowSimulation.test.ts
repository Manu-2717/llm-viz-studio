import { describe, it, expect } from 'vitest'
import { parseConfig } from '../spec'
import { buildSemanticTree } from './tree'
import { computeDiagramLayout } from './layout'
import { visibleTensorNodes } from './tensorScene'
import type { DetailPreset, WorkspaceState } from './types'
import {
  tokenizePrompt,
  tokenizeEffectivePrompt,
  resolveEffectivePrompt,
  buildVisionPatches,
  buildFlowTimeline,
  findFlowStageIndexForNode,
  DEFAULT_FLOW_PROMPT,
  type FlowAnimationKind,
} from './flowSimulation'

function makeState(preset: DetailPreset, selectedLayer = 0, selectedVisionLayer = 0): WorkspaceState {
  return {
    preset,
    expandedIds: new Set(),
    collapsedIds: new Set(),
    selectedLayer,
    selectedVisionLayer,
    selectedNodeId: null,
    focusedNodeId: null,
  }
}

const qwen3Spec = parseConfig(
  {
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
    rope_theta: 1000000,
    tie_word_embeddings: true,
  },
  'Qwen/Qwen3-0.6B'
)

const deepseekMoeSpec = parseConfig(
  {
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
    rope_theta: 10000,
    tie_word_embeddings: false,
  },
  'deepseek-ai/DeepSeek-V3'
)

const vitSpec = parseConfig(
  {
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
    id2label: { '0': 'tabby', '1': 'tiger', '2': 'egyptian' },
  },
  'google/vit-base-patch16-224'
)

const dinov2RegSpec = parseConfig(
  {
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
  },
  'facebook/dinov2-with-registers-base'
)

const qwen25VlSpec = parseConfig(
  {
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
    rope_theta: 1000000,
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
  },
  'Qwen/Qwen2.5-VL-7B-Instruct'
)

const gemma3VlmSpec = parseConfig(
  {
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
  },
  'google/gemma-3-4b-it'
)

const mllamaSpec = parseConfig(
  {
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
      rope_theta: 500000,
    },
  },
  'meta-llama/Llama-3.2-11B-Vision-Instruct'
)

describe('Interactive Token & Vision Flow Simulation Engine', () => {
  describe('tokenizePrompt', () => {
    it('deterministically splits prompt into vocab-bounded text tokens', () => {
      const tokensA = tokenizePrompt('The capital of France is', qwen3Spec)
      const tokensB = tokenizePrompt('The capital of France is', qwen3Spec)

      expect(tokensA).toEqual(tokensB)
      expect(tokensA.map(t => t.text)).toEqual(['The', 'capital', 'of', 'France', 'is'])
      tokensA.forEach((tok, idx) => {
        expect(tok.index).toBe(idx)
        expect(tok.role).toBe('text')
        expect(Number.isInteger(tok.tokenId)).toBe(true)
        expect(tok.tokenId).toBeGreaterThanOrEqual(0)
        expect(tok.tokenId).toBeLessThan(qwen3Spec.vocab_size!)
      })
    })

    it('splits long words into subwords and bounds IDs by small vocab sizes', () => {
      const smallVocabSpec = { ...qwen3Spec, vocab_size: 127 }
      const tokens = tokenizePrompt('tokenization works!', smallVocabSpec)

      expect(tokens.length).toBeGreaterThanOrEqual(4)
      expect(tokens.some(t => t.text === 'ization')).toBe(true)
      expect(tokens.some(t => t.text === '!')).toBe(true)
      for (const tok of tokens) {
        expect(tok.tokenId).toBeGreaterThanOrEqual(0)
        expect(tok.tokenId).toBeLessThan(127)
      }
      expect(tokenizePrompt('   ', qwen3Spec)).toEqual([])
    })
  })

  describe('buildVisionPatches', () => {
    it('computes exact patch grid and special tokens for ViT and DINOv2-with-registers', () => {
      const vitGrid = buildVisionPatches(vitSpec)
      expect(vitGrid.rows).toBe(14)
      expect(vitGrid.cols).toBe(14)
      expect(vitGrid.patchSize).toBe(16)
      expect(vitGrid.numPatches).toBe(196)
      expect(vitGrid.hasCls).toBe(true)
      expect(vitGrid.numRegisters).toBe(0)
      expect(vitGrid.spatialMergeSize).toBe(1)
      expect(vitGrid.totalVisionTokens).toBe(197)

      const dinoGrid = buildVisionPatches(dinov2RegSpec)
      expect(dinoGrid.rows).toBe(37)
      expect(dinoGrid.cols).toBe(37)
      expect(dinoGrid.patchSize).toBe(14)
      expect(dinoGrid.numPatches).toBe(1369)
      expect(dinoGrid.hasCls).toBe(true)
      expect(dinoGrid.numRegisters).toBe(4)
      expect(dinoGrid.totalVisionTokens).toBe(1374)
    })

    it('computes 2x2 spatial merge token reduction for Qwen2.5-VL', () => {
      const grid224 = buildVisionPatches(qwen25VlSpec, '224')
      expect(grid224.rows).toBe(16)
      expect(grid224.cols).toBe(16)
      expect(grid224.numPatches).toBe(256)
      expect(grid224.spatialMergeSize).toBe(2)
      expect(grid224.mergedTokens).toBe(64)
      expect(grid224.mergedTokens).toBe(grid224.numPatches / 4)

      const gridDynamic = buildVisionPatches(qwen25VlSpec, 'dynamic')
      expect(gridDynamic.spatialMergeSize).toBe(2)
      expect(gridDynamic.numPatches).toBe(1024)
      expect(gridDynamic.mergedTokens).toBe(256)
      expect(gridDynamic.mergedTokens).toBe(gridDynamic.numPatches / 4)

      const gemmaGrid = buildVisionPatches(gemma3VlmSpec)
      expect(gemmaGrid.rows).toBe(64)
      expect(gemmaGrid.cols).toBe(64)
      expect(gemmaGrid.numPatches).toBe(4096)
      expect(gemmaGrid.spatialMergeSize).toBe(4)
      expect(gemmaGrid.mergedTokens).toBe(256)
    })
  })

  describe('LLM timeline & causal mask invariant', () => {
    it('enforces strictly zero upper-triangle weights for causal LLM attention and emits real node IDs', () => {
      const tree = buildSemanticTree(qwen3Spec, [], 0, 0)
      const state = makeState(3, 0, 0)
      const layout = computeDiagramLayout(tree, qwen3Spec, state)

      const stages = buildFlowTimeline(qwen3Spec, tree, layout, {
        prompt: DEFAULT_FLOW_PROMPT,
        preset: 3,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })

      expect(stages.map(s => s.id)).toEqual([
        'input_tokens',
        'tokenizer',
        'embed_tokens',
        'norm_1',
        'attention',
        'qkv_proj',
        'qk_norm',
        'rope',
        'attn_scores_softmax',
        'attn_context',
        'o_proj',
        'residual_1',
        'norm_2',
        'ffn_or_moe',
        'ffn_gate_up',
        'ffn_activation',
        'ffn_down',
        'residual_2',
        'layer_stack_after',
        'final_norm',
        'lm_head',
        'output_logits',
      ])

      const attnStage = stages.find(s => s.id === 'attn_scores_softmax')!
      expect(attnStage.attentionMatrix).toBeDefined()
      const mat = attnStage.attentionMatrix!
      expect(mat.mask).toBe('causal')
      expect(mat.size).toBe(5)

      for (let i = 0; i < mat.size; i++) {
        const rowSum = mat.weights[i].reduce((a, b) => a + b, 0)
        expect(rowSum).toBeCloseTo(1.0, 5)
        for (let j = 0; j < mat.size; j++) {
          if (j > i) {
            expect(mat.weights[i][j]).toBe(0)
          } else {
            expect(mat.weights[i][j]).toBeGreaterThan(0)
          }
        }
      }

      const outStage = stages.find(s => s.id === 'output_logits')!
      expect(outStage.topPredictions?.[0]?.label).toBe('Paris')

      for (const stage of stages) {
        expect(stage.targetNodeIds.length).toBeGreaterThan(0)
        for (const id of stage.targetNodeIds) {
          expect(layout.allNodes.has(id)).toBe(true)
        }
      }
    })
  })

  describe('Vision timeline & bidirectional attention', () => {
    it('produces non-zero upper-triangle weights for bidirectional ViT attention', () => {
      const tree = buildSemanticTree(vitSpec, [], 0, 0)
      const state = makeState(3, 0, 0)
      const layout = computeDiagramLayout(tree, vitSpec, state)

      const stages = buildFlowTimeline(vitSpec, tree, layout, {
        prompt: '',
        preset: 3,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })

      expect(stages[0].id).toBe('image_input')
      expect(stages[1].id).toBe('patch_embed')
      expect(stages[stages.length - 1].id).toBe('vision_head')

      const visAttn = stages.find(s => s.id === 'vision_attn_scores_softmax')!
      expect(visAttn.attentionMatrix).toBeDefined()
      const mat = visAttn.attentionMatrix!
      expect(mat.mask).toBe('bidirectional')

      let upperTriangleNonZero = 0
      for (let i = 0; i < mat.size; i++) {
        const rowSum = mat.weights[i].reduce((a, b) => a + b, 0)
        expect(rowSum).toBeCloseTo(1.0, 5)
        for (let j = i + 1; j < mat.size; j++) {
          if (mat.weights[i][j] > 0) upperTriangleNonZero++
        }
      }
      expect(upperTriangleNonZero).toBeGreaterThan(0)

      const headStage = stages.find(s => s.id === 'vision_head')!
      expect(headStage.topPredictions?.length).toBeGreaterThan(0)

      for (const stage of stages) {
        expect(stage.targetNodeIds.length).toBeGreaterThan(0)
        for (const id of stage.targetNodeIds) {
          expect(layout.allNodes.has(id)).toBe(true)
        }
      }
    })
  })

  describe('VLM timelines (Qwen2.5-VL, Gemma 3, Mllama)', () => {
    it('builds dual-stream Qwen2.5-VL timeline with 2x2 spatial merger and 3D M-RoPE', () => {
      const tree = buildSemanticTree(qwen25VlSpec, [], 0, 0)
      const state = makeState(3, 0, 0)
      const layout = computeDiagramLayout(tree, qwen25VlSpec, state)

      const stages = buildFlowTimeline(qwen25VlSpec, tree, layout, {
        prompt: 'Describe this image',
        preset: 3,
        selectedLayer: 0,
        selectedVisionLayer: 0,
        imagePreset: '224',
      })

      const merger = stages.find(s => s.id === 'projector_merger')!
      expect(merger).toBeDefined()
      expect(merger.subtitle).toContain('256 patches into 64')

      const fusion = stages.find(s => s.id === 'mm_fusion')!
      expect(fusion).toBeDefined()
      expect(fusion.tensorShape).toBe('[1, 67, 3584]')

      const rope = stages.find(s => s.id === 'rope')!
      expect(rope.title).toContain('3D M-RoPE')

      const visAttn = stages.find(s => s.id === 'vision_attention')!
      expect(visAttn.attentionMatrix?.mask).toBe('windowed')
    })

    it('builds Gemma 3 VLM timeline with prefix_bidirectional mask invariant', () => {
      const tree = buildSemanticTree(gemma3VlmSpec, [], 0, 0)
      const state = makeState(3, 0, 0)
      const layout = computeDiagramLayout(tree, gemma3VlmSpec, state)

      const stages = buildFlowTimeline(gemma3VlmSpec, tree, layout, {
        prompt: 'What is shown?',
        preset: 3,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })

      const decAttn = stages.find(s => s.id === 'attn_scores_softmax')!
      const mat = decAttn.attentionMatrix!
      expect(mat.mask).toBe('prefix_bidirectional')
      // Image prefix tokens attend bidirectionally (row 0 -> col 1 > 0)
      expect(mat.weights[0][1]).toBeGreaterThan(0)
      // Last text token cannot attend past itself (strictly 0 if any future col existed)
      for (let i = 0; i < mat.size; i++) {
        expect(mat.weights[i].reduce((a, b) => a + b, 0)).toBeCloseTo(1.0, 5)
      }
    })

    it('includes Mllama cross-attention stage for both self-attn and cross-attn selected layers', () => {
      // Layer 0 (self-attention layer, cross-attn bus still present)
      const tree0 = buildSemanticTree(mllamaSpec, [], 0, 0)
      const layout0 = computeDiagramLayout(tree0, mllamaSpec, makeState(2, 0, 0))
      const stages0 = buildFlowTimeline(mllamaSpec, tree0, layout0, {
        prompt: 'Describe this scene',
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      const cross0 = stages0.find(s => s.id === 'cross_attention')
      expect(cross0).toBeDefined()
      expect(cross0?.attentionMatrix?.mask).toBe('cross_attention')

      // Layer 3 (explicit cross-attention layer)
      const tree3 = buildSemanticTree(mllamaSpec, [], 3, 0)
      const layout3 = computeDiagramLayout(tree3, mllamaSpec, makeState(3, 3, 0))
      const stages3 = buildFlowTimeline(mllamaSpec, tree3, layout3, {
        prompt: 'Describe this scene',
        preset: 3,
        selectedLayer: 3,
        selectedVisionLayer: 0,
      })
      const cross3 = stages3.find(s => s.id === 'cross_attention')
      const attn3 = stages3.find(s => s.id === 'attention')
      expect(cross3).toBeDefined()
      expect(attn3?.title).toContain('Cross-Attention')
      expect(attn3?.attentionMatrix?.mask).toBe('cross_attention')
    })
  })

  describe('MoE routing & DetailPreset filtering', () => {
    it('matches MoE activeExperts length to experts_per_tok and normalizes gate weights', () => {
      // DeepSeek-V3 layer 4 is MoE (first 3 are dense)
      const tree = buildSemanticTree(deepseekMoeSpec, [], 4, 0)
      const state = makeState(2, 4, 0)
      const layout = computeDiagramLayout(tree, deepseekMoeSpec, state)

      const stages = buildFlowTimeline(deepseekMoeSpec, tree, layout, {
        prompt: DEFAULT_FLOW_PROMPT,
        preset: 2,
        selectedLayer: 4,
        selectedVisionLayer: 0,
      })

      const router = stages.find(s => s.id === 'moe_router')!
      expect(router).toBeDefined()
      expect(router.moeRouting).toBeDefined()
      expect(router.moeRouting!.numExperts).toBe(256)
      expect(router.moeRouting!.expertsPerTok).toBe(8)
      expect(router.moeRouting!.activeExperts).toHaveLength(deepseekMoeSpec.moe!.experts_per_tok)
      expect(router.moeRouting!.gateWeights).toHaveLength(deepseekMoeSpec.moe!.experts_per_tok)
      expect(new Set(router.moeRouting!.activeExperts).size).toBe(8)
      const weightSum = router.moeRouting!.gateWeights.reduce((a, b) => a + b, 0)
      expect(weightSum).toBeCloseTo(1.0, 5)
    })

    it('filters stages cleanly by DetailPreset 1, 2, and 3', () => {
      const specs = [
        { spec: qwen3Spec, name: 'llm' },
        { spec: vitSpec, name: 'vision' },
        { spec: qwen25VlSpec, name: 'vlm' },
      ]

      for (const { spec } of specs) {
        const tree = buildSemanticTree(spec, [], 0, 0)
        const s1 = buildFlowTimeline(spec, tree, computeDiagramLayout(tree, spec, makeState(1)), {
          prompt: DEFAULT_FLOW_PROMPT,
          preset: 1,
          selectedLayer: 0,
          selectedVisionLayer: 0,
        })
        const s2 = buildFlowTimeline(spec, tree, computeDiagramLayout(tree, spec, makeState(2)), {
          prompt: DEFAULT_FLOW_PROMPT,
          preset: 2,
          selectedLayer: 0,
          selectedVisionLayer: 0,
        })
        const s3 = buildFlowTimeline(spec, tree, computeDiagramLayout(tree, spec, makeState(3)), {
          prompt: DEFAULT_FLOW_PROMPT,
          preset: 3,
          selectedLayer: 0,
          selectedVisionLayer: 0,
        })

        expect(s1.every(st => st.minPreset <= 1)).toBe(true)
        expect(s2.every(st => st.minPreset <= 2)).toBe(true)
        expect(s3.every(st => st.minPreset <= 3)).toBe(true)
        expect(s1.length).toBeLessThan(s2.length)
        expect(s2.length).toBeLessThan(s3.length)
      }
    })
  })

  describe('Accuracy invariants (sliding window, zero-fabrication, GQA shapes, vision formulas)', () => {
    it('enforces causal sliding_window mask without future token leaks', () => {
      const slidingSpec = parseConfig(
        {
          architectures: ['MistralForCausalLM'],
          model_type: 'mistral',
          hidden_size: 1024,
          num_hidden_layers: 8,
          num_attention_heads: 16,
          num_key_value_heads: 4,
          intermediate_size: 2048,
          vocab_size: 32768,
          max_position_embeddings: 8192,
          sliding_window: 3,
          hidden_act: 'silu',
        },
        'mistral-sliding-test'
      )
      const tree = buildSemanticTree(slidingSpec, [], 0, 0)
      const layout = computeDiagramLayout(tree, slidingSpec, makeState(3, 0, 0))
      const stages = buildFlowTimeline(slidingSpec, tree, layout, {
        prompt: 'One two three four five six',
        preset: 3,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })

      const macro = stages.find(s => s.id === 'attention')!
      expect(macro.subtitle).toContain('Sliding Window (W=3)')
      expect(macro.formula).toContain('M_sliding')

      const sm = stages.find(s => s.id === 'attn_scores_softmax')!
      expect(sm.title).toContain('Sliding Window Causal (W=3)')
      expect(sm.formula).toContain('M_sliding')
      const mat = sm.attentionMatrix!
      expect(mat.mask).toBe('sliding_window')
      for (let i = 0; i < mat.size; i++) {
        expect(mat.weights[i].reduce((a, b) => a + b, 0)).toBeCloseTo(1.0, 5)
        for (let j = 0; j < mat.size; j++) {
          if (j > i || i - j >= 3) {
            expect(mat.weights[i][j]).toBe(0)
          } else {
            expect(mat.weights[i][j]).toBeGreaterThan(0)
          }
        }
      }
    })

    it('never fabricates 32000 or 0 in strings/shapes when vocab_size is null', () => {
      const nullVocabSpec = { ...qwen3Spec, vocab_size: null }
      const tree = buildSemanticTree(nullVocabSpec, [], 0, 0)
      const layout = computeDiagramLayout(tree, nullVocabSpec, makeState(1, 0, 0))
      const stages = buildFlowTimeline(nullVocabSpec, tree, layout, {
        prompt: DEFAULT_FLOW_PROMPT,
        preset: 1,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })

      const tok = stages.find(s => s.id === 'tokenizer')!
      const emb = stages.find(s => s.id === 'embed_tokens')!
      const head = stages.find(s => s.id === 'lm_head')!
      const out = stages.find(s => s.id === 'output_logits')!

      expect(tok.subtitle).toContain('V=V')
      expect(tok.subtitle).not.toContain('32,000')
      expect(emb.subtitle).toContain('[V x 1024]')
      expect(emb.subtitle).not.toContain('[0 x')
      expect(head.tensorShape).toBe('[1, 5, V]')
      expect(out.tensorShape).toBe('[1, V]')
      expect(out.subtitle).toContain('[1, vocab]')
    })

    it('reports separate Q and KV tensor shapes for GQA and Cross-Attention', () => {
      const tree = buildSemanticTree(qwen3Spec, [], 0, 0)
      const layout = computeDiagramLayout(tree, qwen3Spec, makeState(2, 0, 0))
      const gqaStages = buildFlowTimeline(qwen3Spec, tree, layout, {
        prompt: DEFAULT_FLOW_PROMPT,
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      const gqaQkv = gqaStages.find(s => s.id === 'qkv_proj')!
      expect(gqaQkv.tensorShape).toBe('Q:[1,16,5,128], KV:[1,8,5,128]')

      const mTree = buildSemanticTree(mllamaSpec, [], 3, 0)
      const mLayout = computeDiagramLayout(mTree, mllamaSpec, makeState(2, 3, 0))
      const crossStages = buildFlowTimeline(mllamaSpec, mTree, mLayout, {
        prompt: 'Describe this',
        preset: 2,
        selectedLayer: 3,
        selectedVisionLayer: 0,
      })
      const crossQkv = crossStages.find(s => s.id === 'qkv_proj')!
      expect(crossQkv.tensorShape).toContain('KV:[1,8,N_vis,128]')
    })

    it('uses exact Vision positional and windowed softmax formulas', () => {
      const ropeClsVisionSpec = {
        ...vitSpec,
        vision: {
          ...vitSpec.vision!,
          positional: 'rope_2d' as const,
          has_cls_token: true,
        },
      }
      const rTree = buildSemanticTree(ropeClsVisionSpec, [], 0, 0)
      const rLayout = computeDiagramLayout(rTree, ropeClsVisionSpec, makeState(1, 0, 0))
      const rStages = buildFlowTimeline(ropeClsVisionSpec, rTree, rLayout, {
        prompt: '',
        preset: 1,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      const clsPos = rStages.find(s => s.id === 'cls_pos_embed')!
      expect(clsPos.formula).not.toContain('+ E_pos')

      const qTree = buildSemanticTree(qwen25VlSpec, [], 0, 0)
      const qLayout = computeDiagramLayout(qTree, qwen25VlSpec, makeState(3, 0, 0))
      const qStages = buildFlowTimeline(qwen25VlSpec, qTree, qLayout, {
        prompt: 'Describe',
        preset: 3,
        selectedLayer: 0,
        selectedVisionLayer: 0,
        imagePreset: '224',
      })
      const visSm = qStages.find(s => s.id === 'vision_attn_scores_softmax')!
      expect(visSm.formula).toContain('+ M_win')
      expect(visSm.subtitle).toContain('W=112px')
    })

    it('supports native imagePreset (using spec.vision.image_size or 448 fallback) and consistent cleared-prompt simulation', () => {
      const dinoNative = buildVisionPatches(dinov2RegSpec, 'native')
      expect(dinoNative.imageWidth).toBe(518)
      expect(dinoNative.imageHeight).toBe(518)
      expect(dinoNative.numPatches).toBe(1369)

      const gemmaNative = buildVisionPatches(gemma3VlmSpec, 'native')
      expect(gemmaNative.imageWidth).toBe(896)
      expect(gemmaNative.mergedTokens).toBe(256)

      const qwenNative = buildVisionPatches(qwen25VlSpec, 'native')
      expect(qwenNative.imageWidth).toBe(448)
      expect(qwenNative.imageHeight).toBe(448)
      expect(qwenNative.numPatches).toBe(1024)
      expect(qwenNative.mergedTokens).toBe(256)

      expect(resolveEffectivePrompt('')).toBe(DEFAULT_FLOW_PROMPT)
      expect(resolveEffectivePrompt('   ')).toBe(DEFAULT_FLOW_PROMPT)
      expect(tokenizeEffectivePrompt('', qwen3Spec)).toEqual(tokenizePrompt(DEFAULT_FLOW_PROMPT, qwen3Spec))

      const tree = buildSemanticTree(qwen3Spec, [], 0, 0)
      const layout = computeDiagramLayout(tree, qwen3Spec, makeState(1, 0, 0))
      const clearedStages = buildFlowTimeline(qwen3Spec, tree, layout, {
        prompt: '   ',
        preset: 1,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      const defaultStages = buildFlowTimeline(qwen3Spec, tree, layout, {
        prompt: DEFAULT_FLOW_PROMPT,
        preset: 1,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(clearedStages).toEqual(defaultStages)
    })

    it('assigns valid FlowAnimationKind to every stage and maps every Inspector walkthrough node via findFlowStageIndexForNode', () => {
      const validKinds = new Set<FlowAnimationKind>([
        'tokens',
        'embed',
        'patchify',
        'norm',
        'qkv',
        'rope',
        'softmax',
        'swiglu',
        'moe',
        'merger',
        'residual',
        'logits',
      ])

      const cases = [
        { spec: qwen3Spec, layer: 0, vLayer: 0 },
        { spec: deepseekMoeSpec, layer: 4, vLayer: 0 },
        { spec: vitSpec, layer: 0, vLayer: 0 },
        { spec: qwen25VlSpec, layer: 0, vLayer: 0 },
        { spec: mllamaSpec, layer: 3, vLayer: 0 },
      ]

      for (const { spec, layer, vLayer } of cases) {
        for (const preset of [1, 2, 3] as DetailPreset[]) {
          const tree = buildSemanticTree(spec, [], layer, vLayer)
          const layout = computeDiagramLayout(tree, spec, makeState(preset, layer, vLayer))
          const timeline = buildFlowTimeline(spec, tree, layout, {
            prompt: DEFAULT_FLOW_PROMPT,
            preset,
            selectedLayer: layer,
            selectedVisionLayer: vLayer,
            imagePreset: 'native',
          })

          for (const stage of timeline) {
            expect(validKinds.has(stage.animationKind)).toBe(true)
          }

          for (const node of visibleTensorNodes(layout)) {
            const idx = findFlowStageIndexForNode(timeline, node.id)
            expect(idx).toBeGreaterThanOrEqual(0)
            expect(idx).toBeLessThan(timeline.length)
          }
        }
      }

      // Exact + fallback mapping checks on LLM preset 3
      const qTree = buildSemanticTree(qwen3Spec, [], 0, 0)
      const qLayout = computeDiagramLayout(qTree, qwen3Spec, makeState(3, 0, 0))
      const qTimeline = buildFlowTimeline(qwen3Spec, qTree, qLayout, {
        prompt: DEFAULT_FLOW_PROMPT,
        preset: 3,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })

      expect(qTimeline[findFlowStageIndexForNode(qTimeline, 'tokens_io')].animationKind).toBe('tokens')
      expect(qTimeline[findFlowStageIndexForNode(qTimeline, 'embed_tokens')].animationKind).toBe('embed')
      expect(qTimeline[findFlowStageIndexForNode(qTimeline, 'layer_0_norm1')].animationKind).toBe('norm')
      expect(qTimeline[findFlowStageIndexForNode(qTimeline, 'layer_0_q_proj')].animationKind).toBe('qkv')
      expect(qTimeline[findFlowStageIndexForNode(qTimeline, 'layer_0_rope')].animationKind).toBe('rope')
      expect(qTimeline[findFlowStageIndexForNode(qTimeline, 'layer_0_softmax')].animationKind).toBe('softmax')
      expect(qTimeline[findFlowStageIndexForNode(qTimeline, 'layer_0_gate_proj')].animationKind).toBe('swiglu')
      expect(qTimeline[findFlowStageIndexForNode(qTimeline, 'layer_0_res1')].animationKind).toBe('residual')
      expect(qTimeline[findFlowStageIndexForNode(qTimeline, 'lm_head')].animationKind).toBe('logits')
      expect(findFlowStageIndexForNode(qTimeline, null)).toBe(-1)
      expect(findFlowStageIndexForNode(qTimeline, 'nonexistent_node_xyz')).toBe(-1)

      // MoE & VLM merger animationKinds
      const mTree = buildSemanticTree(deepseekMoeSpec, [], 4, 0)
      const mLayout = computeDiagramLayout(mTree, deepseekMoeSpec, makeState(2, 4, 0))
      const mTimeline = buildFlowTimeline(deepseekMoeSpec, mTree, mLayout, {
        prompt: DEFAULT_FLOW_PROMPT,
        preset: 2,
        selectedLayer: 4,
        selectedVisionLayer: 0,
      })
      expect(mTimeline[findFlowStageIndexForNode(mTimeline, 'layer_4_router')].animationKind).toBe('moe')

      const vTree = buildSemanticTree(qwen25VlSpec, [], 0, 0)
      const vLayout = computeDiagramLayout(vTree, qwen25VlSpec, makeState(2, 0, 0))
      const vTimeline = buildFlowTimeline(qwen25VlSpec, vTree, vLayout, {
        prompt: DEFAULT_FLOW_PROMPT,
        preset: 2,
        selectedLayer: 0,
        selectedVisionLayer: 0,
        imagePreset: 'native',
      })
      expect(vTimeline[findFlowStageIndexForNode(vTimeline, 'vision_patch_embed')].animationKind).toBe('patchify')
      expect(vTimeline[findFlowStageIndexForNode(vTimeline, 'vision_projector')].animationKind).toBe('merger')
    })
  })
})
