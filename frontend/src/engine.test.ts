import { describe, it, expect, afterEach, vi } from 'vitest'
import { parseConfig, isLayerMoe, verifySpecAgainstTensors, QK_NORM_MODEL_TYPES } from './engine/spec'
import { renderModel } from './engine/render/block'
import { mapTensor } from './graph/mapping'
import { buildGraph, buildHierarchy } from './graph/topology'
import { fetchShardHeader, fetchInventory, clearTensorCache, indexTensors } from './graph/tensors'
import { fetchArchSpec, fetchModelInventory, clearApiCache, HuggingFaceApiError, generateDiagramSvg } from './shared/api/api'
import { annotate } from './graph/mapping'
import type { TensorInfo } from './graph/types'
import qwen4Config from '../../tests/fixtures/qwen4_config.json'
import qwen3VlMoeConfig from '../../backend/tests/fixtures/qwen3_vl_moe.json'

// Sample Qwen fixture
const qwenFixture = {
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

const moeFixture = {
  architectures: ['Qwen3MoeForCausalLM'],
  model_type: 'qwen3_moe',
  hidden_size: 2048,
  num_hidden_layers: 28,
  num_attention_heads: 16,
  num_key_value_heads: 4,
  intermediate_size: 5632,
  num_experts: 64,
  num_experts_per_tok: 4,
  vocab_size: 151936,
  max_position_embeddings: 32768,
  hidden_act: 'silu',
}

describe('TypeScript engine validation', () => {
  afterEach(() => {
    clearApiCache()
    clearTensorCache()
    vi.restoreAllMocks()
  })

  it('parses dense config and estimates parameters', () => {
    const spec = parseConfig(qwenFixture, 'qwen-test')
    expect(spec.hidden_size).toBe(1024)
    expect(spec.num_layers).toBe(24)
    expect(spec.attention.kind).toBe('GQA')
    expect(spec.total_params).toBeGreaterThan(100_000_000)
    expect(spec.is_moe).toBe(false)
    expect(spec.modality).toBe('llm')
  })

  it('parses MoE config with active params < total params', () => {
    const spec = parseConfig(moeFixture, 'moe-test')
    expect(spec.moe).not.toBeNull()
    expect(spec.moe?.num_experts).toBe(64)
    expect(spec.total_params).toBeGreaterThan(spec.active_params)
  })

  it('parses Qwen3-VL-MoE config with backend-parity modality and estimates', () => {
    const spec = parseConfig(qwen3VlMoeConfig, 'qwen3-vl-moe')
    expect(spec.modality).toBe('vlm')
    expect(spec.num_layers).toBe(48)
    expect(spec.attention.qk_norm).toBe(true)
    expect(spec.vision?.num_layers).toBe(27)
    expect(spec.vision?.attention.qkv_fused).toBe(true)
    expect(spec.active_params).toBe(3_796_885_232)
    expect(spec.total_params).toBe(30_975_975_152)
    expect(spec.fusion).toMatchObject({
      strategy: 'token_concat',
      mrope_section: [24, 20, 20],
      image_token_index: 151655,
    })
  })

  it('renders colorful Raschka architecture diagram SVG', () => {
    const spec = parseConfig(qwenFixture, 'qwen-test')
    const svg = renderModel(spec)
    expect(svg).toContain('<svg')
    expect(svg).toContain('llmviz-studio-ff664f') // coral accent
    expect(svg).toContain('FeedForward')
  })

  it('maps tensor names to modules correctly', () => {
    expect(mapTensor('model.embed_tokens.weight')[1]).toBe('embedding')
    expect(mapTensor('model.layers.0.self_attn.q_proj.weight')[1]).toBe('q_proj')
    expect(mapTensor('model.layers.3.mlp.experts.17.gate_proj.weight')[1]).toBe('moe_expert_gate')
    expect(mapTensor('lm_head.weight')[1]).toBe('lm_head')
  })

  it('builds canonical graph structure across levels', () => {
    const spec = parseConfig(qwenFixture, 'qwen-test')
    // Level 0: Whole Model
    const g0 = buildGraph('qwen-test', spec, [], false, 'config only', null, 0)
    expect(g0.metadata_source).toBe('config_only')
    const nodeIds0 = g0.nodes.map(n => n.id)
    expect(nodeIds0).toContain('embed')
    expect(nodeIds0).toContain('layers_all')
    expect(nodeIds0).toContain('final_norm')
    expect(nodeIds0).toContain('lm_head')
    expect(nodeIds0).toContain('out_logits')
    // Zero fabrication: config-only nodes must NOT claim verified params
    expect(g0.verified_params).toBeNull()
    expect(g0.nodes.find(n => n.id === 'embed')?.params).toBeNull()

    // Level 1: Layer Overview
    const g1 = buildGraph('qwen-test', spec, [], false, null, 0, 1)
    const nodeIds1 = g1.nodes.map(n => n.id)
    expect(nodeIds1).toContain('l0_norm1')
    expect(nodeIds1).toContain('l0_attn')
    expect(nodeIds1).toContain('l0_res1')
    expect(nodeIds1).toContain('l0_norm2')
    expect(nodeIds1).toContain('l0_ffn')
    expect(nodeIds1).toContain('l0_res2')

    // Level 2: Module Internals
    const g2 = buildGraph('qwen-test', spec, [], false, null, 0, 2)
    const nodeIds2 = g2.nodes.map(n => n.id)
    expect(nodeIds2).toContain('l0_q_proj')
    expect(nodeIds2).toContain('l0_rope_q')
    expect(nodeIds2).toContain('l0_attn_scores')
    expect(nodeIds2).toContain('l0_softmax')
    expect(nodeIds2).toContain('l0_gate_proj')
    expect(nodeIds2).toContain('l0_silu')
    expect(nodeIds2).toContain('l0_hadamard')
    expect(nodeIds2).toContain('l0_down_proj')
  })

  it('fixes LLM spec accuracy bugs (QK-Norm, tie_word_embeddings, norms, bias, MoE, MLA, KV-cache)', () => {
    // 1. Qwen2.5 does NOT have QK-Norm
    expect(QK_NORM_MODEL_TYPES.has('qwen2_5')).toBe(false)
    expect(QK_NORM_MODEL_TYPES.has('qwen2.5')).toBe(false)
    const qwen25 = parseConfig({ ...qwenFixture, model_type: 'qwen2_5' }, 'qwen2.5')
    expect(qwen25.attention.qk_norm).toBe(false)
    // Qwen2 biases Q/K/V only, NOT o_proj
    expect(qwen25.attention.attention_bias).toBe(true)
    expect(qwen25.attention.o_proj_bias).toBe(false)
    // tie_word_embeddings defaults to true when omitted
    expect(qwen25.tied_embeddings).toBe(true)

    // 2. OLMo2 uses post-norm and full-proj QK-norm [num_heads * head_dim]
    const olmo2 = parseConfig({
      model_type: 'olmo2',
      hidden_size: 4096,
      num_hidden_layers: 32,
      num_attention_heads: 32,
      num_key_value_heads: 32,
      intermediate_size: 11008,
      vocab_size: 100352,
      tie_word_embeddings: false,
      rope_theta: 500000,
    }, 'olmo2')
    expect(olmo2.norm_mode).toBe('post')
    expect(olmo2.attention.qk_norm).toBe(true)
    expect(olmo2.attention.qk_norm_per_head).toBe(false)
    expect(olmo2.tied_embeddings).toBe(false)

    // 3. Gemma 2/3 sandwich norm (4 norms/layer) + sliding window note
    const gemma2 = parseConfig({
      model_type: 'gemma2',
      hidden_size: 2304,
      num_hidden_layers: 26,
      num_attention_heads: 8,
      num_key_value_heads: 4,
      head_dim: 256,
      intermediate_size: 9216,
      vocab_size: 256000,
      sliding_window: 4096,
      hidden_act: 'gelu_pytorch_tanh',
      rope_theta: 10000,
    }, 'gemma2-2b')
    expect(gemma2.norm_mode).toBe('sandwich')
    expect(gemma2.kv_cache_note).toContain('Sliding window 4096')
    expect(gemma2.kv_cache_dtype_assumed).toBe(true)

    // 4. layer_norm_eps (Phi/Falcon) -> layernorm + 2*h per norm
    const phi2 = parseConfig({
      model_type: 'phi',
      hidden_size: 2560,
      num_hidden_layers: 32,
      num_attention_heads: 32,
      intermediate_size: 10240,
      vocab_size: 51200,
      layer_norm_eps: 1e-5,
      hidden_act: 'gelu_new',
      parallel_attn: true,
    }, 'phi-2')
    expect(phi2.norm_type).toBe('layernorm')
    expect(phi2.norm_mode).toBe('parallel')
    expect(phi2.mlp_bias).toBe(true)

    // 5. MoE decoder_sparse_step, mlp_only_layers, shared_expert_intermediate_size
    const sparseMoe = parseConfig({
      model_type: 'qwen3_moe',
      hidden_size: 2048,
      num_hidden_layers: 8,
      num_attention_heads: 16,
      num_key_value_heads: 4,
      intermediate_size: 6144,
      moe_intermediate_size: 768,
      shared_expert_intermediate_size: 1536,
      num_experts: 64,
      num_experts_per_tok: 8,
      decoder_sparse_step: 2,
      mlp_only_layers: [3],
      vocab_size: 151936,
    }, 'sparse-moe')
    expect(isLayerMoe(sparseMoe, 0)).toBe(false)
    expect(isLayerMoe(sparseMoe, 1)).toBe(true)
    expect(isLayerMoe(sparseMoe, 2)).toBe(false)
    expect(isLayerMoe(sparseMoe, 3)).toBe(false) // in mlp_only_layers
    expect(sparseMoe.moe?.shared_expert_intermediate_size).toBe(1536)

    // 6. DeepSeek MLA KV-cache & topology Level 2/3 dimensions
    const ds = parseConfig({
      model_type: 'deepseek_v3',
      hidden_size: 7168,
      num_hidden_layers: 61,
      num_attention_heads: 128,
      num_key_value_heads: 128,
      q_lora_rank: 1536,
      kv_lora_rank: 512,
      qk_nope_head_dim: 128,
      qk_rope_head_dim: 64,
      v_head_dim: 128,
      first_k_dense_replace: 3,
      num_experts: 256,
      num_experts_per_tok: 8,
      n_shared_experts: 1,
      moe_intermediate_size: 2048,
      intermediate_size: 18432,
      vocab_size: 129280,
      torch_dtype: 'float8_e4m3fn',
    }, 'deepseek-v3')
    expect(ds.attention.kind).toBe('MLA')
    expect(ds.kv_cache_dtype).toBe('F8_E4M3')
    expect(ds.kv_cache_per_token_bytes).toBe(61 * (512 + 64) * 1)
    const dsG2 = buildGraph('ds', ds, [], false, null, 3, 2)
    const qb2 = dsG2.nodes.find(n => n.id === 'l3_qb')!
    const kvb2 = dsG2.nodes.find(n => n.id === 'l3_kvb')!
    const o2 = dsG2.nodes.find(n => n.id === 'l3_o_proj')!
    expect(qb2.out_dim).toBe(128 * (128 + 64))
    expect(kvb2.out_dim).toBe(128 * (128 + 128))
    expect(o2.in_dim).toBe(128 * 128)
    const dsG3 = buildGraph('ds', ds, [], false, null, 3, 3)
    expect(dsG3.nodes.some(n => n.id === 'l3_qb_w')).toBe(true)
    expect(dsG3.nodes.some(n => n.id === 'l3_kvb_w')).toBe(true)
    expect(dsG3.nodes.find(n => n.id === 'l3_o_weight')?.in_dim).toBe(128 * 128)

    // MLA kv_a_layernorm [512] must not eclipse kv_a_proj_with_mqa [576, 7168] shape_str
    const mlaTensors: TensorInfo[] = [
      {
        name: 'model.layers.3.self_attn.kv_a_layernorm.weight',
        shape: [512],
        dtype: 'BF16',
        numel: 512,
        bytes: 1024,
        shard: 's0.safetensors',
        layer: 3,
        module: 'attention_kv_a',
        category: 'attention',
        expert: null,
        is_verified_shape: true,
      },
      {
        name: 'model.layers.3.self_attn.kv_a_proj_with_mqa.weight',
        shape: [576, 7168],
        dtype: 'BF16',
        numel: 576 * 7168,
        bytes: 576 * 7168 * 2,
        shard: 's0.safetensors',
        layer: 3,
        module: 'attention_kv_a',
        category: 'attention',
        expert: null,
        is_verified_shape: true,
      },
    ]
    const dsVerifiedG2 = buildGraph('ds', ds, mlaTensors, true, null, 3, 2)
    expect(dsVerifiedG2.nodes.find(n => n.id === 'l3_kva')?.shape_str).toBe('[576 × 7168]')
    expect(dsVerifiedG2.nodes.find(n => n.id === 'l3_kv_a_norm')?.shape_str).toBe('[512]')
  })

  it('parses pure Vision encoders (ViT, CLIP, SigLIP, DINOv2) with zero fabrication', () => {
    const vit = parseConfig({
      architectures: ['ViTForImageClassification'],
      model_type: 'vit',
      hidden_size: 768,
      num_hidden_layers: 12,
      num_attention_heads: 12,
      intermediate_size: 3072,
      image_size: 224,
      patch_size: 16,
      num_channels: 3,
      layer_norm_eps: 1e-12,
      id2label: { '0': 'cat', '1': 'dog' },
    }, 'vit-base')
    expect(vit.modality).toBe('vision')
    expect(vit.vocab_size).toBeNull()
    expect(vit.context_length).toBe(0)
    expect(vit.kv_cache_per_token_bytes).toBe(0)
    expect(vit.vision?.attention.is_causal).toBe(false)
    expect(vit.vision?.has_cls_token).toBe(true)
    expect(vit.vision?.num_patches).toBe(196)
    expect(vit.vision?.num_vision_tokens).toBe(197)
    expect(vit.vision?.head_type).toBe('classifier')

    const clipDual = parseConfig({
      architectures: ['CLIPModel'],
      model_type: 'clip',
      projection_dim: 768,
      vision_config: {
        model_type: 'clip_vision_model',
        hidden_size: 1024,
        num_hidden_layers: 24,
        num_attention_heads: 16,
        intermediate_size: 4096,
        image_size: 224,
        patch_size: 14,
      },
      text_config: {
        model_type: 'clip_text_model',
        hidden_size: 768,
        num_hidden_layers: 12,
        num_attention_heads: 12,
        vocab_size: 49408,
      },
    }, 'clip-vit-l14')
    expect(clipDual.modality).toBe('vision')
    expect(clipDual.vocab_size).toBeNull()
    expect(clipDual.metadata_note).toContain('Dual-encoder contrastive')
    expect(clipDual.vision?.head_type).toBe('projection')
    expect(clipDual.vision?.pre_norm).toBe(true)

    const siglip = parseConfig({
      architectures: ['SiglipVisionModel'],
      model_type: 'siglip_vision_model',
      hidden_size: 1152,
      num_hidden_layers: 27,
      num_attention_heads: 16,
      intermediate_size: 4304,
      image_size: 384,
      patch_size: 14,
    }, 'siglip-so400m')
    expect(siglip.modality).toBe('vision')
    expect(siglip.vision?.has_cls_token).toBe(false)
    expect(siglip.vision?.num_patches).toBe(27 * 27)
    expect(siglip.vision?.head_type).toBe('map_head')

    const dinov2 = parseConfig({
      architectures: ['Dinov2WithRegistersModel'],
      model_type: 'dinov2_with_registers',
      hidden_size: 1024,
      num_hidden_layers: 24,
      num_attention_heads: 16,
      image_size: 518,
      patch_size: 14,
      num_register_tokens: 4,
      layerscale_value: 1e-5,
    }, 'dinov2-large-reg')
    expect(dinov2.modality).toBe('vision')
    expect(dinov2.vision?.has_cls_token).toBe(true)
    expect(dinov2.vision?.num_register_tokens).toBe(4)
    expect(dinov2.vision?.layerscale).toBe(true)
    expect(dinov2.vision?.num_vision_tokens).toBe(1 + 4 + 37 * 37)

    // Canonical vision graph never emits causal mask or lm_head
    const vg0 = buildGraph('vit-base', vit, [], false, null, null, 0)
    expect(vg0.nodes.some(n => n.id === 'lm_head')).toBe(false)
    expect(vg0.nodes.some(n => n.id === 'vision_layers_all')).toBe(true)
    const vg2 = buildGraph('vit-base', vit, [], false, null, 0, 2)
    expect(vg2.nodes.find(n => n.id === 'l0_v_softmax')?.label).toContain('Bidirectional')
  })

  it('parses all VLM families (Qwen2.5-VL, LLaVA, Gemma 3, Llama-3.2-Vision, Pixtral, InternVL)', () => {
    const qwenVL = parseConfig({
      architectures: ['Qwen2_5_VLForConditionalGeneration'],
      model_type: 'qwen2_5_vl',
      hidden_size: 3584,
      num_hidden_layers: 28,
      num_attention_heads: 28,
      num_key_value_heads: 4,
      intermediate_size: 18944,
      vocab_size: 152064,
      rope_scaling: { mrope_section: [16, 24, 24] },
      vision_config: {
        model_type: 'qwen2_5_vl',
        hidden_size: 1280,
        depth: 32,
        num_heads: 16,
        intermediate_size: 3420,
        patch_size: 14,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        window_size: 112,
        fullatt_block_indexes: [7, 15, 23, 31],
        hidden_act: 'silu',
        out_hidden_size: 3584,
      },
    }, 'qwen2.5-vl-7b')
    expect(qwenVL.modality).toBe('vlm')
    expect(qwenVL.vision?.patch_embed_kind).toBe('conv3d')
    expect(qwenVL.vision?.image_size).toBeNull()
    expect(qwenVL.vision?.attention.attention_mode).toBe('windowed_plus_full')
    expect(qwenVL.projector?.kind).toBe('qwen_spatial_merger')
    expect(qwenVL.projector?.in_dim).toBe(1280 * 4)
    expect(qwenVL.fusion?.mrope_section).toEqual([16, 24, 24])

    const llava = parseConfig({
      architectures: ['LlavaForConditionalGeneration'],
      model_type: 'llava',
      mm_projector_type: 'mlp2x_gelu',
      vision_feature_layer: -2,
      vision_feature_select_strategy: 'default',
      vision_config: { model_type: 'clip_vision_model', hidden_size: 1024, num_hidden_layers: 24, num_attention_heads: 16, image_size: 336, patch_size: 14 },
      text_config: { model_type: 'llama', hidden_size: 4096, num_hidden_layers: 32, num_attention_heads: 32, intermediate_size: 11008, vocab_size: 32064 },
    }, 'llava-1.5-7b')
    expect(llava.modality).toBe('vlm')
    expect(llava.projector?.kind).toBe('mlp2x_gelu')
    expect(llava.projector?.tokens_per_image).toBe(576)

    const gemma3 = parseConfig({
      architectures: ['Gemma3ForConditionalGeneration'],
      model_type: 'gemma3',
      mm_tokens_per_image: 256,
      vision_config: { model_type: 'siglip_vision_model', hidden_size: 1152, num_hidden_layers: 27, num_attention_heads: 16, image_size: 896, patch_size: 14 },
      text_config: { model_type: 'gemma3_text', hidden_size: 2560, num_hidden_layers: 34, num_attention_heads: 8, num_key_value_heads: 4, head_dim: 256, intermediate_size: 10240, vocab_size: 262208, sliding_window: 1024 },
    }, 'gemma-3-4b')
    expect(gemma3.modality).toBe('vlm')
    expect(gemma3.norm_mode).toBe('sandwich')
    expect(gemma3.attention.qk_norm).toBe(true)
    expect(gemma3.projector?.kind).toBe('gemma3_avg_pool_proj')
    expect(gemma3.projector?.spatial_merge_size).toBe(4)
    expect(gemma3.fusion?.image_token_bidirectional).toBe(true)

    const mllama = parseConfig({
      architectures: ['MllamaForConditionalGeneration'],
      model_type: 'mllama',
      vision_config: { model_type: 'mllama_vision_model', hidden_size: 1280, num_hidden_layers: 32, num_global_layers: 8, num_attention_heads: 16, image_size: 560, patch_size: 14, intermediate_layers_indices: [3, 7, 15, 23, 30], vision_output_dim: 7680 },
      text_config: { model_type: 'mllama_text_model', hidden_size: 4096, num_hidden_layers: 40, num_attention_heads: 32, num_key_value_heads: 8, intermediate_size: 14336, vocab_size: 128256, cross_attention_layers: [3, 8, 13, 18, 23, 28, 33, 38] },
    }, 'llama-3.2-11b-vision')
    expect(mllama.modality).toBe('vlm')
    expect(mllama.fusion?.strategy).toBe('cross_attention')
    expect(mllama.fusion?.cross_attention_layers).toContain(3)
    expect(mllama.projector?.in_dim).toBe(7680)
    const mllamaG0 = buildGraph('mllama', mllama, [], false, null, null, 0)
    expect(mllamaG0.nodes.some(n => n.id === 'vision_global_layers')).toBe(true)
    expect(mllamaG0.nodes.some(n => n.id === 'mm_fusion')).toBe(false)
    const mllamaG2 = buildGraph('mllama', mllama, [], false, null, 3, 2)
    expect(mllamaG2.nodes.some(n => n.id === 'l3_cross_q')).toBe(true)
    expect(mllamaG2.nodes.some(n => n.id === 'l3_q_proj')).toBe(false)
    const mllamaG1 = buildGraph('mllama', mllama, [], false, null, 3, 1)
    expect(mllamaG1.nodes.some(n => n.id === 'l3_cross_attn')).toBe(true)
    expect(mllamaG1.nodes.some(n => n.id === 'l3_attn')).toBe(false)
    expect(QK_NORM_MODEL_TYPES.has('qwen3_vl')).toBe(true)
    expect(QK_NORM_MODEL_TYPES.has('qwen3_vl_text')).toBe(true)

    const pixtral = parseConfig({
      architectures: ['Mistral3ForConditionalGeneration'],
      model_type: 'mistral3',
      spatial_merge_size: 2,
      vision_config: { model_type: 'pixtral', hidden_size: 1024, num_hidden_layers: 24, num_attention_heads: 16, image_size: 1024, patch_size: 16 },
      text_config: { model_type: 'mistral', hidden_size: 5120, num_hidden_layers: 40, num_attention_heads: 32, num_key_value_heads: 8, intermediate_size: 14336, vocab_size: 131072 },
    }, 'pixtral-12b')
    expect(pixtral.projector?.kind).toBe('pixtral_patch_merger')
    expect(pixtral.vision?.attention.attention_mode).toBe('block_diagonal')

    const internvl = parseConfig({
      architectures: ['InternVLChatModel'],
      model_type: 'internvl_chat',
      downsample_ratio: 0.5,
      vision_config: { model_type: 'intern_vit_6b', hidden_size: 3200, num_hidden_layers: 45, num_attention_heads: 25, image_size: 448, patch_size: 14, qk_normalization: true },
      llm_config: { model_type: 'qwen2', hidden_size: 4096, num_hidden_layers: 32, num_attention_heads: 32, num_key_value_heads: 8, intermediate_size: 14336, vocab_size: 151674 },
    }, 'internvl2.5-8b')
    expect(internvl.modality).toBe('vlm')
    expect(internvl.projector?.kind).toBe('pixel_unshuffle_mlp')
    expect(internvl.projector?.in_dim).toBe(3200 * 4)
    expect(internvl.vision?.attention.qk_norm).toBe(true)
    const hier = buildHierarchy(internvl, [])
    expect(hier.some(i => i.id === 'tree_projector')).toBe(true)
  })

  it('verifies spec against SafeTensors and catches shape mismatches', () => {
    const vit = parseConfig({
      architectures: ['ViTModel'],
      model_type: 'vit',
      hidden_size: 768,
      num_hidden_layers: 12,
      num_attention_heads: 12,
      image_size: 224,
      patch_size: 16,
    }, 'vit-check')

    const badTensors: TensorInfo[] = [
      {
        name: 'embeddings.patch_embeddings.projection.weight',
        shape: [768, 3, 14, 14], // mismatch: config says patch_size=16
        dtype: 'F32',
        numel: 768 * 3 * 14 * 14,
        bytes: 768 * 3 * 14 * 14 * 4,
        shard: 'model.safetensors',
        layer: null,
        module: 'vision_patch_embed',
        category: 'vision_embed',
        expert: null,
        is_verified_shape: true,
        component: 'vision',
      },
    ]
    const res = verifySpecAgainstTensors(vit, badTensors)
    expect(res.status).toBe('mismatch')
    expect(res.issues[0].code).toBe('patch_embed_shape')
  })

  it('aborts HTTP 200 SafeTensors streams without downloading multi-GB weights & avoids 404 when index.json exists', async () => {
    const cancelSpy = vi.fn(async () => {})
    const arrayBufferSpy = vi.fn(async () => new ArrayBuffer(0))

    globalThis.fetch = vi.fn(async () => ({
      ok: true,
      status: 200,
      headers: new Headers({ 'Content-Length': '5000000000' }), // 5 GB ignoring Range!
      body: { cancel: cancelSpy },
      arrayBuffer: arrayBufferSpy,
    })) as any

    const header = await fetchShardHeader('https://huggingface.co/fake/model/resolve/main/model.safetensors', 'abort-200')
    expect(header).toBeNull()
    expect(cancelSpy).toHaveBeenCalledTimes(1)
    expect(arrayBufferSpy).not.toHaveBeenCalled()

    // Sharded model index.json should be checked before single model.safetensors (0 probes to model.safetensors)
    clearTensorCache()
    const requestedUrls: string[] = []
    const smallHeaderPayload = JSON.stringify({
      'model.embed_tokens.weight': { dtype: 'BF16', shape: [100, 64], data_offsets: [0, 12800] },
    })
    const headerBytes = new TextEncoder().encode(smallHeaderPayload)
    const safetensorsProbe = new Uint8Array(8 + headerBytes.length)
    new DataView(safetensorsProbe.buffer).setUint32(0, headerBytes.length, true)
    safetensorsProbe.set(headerBytes, 8)

    globalThis.fetch = vi.fn(async (url: any) => {
      const s = String(url)
      requestedUrls.push(s)
      if (s.endsWith('model.safetensors.index.json')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            weight_map: { 'model.embed_tokens.weight': 'model-00001-of-00002.safetensors' },
          }),
        } as any
      }
      return {
        ok: true,
        status: 206,
        headers: new Headers({ 'Content-Range': `bytes 0-${safetensorsProbe.length - 1}/999999` }),
        arrayBuffer: async () => safetensorsProbe.buffer,
      } as any
    }) as any

    const inv = await fetchInventory('org/sharded-model')
    expect(inv.available).toBe(true)
    expect(requestedUrls.some(u => u.endsWith('/model.safetensors'))).toBe(false)
    expect(indexTensors(inv.tensors).find(null, 'unknown').length).toBe(1)

    // When HF tree API lists single model.safetensors, index.json is NOT probed (zero 404s)
    clearTensorCache()
    const singleUrls: string[] = []
    globalThis.fetch = vi.fn(async (url: any) => {
      const s = String(url)
      singleUrls.push(s)
      if (s.includes('/api/models/') && s.includes('/tree/')) {
        return {
          ok: true,
          status: 200,
          json: async () => [{ path: 'config.json' }, { path: 'model.safetensors' }],
        } as any
      }
      return {
        ok: true,
        status: 206,
        headers: new Headers({ 'Content-Range': `bytes 0-${safetensorsProbe.length - 1}/999999` }),
        arrayBuffer: async () => safetensorsProbe.buffer,
      } as any
    }) as any

    const singleInv = await fetchInventory('org/single-model')
    expect(singleInv.available).toBe(true)
    expect(singleUrls.some(u => u.endsWith('model.safetensors.index.json'))).toBe(false)
    expect(singleUrls.some(u => u.endsWith('/model.safetensors'))).toBe(true)
  })

  it('evicts aborted/rejected promises from api.ts cache and classifies HTTP errors', async () => {
    let calls = 0
    globalThis.fetch = vi.fn(async () => {
      calls++
      if (calls === 1) {
        return { ok: false, status: 403 } as any
      }
      return {
        ok: true,
        status: 200,
        json: async () => qwenFixture,
      } as any
    }) as any

    await expect(fetchArchSpec('gated/model')).rejects.toThrow(HuggingFaceApiError)
    // Second call must NOT receive poisoned cached rejection
    const spec = await fetchArchSpec('gated/model')
    expect(spec.hidden_size).toBe(1024)
    expect(calls).toBe(2)

    // Inventory abort eviction
    const ac = new AbortController()
    ac.abort()
    await expect(fetchModelInventory('gated/model', ac.signal)).rejects.toThrow()
  })

  it('survives StrictMode double-mount abort without failing second subscriber', async () => {
    globalThis.fetch = vi.fn(async (url: any) => {
      await new Promise(r => setTimeout(r, 10))
      if (String(url).includes('config.json')) {
        return {
          ok: true,
          status: 200,
          json: async () => qwenFixture,
        } as any
      }
      return { ok: false, status: 404 } as any
    }) as any

    const c1 = new AbortController()
    const c2 = new AbortController()

    const p1 = fetchArchSpec('strictmode/qwen', c1.signal)
    const inv1 = fetchModelInventory('strictmode/qwen', c1.signal)

    // StrictMode synchronously aborts mount 1 and mounts mount 2 before microtasks settle
    c1.abort()
    const p2 = fetchArchSpec('strictmode/qwen', c2.signal)
    const inv2 = fetchModelInventory('strictmode/qwen', c2.signal)

    await expect(p1).rejects.toMatchObject({ name: 'AbortError' })
    await expect(inv1).rejects.toMatchObject({ name: 'AbortError' })

    const spec = await p2
    const inv = await inv2
    expect(spec.hidden_size).toBe(1024)
    expect(inv.available).toBe(false)
  })

  it('resolves Hugging Face diff_dict LLaVA-1.5 text_config via _name_or_path and LlamaConfig defaults', async () => {
    const llavaDiffCfg = {
      architectures: ['LlavaForConditionalGeneration'],
      model_type: 'llava',
      projector_hidden_act: 'gelu',
      tie_word_embeddings: false,
      vocab_size: 32064,
      vision_feature_layer: -2,
      vision_feature_select_strategy: 'default',
      text_config: {
        _name_or_path: 'lmsys/vicuna-7b-v1.5',
        architectures: ['LlamaForCausalLM'],
        max_position_embeddings: 4096,
        model_type: 'llama',
        rms_norm_eps: 1e-5,
        torch_dtype: 'float16',
        vocab_size: 32064,
      },
      vision_config: {
        hidden_size: 1024,
        image_size: 336,
        intermediate_size: 4096,
        model_type: 'clip_vision_model',
        num_attention_heads: 16,
        num_hidden_layers: 24,
        patch_size: 14,
      },
    }

    // 1. Offline parseConfig fallback succeeds without throwing
    const offlineSpec = parseConfig(llavaDiffCfg, 'llava-hf/llava-1.5-7b-hf')
    expect(offlineSpec.modality).toBe('vlm')
    expect(offlineSpec.hidden_size).toBe(4096)
    expect(offlineSpec.num_layers).toBe(32)
    expect(offlineSpec.intermediate_size).toBe(11008)
    expect(offlineSpec.positional).toBe('rope')

    // 2. fetchArchSpec resolves _name_or_path base repo config when available
    clearApiCache()
    globalThis.fetch = vi.fn(async (url: any) => {
      const s = String(url)
      if (s.includes('llava-hf/llava-1.5-7b-hf')) {
        return { ok: true, status: 200, json: async () => llavaDiffCfg } as any
      }
      if (s.includes('lmsys/vicuna-7b-v1.5')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            hidden_size: 4096,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: 32,
            intermediate_size: 11008,
            hidden_act: 'silu',
            vocab_size: 32000,
          }),
        } as any
      }
      return { ok: false, status: 404 } as any
    }) as any

    const onlineSpec = await fetchArchSpec('llava-hf/llava-1.5-7b-hf')
    expect(onlineSpec.modality).toBe('vlm')
    expect(onlineSpec.vocab_size).toBe(32064) // preserved from outer/text_config over 32000
    expect(onlineSpec.hidden_size).toBe(4096)
    expect(onlineSpec.num_layers).toBe(32)
    expect(onlineSpec.projector?.kind).toBe('mlp2x_gelu')
  })

  it('applies SigLIP/SigLIP2 to_diff_dict() defaults and NaFlex num_patches fallback', () => {
    const siglip2Diff = parseConfig({
      architectures: ['Siglip2Model'],
      model_type: 'siglip2',
      vision_config: {
        model_type: 'siglip2_vision_model',
      },
    }, 'google/siglip2-base-patch16-224')
    expect(siglip2Diff.modality).toBe('vision')
    expect(siglip2Diff.vision?.hidden_size).toBe(768)
    expect(siglip2Diff.vision?.num_layers).toBe(12)
    expect(siglip2Diff.vision?.attention.num_heads).toBe(12)
    expect(siglip2Diff.vision?.intermediate_size).toBe(3072)
    expect(siglip2Diff.vision?.patch_size).toBe(16)
    expect(siglip2Diff.vision?.image_size).toBe(224)
    expect(siglip2Diff.vision?.num_patches).toBe(196)
    expect(siglip2Diff.metadata_note).toContain('SiglipVisionConfig defaults')

    const siglip2Naflex = parseConfig({
      architectures: ['Siglip2VisionModel'],
      model_type: 'siglip2_vision_model',
      num_patches: 256,
    }, 'google/siglip2-base-patch16-naflex')
    expect(siglip2Naflex.vision?.hidden_size).toBe(768)
    expect(siglip2Naflex.vision?.image_size).toBeNull()
    expect(siglip2Naflex.vision?.num_patches).toBe(256)
    expect(siglip2Naflex.vision?.num_vision_tokens).toBe(256)

    const siglipExplicit = parseConfig({
      architectures: ['SiglipVisionModel'],
      model_type: 'siglip_vision_model',
      hidden_size: 1152,
      num_hidden_layers: 27,
      num_attention_heads: 16,
      intermediate_size: 4304,
      patch_size: 14,
      image_size: 384,
    }, 'google/siglip-so400m-patch14-384')
    expect(siglipExplicit.vision?.hidden_size).toBe(1152)
    expect(siglipExplicit.vision?.num_patches).toBe(27 * 27)
    expect(siglipExplicit.metadata_note).toBeNull()
  })

  it('verifies Mistral3 pixtral_patch_merger with norm, merging_layer, linear_1, and linear_2 without false mismatch', () => {
    const mistral3 = parseConfig({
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

    const mkTensor = (name: string, shape: number[]): TensorInfo => {
      const numel = shape.reduce((a, b) => a * b, 1)
      return {
        name,
        shape,
        dtype: 'BF16',
        numel,
        bytes: numel * 2,
        shard: 'model-00001-of-00010.safetensors',
        layer: null,
        module: 'unknown',
        category: 'unknown',
        expert: null,
        is_verified_shape: true,
      }
    }

    const validTensors = annotate([
      mkTensor('multi_modal_projector.norm.weight', [1024]),
      mkTensor('multi_modal_projector.patch_merger.merging_layer.weight', [1024, 4096]),
      mkTensor('multi_modal_projector.linear_1.weight', [5120, 1024]),
      mkTensor('multi_modal_projector.linear_2.weight', [5120, 5120]),
    ])
    const okRes = verifySpecAgainstTensors(mistral3, validTensors)
    expect(okRes.status).toBe('verified')
    expect(okRes.issues).toHaveLength(0)

    const badL1 = annotate([
      mkTensor('multi_modal_projector.patch_merger.merging_layer.weight', [1024, 4096]),
      mkTensor('multi_modal_projector.linear_1.weight', [4096, 1024]),
    ])
    const badRes = verifySpecAgainstTensors(mistral3, badL1)
    expect(badRes.status).toBe('mismatch')
    expect(badRes.issues[0].code).toBe('projector_out_dim')
  })

  it('parses Qwen4-MoE vision and verifies its spatial merger tensor shapes', () => {
    const qwen4 = parseConfig(qwen4Config, 'Qwen/Qwen4-35B-A3B')

    expect(qwen4.modality).toBe('vlm')
    expect(qwen4.projector?.kind).toBe('qwen_spatial_merger')
    expect(qwen4.projector?.in_dim).toBe(4608)
    expect(qwen4.projector?.out_dim).toBe(2048)

    const mkTensor = (name: string, shape: number[]): TensorInfo => ({
      name,
      shape,
      dtype: 'BF16',
      numel: shape.reduce((a, b) => a * b, 1),
      bytes: 0,
      shard: 'model-00001.safetensors',
      layer: null,
      module: 'unknown',
      category: 'unknown',
      expert: null,
      is_verified_shape: true,
    })

    const result = verifySpecAgainstTensors(qwen4, annotate([
      mkTensor('model.visual.merger.mlp.0.weight', [4608, 1152]),
      mkTensor('model.visual.merger.mlp.2.weight', [2048, 4608]),
    ]))
    expect(result.status).toBe('verified')
    expect(result.issues).toHaveLength(0)
  })

  it('parses Qwen3-VL-MoE and Gemma 3 sliding_window_pattern layer_types accurately', () => {
    expect(QK_NORM_MODEL_TYPES.has('qwen3_vl_moe')).toBe(true)
    expect(QK_NORM_MODEL_TYPES.has('qwen3_vl_moe_text')).toBe(true)

    const qwen3VlMoe = parseConfig({
      architectures: ['Qwen3VLMoeForConditionalGeneration'],
      model_type: 'qwen3_vl_moe',
      vision_config: {
        model_type: 'qwen3_vl_moe',
        depth: 27,
        hidden_size: 1152,
        intermediate_size: 4304,
        num_heads: 16,
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        out_hidden_size: 2048,
      },
      text_config: {
        model_type: 'qwen3_vl_moe_text',
        hidden_size: 2048,
        num_hidden_layers: 48,
        num_attention_heads: 32,
        num_key_value_heads: 4,
        head_dim: 128,
        moe_intermediate_size: 768,
        num_experts: 128,
        num_experts_per_tok: 8,
        vocab_size: 151936,
        rope_theta: 5000000,
      },
    }, 'Qwen/Qwen3-VL-30B-A3B-Instruct')

    expect(qwen3VlMoe.modality).toBe('vlm')
    expect(qwen3VlMoe.attention.qk_norm).toBe(true)
    expect(qwen3VlMoe.is_moe).toBe(true)
    expect(qwen3VlMoe.vision?.patch_embed_kind).toBe('conv3d')
    expect(qwen3VlMoe.vision?.positional).toBe('rope_2d')
    expect(qwen3VlMoe.vision?.attention.qkv_fused).toBe(true)
    expect(qwen3VlMoe.vision?.norm_type).toBe('rmsnorm')
    expect(qwen3VlMoe.projector?.kind).toBe('qwen_spatial_merger')

    const gemma3 = parseConfig({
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
        sliding_window: 1024,
        sliding_window_pattern: 6,
      },
    }, 'google/gemma-3-4b-it')

    expect(gemma3.layer_types).toHaveLength(34)
    expect(gemma3.layer_types?.[0]).toBe('sliding_attention')
    expect(gemma3.layer_types?.[5]).toBe('full_attention')
    expect(gemma3.layer_types?.[11]).toBe('full_attention')
    expect(gemma3.layer_types?.[29]).toBe('full_attention')
  })

  it('threads selectedVisionLayer and activeStage through generateDiagramSvg', async () => {
    clearApiCache()
    globalThis.fetch = vi.fn(async (url: any) => {
      const s = String(url)
      if (s.includes('config.json')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            architectures: ['Qwen2_5_VLForConditionalGeneration'],
            model_type: 'qwen2_5_vl',
            hidden_size: 3584,
            num_hidden_layers: 28,
            num_attention_heads: 28,
            num_key_value_heads: 4,
            intermediate_size: 18944,
            vocab_size: 152064,
            vision_config: {
              model_type: 'qwen2_5_vl',
              hidden_size: 1280,
              depth: 32,
              num_heads: 16,
              intermediate_size: 3420,
              patch_size: 14,
              window_size: 112,
              fullatt_block_indexes: [7, 15, 23, 31],
            },
          }),
        } as any
      }
      return { ok: false, status: 404 } as any
    }) as any

    const svgVisionL7 = await generateDiagramSvg('org/qwen-vl-svg', 'preset2', {
      selectedLayer: 0,
      selectedVisionLayer: 7,
      activeStage: 'vision',
    })
    expect(svgVisionL7).toContain('<svg')
    expect(svgVisionL7).toContain('Full Self-Attention')
    expect(svgVisionL7).not.toContain('Windowed')
    expect(svgVisionL7).toContain('Vision MLP FC1')
    expect(svgVisionL7).not.toContain('Gate Projection')
  })
})
