import { describe, it, expect } from 'vitest'
import { mapTensor, mapTensorDetailed } from './graph/mapping'

describe('Module Mapping Precedence and Recognition (Phase 2.2)', () => {
  it('maps Qwen hybrid and auxiliary modules without counting FP8 scales as weights', () => {
    const prefix = 'model.language_model.layers.2.'
    for (const [name, module] of [
      ['linear_attn.in_proj_qkv.weight', 'linear_attn'], ['linear_attn.A_log', 'linear_attn'],
      ['attn_hyper_connection.hc_norm.weight', 'attn_hyper'], ['mlp_hyper_connection.block_inject_weight.weight', 'mlp_hyper'],
      ['ple.ple_embedding.ngram_embedding.shard_127.weight', 'ple'], ['self_attn.indexer.index_qk_proj.weight', 'qsa_indexer'],
      ['mlp.shared_expert_gate.weight', 'shared_expert_gate'], ['mlp.experts.3.gate_proj.weight_scale_inv', 'quant_scale'],
      ['linear_attn.unrecognized.weight', 'unknown'],
    ]) expect(mapTensorDetailed(prefix + name)).toMatchObject({ layer: 2, module })
    expect(mapTensorDetailed('mtp.layers.0.self_attn.q_proj.weight')).toMatchObject({ layer: null, module: 'mtp' })
  })

  it('maps embeddings and model-level components correctly', () => {
    expect(mapTensor('model.embed_tokens.weight')).toEqual([null, 'embedding', 'embedding', null, 'Token Embeddings'])
    expect(mapTensor('model.norm.weight')).toEqual([null, 'final_norm', 'norm', null, 'Final Normalization'])
    expect(mapTensor('lm_head.weight')).toEqual([null, 'lm_head', 'lm_head', null, 'LM Head'])
  })

  it('preserves distinct attention projections without swallowing o_proj', () => {
    const [layerQ, modQ, catQ] = mapTensor('model.layers.5.self_attn.q_proj.weight')
    expect(layerQ).toBe(5)
    expect(modQ).toBe('q_proj')
    expect(catQ).toBe('attention')

    const [layerK, modK, catK] = mapTensor('model.layers.5.self_attn.k_proj.weight')
    expect(layerK).toBe(5)
    expect(modK).toBe('k_proj')
    expect(catK).toBe('attention')

    const [layerV, modV, catV] = mapTensor('model.layers.5.self_attn.v_proj.weight')
    expect(layerV).toBe(5)
    expect(modV).toBe('v_proj')
    expect(catV).toBe('attention')

    // Critical precedence test: o_proj must map to o_proj, NOT generic attention
    const [layerO, modO, catO] = mapTensor('model.layers.5.self_attn.o_proj.weight')
    expect(layerO).toBe(5)
    expect(modO).toBe('o_proj')
    expect(catO).toBe('attention')
  })

  it('maps attention normalization (q_norm and k_norm)', () => {
    const [, modQn, catQn] = mapTensor('model.layers.0.self_attn.q_norm.weight')
    expect(modQn).toBe('q_norm')
    expect(catQn).toBe('norm')

    const [, modKn, catKn] = mapTensor('model.layers.0.self_attn.k_norm.weight')
    expect(modKn).toBe('k_norm')
    expect(catKn).toBe('norm')
  })

  it('maps layer-level normalizations', () => {
    const [l1, modNorm1] = mapTensor('model.layers.3.input_layernorm.weight')
    expect(l1).toBe(3)
    expect(modNorm1).toBe('input_layernorm')

    const [l2, modNorm2] = mapTensor('model.layers.3.post_attention_layernorm.weight')
    expect(l2).toBe(3)
    expect(modNorm2).toBe('post_attention_layernorm')
  })

  it('maps dense FFN projections distinctly', () => {
    expect(mapTensor('model.layers.2.mlp.gate_proj.weight')[1]).toBe('gate_proj')
    expect(mapTensor('model.layers.2.mlp.up_proj.weight')[1]).toBe('up_proj')
    expect(mapTensor('model.layers.2.mlp.down_proj.weight')[1]).toBe('down_proj')
    expect(mapTensor('model.layers.2.mlp.gate_up_proj.weight')[1]).toBe('mlp_gate_up_fused')
  })

  it('maps MoE router, shared experts, and routed experts with index', () => {
    // Router
    const [rLayer, rMod, rCat] = mapTensor('model.layers.7.mlp.gate.weight')
    expect(rLayer).toBe(7)
    expect(rMod).toBe('moe_router')
    expect(rCat).toBe('moe')

    // Shared experts
    const [, sGate] = mapTensor('model.layers.7.mlp.shared_experts.gate_proj.weight')
    expect(sGate).toBe('moe_shared_gate')
    const [, sUp] = mapTensor('model.layers.7.mlp.shared_experts.up_proj.weight')
    expect(sUp).toBe('moe_shared_up')
    const [, sDown] = mapTensor('model.layers.7.mlp.shared_experts.down_proj.weight')
    expect(sDown).toBe('moe_shared_down')

    // Routed individual expert
    const [expLayer, expMod, expCat, expIdx] = mapTensor('model.layers.12.mlp.experts.23.gate_proj.weight')
    expect(expLayer).toBe(12)
    expect(expMod).toBe('moe_expert_gate')
    expect(expCat).toBe('moe')
    expect(expIdx).toBe(23)
  })

  it('maps DeepSeek Multi-Head Latent Attention (MLA) tensors', () => {
    expect(mapTensor('model.layers.4.self_attn.q_a_proj.weight')[1]).toBe('attention_q_a')
    expect(mapTensor('model.layers.4.self_attn.q_b_proj.weight')[1]).toBe('attention_q_b')
    expect(mapTensor('model.layers.4.self_attn.kv_a_proj_with_mqa.weight')[1]).toBe('attention_kv_a')
    expect(mapTensor('model.layers.4.self_attn.kv_b_proj.weight')[1]).toBe('attention_kv_b')
  })

  it('handles unknown tensors and quantization scale fallbacks cleanly', () => {
    const [layer, mod, cat] = mapTensor('model.layers.1.self_attn.unknown_weight')
    expect(layer).toBe(1)
    expect(mod).toBe('unknown')
    expect(cat).toBe('unknown')

    const [qLayer, qMod, qCat] = mapTensor('model.layers.1.self_attn.q_proj.weight_scale_inv')
    expect(qLayer).toBe(1)
    expect(qMod).toBe('quant_scale')
    expect(qCat).toBe('quant_scale')
  })

  it('maps GPT-2, Mixtral, Qwen3-MoE 3D experts, Phi-3/4, and Gemma 2/3 sandwich & VLM text prefixes', () => {
    // GPT-2
    expect(mapTensorDetailed('transformer.wte.weight')).toMatchObject({ component: 'text', module: 'embedding' })
    expect(mapTensorDetailed('transformer.wpe.weight')).toMatchObject({ component: 'text', module: 'pos_embedding' })
    expect(mapTensorDetailed('transformer.h.0.ln_1.weight')).toMatchObject({ component: 'text', layer: 0, module: 'input_layernorm' })
    expect(mapTensorDetailed('transformer.h.0.attn.c_attn.bias')).toMatchObject({ component: 'text', layer: 0, module: 'attention_qkv_fused' })
    expect(mapTensorDetailed('transformer.h.0.attn.c_proj.weight')).toMatchObject({ component: 'text', layer: 0, module: 'o_proj' })
    expect(mapTensorDetailed('transformer.h.0.mlp.c_fc.weight')).toMatchObject({ component: 'text', layer: 0, module: 'fc1' })
    expect(mapTensorDetailed('transformer.h.0.mlp.c_proj.weight')).toMatchObject({ component: 'text', layer: 0, module: 'fc2' })
    expect(mapTensorDetailed('transformer.ln_f.bias')).toMatchObject({ component: 'text', module: 'final_norm' })

    // Mixtral
    expect(mapTensorDetailed('model.layers.2.block_sparse_moe.gate.weight')).toMatchObject({ component: 'text', layer: 2, module: 'moe_router' })
    expect(mapTensorDetailed('model.layers.2.block_sparse_moe.experts.5.w1.weight')).toMatchObject({ component: 'text', layer: 2, expert: 5, module: 'moe_expert_gate' })
    expect(mapTensorDetailed('model.layers.2.block_sparse_moe.experts.5.w3.weight')).toMatchObject({ component: 'text', layer: 2, expert: 5, module: 'moe_expert_up' })
    expect(mapTensorDetailed('model.layers.2.block_sparse_moe.experts.5.w2.weight')).toMatchObject({ component: 'text', layer: 2, expert: 5, module: 'moe_expert_down' })

    // Qwen3-MoE 3D stacked experts
    expect(mapTensorDetailed('model.layers.4.mlp.experts.gate_up_proj')).toMatchObject({ component: 'text', layer: 4, module: 'moe_expert_gate_up_fused', expert: null })
    expect(mapTensorDetailed('model.layers.4.mlp.experts.down_proj')).toMatchObject({ component: 'text', layer: 4, module: 'moe_expert_down', expert: null })

    // Gemma 2/3 Sandwich norms + language_model prefix
    expect(mapTensorDetailed('language_model.model.layers.1.pre_feedforward_layernorm.weight')).toMatchObject({ component: 'text', layer: 1, module: 'pre_feedforward_layernorm' })
    expect(mapTensorDetailed('language_model.model.layers.1.post_feedforward_layernorm.weight')).toMatchObject({ component: 'text', layer: 1, module: 'post_feedforward_layernorm' })
    expect(mapTensorDetailed('language_model.model.embed_tokens.weight')).toMatchObject({ component: 'text', module: 'embedding' })
    expect(mapTensorDetailed('language_model.lm_head.weight')).toMatchObject({ component: 'head', module: 'lm_head' })
  })

  it('maps Vision, Projector/Merger, and Mllama Cross-Attention tensors accurately', () => {
    // Pure Vision (ViT, CLIP, SigLIP, DINOv2)
    expect(mapTensorDetailed('embeddings.patch_embeddings.projection.weight')).toMatchObject({ component: 'vision', module: 'vision_patch_embed' })
    expect(mapTensorDetailed('dinov2.embeddings.register_tokens')).toMatchObject({ component: 'vision', module: 'vision_reg_tokens' })
    expect(mapTensorDetailed('vision_model.pre_layrnorm.weight')).toMatchObject({ component: 'vision', module: 'vision_pre_norm' })
    expect(mapTensorDetailed('vision_model.post_layernorm.weight')).toMatchObject({ component: 'vision', module: 'vision_post_norm' })
    expect(mapTensorDetailed('vision_tower.vision_model.encoder.layers.3.self_attn.q_proj.weight')).toMatchObject({ component: 'vision', layer: 3, module: 'vision_q_proj', visionStage: 'local' })
    expect(mapTensorDetailed('vision_model.head.probe')).toMatchObject({ component: 'vision', module: 'vision_map_head' })
    expect(mapTensorDetailed('visual_projection.weight')).toMatchObject({ component: 'vision', module: 'vision_projection' })
    expect(mapTensorDetailed('classifier.weight')).toMatchObject({ component: 'vision', module: 'vision_classifier' })

    // Qwen2.5-VL Conv3d + fused QKV + spatial merger
    expect(mapTensorDetailed('model.visual.patch_embed.proj.weight')).toMatchObject({ component: 'vision', module: 'vision_patch_embed' })
    expect(mapTensorDetailed('model.visual.blocks.7.attn.qkv.weight')).toMatchObject({ component: 'vision', layer: 7, module: 'vision_qkv_fused' })
    expect(mapTensorDetailed('model.visual.blocks.7.mlp.gate_proj.weight')).toMatchObject({ component: 'vision', layer: 7, module: 'vision_gate_proj' })
    expect(mapTensorDetailed('model.visual.merger.ln_q.weight')).toMatchObject({ component: 'projector', module: 'projector_norm' })
    expect(mapTensorDetailed('model.visual.merger.mlp.0.weight')).toMatchObject({ component: 'projector', module: 'projector_linear1' })
    expect(mapTensorDetailed('model.visual.merger.mlp.2.weight')).toMatchObject({ component: 'projector', module: 'projector_linear2' })

    // Qwen3-VL / Qwen3-VL-MoE visual linear_fc1/fc2, pos_embed, and merger linear_fc1/fc2
    expect(mapTensorDetailed('model.visual.pos_embed.weight')).toMatchObject({ component: 'vision', module: 'vision_pos_embed' })
    expect(mapTensorDetailed('visual.pos_embed.weight')).toMatchObject({ component: 'vision', module: 'vision_pos_embed' })
    expect(mapTensorDetailed('model.visual.blocks.2.mlp.linear_fc1.weight')).toMatchObject({ component: 'vision', layer: 2, module: 'vision_fc1' })
    expect(mapTensorDetailed('model.visual.blocks.2.mlp.linear_fc2.bias')).toMatchObject({ component: 'vision', layer: 2, module: 'vision_fc2' })
    expect(mapTensorDetailed('model.visual.merger.linear_fc1.weight')).toMatchObject({ component: 'projector', module: 'projector_linear1' })
    expect(mapTensorDetailed('model.visual.merger.linear_fc2.bias')).toMatchObject({ component: 'projector', module: 'projector_linear2' })

    // InternVL, Gemma 3, Pixtral, Mistral3, LLaVA projectors
    expect(mapTensorDetailed('mlp1.0.weight')).toMatchObject({ component: 'projector', module: 'projector_norm' })
    expect(mapTensorDetailed('mlp1.1.weight')).toMatchObject({ component: 'projector', module: 'projector_linear1' })
    expect(mapTensorDetailed('mlp1.3.weight')).toMatchObject({ component: 'projector', module: 'projector_linear2' })
    expect(mapTensorDetailed('multi_modal_projector.mm_soft_emb_norm.weight')).toMatchObject({ component: 'projector', module: 'projector_norm' })
    expect(mapTensorDetailed('multi_modal_projector.norm.weight')).toMatchObject({ component: 'projector', module: 'projector_norm', category: 'projector' })
    expect(mapTensorDetailed('model.multi_modal_projector.norm.bias')).toMatchObject({ component: 'projector', module: 'projector_norm', category: 'projector' })
    expect(mapTensorDetailed('multi_modal_projector.mm_input_projection_weight')).toMatchObject({ component: 'projector', module: 'projector_linear' })
    expect(mapTensorDetailed('vision_tower.patch_conv.weight')).toMatchObject({ component: 'vision', module: 'vision_patch_embed' })
    expect(mapTensorDetailed('multi_modal_projector.patch_merger.merging_layer.weight')).toMatchObject({ component: 'projector', module: 'projector_merger' })

    // Mllama global vision + cross-attention
    expect(mapTensorDetailed('vision_model.global_transformer.layers.2.self_attn.q_proj.weight')).toMatchObject({ component: 'vision', layer: 2, module: 'vision_q_proj', visionStage: 'global' })
    expect(mapTensorDetailed('language_model.model.layers.3.cross_attn.q_proj.weight')).toMatchObject({ component: 'text', layer: 3, module: 'cross_q_proj', category: 'cross_attention' })
    expect(mapTensorDetailed('language_model.model.layers.3.cross_attn_attn_gate')).toMatchObject({ component: 'text', layer: 3, module: 'cross_attn_gate' })
  })
})
