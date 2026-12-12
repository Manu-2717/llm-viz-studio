import type { ModelComponent, TensorInfo } from './types'

export interface MappingResult {
  component: ModelComponent
  layer: number | null
  module: string
  category: string
  expert: number | null
  submodule?: string
  visionStage?: 'local' | 'global'
}

interface PatternRule {
  re: RegExp
  component: ModelComponent
  module: string
  category: string
  submodule: string
  visionStage?: 'local' | 'global'
}

const TXT_PRE = '(?:(?:model\\.)?language_model\\.(?:model\\.)?|model\\.)?'
const TXT_LAYER_PRE = '(?:(?:model\\.)?language_model\\.(?:model\\.)?|model\\.)layers\\.(?<layer>\\d+)\\.'
const GPT2_LAYER_PRE = 'transformer\\.h\\.(?<layer>\\d+)\\.'
const ANY_TEXT_LAYER_PRE = '(?:(?:(?:model\\.)?language_model\\.(?:model\\.)?|model\\.)layers|transformer\\.h)\\.(?<layer>\\d+)\\.'
const VISION_BLOCK_LOCAL_PRE =
  '(?:(?:model\\.)?(?:vision_tower\\.(?:vision_model\\.)?|vision_model\\.|vit\\.|dinov2\\.)(?:encoder|transformer)\\.(?:layers|layer)|(?:encoder|transformer)\\.(?:layers|layer)|(?:model\\.)?visual\\.blocks)\\.(?<layer>\\d+)\\.'
const VISION_BLOCK_GLOBAL_PRE =
  '(?:model\\.)?vision_model\\.global_transformer\\.layers\\.(?<layer>\\d+)\\.'

function visionInnerRules(prefix: string, stage: 'local' | 'global'): PatternRule[] {
  return [
    // Norms inside Vision Block
    {
      re: new RegExp(`^${prefix}(?:input_layernorm|layernorm_before|layer_norm1|norm1|attention_norm)\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_norm1',
      category: 'vision_norm',
      submodule: 'Vision Norm 1',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:post_attention_layernorm|layernorm_after|layer_norm2|norm2|ffn_norm)\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_norm2',
      category: 'vision_norm',
      submodule: 'Vision Norm 2',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:attn|self_attn)\\.q_norm\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_q_norm',
      category: 'vision_norm',
      submodule: 'Vision Q Norm',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:attn|self_attn)\\.k_norm\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_k_norm',
      category: 'vision_norm',
      submodule: 'Vision K Norm',
      visionStage: stage,
    },
    // LayerScale & Mllama Gating
    {
      re: new RegExp(`^${prefix}(?:layer_scale1\\.lambda1|ls1)$`),
      component: 'vision',
      module: 'vision_ls1',
      category: 'vision_norm',
      submodule: 'Vision LayerScale 1',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:layer_scale2\\.lambda1|ls2)$`),
      component: 'vision',
      module: 'vision_ls2',
      category: 'vision_norm',
      submodule: 'Vision LayerScale 2',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:gate_attn|gate_ffn)$`),
      component: 'vision',
      module: 'vision_gate',
      category: 'vision_norm',
      submodule: 'Vision Gating Scalar',
      visionStage: stage,
    },
    // Attention inside Vision Block
    {
      re: new RegExp(`^${prefix}(?:self_attn|attention\\.attention|attn|attention)\\.(?:q_proj|query)\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_q_proj',
      category: 'vision_attention',
      submodule: 'Vision Query Projection',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:self_attn|attention\\.attention|attn|attention)\\.(?:k_proj|key)\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_k_proj',
      category: 'vision_attention',
      submodule: 'Vision Key Projection',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:self_attn|attention\\.attention|attn|attention)\\.(?:v_proj|value)\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_v_proj',
      category: 'vision_attention',
      submodule: 'Vision Value Projection',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:self_attn|attention|attn)\\.(?:o_proj|out_proj|proj|output\\.dense)\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_o_proj',
      category: 'vision_attention',
      submodule: 'Vision Output Projection',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:attn|self_attn)\\.qkv\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_qkv_fused',
      category: 'vision_attention',
      submodule: 'Vision Fused QKV',
      visionStage: stage,
    },
    // MLP inside Vision Block
    {
      re: new RegExp(`^${prefix}(?:mlp|feed_forward)\\.gate_proj\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_gate_proj',
      category: 'vision_mlp',
      submodule: 'Vision MLP Gate',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:mlp|feed_forward)\\.up_proj\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_up_proj',
      category: 'vision_mlp',
      submodule: 'Vision MLP Up',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:mlp|feed_forward)\\.down_proj\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_down_proj',
      category: 'vision_mlp',
      submodule: 'Vision MLP Down',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:mlp\\.(?:fc1|linear_fc1)|intermediate\\.dense|mlp\\.weights_in)\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_fc1',
      category: 'vision_mlp',
      submodule: 'Vision MLP FC1',
      visionStage: stage,
    },
    {
      re: new RegExp(`^${prefix}(?:mlp\\.(?:fc2|linear_fc2)|output\\.dense|mlp\\.weights_out)\\.(?:weight|bias)$`),
      component: 'vision',
      module: 'vision_fc2',
      category: 'vision_mlp',
      submodule: 'Vision MLP FC2',
      visionStage: stage,
    },
  ]
}

// Ordered rules: First match wins. Specific rules MUST precede generic ones!
const RULES: PatternRule[] = [
  {
    re: new RegExp(String.raw`^${TXT_LAYER_PRE}linear_attn\.(?:A_log|dt_bias|(?:conv1d|in_proj_(?:qkv|z|a|b)|norm|out_proj)\.weight)$`),
    component: 'text', module: 'linear_attn', category: 'linear_attention', submodule: 'Gated DeltaNet',
  },
  {
    re: new RegExp(String.raw`^${TXT_LAYER_PRE}self_attn\.indexer\.(?:index_qk_proj|[qk]_layernorm)\.weight$`),
    component: 'text', module: 'qsa_indexer', category: 'attention_index', submodule: 'Sparse attention indexer',
  },
  {
    re: new RegExp(String.raw`^${TXT_LAYER_PRE}ple\.(?:(?:conv1d|key_proj|value_proj|norm_(?:conv|key|query))\.weight|ple_embedding\.(?:layer_multipliers|ngram_heads_(?:offsets|vocab_sizes)|ngram_embedding\.shard_\d+\.weight))$`),
    component: 'text', module: 'ple', category: 'ple', submodule: 'Per-layer n-gram embedding',
  },
  {
    re: new RegExp(String.raw`^${TXT_LAYER_PRE}attn_hyper_connection\.(?:hc_norm|input_mix_weight_(?:up|down)|block_inject_weight)\.weight$`),
    component: 'text', module: 'attn_hyper', category: 'hyper_connection', submodule: 'Attention hyper-connection',
  },
  {
    re: new RegExp(String.raw`^${TXT_LAYER_PRE}mlp_hyper_connection\.(?:hc_norm|input_mix_weight_(?:up|down)|block_inject_weight)\.weight$`),
    component: 'text', module: 'mlp_hyper', category: 'hyper_connection', submodule: 'MLP hyper-connection',
  },
  {
    re: new RegExp(String.raw`^${TXT_LAYER_PRE}mlp\.shared_expert_gate\.weight$`),
    component: 'text', module: 'shared_expert_gate', category: 'moe_shared', submodule: 'Shared expert router',
  },
  {
    re: new RegExp(String.raw`^${TXT_PRE}hyper_connection_mixer\.(?:hc_norm|input_mix_weight_(?:up|down))\.weight$`),
    component: 'text', module: 'hyper_mixer', category: 'hyper_connection', submodule: 'Final stream mixer',
  },
  {
    re: new RegExp(String.raw`^mtp\.(?:(?:pre_fc_norm_|fc_)(?:embedding|hidden)\.weight|hyper_connection_mixer\.\w+\.weight|layers\.\d+\.(?:self_attn|mlp|attn_hyper_connection|mlp_hyper_connection)\.[\w.]+(?:\.weight|_proj))$`),
    component: 'text', module: 'mtp', category: 'mtp', submodule: 'Multi-token prediction',
  },

  // =========================================================================
  // A. Vision Embeddings & Pre/Post Norms
  // =========================================================================
  {
    re: /^(?:model\.)?(?:vision_tower\.(?:vision_model\.)?|vision_model\.|visual\.|vit\.|dinov2\.)?embeddings\.(?:patch_embeddings\.projection|patch_embedding)\.(?:weight|bias)$/,
    component: 'vision',
    module: 'vision_patch_embed',
    category: 'vision_embed',
    submodule: 'Vision Patch Embedding',
  },
  {
    re: /^(?:model\.)?visual\.patch_embed\.proj\.(?:weight|bias)$/,
    component: 'vision',
    module: 'vision_patch_embed',
    category: 'vision_embed',
    submodule: 'Vision Conv3d Patch Embedding',
  },
  {
    re: /^(?:model\.)?(?:vision_tower\.|vision_model\.)?patch_(?:conv|embedding)\.(?:weight|bias)$/,
    component: 'vision',
    module: 'vision_patch_embed',
    category: 'vision_embed',
    submodule: 'Vision Patch Embedding',
  },
  {
    re: /^(?:model\.)?(?:vision_tower\.(?:vision_model\.)?|vision_model\.|vit\.|dinov2\.)?(?:embeddings\.)?(?:class_embedding|cls_token)$/,
    component: 'vision',
    module: 'vision_cls_token',
    category: 'vision_embed',
    submodule: 'Vision CLS Token',
  },
  {
    re: /^(?:model\.)?(?:vit\.|dinov2\.)?embeddings\.register_tokens$/,
    component: 'vision',
    module: 'vision_reg_tokens',
    category: 'vision_embed',
    submodule: 'Vision Register Tokens',
  },
  {
    re: /^(?:model\.)?(?:vision_tower\.(?:vision_model\.)?|vision_model\.|vit\.|dinov2\.)?(?:embeddings\.)?(?:position_embedding(?:\.weight)?|position_embeddings|gated_positional_embedding\.(?:embedding|gate)|pre_tile_positional_embedding\.(?:embedding|gate)|post_tile_positional_embedding\.(?:embedding|gate))$/,
    component: 'vision',
    module: 'vision_pos_embed',
    category: 'vision_embed',
    submodule: 'Vision Positional Embedding',
  },
  {
    re: /^(?:model\.)?visual\.pos_embed\.weight$/,
    component: 'vision',
    module: 'vision_pos_embed',
    category: 'vision_embed',
    submodule: 'Vision Positional Embedding',
  },
  {
    re: /^(?:model\.)?(?:vision_tower\.(?:vision_model\.)?|vision_model\.)?(?:pre_layrnorm|pre_layernorm|ln_pre)\.(?:weight|bias)$/,
    component: 'vision',
    module: 'vision_pre_norm',
    category: 'vision_norm',
    submodule: 'Vision Pre-Norm',
  },

  // =========================================================================
  // B. Vision Heads & C. Multimodal Projector / Spatial Merger
  // =========================================================================
  {
    re: /^(?:vit\.)?pooler\.dense\.(?:weight|bias)$/,
    component: 'vision',
    module: 'vision_pooler',
    category: 'vision_head',
    submodule: 'Vision Pooler',
  },
  {
    re: /^classifier\.(?:weight|bias)$/,
    component: 'vision',
    module: 'vision_classifier',
    category: 'vision_head',
    submodule: 'Vision Classifier Head',
  },
  {
    re: /^visual_projection\.weight$/,
    component: 'vision',
    module: 'vision_projection',
    category: 'vision_head',
    submodule: 'CLIP Visual Projection',
  },
  {
    re: /^(?:vision_model\.)?head\.(?:probe|attention\..*|layernorm\..*|mlp\..*)$/,
    component: 'vision',
    module: 'vision_map_head',
    category: 'vision_head',
    submodule: 'SigLIP Attention Pooling Head',
  },

  // Projector & Merger (before vision post-norm so visual.merger.norm doesn't match vision_post_norm)
  {
    re: /^(?:model\.)?multi_modal_projector\.linear_1\.(?:weight|bias)$/,
    component: 'projector',
    module: 'projector_linear1',
    category: 'projector',
    submodule: 'Projector Linear 1',
  },
  {
    re: /^(?:model\.)?multi_modal_projector\.linear_2\.(?:weight|bias)$/,
    component: 'projector',
    module: 'projector_linear2',
    category: 'projector',
    submodule: 'Projector Linear 2',
  },
  {
    re: /^(?:model\.)?multi_modal_projector\.(?:linear\.(?:weight|bias)|weight|bias|mm_input_projection_weight)$/,
    component: 'projector',
    module: 'projector_linear',
    category: 'projector',
    submodule: 'Multimodal Linear Projector',
  },
  {
    re: /^(?:model\.)?multi_modal_projector\.mm_soft_emb_norm\.weight$/,
    component: 'projector',
    module: 'projector_norm',
    category: 'projector',
    submodule: 'Projector Soft Emb Norm',
  },
  {
    re: /^(?:model\.)?multi_modal_projector\.norm\.(?:weight|bias)$/,
    component: 'projector',
    module: 'projector_norm',
    category: 'projector',
    submodule: 'Projector Norm',
  },
  {
    re: /^(?:model\.)?multi_modal_projector\.patch_merger\.(?:merging_layer\.(?:weight|bias)|norm\.weight)$/,
    component: 'projector',
    module: 'projector_merger',
    category: 'projector',
    submodule: 'Pixtral Patch Merger',
  },
  {
    re: /^(?:model\.)?visual\.merger\.(?:ln_q|norm)\.(?:weight|bias)$/,
    component: 'projector',
    module: 'projector_norm',
    category: 'projector',
    submodule: 'Spatial Merger Norm',
  },
  {
    re: /^(?:model\.)?visual\.merger\.(?:mlp\.0|linear_fc1)\.(?:weight|bias)$/,
    component: 'projector',
    module: 'projector_linear1',
    category: 'projector',
    submodule: 'Spatial Merger MLP 1',
  },
  {
    re: /^(?:model\.)?visual\.merger\.(?:mlp\.2|linear_fc2)\.(?:weight|bias)$/,
    component: 'projector',
    module: 'projector_linear2',
    category: 'projector',
    submodule: 'Spatial Merger MLP 2',
  },
  {
    re: /^mlp1\.0\.(?:weight|bias)$/,
    component: 'projector',
    module: 'projector_norm',
    category: 'projector',
    submodule: 'InternVL Projector Norm',
  },
  {
    re: /^mlp1\.1\.(?:weight|bias)$/,
    component: 'projector',
    module: 'projector_linear1',
    category: 'projector',
    submodule: 'InternVL Projector Linear 1',
  },
  {
    re: /^mlp1\.3\.(?:weight|bias)$/,
    component: 'projector',
    module: 'projector_linear2',
    category: 'projector',
    submodule: 'InternVL Projector Linear 2',
  },

  // Vision Post-Norm (must not match model.norm or language_model.model.norm)
  {
    re: /^(?:model\.)?(?:vision_tower\.(?:vision_model\.)?|vision_model\.|vit\.|dinov2\.)(?:post_layernorm|layernorm|norm|ln_post)\.(?:weight|bias)$/,
    component: 'vision',
    module: 'vision_post_norm',
    category: 'vision_norm',
    submodule: 'Vision Post-Norm',
  },
  {
    re: /^(?:model\.)?visual\.(?:post_layernorm|layernorm|norm|ln_post)\.(?:weight|bias)$/,
    component: 'vision',
    module: 'vision_post_norm',
    category: 'vision_norm',
    submodule: 'Vision Post-Norm',
  },
  {
    re: /^(?:post_layernorm|layernorm|ln_post)\.(?:weight|bias)$/,
    component: 'vision',
    module: 'vision_post_norm',
    category: 'vision_norm',
    submodule: 'Vision Post-Norm',
  },

  // =========================================================================
  // D. Vision Encoder Layer Blocks (Local & Mllama Global)
  // =========================================================================
  ...visionInnerRules(VISION_BLOCK_GLOBAL_PRE, 'global'),
  ...visionInnerRules(VISION_BLOCK_LOCAL_PRE, 'local'),

  // =========================================================================
  // E. LLM Text Decoder + Cross-Attention + New Families
  // =========================================================================
  // 1. Embeddings & Model-Level Heads / Norms
  {
    re: new RegExp(`^${TXT_PRE}(?:embed_tokens|wte)\\.weight$`),
    component: 'text',
    module: 'embedding',
    category: 'embedding',
    submodule: 'Token Embeddings',
  },
  {
    re: /^transformer\.wte\.weight$/,
    component: 'text',
    module: 'embedding',
    category: 'embedding',
    submodule: 'Token Embeddings',
  },
  {
    re: /^transformer\.wpe\.weight$/,
    component: 'text',
    module: 'pos_embedding',
    category: 'embedding',
    submodule: 'Learned Positional Embeddings',
  },
  {
    re: /^(?:(?:model\.)?language_model\.|model\.)?lm_head\.weight$/,
    component: 'head',
    module: 'lm_head',
    category: 'lm_head',
    submodule: 'LM Head',
  },
  {
    re: new RegExp(`^${TXT_PRE}(?:norm|final_layernorm)\\.(?:weight|bias)$`),
    component: 'text',
    module: 'final_norm',
    category: 'norm',
    submodule: 'Final Normalization',
  },
  {
    re: /^transformer\.ln_f\.(?:weight|bias)$/,
    component: 'text',
    module: 'final_norm',
    category: 'norm',
    submodule: 'Final Normalization',
  },

  // 2. Mllama Cross-Attention inside Text Decoder
  {
    re: new RegExp(`^${TXT_LAYER_PRE}cross_attn\\.q_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'cross_q_proj',
    category: 'cross_attention',
    submodule: 'Cross-Attention Query',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}cross_attn\\.k_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'cross_k_proj',
    category: 'cross_attention',
    submodule: 'Cross-Attention Key',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}cross_attn\\.v_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'cross_v_proj',
    category: 'cross_attention',
    submodule: 'Cross-Attention Value',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}cross_attn\\.o_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'cross_o_proj',
    category: 'cross_attention',
    submodule: 'Cross-Attention Output',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}cross_attn\\.q_norm\\.(?:weight|bias)$`),
    component: 'text',
    module: 'cross_q_norm',
    category: 'norm',
    submodule: 'Cross-Attention Q Norm',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}cross_attn\\.k_norm\\.(?:weight|bias)$`),
    component: 'text',
    module: 'cross_k_norm',
    category: 'norm',
    submodule: 'Cross-Attention K Norm',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}cross_attn_attn_gate$`),
    component: 'text',
    module: 'cross_attn_gate',
    category: 'cross_attention',
    submodule: 'Cross-Attention Gate',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}cross_attn_mlp_gate$`),
    component: 'text',
    module: 'cross_mlp_gate',
    category: 'cross_attention',
    submodule: 'Cross-Attention MLP Gate',
  },

  // 3. Layer-Level Normalizations (incl. Gemma 2/3 Sandwich & GPT-2 ln_1/ln_2)
  {
    re: new RegExp(`^${ANY_TEXT_LAYER_PRE}(?:input_layernorm|norm1|ln_1)\\.(?:weight|bias)$`),
    component: 'text',
    module: 'input_layernorm',
    category: 'norm',
    submodule: 'Input LayerNorm / RMSNorm',
  },
  {
    re: new RegExp(`^${ANY_TEXT_LAYER_PRE}(?:post_attention_layernorm|norm2|ln_2)\\.(?:weight|bias)$`),
    component: 'text',
    module: 'post_attention_layernorm',
    category: 'norm',
    submodule: 'Post-Attention LayerNorm / RMSNorm',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}pre_feedforward_layernorm\\.(?:weight|bias)$`),
    component: 'text',
    module: 'pre_feedforward_layernorm',
    category: 'norm',
    submodule: 'Pre-FeedForward LayerNorm / RMSNorm',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}post_feedforward_layernorm\\.(?:weight|bias)$`),
    component: 'text',
    module: 'post_feedforward_layernorm',
    category: 'norm',
    submodule: 'Post-FeedForward LayerNorm / RMSNorm',
  },

  // 4. Attention Head Norms (Qwen3, Olmo2, Gemma3)
  {
    re: new RegExp(`^${TXT_LAYER_PRE}self_attn\\.q_norm\\.(?:weight|bias)$`),
    component: 'text',
    module: 'q_norm',
    category: 'norm',
    submodule: 'Query Normalization',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}self_attn\\.k_norm\\.(?:weight|bias)$`),
    component: 'text',
    module: 'k_norm',
    category: 'norm',
    submodule: 'Key Normalization',
  },

  // 5. Specific Attention Projections
  {
    re: new RegExp(`^${TXT_LAYER_PRE}self_attn\\.q_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'q_proj',
    category: 'attention',
    submodule: 'Query Projection',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}self_attn\\.k_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'k_proj',
    category: 'attention',
    submodule: 'Key Projection',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}self_attn\\.v_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'v_proj',
    category: 'attention',
    submodule: 'Value Projection',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}self_attn\\.o_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'o_proj',
    category: 'attention',
    submodule: 'Output Projection',
  },
  {
    re: new RegExp(`^${GPT2_LAYER_PRE}attn\\.c_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'o_proj',
    category: 'attention',
    submodule: 'Output Projection',
  },

  // 6. DeepSeek Multi-Head Latent Attention (MLA)
  {
    re: new RegExp(`^${TXT_LAYER_PRE}self_attn\\.q_a_proj\\.weight$`),
    component: 'text',
    module: 'attention_q_a',
    category: 'attention',
    submodule: 'Q Latent Down-Projection (q_a)',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}self_attn\\.q_b_proj\\.weight$`),
    component: 'text',
    module: 'attention_q_b',
    category: 'attention',
    submodule: 'Q Latent Up-Projection (q_b)',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}self_attn\\.(?:q|kv)_a(?:_layernorm|_proj).*$`),
    component: 'text',
    module: 'attention_kv_a',
    category: 'attention',
    submodule: 'KV Latent Down-Projection (kv_a)',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}self_attn\\.kv_b_proj\\.weight$`),
    component: 'text',
    module: 'attention_kv_b',
    category: 'attention',
    submodule: 'KV Latent Up-Projection (kv_b)',
  },

  // 7. Fused Attention Projections (Phi-3/4, GPT-2 c_attn)
  {
    re: new RegExp(`^${ANY_TEXT_LAYER_PRE}(?:self_attn\\.(?:qkv_proj|W_pack)|attn\\.c_attn)\\.(?:weight|bias)$`),
    component: 'text',
    module: 'attention_qkv_fused',
    category: 'attention',
    submodule: 'Fused QKV Projection',
  },

  // 8. Dense FFN Projections (SwiGLU, Phi-3/4, GPT-2)
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.gate_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'gate_proj',
    category: 'mlp',
    submodule: 'Gate Projection',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.up_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'up_proj',
    category: 'mlp',
    submodule: 'Up Projection',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.down_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'down_proj',
    category: 'mlp',
    submodule: 'Down Projection',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.gate_up_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'mlp_gate_up_fused',
    category: 'mlp',
    submodule: 'Fused Gate-Up Projection',
  },
  {
    re: new RegExp(`^${ANY_TEXT_LAYER_PRE}mlp\\.(?:c_fc|fc1|dense_h_to_4h)\\.(?:weight|bias)$`),
    component: 'text',
    module: 'fc1',
    category: 'mlp',
    submodule: 'FFN Up / FC1 Projection',
  },
  {
    re: new RegExp(`^${ANY_TEXT_LAYER_PRE}mlp\\.(?:c_proj|fc2|dense_4h_to_h)\\.(?:weight|bias)$`),
    component: 'text',
    module: 'fc2',
    category: 'mlp',
    submodule: 'FFN Down / FC2 Projection',
  },

  // 9. MoE Router (Standard + Mixtral)
  {
    re: new RegExp(`^${TXT_LAYER_PRE}(?:mlp\\.(?:gate|router)|block_sparse_moe\\.gate)\\.weight$`),
    component: 'text',
    module: 'moe_router',
    category: 'moe',
    submodule: 'MoE Gating Router',
  },

  // 10. MoE Shared Experts
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.shared_experts?\\.gate_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'moe_shared_gate',
    category: 'moe',
    submodule: 'Shared Expert Gate',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.shared_experts?\\.up_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'moe_shared_up',
    category: 'moe',
    submodule: 'Shared Expert Up',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.shared_experts?\\.down_proj\\.(?:weight|bias)$`),
    component: 'text',
    module: 'moe_shared_down',
    category: 'moe',
    submodule: 'Shared Expert Down',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.shared_experts?\\..*$`),
    component: 'text',
    module: 'moe_shared',
    category: 'moe',
    submodule: 'Shared Expert',
  },

  // 11. MoE Routed Experts (Standard + Mixtral w1/w2/w3 + Qwen3-MoE 3D Stacked)
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.experts\\.(?<expert>\\d+)\\.gate_proj\\.weight$`),
    component: 'text',
    module: 'moe_expert_gate',
    category: 'moe',
    submodule: 'Routed Expert Gate',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.experts\\.(?<expert>\\d+)\\.up_proj\\.weight$`),
    component: 'text',
    module: 'moe_expert_up',
    category: 'moe',
    submodule: 'Routed Expert Up',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.experts\\.(?<expert>\\d+)\\.down_proj\\.weight$`),
    component: 'text',
    module: 'moe_expert_down',
    category: 'moe',
    submodule: 'Routed Expert Down',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.experts\\.(?<expert>\\d+)\\.gate_up_proj.*$`),
    component: 'text',
    module: 'moe_expert_gate_up_fused',
    category: 'moe',
    submodule: 'Routed Expert Fused Gate-Up',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}block_sparse_moe\\.experts\\.(?<expert>\\d+)\\.w1\\.weight$`),
    component: 'text',
    module: 'moe_expert_gate',
    category: 'moe',
    submodule: 'Routed Expert Gate (Mixtral w1)',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}block_sparse_moe\\.experts\\.(?<expert>\\d+)\\.w3\\.weight$`),
    component: 'text',
    module: 'moe_expert_up',
    category: 'moe',
    submodule: 'Routed Expert Up (Mixtral w3)',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}block_sparse_moe\\.experts\\.(?<expert>\\d+)\\.w2\\.weight$`),
    component: 'text',
    module: 'moe_expert_down',
    category: 'moe',
    submodule: 'Routed Expert Down (Mixtral w2)',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.experts\\.gate_up_proj.*$`),
    component: 'text',
    module: 'moe_expert_gate_up_fused',
    category: 'moe',
    submodule: 'Stacked 3D Experts Gate-Up',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}mlp\\.experts\\.down_proj.*$`),
    component: 'text',
    module: 'moe_expert_down',
    category: 'moe',
    submodule: 'Stacked 3D Experts Down',
  },
  {
    re: new RegExp(`^${TXT_LAYER_PRE}(?:mlp|block_sparse_moe)\\.experts\\.(?<expert>\\d+)\\..*$`),
    component: 'text',
    module: 'moe_expert',
    category: 'moe',
    submodule: 'Routed Expert',
  },
]

const VISION_GLOBAL_FALLBACK_RE = new RegExp(`^${VISION_BLOCK_GLOBAL_PRE}`)
const VISION_LOCAL_FALLBACK_RE = new RegExp(`^${VISION_BLOCK_LOCAL_PRE}`)
const TXT_LAYER_FALLBACK_RE = new RegExp(`^${ANY_TEXT_LAYER_PRE}`)

export function mapTensorDetailed(name: string): MappingResult {
  // Check scales before broad expert rules can treat them as model parameters.
  const scale = name.endsWith('.weight_scale') || name.includes('weight_scale_inv') || name.includes('.scales')
  for (const rule of scale ? [] : RULES) {
    const m = rule.re.exec(name)
    if (m) {
      const groups = m.groups || {}
      const layer = groups.layer !== undefined ? parseInt(groups.layer, 10) : null
      const expert = groups.expert !== undefined ? parseInt(groups.expert, 10) : null
      return {
        component: rule.component,
        layer,
        module: rule.module,
        category: rule.category,
        expert,
        submodule: rule.submodule,
        visionStage: rule.visionStage,
      }
    }
  }

  let component: ModelComponent = 'unknown'
  let layer: number | null = null
  let visionStage: 'local' | 'global' | undefined

  const vg = VISION_GLOBAL_FALLBACK_RE.exec(name)
  if (vg?.groups?.layer !== undefined) {
    component = 'vision'
    layer = parseInt(vg.groups.layer, 10)
    visionStage = 'global'
  } else {
    const vl = VISION_LOCAL_FALLBACK_RE.exec(name)
    if (vl?.groups?.layer !== undefined) {
      component = 'vision'
      layer = parseInt(vl.groups.layer, 10)
      visionStage = 'local'
    } else {
      const tl = TXT_LAYER_FALLBACK_RE.exec(name)
      if (tl?.groups?.layer !== undefined) {
        component = 'text'
        layer = parseInt(tl.groups.layer, 10)
      } else if (
        name.startsWith('vision_tower.') ||
        name.startsWith('vision_model.') ||
        name.startsWith('visual.') ||
        name.startsWith('vit.') ||
        name.startsWith('dinov2.')
      ) {
        component = 'vision'
      } else if (name.startsWith('multi_modal_projector.') || name.startsWith('mlp1.')) {
        component = 'projector'
      } else if (name.startsWith('language_model.') || name.startsWith('model.') || name.startsWith('transformer.')) {
        component = 'text'
      }
    }
  }

  if (scale) {
    return {
      component,
      layer,
      module: 'quant_scale',
      category: 'quant_scale',
      expert: null,
      submodule: 'Quantization Scale',
      visionStage,
    }
  }

  return {
    component,
    layer,
    module: 'unknown',
    category: 'unknown',
    expert: null,
    submodule: 'Unmapped Tensor',
    visionStage,
  }
}

export function mapTensor(name: string): [number | null, string, string, number | null, string?] {
  const res = mapTensorDetailed(name)
  return [res.layer, res.module, res.category, res.expert, res.submodule]
}

export function annotate(tensors: TensorInfo[]): TensorInfo[] {
  for (const t of tensors) {
    const res = mapTensorDetailed(t.name)
    t.layer = res.layer
    t.module = res.module
    t.category = res.category
    t.expert = res.expert
    t.component = res.component
    t.visionStage = res.visionStage
  }
  return tensors
}
