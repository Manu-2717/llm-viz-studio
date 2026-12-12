import type { TensorRef, ModelComponent } from '../../graph/types'
import type { ModelModality, ParamSource } from '../spec'

export type DetailPreset = 1 | 2 | 3
export type DiagramStage = 'all' | 'vision' | 'projector' | 'text'

export type SemanticNodeKind =
  | 'model'
  | 'sample_input'
  | 'tokenized_text'
  | 'tokens_io'
  | 'embedding_group'
  | 'embedding'
  | 'pos_embedding'
  | 'layers_container'
  | 'layer_block'
  | 'residual_add_1'
  | 'residual_add_2'
  | 'ngram_table'
  | 'ple_update'
  | 'norm_1'
  | 'post_attn_norm'
  | 'norm_2'
  | 'post_ffn_norm'
  | 'attention'
  | 'attention_internals'
  | 'q_proj'
  | 'k_proj'
  | 'v_proj'
  | 'qkv_fused'
  | 'o_proj'
  | 'q_norm'
  | 'k_norm'
  | 'qk_norm'
  | 'rope_op'
  | 'mrope_op'
  | 'decoupled_rope'
  | 'attn_scores'
  | 'softmax_op'
  | 'softmax_bidir_op'
  | 'attn_context'
  | 'mla_latent'
  | 'mla_norm'
  | 'ffn'
  | 'ffn_internals'
  | 'gate_proj'
  | 'up_proj'
  | 'gate_up_fused'
  | 'fc1'
  | 'fc2'
  | 'act_op'
  | 'hadamard_op'
  | 'down_proj'
  | 'moe'
  | 'moe_internals'
  | 'moe_router'
  | 'moe_expert_group'
  | 'moe_expert'
  | 'moe_shared'
  | 'final_norm'
  | 'lm_head'
  | 'output_logits'
  // Vision IO & Embeddings
  | 'image_input'
  | 'patch_embed'
  | 'vision_cls_reg'
  | 'vision_pos_embed'
  // Vision Block & Ops
  | 'vision_layers_container'
  | 'vision_layer_block'
  | 'vision_global_layers_container'
  | 'vision_global_layer_block'
  | 'vision_pre_norm'
  | 'vision_norm_1'
  | 'vision_norm_2'
  | 'vision_attention'
  | 'vision_qkv_fused'
  | 'vision_ffn'
  | 'vision_layerscale'
  | 'vision_post_norm'
  | 'vision_head'
  | 'rope_2d_op'
  // Multimodal Projector & Fusion
  | 'projector'
  | 'spatial_merge'
  | 'pixel_unshuffle'
  | 'avg_pool_2d'
  | 'mm_fusion'
  | 'cross_attention'
  | 'cross_gate'

export interface SemanticNode {
  id: string
  kind: SemanticNodeKind
  label: string
  sublabel?: string
  badge?: string
  parent?: string | null
  children?: SemanticNode[]
  tensors?: TensorRef[]
  params?: number | null
  verified_params?: number | null
  estimated_params?: number | null
  param_source?: ParamSource
  is_causal?: boolean
  component?: ModelComponent
  in_dim?: number | string | null
  out_dim?: number | string | null
  shape_str?: string | null
  dtype?: string | null
  is_expandable: boolean
  default_detail_level: DetailPreset
  description?: string
  evidence?: string
  details?: Record<string, any>
  layerIndex?: number
  expertIndex?: number
}

export interface WorkspaceState {
  preset: DetailPreset
  expandedIds: Set<string>
  collapsedIds: Set<string>
  selectedLayer: number
  selectedVisionLayer?: number
  activeStage?: DiagramStage
  selectedNodeId: string | null
  focusedNodeId: string | null // For Focus Mode
}

export interface LayoutedNode extends Omit<SemanticNode, 'children'> {
  x: number
  y: number
  width: number
  height: number
  isExpanded: boolean
  children?: LayoutedNode[]
  // Layout metadata
  cx: number
  topY: number
  bottomY: number
  leftX: number
  rightX: number
}

export interface DataflowEdge {
  fromId: string
  toId: string
  fromX: number
  fromY: number
  toX: number
  toY: number
  label?: string
  badge?: string
  style?: 'solid' | 'dashed'
}

export type MagnifiedInsetKind =
  | 'attention'
  | 'ffn'
  | 'moe'
  | 'vision_attention'
  | 'vision_ffn'
  | 'projector'
  | 'cross_attention'

export interface MagnifiedInset {
  id: string
  kind: MagnifiedInsetKind
  title: string
  sourceNodeId: string
  sourceX: number
  sourceTopY: number
  sourceBottomY: number
  x: number
  y: number
  width: number
  height: number
  children: LayoutedNode[]
  edges: DataflowEdge[]
}

export interface DiagramLayout {
  width: number
  height: number
  viewBox: string
  modality?: ModelModality
  rootNodes: LayoutedNode[]
  allNodes: Map<string, LayoutedNode>
  residualRails: {
    startCx: number
    startY: number
    railX: number
    endY: number
    endCx: number
  }[]
  spineEdges?: DataflowEdge[]
  internalEdges?: DataflowEdge[]
  magnifiedInsets?: MagnifiedInset[]
  callouts: {
    x: number
    y: number
    lines: [string, string][][]
    targetX: number
    targetY: number
  }[]
  outerContainer?: {
    x: number
    y: number
    w: number
    h: number
    label?: string
  }
  repeatedBlockContainer?: {
    x: number
    y: number
    w: number
    h: number
    numLayers: number
    label?: string
  }
  visionOuterContainer?: {
    x: number
    y: number
    w: number
    h: number
    label?: string
  }
  visionRepeatedBlockContainer?: {
    x: number
    y: number
    w: number
    h: number
    numLayers: number
    numGlobalLayers?: number
    label?: string
  }
}
