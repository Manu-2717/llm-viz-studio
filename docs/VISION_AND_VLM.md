# Vision & Multimodal (VLM) Architecture Guide

This guide explains how **LLMViz Studio** parses, verifies, and visualizes **Pure Vision Encoders** (`modality: 'vision'`) and **Vision-Language Models** (`modality: 'vlm'`).

Qwen 4 and Qwen 3.5 combine a vision encoder, spatial merger and hybrid text decoder. The presets use dynamic image sizes. Their multimodal rotary sections come from `text_config.rope_parameters.mrope_section`. Qwen 4 text layer 1 also reads hashed token history through a per-layer embedding table. Change the text layer independently of the vision selection to inspect the mixer schedule.

---

## 1. Pure Vision Encoders (`parseVisionConfig`)

Pure Vision configs enter via `VISION_MODEL_TYPES`, `VISION_ARCHITECTURES`, `DUAL_ENCODER_ARCHITECTURES` (`CLIPModel`, `SiglipModel`, `Siglip2Model`), or image-only patch configs without text vocabularies.

### Patch Embeddings & Special Tokens
- **Patch Embed Kind (`patch_embed_kind`):**
  - `'conv2d'` (`patch_size × patch_size × in_channels -> D_v`) for ViT, CLIP, SigLIP, DINOv2, Pixtral, InternViT, Gemma 3 Vision, and Mllama.
  - `'conv3d'` (`temporal_patch_size × P × P × C -> D_v`, default `temporal_patch_size = 2`) for Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3-VL-MoE, and Qwen4-MoE (`QWEN_VL_MODEL_TYPES`).
- **`to_diff_dict()` & NaFlex Defaults (`spec.ts`):** Handles minimal SigLIP/SigLIP2 diff configs missing `hidden_size` (`768`), `intermediate_size` (`3072`), `num_hidden_layers` (`12`), `num_attention_heads` (`12`), `patch_size` (`16`), or using explicit `num_patches` when `image_size === null` (NaFlex dynamic resolution).
- **Token Count Formula:**
  `num_vision_tokens = (has_cls_token ? 1 : 0) + num_register_tokens + num_patches`
  - `has_cls_token = false` by default for SigLIP / SigLIP2 / PaliGemma / Gemma 3 / Qwen-VL / Pixtral (`noClsTypes`).
  - `num_register_tokens = 4` by default for `dinov2_with_registers`.

### Vision Positional Encodings & Block Variants
- **`learned_abs`:** ViT, CLIP, SigLIP, DINOv2, InternViT.
- **`rope_2d`:** Qwen-VL family, Pixtral, or any vision config specifying `rope_theta`.
- **`gated_tile_learned`:** Llama-3.2-Vision (`mllama_vision_model`) with `gated_positional_embedding`, `pre_tile_positional_embedding`, `post_tile_positional_embedding`, and `num_global_layers` global blocks stacked above local blocks.
- **Vision Attention Modes:**
  - Bidirectional full (`attention_mode: 'bidirectional'`, `is_causal = false`).
  - Windowed + periodic full layers (`windowed_plus_full` with `fullatt_block_indexes` in Qwen2.5-VL).
- **Norms, LayerScale & Heads:** Detects `vision_pre_norm` (CLIP/Pixtral), `vision_post_norm` (omitted on Pixtral & Qwen3-VL* vision towers), `layerscale` (`dinov2*`, `intern_vit_6b`), `qkv_fused` (`visual.blocks.*.attn.qkv`), `swiglu` (`pixtral`, `qwen2_5_vl+` SiLU), and `MAP` pooling vs `[CLS]` classifier heads (`vision_head`).

---

## 2. Multimodal Projectors & Connectors (`parseProjectorConfig`)

| `ProjectorKind` | Used By | Structural Behavior | Tensor Patterns (`mapping.ts` / `.py`) |
| --- | --- | --- | --- |
| `qwen_spatial_merger` | Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3-VL-MoE, Qwen4-MoE | Groups `spatial_merge_size × spatial_merge_size` (`2x2`) adjacent patches (`4 * D_v`) -> RMSNorm/LN -> 2-layer GELU MLP -> `D_text` | `visual.merger.(ln_q\|norm)`, `visual.merger.(mlp.0\|linear_fc1)`, `visual.merger.(mlp.2\|linear_fc2)` |
| `gemma3_avg_pool_proj` | Gemma 3 | Spatial `AvgPool2d` (`4x4` down to `mm_tokens_per_image = 256` tokens) -> `mm_soft_emb_norm` -> Linear projection (`D_v -> D_text`) | `multi_modal_projector.mm_soft_emb_norm.weight`, `mm_input_projection_weight` |
| `pixtral_patch_merger` | Mistral3, Pixtral VLM | Pre-merger `norm` -> `2x2` `merging_layer` -> Linear 1 -> GELU -> Linear 2 | `multi_modal_projector.patch_merger.*`, `multi_modal_projector.norm`, `linear_1`, `linear_2` |
| `pixel_unshuffle_mlp` | InternVL 2 / 2.5 | `downsample_ratio` (`0.5` -> `2x2` pixel unshuffle -> `4 * D_v`) -> Norm -> 2-layer GELU MLP | `mlp1.0`, `mlp1.1`, `mlp1.3` |
| `mlp2x_gelu` | LLaVA-1.5 / NeXT / OneVision | Linear 1 (`D_v -> D_text`) -> GELU -> Linear 2 (`D_text -> D_text`) | `multi_modal_projector.linear_1`, `linear_2` |
| `linear` | PaliGemma, Mllama, linear LLaVA | Single linear projection (concatenating `1 + intermediate_layers_indices.length` vision streams in Mllama) | `multi_modal_projector.linear.*` / `.weight` |

---

## 3. Fusion Strategies (`parseFusionConfig`)

1. **Token Concatenation (`strategy: 'token_concat'`):**
   - Visual projector tokens are spliced into the text token sequence at `image_token_index` (`image_token_id`) prior to the LLM decoder layers.
   - **Qwen-VL 3D M-RoPE:** `mrope_section` (e.g. `[24, 20, 20]` / `[16, 24, 24]`) encodes temporal, height, and width coordinates in text/vision attention.
   - **Gemma 3 / PaliGemma Prefix-Bidirectional Mask:** Image tokens attend bidirectionally to each other (`image_token_bidirectional: true`) while text tokens remain causal (or sliding-window local on non-global Gemma 3 layers).
2. **Cross-Attention (`strategy: 'cross_attention'`):**
   - Used by **Llama-3.2-Vision (`mllama`)**: Vision tokens are never concatenated into `tokens_io`; instead, projected vision features feed as `K_vis, V_vis` into gated `cross_attention` layers listed in `text_config.cross_attention_layers` (with `cross_attn_gate` / `cross_mlp_gate` tanh gates).

---

## 4. SafeTensors Verification & UI Controls

- **Vision SafeTensors Invariants (`verifySpecAgainstTensors`):**
  - Verifies `vision_patch_embed.weight` rank & kernel dimensions (`4D [D_v, C, P, P]` for `conv2d` vs `5D [D_v, C, T_p, P, P]` for `conv3d`), flagging shape mismatches explicitly (`patch_embed_shape`).
  - Reconciles `has_cls_token` and `qkv_fused` against inspected shard headers (`completeCheckpoint` prevents false negatives on partial shards).
- **Workspace Controls (`DiagramView.tsx`, `flowSimulation.ts`):**
  - **Stage Filter (`All | Vision | Projector | Text`):** Available on VLMs in both 2D and 3D to spotlight or isolate individual towers.
  - **Dual Layer Pickers:** Separate `Vision {i}` selector (tagging `Full Attn` vs `Windowed` on Qwen2.5-VL) and `Text {i}` selector (tagging `Cross-Attn`, `Full Attn` vs `Sliding`, `Dense` vs `MoE`).
  - **Image Presets (`Native`, `224x224`, `384x384`, `Dynamic`):** Drive live token/patch simulation inside `Watch Live Explanation` (`buildVisionPatches`).
