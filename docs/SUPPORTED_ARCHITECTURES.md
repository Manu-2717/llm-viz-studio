# Supported Architectures & Extension Matrix

This file is the canonical inventory of what **LLMViz Studio** supports across TypeScript config parsing, SafeTensors weight mapping, 2D semantic diagrams, 3D Tensor Atlas, and FastAPI backend parity—along with known gaps and a checklist for adding or requesting new architectures.

> **Maintenance Rule:** Whenever a PR adds a `model_type`, projector, attention variant, topology rule, or SafeTensors mapping regex, update this matrix in the same PR.

---

## 1. Quick Support Legend

- **Full Parity**: Config parsing (`spec.ts` + `spec.py`), SafeTensors weight mapping (`mapping.ts` + `mapping.py`), 2D SVG, 3D Atlas, Live Explanation tour, and automated fixture tests all match.
- **Frontend Spec + Partial Tensor Map**: `parseConfig` computes accurate specs/layers/2D/3D diagrams from `config.json`, while newer checkpoint-specific tensor keys (`hyper_connection_mixer`, `linear_attn.*`, etc.) currently bucket some tensors as `unknown` during SafeTensors inspection.
- **Summary-Only / Heuristic Hybrid**: Hybrid non-attention mixers (linear attention / SSM / Mamba / conv) are detected via metadata (`hybrid_note` / `layer_types`) and rendered through the token-mixer abstraction rather than custom matrix-math internals.

---

## 2. Large Language Models (Text-Only Decoders)

| Family / `model_type` | Key Architectural Traits Handled | TS Spec & 2D/3D | SafeTensors Map | Backend Parity (`spec.py` / `mapping.py`) | Reference Fixture(s) |
| --- | --- | --- | --- | --- | --- |
| **Llama 2 / 3 / 3.1 / 3.2 / SmolLM2** (`llama`) | Pre-RMSNorm, GQA/MHA, RoPE (`10000` default), SwiGLU | Full | Full (`model.layers.*`) | Full (`qkv`, `gate/up/down`) | `llama3_8b.json` |
| **Qwen 2 / 2.5** (`qwen2`) | Pre-RMSNorm, GQA, QKV bias on (`attention_bias` default `true`, `o_proj_bias: false`), RoPE | Full | Full | Full | `qwen` fixtures |
| **Qwen 3** (`qwen3`) | Pre-RMSNorm, GQA, per-head QK-Norm (`q_norm`/`k_norm`), SwiGLU, RoPE | Full | Full | Full | `qwen3_06b.json`, `Qwen_Qwen3-0.6B.json` |
| **Qwen 3 MoE** (`qwen3_moe`) | Sparse MoE (routed + optional `decoder_sparse_step` / `mlp_only_layers`), QK-Norm, stacked 3D or indexed experts | Full | Full | Full | `qwen3_moe.json` |
| **Qwen 3.5 / Qwen 3 Next** (`qwen3_5`, `qwen3.5`, `qwen3_next`) | QK-Norm, Gated-DeltaNet / linear-attention hybrid annotations (`_hybrid_note` / `layer_types`) | Spec + Partial Hybrid | Standard attn/MLP full; `linear_attn.*` partial (`unknown`) | `qwen3_next` in `QK_NORM_MODEL_TYPES` & `MOE_TYPES`; TS also recognizes `qwen3_5` | `test` parity |
| **Mixtral** (`mixtral`) | Sliding-window attention, sparse MoE (`num_local_experts`, `block_sparse_moe.gate`, `experts.*.w1/w2/w3`) | Full | Full | Full | `mistralai_Mixtral-8x7B-v0.1.json` |
| **Mistral Dense** (`mistral`) | GQA + uniform sliding-window attention (`sliding_window`) | Full | Full | Full | — |
| **DeepSeek-V2 / V3 / Lite** (`deepseek_v2`, `deepseek_v3`) | Multi-Head Latent Attention (MLA: `kv_lora_rank`, `q_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim`), `first_k_dense_replace` dense prefix layers, routed + shared experts, `weight_scale_inv` FP8 scale filtering | Full | Full (FP8 scales grouped as `quant_scale`) | Full | `deepseek-ai_DeepSeek-V2-Lite.json`, `Semantic/Validation` DeepSeek-V3 |
| **GLM-4 / GLM-4 MoE** (`glm`, `glm4_moe`) | MoE routing + shared/routed experts (`glm4_moe` in `MOE_TYPES`) | Full | Standard HF + MoE | Full (`MOE_TYPES`) | — |
| **Gemma 2 / Gemma 3 Text** (`gemma2`, `gemma3_text`) | 4-Norm Sandwich (`pre` + `post_attn_norm` + `post_ffn_norm`), alternating or `sliding_window_pattern` local/global masks, QK-Norm (`gemma3*`) | Full | Full | Full | `unsloth_gemma-2-2b.json` |
| **OLMo 3** (`olmo3`) | Full-width Q/K RMSNorm, post-attention and post-FFN norms, per-layer local/global masks | TS + Python | Standard HF projections and post norms | Layer-aware | [7B Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct/blob/main/config.json), `olmo3_7b.json` |
| **SmolLM3** (`smollm3`) | GQA, mixed RoPE and NoPE layers, tied embeddings on 3B | TS + Python | Standard HF projections | Layer-aware | [3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/main/config.json), `smollm3_3b.json` |
| **OLMo 2** (`olmo2`) | Post-Norm ordering (`norm_mode: 'post'`), full-width QK-Norm (`qk_norm_per_head: false`) | Full | Standard HF `q/k/v/o` + norms | Full | `semantic.test.ts` |
| **Phi-3 / Phi-4** (`phi3`, `phi4`) | Fused `qkv_proj` (`attention_qkv_fused`) + fused `gate_up_proj` (`mlp_gate_up_fused`), RMSNorm, GQA/MHA | Full | Full (`qkv_proj`, `gate_up_proj`, `down_proj`) | Full | `mapping.test.ts`, `validation.test.ts` |
| **Falcon** (`falcon`) | Multi-Query Attention (`MQA`), Parallel Residual (`parallel_attn`, `Shared LayerNorm`), ALiBi or RoPE | Full | `query_key_value` / parallel layout | `parallel_block` in TS & Py | `tiiuae_falcon-7b.json` |
| **GPT-NeoX / Pythia / GPT-J / CodeGen / Phi-1/2 / Cohere** (`gpt_neox`, `gptj`, `codegen`, `phi`, `cohere`) | Parallel Attention + MLP residual stream (`norm_mode: 'parallel'`), LayerNorm / parallel norms | Full | GPT-NeoX / standard mappings | Full | `EleutherAI_pythia-160m.json` |
| **GPT-2 / OPT / BLOOM** (`gpt2`, `opt`, `bloom`) | Classic non-gated 2-layer MLP (`fc1`/`fc2`), Conv1D weights, learned positional embeddings (`wpe`) or ALiBi (`bloom`), LayerNorm | Full | Full (`c_attn`/`c_proj`/`c_fc`) | Full | `validation.test.ts` |
| **MiniCPM5 MoE / DBRX / Arctic** (`minicpm5_moe`, `dbrx`, `arctic`) | Sparse MoE configs (`n_routed_experts`, `n_shared_experts`) parsed dynamically via generic `nExperts` extractor | Spec + 2D/3D full | Maps standard + MoE keys (`e_score_correction_bias` unmapped) | `dbrx`/`arctic` in TS `MOE_TYPES` (`minicpm5_moe` via `spec.moe`) | Live verified |

---

## 3. Pure Vision Encoders

All Pure Vision encoders enforce **bidirectional (non-causal)** attention (`is_causal = false`) and filter out LLM-only metrics (Vocab Size, Context Length, KV Cache). Dual-encoder repos (`CLIPModel`, `SiglipModel`, `Siglip2Model`) automatically isolate and display the **Vision Encoder**.

| Family | `model_type` / `architectures` | Stem, Positional & Head Details | Reference Fixture |
| --- | --- | --- | --- |
| **ViT** | `vit` / `ViTModel`, `ViTForImageClassification` | Conv2d `patch_embed`, `[CLS]` token, `learned_abs` pos embed, bidirectional MHA, LayerNorm pre-norm, `vision_post_norm` + classifier/pooler head | `vit_base.json`, `google_vit-base-patch16-224.json` |
| **CLIP Vision** | `clip_vision_model`, `CLIPModel`, `CLIPVisionModel*` | Conv2d `patch_embed`, `[CLS]`, `learned_abs`, **vision pre-layernorm**, `quick_gelu` MLP, `vision_post_norm` | `clip_vit_l14.json` |
| **SigLIP / SigLIP2** | `siglip_vision_model`, `siglip2_vision_model`, `SiglipModel`, `Siglip2Model` | Conv2d `patch_embed`, **no `[CLS]` token**, `learned_abs` (or `rope_2d`), bidirectional MHA, **MAP (`MultiheadAttentionPoolingHead`)** readout; handles HF `to_diff_dict()` defaults & NaFlex `num_patches` | `siglip_so400m.json` |
| **DINOv2 (+ Registers)** | `dinov2`, `dinov2_with_registers` / `Dinov2*Model` | Conv2d `patch_embed`, `[CLS]` + **`register_tokens`** (default `4` for `dinov2_with_registers`), `learned_abs`, **LayerScale** scalars (`ls1`/`ls2`), `vision_post_norm` | `dinov2_reg.json` |
| **Pixtral Standalone Vision** | `pixtral` / `PixtralVisionModel` | Conv2d, no `[CLS]`, `rope_2d`, RMSNorm, SwiGLU MLP (`post_norm = false`) | Covered via Mistral3/Pixtral |
| **InternViT** | `intern_vit_6b`, `internvl_vision` / `InternVisionModel` | Conv2d, `[CLS]`, LayerScale scalars, optional QK-Norm & RMSNorm | Covered via InternVL |

---

## 4. Vision-Language Models (VLMs) & Projectors

VLMs combine a **Vision Encoder Tower** + **Multimodal Projector / Merger** + **LLM Text Decoder** with either **Token Concatenation** or **Cross-Attention** fusion.

| Family (`model_type`) | Vision Tower | Projector Kind | Fusion & Attention Masks | Backend Parity | Reference Fixture |
| --- | --- | --- | --- | --- | --- |
| **Qwen2-VL / Qwen2.5-VL** (`qwen2_vl`, `qwen2_5_vl`) | Conv3d (`temporal_patch_size=2`), 2D RoPE, RMSNorm, SwiGLU (`qwen2_5_vl`), `windowed_plus_full` (`fullatt_block_indexes`) | `qwen_spatial_merger` (`2x2` spatial concat + RMSNorm/LN + 2-layer GELU MLP) | `token_concat`, 3D `M-RoPE` (`mrope_section`), QKV bias default `true` on Qwen2 | Full | `qwen2_5_vl_7b.json`, `Qwen_Qwen2.5-VL-7B-Instruct.json` |
| **Qwen3-VL / Qwen3-VL-MoE** (`qwen3_vl`, `qwen3_vl_moe`) | Conv3d, 2D RoPE, no `post_norm`, fused QKV, `linear_fc1`/`linear_fc2` | `qwen_spatial_merger` (`visual.merger.norm` + `linear_fc1`/`linear_fc2`) | `token_concat`, `M-RoPE`, QK-Norm, dense or 128-expert stacked 3D MoE | Full (PR #45) | `qwen3_vl_moe.json` |
| **Qwen4-MoE** (`qwen4_moe`) | Conv3d (`qwen4_moe_vision`), `spatial_merge_size` | `qwen_spatial_merger` | `token_concat`, QK-Norm, stacked 3D MoE | `qwen4_moe*` in `QK_NORM_MODEL_TYPES`; TS + Py spec pass, `hyper_connection_mixer` & `deepstack_merger` tensors not yet mapped (`unknown`) | `tests/fixtures/qwen4_config.json` |
| **Gemma 3** (`gemma3`) | SigLIP-style Conv2d, no `[CLS]` | `gemma3_avg_pool_proj` (`AvgPool2d` -> `mm_soft_emb_norm` -> Linear projection to `mm_tokens_per_image=256`) | `token_concat` with **`prefix_bidirectional` image mask**, text `sandwich` 4-norm + hybrid `sliding_window_pattern=6` + QK-Norm | Full | `gemma3_4b.json`, `unsloth_gemma-3-4b-it.json` |
| **Llama-3.2-Vision / Mllama** (`mllama`) | `mllama_vision_model`: Conv2d, `[CLS]`, `gated_tile_learned` positional embed, `num_global_layers` global + local blocks | `linear` multi-layer intermediate feature projection | **`cross_attention`** (`cross_attention_layers`, `cross_gate` scalars on attention & MLP, horizontal Cross-Attn Bus) | Full | `llama3_2_11b_vision.json` |
| **Mistral3 / Pixtral** (`mistral3`, `pixtral`) | `pixtral` Conv2d, 2D RoPE, SwiGLU, RMSNorm | `pixtral_patch_merger` (`norm` + `merging_layer` + `linear_1` + `linear_2`, `2x2`) | `token_concat`, Mistral GQA + optional sliding window | Full (0/585 unmapped on `Mistral-Small-3.1-24B`) | `pixtral_12b.json` |
| **LLaVA-1.5 / LLaVA-NeXT / OneVision** (`llava`, `llava_next`) | CLIP / SigLIP | `mlp2x_gelu` (`multi_modal_projector.linear_1`/`linear_2`) or `linear` | `token_concat`, Llama/Qwen text backbone (supports HF `diff_dict` defaults) | Full | `llava_1_5_7b.json`, `llava-hf_llava-1.5-7b-hf.json` |
| **PaliGemma** (`paligemma`) | SigLIP | `linear` | `token_concat` (`image_token_bidirectional: true` -> prefix bidirectional mask) | Full | `mapping.test.ts` |
| **InternVL 2 / 2.5** (`internvl_chat`, `internvl`) | InternViT | `pixel_unshuffle_mlp` (`downsample_ratio`, `mlp1.0/1/3`) | `token_concat`, `llm_config` / `text_config` unwrapping | Spec + Projector full; InternLM `wqkv` keys partial | `internvl2_5_8b.json` |

---

## 5. Known Gaps & Unsupported Scopes (Avoid Loopholes)

Be transparent about what is **not** yet fully supported so users never see silent misrepresentation:

1. **Non-Transformer / Exotic Sublayer Weights:** Models with `hyper_connection_mixer` (`Qwen4-35B-A3B`), `linear_attn.*` (Gated-DeltaNet / KDA), Mamba/SSM layers, or `deepstack_merger_list` (`Qwen3-VL-MoE` deepstack features) parse cleanly at config level, **but those specific SafeTensors tensors map to `unknown`** until explicit patterns are added in `mapping.ts` + `mapping.py`.
2. **Router Auxiliary Biases & Custom Offsets:** Tensors like `mlp.gate.e_score_correction_bias` (MiniCPM5) or `self_attn.softmax_offset` map to `unknown` (`0.2%` of weights; they do not distort main parameter verification).
3. **Pure Audio, Speech, Robotics, Diffusion, & Text-to-Image/Video:** Models without standard causal decoder or vision encoder config fields (e.g., UNet/DiT image/video generators, pure TTS/ASR checkpoints) raise clean explicit parse errors rather than guessing.
4. **Backend (`spec.py`) vs Frontend (`spec.ts`) Minor Deltas:**
   - `MOE_TYPES` in `frontend/src/graph/topology.ts` includes `dbrx` and `arctic` (in addition to `spec.moe` detection), whereas `backend/app/graph/topology.py` lists `qwen3_vl_moe` explicitly (`spec.moe` handles DBRX/Arctic dynamically when `num_experts > 1`).
   - `frontend/src/engine/spec.ts` explicitly checks `qwen3_5` / `qwen3.5` in `QK_NORM_MODEL_TYPES` (verify `backend/app/engine/spec.py` whenever expanding Qwen3.5 parity).

---

## 6. How to Add or Request a New Architecture

### Checklist for Requesting an Architecture (GitHub Issue)
Include:
1. Public ungated Hugging Face repo ID (e.g., `org/model-name`) and its `config.json` `model_type` + `architectures`.
2. Modality (`llm`, `vision`, or `vlm`) and distinctive architectural primitives (attention mask, QK-norm, norm mode, RoPE/M-RoPE, MoE routing, projector/merger type, hybrid layers).
3. Sample `model.safetensors.index.json` key patterns if tensor names deviate from standard `model.layers.{i}.*` / `visual.*`.

### Checklist for Implementing an Architecture (Contributors / Agents)
1. **Spec Normalization (TS + Python):** Update `frontend/src/engine/spec.ts` and `backend/app/engine/spec.py` (`QK_NORM_MODEL_TYPES`, `POST_NORM_MODEL_TYPES`, `SANDWICH_NORM_MODEL_TYPES`, `VISION_MODEL_TYPES`, `parseVisionConfig`, `parseProjectorConfig`, `parseFusionConfig`).
2. **SafeTensors Tensor Mapping (TS + Python):** Add prefix/suffix regexes in `frontend/src/graph/mapping.ts` and `backend/app/graph/mapping.py`, plus `MOE_TYPES` / node wiring in `topology.ts` and `topology.py`.
3. **2D Semantic View:** Verify `engine/semantic/tree.ts`, `layout.ts`, and `render.ts` expand and label all new layers, masks, and projectors without overlaps.
4. **3D Atlas Plugins:** Prefer adding a targeted plugin via `registerArchPlugin`, `registerMixer`, `registerFfn`, `registerTopology`, `registerVision`, `registerProjector`, or `registerFlowAnimator` in `visualization/diagram/atlas/` (instead of hardcoding `if (modelType)` branches in `Scene3DCanvas.tsx`). Ensure `flowSimulation.ts` and `scene3dNarration.ts` emit matching steps and chapters.
5. **Fixtures & Verification:** Add a stripped JSON fixture under `backend/tests/fixtures/` (and/or `atlas/__fixtures__/`), add Vitest + Pytest parity assertions checking zero unexpected `unknown` tensors, run `npm run check:all`, and **update this file**.
