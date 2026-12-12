# Tensor Atlas (`diagram/atlas`)

The 3D view renders an **AtlasLayout**: one vertical residual stream per tower (vision -> projector -> text), with one layer opened in detail and every other layer condensed along the same stream. Each tensor's `dx / dy` comes from its real shape, its shader grid shows true cell counts, and each walkthrough step maps to one `AtlasFlow`.

Use `b.section` with the IDs of the blocks a camera shortcut should frame. The layout stores these in `AtlasSection.blockIds`. Decoder-only layouts widen world-space geometry and connectors before computing bounds. Cell counts and model dimensions stay unchanged.

Set `AtlasOptions.depth` to `compact`, `standard` (default), or `expanded`. The atlas applies this choice before computing camera bounds. Plugins should supply the original z coordinates and physical depths, with logical cell counts independent of spacing.

When `cfg.table` is present, `parts/ngram.ts` injects the per-layer embedding before the first mixer. Pass its output to the residual skip and normalization paths. Shard depth is independent of sequence length.

The `gated-delta` mixer consumes the shared steps in `engine/semantic/delta.ts`. Keep the state block independent of sequence length and reuse the common output projection. The text layer selector resolves the mixer before layout.

## Unified Plugin System

All architecture-building **and** 3D animation logic lives in pluggable registries (`plugins.ts`, `animators.ts`, `builtins.ts`):

| Extension point | Register with | When it runs |
| --- | --- | --- |
| **ArchPlugin** | `registerArchPlugin` | Refines `LayerCfg` per layer from `ArchSpec` (masks, MLA widths, parallel topology, sliding windows, M-RoPE). |
| **MixerPlugin** | `registerMixer` | Builds a layer's token-mixing sub-layer inside `buildDetailedLayer` (softmax attention, state-space/recurrent mixer). |
| **FfnPlugin** | `registerFfn` | Builds a layer's FFN / MoE sub-layer (dense gated MLP, classic 2-layer MLP, sparse MoE router + active/idle experts). |
| **TopologyPlugin** | `registerTopology` | Wires residual adds, normalization order (`pre` / `post` / `sandwich`), and `parallel` branches. |
| **VisionPlugin** | `registerVision` | Builds vision patch embedding stems (`buildInput`) and post-norm / pooling / classification heads (`buildOutput`). |
| **ProjectorPlugin** | `registerProjector` | Builds multimodal vision -> text connectors (`gemma3_avg_pool_proj`, `qwen_spatial_merger`, `pixel_unshuffle_mlp`, `linear`, MLP). |
| **FlowAnimatorPlugin** | `registerFlowAnimator` | Drives per-frame 3D tensor fills, operand bands, focus cells, data threads, and cell readouts for each `FlowKind`. |

Most specific (newest-registered) matching plugin wins. Built-ins are registered lowest-priority first in `builtins.ts` and `animators.ts`, so calling any `register*` API from external code or a new module cleanly adds or overrides behavior.

## Layer and Tour Contract

`atlas.test.ts` runs against real Hugging Face configs in `__fixtures__/` and verifies every preset and stage:

1. Every stage in `buildFlowTimeline` (for `preset` 1, 2, 3) exists in `atlas.flows` with valid block IDs.
2. Non-opened layers before and after the selected layer wire sequentially into `layer_stack_before` / `layer_stack_after` (`cascade` flows) without skipping intermediate layers.
3. All built-in plugins (`arch`, `mixer`, `ffn`, `topology`, `vision`, `projector`, `animator`) resolve cleanly across LLMs, Vision encoders, and VLMs (including Gemma 3 4B's 4-norm sandwich, `AvgPool2d`, and hybrid prefix+sliding attention).
