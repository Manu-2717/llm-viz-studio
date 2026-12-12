# 2D Semantic Diagrams (`engine/semantic/` & `engine/render/`)

This document explains how **LLMViz Studio** constructs and renders interactive publication-grade 2D SVG architecture diagrams from `ArchSpec`.

---

## 1. Module Responsibilities

| File | Role | Key Exports |
| --- | --- | --- |
| `frontend/src/engine/semantic/types.ts` | Defines `SemanticNodeKind`, `DetailPreset` (`1\|2\|3`), `DiagramStage`, `SemanticNode`, `LayoutedNode`, `MagnifiedInset`, `DiagramLayout` | Shared semantic contracts |
| `frontend/src/engine/semantic/tree.ts` | Builds hierarchical semantic node tree respecting layer index (`selectedLayer` / `selectedVisionLayer`), MoE dense-prefix rules, hybrid attention mode, and VLM fusion type | `buildSemanticTree` |
| `frontend/src/engine/semantic/layout.ts` | Computes coordinates for Standard/MLA/Parallel/Post/Sandwich LLM, Pure Vision, Concat VLM, Cross-Attn VLM, Focus Mode, and stacked right-hand `MagnifiedInset` panels | `computeDiagramLayout` |
| `frontend/src/engine/semantic/render.ts` | Emits interactive `<svg>` string with curly braces, semantic pill styling, orthogonal rounded wires + halo wire labels, MoE inset, and clean VLM corridor routing | `renderSemanticDiagram` |
| `frontend/src/engine/render/svg.ts` | Low-level SVG vector builder (`rect`, `text`, `richText`, `arrow`, `leader`, `plusNode`, `otimesNode`, `curlyBrace`, `fmtParams`) | `SVG` class & primitives |
| `frontend/src/engine/render/tokens.ts` | Model-family color accents (`accentFor`), cohesive non-yellow pill tint helper (`pillTint`), theme-aware SVG CSS (`stylesheet` using CSS variables + `light-dark(...)` with light fallbacks) | Theme tokens & CSS |

---

## 2. Progressive Disclosure & Layout Modes

### Detail Presets (`1 · Overview`, `2 · Modules`, `3 · Deep`)
- **Preset 1 (`Overview`):** Collapsed macro blocks (`Attention`, `Feed forward` / `MoE` / `Projector`). If LLM is sparse MoE, displays `drawMoeInset` directly beside the spine with numbered expert index badges (`1 .. N`), converging combine `⊕`, shared expert callout, and `Active / Total` parameter summary.
- **Preset 2 (`Modules`):** Expands module blocks into right-hand `MagnifiedInset` boxes (`Q/K/V/O Projections`, `RoPE` / `QK-Norm`, `SwiGLU` / `2-Layer MLP`, `Projector`, `Vision Attention` / `Vision FFN`), plus stage-filtered expansion in VLMs (`activeStage`).
- **Preset 3 (`Deep`):** Adds atomic math steps inside insets (`Scaled Dot-Product`, `Causal/Sliding/Bidirectional/Prefix Mask + Softmax`, `Value Aggregation`, `SiLU/GELU`, `Elementwise Product`, `MLA` 11-node graph).
- **Focus Mode (`focusedNodeId`):** Isolates any expandable module cleanly centered with breadcrumb return bar and synced layer dropdowns.

On Qwen 4 Text 1, token IDs address the n-gram table. The table feeds gated injection alongside the incoming residual stream. The first skip connection starts after injection.

On Qwen 4 and 3.5, a linear layer expands into fused QKV, causal convolution, a recurrent update, gated normalization and output projection. The attention heatmap is omitted for recurrent layers and for Qwen 4 sparse selection, which depends on the input.

The selected decoder layer controls the RoPE pill, rotary operation and sliding-window callout. Compare layers 2 and 3 in SmolLM3 to see the rotation disappear, or in OLMo 3 to see the switch to full causal attention. Model-wide static diagrams label mixed rotation schedules as RoPE / NoPE.

### Tower Geometries (`layout.ts`)
- **Single-Tower LLM (`computeDiagramLayout`):** Centers spine at `cx = 470` (`blkW = 460`, `totalWidth = 1100` collapsed / `1600` magnified), placing `{ N ×` curly braces on the bottom-left of `repeatedBlockContainer`, `RoPE` pill left of `Attention` (when `positional === 'rope'`), and non-overlapping `heads` / `vocab` / `context` callouts. Note: when `hasMagnified = true`, left-side `heads` callout is positioned above `attnLayouted.y - headLines.length * 20 - 16` to clear the `RoPE` pill.
- **Pure Vision (`computePureVisionLayout`):** Renders `Patchify -> [CLS] / Registers -> Pos Embed -> Bidirectional Vision Block -> Vision Post-Norm -> Classifier/MAP Head` (`visionblockc` indigo-tinted container).
- **Concat VLM (`computeVlmLayout`, `!isCrossAttn`):** Upper LLM decoder (`llmCx = 520`) -> `Multimodal Token Fusion` (`mm_fusion`, `450px` wide) -> forked lower branches (`visCx = 255` Vision + Projector on left, `txtCx = 785` Text Embed + Tokens on right), magnified insets starting at `insetX = 1040`.
- **Cross-Attention VLM (`computeVlmLayout`, `isCrossAttn`, e.g. Mllama):** Offset Vision side tower (`visCx = 250`, leaving clean left margin for `{ N ×` braces) wired via dashed horizontal `K_vis, V_vis (Cross-Attn Bus)` into upper LLM (`llmCx = 740`) and `insetX = 1060`.

---

## 3. Visual Standards & Anti-Overlap Rules

1. **Cohesive Non-Yellow Palette & Theme Support (`tokens.ts`, `render.ts`):**
   - Never hardcode bright yellow (`#fef9c3` / `#fffbeb` / `#eab308`) for activation or attention-core pills.
   - Use `pillTint(accent, weight)` so `.pill-act` and `.pill-router` harmonize subtly with each model's own family accent (`coral`, `violet`, `teal`, `amber`, etc.), `.pill-attn-core` uses cool ice-cyan (`light-dark(#f0f9ff, #153347)`), `.pill-norm` uses `var(--bg-surface-subtle, #f1f5f9)`, and Linear/Projection pills use `var(--bg-surface, #ffffff)` so both light and dark modes stay crisp while preserving `#ffffff` fallbacks for standalone vector exports. Keep `.tagdark` (`#000000`) and `.tagaccent` (`${accent}`) dark enough for `.white` (`#ffffff`) badge text even on `#000000`-accent MoE models.
2. **Unobstructed Internal Attention & SwiGLU Wiring (`layoutAttentionInternals`, `drawDetailEdges`):**
   - Align `scoresLn` and `softmaxLn` (`cx - 105`, `w = 420`) with `ropeLn`/`qkNormLn` (`cx - 105`), and wire `vLn` (`cx + 212`) straight vertically into `ctxLn` (`vTarget.cx + 212`), keeping **>= 100 px clear** of `Scaled Dot-Product` and `Causal Mask + Softmax`.
   - `drawDetailEdges` draws rounded orthogonal elbows and renders edge labels (`Q`, `K`, `V`, `Attn Matrix`, `Normalized Q, K`) with a surface halo (`stroke="var(--bg-surface, #ffffff)"`, `paint-order="stroke"`).
3. **Non-Crossing VLM Left-Tower Inset Leaders (`render.ts`):**
   - For right-column insets (`!isVlmLeftTower`), draw subtle `0.022` fill trapezoid wedges + straight corner leaders.
   - For left-tower VLM insets (`spec.modality === 'vlm' && inset.sourceX < 600` — Projector, Vision Attn, Vision FFN), **do not** draw diagonal trapezoids across the Text tower. Route staggered orthogonal dashed leaders (`gutterX` or left-margin bypass -> `corridorY` below `rightTowerClearY` -> `rightLaneX`) cleanly around the Text tower.
4. **Interactive DOM & Test Contracts:**
   - Interactive nodes carry `data-node-id`, `data-expandable`, `data-expanded`, `role="button"`, `aria-pressed`.
   - Preserve layout invariants checked by `semantic.test.ts` and `layout.test.ts` (`assertNoInsetOverlap`, `<polygon` rays on standard insets, curly brace `.brace`, non-null finite node coords).
