# 3D Tensor Atlas, WebGL2 Shaders & Live Explanation (`atlas/` & `inference/`)

This document explains how the interactive 3D tensor workspace (`Scene3DCanvas`) and the synchronized walkthrough modal (`Watch Live Explanation`) work.

---

## 1. Modular 3D Tensor Atlas (`frontend/src/visualization/diagram/atlas/`)

On Qwen 4 select Text 1, then N-gram table. The weight block axes show row width, rows per shard and shard count. Gather concatenates 16 vectors into 2,048 features. The gated update adds the projected value and its dilated causal convolution to the four streams before DeltaNet. The tour illustrates the data flow without calculating actual token hashes.

Choose Qwen 4 and jump to Gated DeltaNet on text layer 2. The state block has one key-by-value matrix per value head. Switch to layer 3 and jump to Indexed GQA to see the query gate and grouped keys and values. The causal mask shows eligible positions. The configured budget limits retrieved tokens, and the actual selection depends on inference.

Rather than hardcoding model branches inside the WebGL loop, the 3D builder uses 7 composable plugin registries (`plugins.ts`, `animators.ts`), with **built-ins registered lowest-priority first** (`builtins.ts`) so newest-registered matching plugins win:

| Registry / File | Register Function | Purpose |
| --- | --- | --- |
| `ArchPlugin` (`plugins.ts`, `builtins.ts`) | `registerArchPlugin` | Refines per-layer `LayerCfg` (`vlm-prefix-mask`, `sliding-window`, `mla`, `parallel-block`, `windowed-vision-attention`) |
| `MixerPlugin` (`parts/attention.ts`, `parts/tokenMixer.ts`) | `registerMixer` | Builds token-mixing tensors (`Q/K/V/O`, QK-norm, scores, context, or abstract token-mixer block) |
| `FfnPlugin` (`parts/mlp.ts`, `parts/moe.ts`) | `registerFfn` | Builds dense gated/2-layer MLP or sparse MoE (`router`, `active` + `idle` expert grids, optional `shared` experts) |
| `TopologyPlugin` (`topologies.ts`) | `registerTopology` | Wires residual adds and normalization order (`sequentialTopology` for `pre`/`post`/`sandwich`; `parallelTopology` for `parallel`) |
| `VisionPlugin` (`sections.ts`) | `registerVision` | Builds vision patchify/CLS/register/pos-embed stems and output heads |
| `ProjectorPlugin` (`sections.ts`) | `registerProjector` | Builds multimodal connectors (`gemma3_avg_pool_proj`, `qwen_spatial_merger`, `pixel_unshuffle_mlp`, etc.) |
| `FlowAnimatorPlugin` (`animators.ts`) | `registerFlowAnimator` | Drives per-frame `setFill`, `setBands`, `setFocusCell`, 3D particle `addThread`, and formula readouts for `matmul`, `attn`, `context`, `lookup`, `add`, `map`, `cascade`, `focus` |

### Atlas Build & Verification Contract
- `buildAtlas.ts` builds one vertical residual stream per tower (`vision -> projector -> text`), opening `selectedLayer` (`layer.ts`) in full detail (`layerConfig.ts`) and condensing preceding/following layers into sequential blocks (`layer_stack_before` / `layer_stack_after`).
- `atlas.test.ts` enforces that across all fixtures and Presets `1..3`, every stage from `buildFlowTimeline` exists in `atlas.flows` with valid block IDs and sequential `cascade` animators never skip intermediate layers.

---

## 2. WebGL2 Rendering & Camera Controls (`Scene3DCanvas.tsx`, `scene3dModels.ts`)

### Custom `THREE.GLSL3` Tensor Shader & Live Theme Sync
- Each tensor block uses `createTensorMaterial` (`scene3dModels.ts`) rendering:
  - Zoom-adaptive grid lines every `1`, `16`, and `256` cells (`orange` major markers).
  - Signed pseudo-random activation/weight dot glyphs inside cells.
  - Attention mask hatching (`MASK.causal`, `MASK.sliding`, `MASK.prefix`, `MASK.windowed`, `MASK.bidir`).
  - Dynamic animation uniforms: `uFill` (sweep progress), `uBandA` / `uBandB` (highlighted row/column operand bands), `uFocusCell` (hovered cell), and theme-synced `uBg` (`#0f172a` in dark mode, `STUDIO_BG` in light mode).
- `Scene3DCanvas` subscribes to `themechange` and `[atlas, theme]` to update WebGL `clearColor`, background gradient textures, `uBg` uniforms, 3D text planes, and section subtitle pills cleanly without snapping the camera (`prevSpecRef.current !== spec`).

### Explore shortcuts and depth cues

Each section retains its block IDs. The numbered camera shortcuts fit their combined bounds and **Fit model** restores the complete scene. Sequential layers split at the first residual addition so attention and FFN can be inspected separately. On narrow canvases the shortcuts scroll horizontally along the bottom.

The **Compact**, **Standard** and **Spread** controls change the physical thickness and separation of stacked projections and attention heads. They preserve tensor cells, semantic shapes and flow dependencies. Use **Spread** with the attention shortcut to inspect individual heads.

`studioLighting.ts` caches rounded geometry by physical dimensions and bakes a 1024-pixel directional depth map when the layout, theme or WebGL context changes. The fragment shader samples neighboring depths for soft shadows and uses the camera direction for surface reflections. The translucent backdrop adds a blurred silhouette behind the assembly. It stays outside the picking list. The renderer releases the shadow target alongside the layout resources.

Major grid markers soften when zoomed out. The dotted backdrop and section labels render in WebGL for PNG capture. The legend filters roles to the current scene.

For post-norm layers the mixer and FFN consume the residual stream directly. The `norm_1` and `norm_2` steps rescale the branch outputs. NoPE layers omit the rotary step from both the timeline and the atlas.

### Camera Navigation, Orbit & Screen-Space Panning
- Powered by Three.js `OrbitControls` with:
  - `controls.screenSpacePanning = true`
  - `controls.zoomToCursor = true`
  - `controls.enableDamping = true` (`dampingFactor = 0.08`)
- **Controls (`scene3d-explore-hint`):**
  - `Left-drag` -> **Orbit / rotate** around `controls.target`
  - `Right-drag` or `Shift + left-drag` (two-finger/middle drag) -> **Pan** vertically & horizontally in screen space without altering model blocks
  - `Scroll / pinch` -> **Zoom** to cursor
  - `R` key or Fit toolbar button -> **Reset** camera (`resetTrigger`)
  - `Hover cell` -> **Dependency trace** highlighting upstream tensor bands & animated particle threads

### 3D Tour Play / Pause Clock Contract (`stepTourClock`)
- Exported pure state helper `stepTourClock(clock: TourClockState, stageKey, isPlaying, nowMs, playDurSec)` (`Scene3DCanvas.tsx`):
  - When `isPlaying` is `false` (paused), `s` holds **`clock.pausedFrac`** frozen (`0` elapsed advance), and sinusoidal halo/arrow/stream pulses (`pulse`, `halo`) are held steady so pausing genuinely freezes the 3D scene while still allowing the user to orbit, pan, and inspect.
  - When toggling `Pause -> Play` on the same step, `clock.stageT0Ms` restores using **`* 1000`** milliseconds (`nowMs - Math.min(0.95, clock.pausedFrac) * durSec * 1000`) so playback resumes seamlessly from the paused frame.
  - When jumping steps while paused, `pausedFrac` initializes to `0.35` so each step presents a clean frozen snapshot until `Play` is pressed.

---

## 3. Watch Live Explanation (`visualization/inference/` & `flowSimulation.ts`)

- **Entry Point (`DiagramView.tsx` & `style.css`):**
  - Floating **`.stage-live-cta`** card (`46px` tall, theme-aware `var(--bg-surface, #ffffff)` background, `var(--border-strong, #cbd5e1)` border, teal play triangle icon, `"Watch Live Explanation"` label) positioned at `top: 16px; right: 16px` inside `.interactive-stage` in both **2D** and **3D** views (`stopPropagation` prevents canvas pan interference).
- **Shared Timeline (`flowSimulation.ts` + `InferenceWalkthrough.tsx`):**
  - `buildFlowTimeline(spec, tokens, preset, visionGrid, ...)` produces sequential stages (`FlowStage[]`), each carrying real dimensions, tensor formulas, attention mask matrices (`FlowAttentionMatrix`), illustrative MoE routing (`FlowMoeRouting`), or top predictions (`FlowPrediction`).
  - `InferenceWalkthrough.tsx` runs ONE shared step index (`idx`), `playing` state, and playback speed (`0.5x`, `1x`, `2x`) across:
    - **3D Walkthrough tab (`Scene3DCanvas` in `mode="tour"`):** Chapter guide sidebar (`scene3dNarration.ts`), camera auto-framing per step + multi-layer cascade windowing (`winBox`).
    - **Step Cards tab (`TourStepVisual.tsx` + `TensorVolume.tsx`):** Synchronized animated 2D grid schematics and `requestAnimationFrame`-driven 3D CSS tensor bar waves (`TensorVolume`) that pause immediately when `playing === false`.
  - **Keyboard shortcuts:** `Space` (Play/Pause, guarded against double-trigger on focused buttons), `Left` / `Right` arrows (step back/forward, auto-pausing), `Esc` (close).
