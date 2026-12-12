# LLMViz Studio — Interactive LLM, Vision & VLM Architecture Explorer

Transform Hugging Face model configurations and SafeTensors checkpoints into accurate, publication-grade 2D diagrams, interactive Three.js WebGL2 3D tensor visualizations, and animated token/vision forward-pass flows. Runs 100% client-side in the browser with bounded HTTP Range requests directly to Hugging Face (no weight downloads, GPUs, API keys, or backend server required).

- **Repository**: [https://github.com/kaushikharsh99/llm-viz-studio](https://github.com/kaushikharsh99/llm-viz-studio)
- **Live Deployment**: [https://llm-viz-studio.vercel.app/](https://llm-viz-studio.vercel.app/)

## Key Capabilities

- **LLMs, Pure Vision Encoders, and Multimodal VLMs**:
  - **LLMs**: Llama / SmolLM2, Qwen 2 / 2.5 / 3 / 3.5 (GQA, QK-Norm, MoE), DeepSeek-V3 (MLA + heterogeneous Dense/MoE layers), Gemma 2 / 3 (4-norm sandwich), OLMo2 (post-norm), Phi-3/4 (fused QKV/Gate-Up), Mixtral, and GPT-2 (learned positional embeddings + Conv1D + 2-layer MLP).
  - **Hybrid decoders**. Choose Qwen 4 35B-A3B, its FP8 variant or Qwen 3.5 0.8B under Vision-Language. Select Text 1 in Qwen 4 for its n-gram table. Switch the text layer from 2 to 3 in Deep view to compare Gated DeltaNet with attention in 2D or 3D.
  - **Layer-specific attention**: Try OLMo 3 7B Instruct for sliding and full attention, or SmolLM3 3B for RoPE and NoPE. Switch from layer 2 to layer 3 to see the difference in both 2D and 3D.
  - **Pure Vision Encoders**: ViT, CLIP-Vision, SigLIP / SigLIP2 (no CLS + MAP head), and DINOv2 (with registers and LayerScale) enforcing bidirectional (non-causal) self-attention.
  - **Vision-Language Models (VLMs)**: Qwen2-VL / Qwen2.5-VL (Conv3d patchify, 2D RoPE, windowed + full attention, 2x2 spatial merger, 3D M-RoPE), LLaVA / LLaVA-OneVision, PaliGemma, Gemma 3 (AvgPool2d + prefix-bidirectional image attention), Llama-3.2-Vision / Mllama (local + global vision towers + gated cross-attention), Pixtral / Mistral3, and InternVL (`llm_config` + pixel-unshuffle).
- **Synchronized 3-Level Detail Modes (`1 · Overview` / `2 · Modules` / `3 · Deep`)**:
  - **1 · Overview**: Clean macro topology (embeddings / patchify, repeated blocks, attention, FFN/MoE, spatial merger, output head).
  - **2 · Modules**: Expands module structure (Q/K/V/O projections, GQA/MLA, RoPE/M-RoPE, SwiGLU vs 2-layer MLP, MoE router + active/shared experts, Vision/Projector stages).
  - **3 · Deep**: Exposes atomic math operations (`Q·K^T / sqrt(d)`, exact causal/sliding-window/bidirectional/prefix-bidirectional/cross-attention masks, QK-Norm, Softmax, Hadamard product, LayerScale), world-space 3D dimension callipers, and exact tensor shapes.
- **Modular 3D Tensor Atlas & WebGL2 GLSL3 Shader Grids**:
  - **Modular Plugin Architecture**: Spec-driven 3D tensor layout and animation system ([`atlas/`](frontend/src/visualization/diagram/atlas/)) built from extensible `ArchPlugin`, `MixerPlugin`, `FfnPlugin`, `TopologyPlugin`, `VisionPlugin`, `ProjectorPlugin`, and `FlowAnimatorPlugin` registries — making new attention variants, vision stems, multimodal projectors, and animation flows straightforward to add.
  - **WebGL2 GLSL3 Tensor Grids**: Custom `THREE.GLSL3` tensor shader renders zoom-adaptive `1` / `16` / `256` cell grid dividers, raised-cell bevels, signed scalar cell dots, causal/sliding-window/windowed/prefix mask hatching, progressive compute fills, and dependency bands.
  - **3D tensor spacing**: Switch between Compact, Standard and Spread to separate attention heads and parallel projections. Rounded edges, moving highlights and soft shadows help show depth as you orbit.
  - **Section shortcuts**: Jump to embeddings, attention, the feed-forward network or the output head, then choose **Fit model** to return to the complete stack.
  - **Interactive 3D Explore**: Left-drag to orbit, right-drag or Shift+drag to pan, scroll to zoom, hover any tensor cell to trace upstream dependencies, click blocks to inspect specs and SafeTensors shapes, switch VLM towers (`All`, `Vision`, `Projector`, `Text`), or jump to any searched component.
- **Watch Live Explanation (3D Walkthrough & Synchronized Step Cards)**:
  - Accessible via the **Watch Live Explanation** card at the top-right corner of the 2D/3D canvas. Switches seamlessly between **3D walkthrough** and **Step cards** (`TourStepVisual`) on a shared timeline with chapter navigation, editable prompt & image resolution presets (`Native`, `224x224`, `384x384`, `Dynamic`), `Play`/`Pause` (freezing both step progression and 3D shader/pulse animations), `Step Back`/`Next`, `0.5x`/`1x`/`2x` speed, smooth sliding camera tracking across layer cascades, attention heatmaps, MoE routing bars, and keyboard shortcuts (`Space`, `Left`/`Right`, `Esc`).
- **SafeTensors HTTP Range Verification (Zero Fabrication)**:
  - Inspects `model.safetensors` / `model.safetensors.index.json` headers via bounded Range requests (aborting HTTP 200 full-file streams) and surfaces explicit confidence badges (`SafeTensors Verified`, `Partial Shards`, `Mismatch Warning`, `Config Estimate`).
- **Focus Mode, Full-Tree Search, Compare, Theme & 2D/3D Export**:
  - Isolate subsystems in Focus Mode (synced across layer switches), search across collapsed and MoE/MLA/Vision/Projector nodes, find Hugging Face models in Compare and compare compatible LLM, VLM, and Vision architectures side-by-side, switch seamlessly between system-aware Light and Dark modes (persisted across tabs and applied before first paint), share exact view URLs, and export SVG or high-DPI PNG from Presets 1-3 or your active 2D/3D workspace.

## Quick Start (Development)

```bash
npm --prefix frontend install
npm --prefix frontend run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser.

Optional local FastAPI backend (parity engine and SVG/graph API):

```bash
./start.sh
```

The API rate limit is stored in memory per worker process, so multiple workers each enforce the configured limit independently.

## Production Build

```bash
npm run build
```

Type-checks with `tsc -b` and generates the static production bundle in `frontend/dist/`.

## Running Tests

Frontend unit and integration suite (Vitest):

```bash
npm test
```

Backend parity and fixture test suite (Pytest):

```bash
cd backend
pytest -v
```

For offline runs without live Hugging Face network calls:

```bash
python -m pytest backend/tests -q -k "not live"
```

## Pre-PR Verification

Before opening a pull request, run the required quick verification suite (executes `bash scripts/pre_pr_check.sh --quick`):

```bash
npm run check
```

`npm run check` runs repository hygiene and JSON/TOML config checks (`scripts/check_repo_hygiene.py`), frontend TypeScript type-checking (`tsc -b`), frontend Vitest tests (`vitest run`), frontend production build plus the 750 kB per-chunk bundle budget check, and backend syntax compilation, optional critical `ruff` linting, and offline Pytest (`-k "not live"`).

For comprehensive verification—including the headless Chromium WebGL2 E2E smoke test (`scripts/e2e_webgl_smoke.py`) recommended whenever UI, 3D WebGL2 shaders, or camera flow change—run:

```bash
npm run check:all
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for prerequisites, local setup, project conventions, and pull request guidelines, and [AGENTS.md](AGENTS.md) for contributor/agent onboarding and documentation sync rules.

## Documentation & Deep Technical Guides

- [AGENTS.md](AGENTS.md) — Start-from-scratch developer/agent guide, invariants, decision table, and doc sync checklist
- [docs/SUPPORTED_ARCHITECTURES.md](docs/SUPPORTED_ARCHITECTURES.md) — Matrix of supported LLMs, Vision encoders, VLMs, known gaps, and new-architecture checklist
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Config parsing, bounded SafeTensors Range inspection, parameter math, and FastAPI backend parity
- [docs/VISION_AND_VLM.md](docs/VISION_AND_VLM.md) — Pure Vision stems, projectors/mergers, fusion strategies, and dual-stream UI controls
- [docs/DIAGRAMS_2D.md](docs/DIAGRAMS_2D.md) — 2D semantic trees, layouts, SVG styling/wiring rules, and vector export
- [docs/DIAGRAMS_3D_AND_TOUR.md](docs/DIAGRAMS_3D_AND_TOUR.md) — Modular 3D Atlas plugins, WebGL2 shaders, camera/pan/pause contracts, and Live Explanation

## License

Open source under the [Apache-2.0 License](LICENSE).
