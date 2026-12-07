# LLMViz Studio — Interactive LLM, Vision & VLM Architecture Explorer

Transform Hugging Face model configurations and SafeTensors checkpoints into accurate, publication-grade 2D diagrams, interactive Three.js WebGL2 3D tensor visualizations, and animated token/vision forward-pass flows. Runs 100% client-side in the browser with bounded HTTP Range requests directly to Hugging Face (no weight downloads, GPUs, API keys, or backend server required).

- **Repository**: [https://github.com/kaushikharsh99/llm-viz-studio](https://github.com/kaushikharsh99/llm-viz-studio)
- **Live Deployment**: [https://llm-viz-studio.vercel.app/](https://llm-viz-studio.vercel.app/)

## Key Capabilities

- **LLMs, Pure Vision Encoders, and Multimodal VLMs**:
  - **LLMs**: Llama / SmolLM2, Qwen 2 / 2.5 / 3 / 3.5 (GQA, QK-Norm, MoE), DeepSeek-V3 (MLA + heterogeneous Dense/MoE layers), Gemma 2 / 3 (4-norm sandwich), OLMo2 (post-norm), Phi-3/4 (fused QKV/Gate-Up), Mixtral, and GPT-2 (learned positional embeddings + Conv1D + 2-layer MLP).
  - **Pure Vision Encoders**: ViT, CLIP-Vision, SigLIP / SigLIP2 (no CLS + MAP head), and DINOv2 (with registers and LayerScale) enforcing bidirectional (non-causal) self-attention.
  - **Vision-Language Models (VLMs)**: Qwen2-VL / Qwen2.5-VL (Conv3d patchify, 2D RoPE, windowed + full attention, 2x2 spatial merger, 3D M-RoPE), LLaVA / LLaVA-OneVision, PaliGemma, Gemma 3 (AvgPool2d + prefix-bidirectional image attention), Llama-3.2-Vision / Mllama (local + global vision towers + gated cross-attention), Pixtral / Mistral3, and InternVL (`llm_config` + pixel-unshuffle).
- **Synchronized 3-Level Detail Modes (`1 · Overview` / `2 · Modules` / `3 · Deep`)**:
  - **1 · Overview**: Clean macro topology (embeddings / patchify, repeated blocks, attention, FFN/MoE, spatial merger, output head).
  - **2 · Modules**: Expands module structure (Q/K/V/O projections, GQA/MLA, RoPE/M-RoPE, SwiGLU vs 2-layer MLP, MoE router + active/shared experts, Vision/Projector stages).
  - **3 · Deep**: Exposes atomic math operations (`Q·K^T / sqrt(d)`, exact causal/sliding-window/bidirectional/prefix-bidirectional/cross-attention masks, QK-Norm, Softmax, Hadamard product, LayerScale), world-space 3D dimension callipers, and exact tensor shapes.
- **Interactive Three.js WebGL2 3D Scene & Animated Flow Simulation**:
  - **WebGL2 GLSL3 Tensor Grids**: Custom `THREE.GLSL3` tensor shader (`TENSOR_VERTEX_SHADER` / `TENSOR_FRAGMENT_SHADER`) using screen-space derivatives (`fwidth`) to render zoom-adaptive multi-scale `1` / `16` / `256` cellular grid dividers, camera-distance LOD fade, per-cell checkerboard parity, deterministic signed scalar circular dots, active-row wave modulation, causal/sliding-window mask hatching, and opaque light-studio spotlight dimming.
  - **Procedural 3D Models**: Token stream + tokenizer gate, RGB image + sweeping Conv2d/3d patchify kernel, 1D/2D/M-RoPE helical phase rings, Z-fanned attention heads + GQA conduits, live 3D `Q·K^T` Softmax heightfield with sub-cell hover provenance, MoE router conduits, 2x2 spatial merger funnel, residual bypass pipes, and output probability histogram.
  - **3D Flow & Follow Camera Controls**: Editable prompt input and image preset selector (`Native`, `224×224`, `384×384`, `Dynamic`) with `Play`/`Pause`, `Step Back`, `Step Next`, `Reset`, playback speed (`0.5×`, `1×`, `2×`), active-stage telemetry readout, and keyboard shortcuts (`Space`, `[`/`]` or `ArrowLeft`/`ArrowRight`, `R`). **Follow Camera** (enabled by default) smoothly interpolates the `OrbitControls` target and camera position to frame the active stage's blocks at a 3/4 isometric angle clear of the HUD/legend, yielding automatically for 4.5 seconds whenever you manually orbit or zoom and re-engaging on Play, stage step, or Reset.
- **Model Architecture Tour & Live Tensor Execution**:
  - Accessible via the **Full Tour** CTA positioned directly **above** the **Export** (`Export 2D` / `Export 3D`) control in the top-right toolbar stack, opening the interactive phase-by-phase Architecture Tour tied to the active Hugging Face model alongside the live Tiny Recall numerical forward-pass explorer.
- **SafeTensors HTTP Range Verification (Zero Fabrication)**:
  - Inspects `model.safetensors` / `model.safetensors.index.json` headers via bounded Range requests (aborting HTTP 200 full-file streams) and surfaces explicit confidence badges (`SafeTensors Verified`, `Partial Shards`, `Mismatch Warning`, `Config Estimate`).
- **Focus Mode, Full-Tree Search, Compare & 2D/3D Export**:
  - Isolate subsystems in Focus Mode (synced across layer switches), search across collapsed and MoE/MLA/Vision/Projector nodes, compare LLM + Vision/VLM metrics side-by-side, share exact view URLs, and export SVG or high-DPI PNG from Presets 1-3 or your active 2D/3D workspace.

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

See [CONTRIBUTING.md](CONTRIBUTING.md) for prerequisites, local setup, project conventions, and pull request guidelines.

## License

Open source under the [Apache-2.0 License](LICENSE).
