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
  - Procedural 3D models with multi-scale power-of-16 grids: token stream + tokenizer gate, RGB image + sweeping Conv2d/3d patchify kernel, 1D/2D/M-RoPE helical phase rings, Z-fanned attention heads + GQA conduits, live 3D `Q·K^T` Softmax heightfield with sub-cell hover provenance, MoE router conduits, 2x2 spatial merger funnel, residual bypass pipes, and output probability histogram.
  - Editable prompt input and image preset selector with Play/Pause, Step Back/Next, speed (`0.5x`, `1x`, `2x`), stage scrubber pills, and smooth Follow Camera controls.
- **Model Architecture Tour & Live Tensor Execution**:
  - Interactive phase-by-phase Architecture Tour tied to the active Hugging Face model alongside the live Tiny Recall numerical forward-pass explorer.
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

## License

Open source under the [Apache-2.0 License](LICENSE).
