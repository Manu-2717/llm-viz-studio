# Agent Guide (`AGENTS.md`)

Welcome to **LLMViz Studio** — an interactive architecture explorer that turns Hugging Face model configurations and bounded SafeTensors header metadata into 2D vector diagrams, interactive Three.js WebGL2 3D tensor visualizations, and synchronized step-by-step live explanations.

The production web app runs **100% client-side in the browser** (`frontend/`) with direct HTTP `Range` requests to Hugging Face (no weight downloads, GPUs, or API keys required). An optional FastAPI backend (`backend/`) provides API/SVG/graph parity.

---

## 1. Quick Orientation: Repository Map

| Area | Path | Responsibility |
| --- | --- | --- |
| Root Scripts & Config | `package.json`, `scripts/pre_pr_check.sh`, `scripts/check_repo_hygiene.py`, `scripts/e2e_webgl_smoke.py` | Workspace commands, hygiene/bundle checks, Chromium WebGL2 smoke suite |
| Frontend App Shell | `frontend/index.html`, `frontend/src/App.tsx`, `frontend/src/theme.ts`, `frontend/src/style.css` | Landing page, pre-paint theme bootstrap & toggle, HF search & presets (`EXAMPLES`), routing |
| HF API & Range Fetch | `frontend/src/shared/api/api.ts`, `frontend/src/graph/tensors.ts` | HF search, `config.json` fetch, bounded SafeTensors Range header inspector, error classification |
| Core Spec & Verification | `frontend/src/engine/spec.ts`, `frontend/src/shared/model-metadata/types.ts` | Normalizes `config.json` -> `ArchSpec`, parameter/KV-cache math, SafeTensors verification |
| Tensor Mapping & Graph | `frontend/src/graph/mapping.ts`, `frontend/src/graph/topology.ts`, `frontend/src/graph/export.ts` | Maps SafeTensors weight names to modules, emits canonical `ArchGraph`, SVG/PNG exports |
| 2D Semantic Diagrams | `frontend/src/engine/semantic/types.ts`, `tree.ts`, `layout.ts`, `render.ts`, `frontend/src/engine/render/` | Builds 3-preset expandable trees, coordinates, and publication-grade interactive SVG |
| Main Workspace & Compare | `frontend/src/visualization/diagram/DiagramView.tsx` | Unified 2D/3D canvas, detail presets, layer/stage controls, search, Focus Mode, Compare modal, exports |
| Modular 3D Tensor Atlas | `frontend/src/visualization/diagram/atlas/` (`core.ts`, `plugins.ts`, `builtins.ts`, `animators.ts`, `topologies.ts`, `sections.ts`, `buildAtlas.ts`) | Extensible plugin registries converting `ArchSpec` into 3D blocks, residual streams & animations |
| 3D WebGL2 Canvas | `frontend/src/visualization/diagram/Scene3DCanvas.tsx`, `scene3dModels.ts`, `scene3dNarration.ts` | Three.js `GLSL3` shader renderer, Orbit/Pan/Zoom controls, tour clock (`stepTourClock`), HUD |
| Watch Live Explanation | `frontend/src/visualization/inference/InferenceWalkthrough.tsx`, `TourStepVisual.tsx`, `TensorVolume.tsx`, `frontend/src/engine/semantic/flowSimulation.ts` | Synchronized 3D walkthrough + 2D Step cards sharing one timeline, prompt & image presets |
| Optional Parity Backend | `backend/app/main.py`, `backend/app/engine/`, `backend/app/graph/` | FastAPI parity engine (`spec.py`, `mapping.py`, `topology.py`, `tensors.py`, `export.py`) |
| Parity & Test Fixtures | `backend/tests/fixtures/*.json`, `frontend/src/visualization/diagram/atlas/__fixtures__/*.json`, `tests/fixtures/` | Shared Hugging Face configs for offline deterministic unit/integration tests |

---

## 2. Deep Technical Guides (`docs/`)

Read the relevant guide(s) **before** modifying a subsystem:

- [docs/SUPPORTED_ARCHITECTURES.md](docs/SUPPORTED_ARCHITECTURES.md) — Exact matrix of supported LLMs, Pure Vision encoders, VLMs, tensor-mapping coverage, known gaps, and the checklist for adding or requesting new architectures.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Core `config.json` parsing (`ArchSpec`), SafeTensors HTTP Range verification, parameter/KV math, and TypeScript <-> Python backend parity rules.
- [docs/VISION_AND_VLM.md](docs/VISION_AND_VLM.md) — Pure Vision stems, Conv2d/Conv3d patches, bidirectional vs windowed attention, multimodal projectors, and token-concat vs cross-attention fusion.
- [docs/DIAGRAMS_2D.md](docs/DIAGRAMS_2D.md) — 2D semantic tree presets, layout geometry across topologies, non-overlapping insets, Raschka-inspired SVG styling rules, and export pipelines.
- [docs/DIAGRAMS_3D_AND_TOUR.md](docs/DIAGRAMS_3D_AND_TOUR.md) — Modular 3D Atlas plugin registries (`Arch`, `Mixer`, `Ffn`, `Topology`, `Vision`, `Projector`, `FlowAnimator`), WebGL2 GLSL3 shader mechanics, camera/pause clock contracts, and Live Explanation walkthrough.

---

## 3. Non-Negotiable Invariants

1. **Zero Fabrication:** Never invent hidden dimensions, parameter counts, tensor shapes, or verified status when metadata is missing. Preserve exact provenance badges (`SafeTensors Verified`, `Partial Shards`, `Mismatch Warning`, `Config Estimate`) and mark unmapped weights explicitly as `unknown`.
2. **Frontend / Backend Parity:** Changes to model parsing, QK-norm/norm-mode rules, projector kinds, parameter estimation, or SafeTensors mapping in `frontend/src/engine/spec.ts` and `frontend/src/graph/` must be mirrored cleanly in `backend/app/engine/spec.py` and `backend/app/graph/` (and covered in both Vitest and Pytest with shared fixtures).
3. **Repository Hygiene (`scripts/check_repo_hygiene.py`):**
   - **Zero Unicode emojis** anywhere in `frontend/src/**` or `backend/app/**` (enforced by both hygiene script and `App.test.tsx`). Use crisp SVG icons from `frontend/src/shared/ui/Icons.tsx`.
   - **Zero personal filesystem paths** (e.g. local home directories) in source, tests, configs, or Markdown docs.
   - **Per-chunk bundle budget:** Production JS chunks under `frontend/dist/assets/*.js` must stay `<= 750 kB`.
4. **Ungated Curated Examples:** Every curated preset in `EXAMPLES` (`frontend/src/App.tsx`) must remain publicly accessible (`gated: false`, HTTP 200 on `config.json` and SafeTensors headers without an HF token).
5. **Protected `main` Branch:** Repository ruleset **`Protect main`** requires Pull Requests and all 4 GitHub Actions CI checks (`Hygiene, Typecheck & Build`, `Frontend Unit & Integration Tests`, `Backend Compile, Lint & Pytest`, `Playwright WebGL2 E2E Smoke`). Never push directly to `main`.

---

## 4. Where to Edit What (Decision Table)

| Task | Primary Files to Inspect & Edit | Docs to Read & Sync |
| --- | --- | --- |
| Add/fix LLM, Vision, or VLM config parsing | `frontend/src/engine/spec.ts`, `backend/app/engine/spec.py` | `docs/SUPPORTED_ARCHITECTURES.md`, `docs/ARCHITECTURE.md`, (`docs/VISION_AND_VLM.md` if multimodal) |
| Add/fix SafeTensors weight-name regexes | `frontend/src/graph/mapping.ts`, `backend/app/graph/mapping.py`, `topology.ts`/`topology.py` | `docs/SUPPORTED_ARCHITECTURES.md`, `docs/ARCHITECTURE.md` |
| Change homepage presets or search UX | `frontend/src/App.tsx`, `frontend/src/shared/api/api.ts`, `frontend/src/App.test.tsx` | `README.md`, `AGENTS.md` |
| Edit 2D diagram layout, colors, or labels | `frontend/src/engine/semantic/tree.ts`, `layout.ts`, `render.ts`, `engine/render/tokens.ts` | `docs/DIAGRAMS_2D.md` |
| Add/edit 3D block layouts or animators | `frontend/src/visualization/diagram/atlas/` (`builtins.ts`, `animators.ts`, `topologies.ts`, `sections.ts`) | `docs/DIAGRAMS_3D_AND_TOUR.md`, `frontend/src/visualization/diagram/atlas/README.md` |
| Fix 3D WebGL2 shaders, camera, or Pause clock | `frontend/src/visualization/diagram/Scene3DCanvas.tsx`, `scene3dModels.ts` | `docs/DIAGRAMS_3D_AND_TOUR.md` |
| Edit UI theme, dark mode, or shared tokens | `frontend/index.html`, `frontend/src/theme.ts`, `frontend/src/style.css`, `engine/render/tokens.ts`, `Scene3DCanvas.tsx`, `inference/inference.css` | `docs/DIAGRAMS_2D.md`, `docs/DIAGRAMS_3D_AND_TOUR.md`, `README.md` |
| Edit Live Explanation dialog, Step cards, or Compare | `frontend/src/visualization/inference/`, `DiagramView.tsx`, `style.css`, `flowSimulation.ts` | `docs/DIAGRAMS_3D_AND_TOUR.md`, `README.md` |

---

Use `qwen4_35b_a3b.json` and `qwen35_08b.json` in `backend/tests/fixtures/` for hybrid decoder parity. Check that layer 2 has recurrent state and layer 3 has attention. Treat FP8 scales separately from expert parameters. Qwen 4 uses one-based `ple_layer_ids`. Check that the n-gram table appears only on zero-based text layer 1 for this fixture.

The OLMo 3 and SmolLM3 presets share configs under `backend/tests/fixtures/` between Pytest and the atlas Vitest suite. Check layers 2 and 3 when changing mask or rotary behavior.

## 5. Development & Verification Commands

Run from repository root unless noted:

```bash
# Local frontend dev server (http://localhost:5173)
npm run dev

# Fast pre-PR check (hygiene + tsc + vitest + vite build + bundle budget + offline pytest + compileall/ruff)
npm run check

# Full pre-PR check including Chromium Headless WebGL2 E2E smoke test (required for UI, 2D/3D, shader, or camera changes)
npm run check:all

# Standalone targeted checks
npm test
npm run test:backend
npm run test:e2e
python3 scripts/check_repo_hygiene.py --verify-dist
```

---

## 6. Mandatory Post-Task Documentation Sync Protocol

**Every time you finish a code change, fix, or feature, check whether documentation needs an update before concluding the task.** Do not let docs lag behind code.

1. **Check all potentially affected docs after your final code edit:**
   - **Added, fixed, or changed model / tensor / projector / fusion / parity support?** Update `docs/SUPPORTED_ARCHITECTURES.md` and `docs/ARCHITECTURE.md` (and `docs/VISION_AND_VLM.md` if Vision/VLM).
   - **Changed 2D diagram hierarchy, layout coordinates, SVG primitives, semantic colors, or exports?** Update `docs/DIAGRAMS_2D.md`.
   - **Changed 3D plugins, shaders, camera/pan/pause behavior, or Live Explanation (`Watch Live Explanation`)?** Update `docs/DIAGRAMS_3D_AND_TOUR.md` (and `atlas/README.md` if plugin APIs changed).
   - **Changed curated homepage presets, toolbar/canvas controls, scripts, environment variables, or CI checks?** Update `README.md`, `CONTRIBUTING.md`, or `AGENTS.md`.
2. **Update docs in the same PR — or via a dedicated docs Issue + PR:**
   - Include documentation updates cleanly in your working PR whenever you alter behavior covered by these guides.
   - If you discover documentation drift on already-merged code while finishing another task, create a GitHub issue for the stale docs, update the affected Markdown file(s), verify `python3 scripts/check_repo_hygiene.py`, and open a PR referencing that issue.
