# Contributing to LLMViz Studio

Thank you for your interest in contributing to **LLMViz Studio**. LLMViz Studio transforms Hugging Face model configurations and SafeTensors checkpoints into accurate 2D architecture diagrams, interactive Three.js WebGL2 3D tensor visualizations, and animated token/vision forward-pass flows that run 100% client-side in the browser, alongside an optional FastAPI parity backend.

We welcome external contributors of all experience levels. Accepted contributions include:

- **Documentation**: Clarifying setup steps, architecture notes, examples, and contributor workflows.
- **Bug Fixes**: Resolving parsing edge cases, 2D/3D rendering bugs, UI regressions, or backend API issues.
- **Feature Improvements**: Adding support for new LLM, Vision, or VLM architectures, visualization enhancements, accessibility improvements, and automated tests.

Before starting work on a new change, please check existing [GitHub Issues](https://github.com/kaushikharsh99/llm-viz-studio/issues) and pull requests to avoid duplicate effort. If you are reporting a bug or proposing an enhancement, please use the provided issue templates under `.github/ISSUE_TEMPLATE/`.

---

## Prerequisites

Verify that your local environment meets the following requirements:

- **Node.js 20 or newer** (CI runs Node.js 20; the frontend uses React 18, TypeScript, Vite, Vitest, Three.js, and ELKjs).
- **Python 3.11 or newer** (required by `backend/pyproject.toml` `requires-python = ">=3.11"` and `scripts/check_repo_hygiene.py`, which uses Python 3.11's `tomllib` standard-library module).
- **Git** for version control and branching.

Optional tools depending on what you run locally:

- **Bash** (native on Linux/macOS; Git Bash or WSL on Windows) to run `scripts/pre_pr_check.sh` via `npm run check` and `npm run check:all`.
- **Playwright + Chromium** (`pip install playwright && python -m playwright install chromium --with-deps`) to run the WebGL2 E2E smoke test (`npm run check:all` / `npm run test:e2e`).
- **Ruff** (`pip install ruff`) for critical Python lint checks during pre-PR verification.
- **Cairo/Pango system libraries** (`libcairo2`, `libpango-1.0-0`, `libgdk-pixbuf-2.0-0` on Debian/Ubuntu) if you use the backend PNG export endpoints powered by `cairosvg`.

---

## Getting Started

1. **Fork the repository** on GitHub at [kaushikharsh99/llm-viz-studio](https://github.com/kaushikharsh99/llm-viz-studio).

2. **Clone your fork and enter the project directory**:

```bash
git clone https://github.com/<your-username>/llm-viz-studio.git
cd llm-viz-studio
```

Optionally add the upstream repository remote to keep your fork up to date:

```bash
git remote add upstream https://github.com/kaushikharsh99/llm-viz-studio.git
```

3. **Install frontend dependencies**:

```bash
npm --prefix frontend install
```

4. **Set up backend dependencies (optional for browser-only work, required for backend development and full pre-PR checks)**:

Backend dependencies are declared in `backend/pyproject.toml`. Create a Python virtual environment and install the backend package with its `dev` extras (`pytest` and `httpx`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e "./backend[dev]"
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e "./backend[dev]"
```

5. **Configure environment variables (optional, for the backend)**:

Copy `.env.example` to `.env` if you need to customize backend settings:

```bash
cp .env.example .env
```

Available environment variables (defined in `.env.example` and `backend/app/main.py`):

| Variable | Default | Description |
| --- | --- | --- |
| `HF_TOKEN` | _(empty)_ | Optional Hugging Face token for accessing gated or private models via the backend. |
| `CORS_ORIGINS` | `http://localhost:5173,http://localhost:4173` (`.env.example`: `http://localhost:5173`) | Comma-separated list of allowed frontend origins for backend CORS headers. |
| `CACHE_TTL` | `3600` | In-memory backend cache lifetime in seconds. |
| `RATE_LIMIT_PER_MIN` | `120` | Maximum `/api/` requests per client IP per minute. |

---

## Running Locally

### Frontend Development Server

Start the Vite development server from the repository root:

```bash
npm run dev
```

Or directly via the `frontend` workspace:

```bash
npm --prefix frontend run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser. The frontend runs 100% client-side and fetches `config.json` and bounded SafeTensors HTTP Range headers directly from Hugging Face, so no backend server is required for normal frontend work.

### Optional Backend Server

To run the optional FastAPI parity server alongside the frontend, open a **separate terminal**, activate your Python virtual environment, and start Uvicorn from the repository root:

```bash
PYTHONPATH=backend uvicorn app.main:app --host 0.0.0.0 --port 8000
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH="backend"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The backend API serves health checks at [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health) and interactive OpenAPI docs at [http://localhost:8000/docs](http://localhost:8000/docs).

### Combined Startup Script (Linux / macOS / Git Bash / WSL)

You can also install dependencies and start both the backend (`:8000`) and frontend (`:5173`) using:

```bash
./start.sh
```

### Frontend and Backend Communication

- In local development (`npm run dev`), the frontend queries Hugging Face directly in the browser rather than calling the local backend.
- The backend enables CORS for the origins listed in `CORS_ORIGINS` (including `http://localhost:5173` and `http://localhost:4173` by default) so local tools or browser requests from the dev/preview server can reach `/api/v1/*` endpoints.
- In Docker Compose (`docker-compose.yml`), `frontend/nginx.conf` serves the production build on port `8080` and proxies `/api/` requests to `http://backend:8000`, with `CORS_ORIGINS=http://localhost:8080`.

---

## Project Structure

```text
llm-viz-studio/
├── .github/                  # GitHub Actions CI workflow, PR template, and ISSUE_TEMPLATE configs
├── backend/                  # Optional Python FastAPI parity server and Pytest suite
│   ├── app/
│   │   ├── engine/           # HF config fetcher, ArchSpec parser, GGUF reader, SVG tower renderer
│   │   ├── graph/            # SafeTensors metadata inventory, tensor mapper, topology & SVG export
│   │   └── main.py           # FastAPI application, CORS/security middleware, and /api/v1/* routes
│   ├── tests/                # Pytest test suite and offline model config fixtures (fixtures/)
│   ├── Dockerfile            # Python 3.12 container with Cairo/Pango dependencies
│   └── pyproject.toml        # Package metadata, Python >=3.11 requirement, and dependencies
├── docs/                     # Project architecture documentation (e.g. AUDIT.md)
├── frontend/                 # Client-side React + TypeScript + Vite web application
│   ├── src/
│   │   ├── engine/           # Config parser (spec.ts), semantic 2D layout/flow simulation, Tiny Recall inference
│   │   ├── graph/            # Browser SafeTensors Range fetcher, tensor mapper, topology builder, ELKjs layout
│   │   ├── shared/           # Hugging Face API/cache client, SVG/PNG export utilities, icons, shared types
│   │   ├── visualization/    # 2D/3D DiagramView, WebGL2 Scene3DCanvas & shaders, InferenceWalkthrough tour
│   │   ├── App.tsx           # Landing page, model search/presets, and viewer shell
│   │   └── *.test.ts(x)      # Vitest unit, integration, and UI hygiene test suites
│   ├── Dockerfile            # Multi-stage Node 22 build + Nginx static/proxy container
│   ├── nginx.conf            # Nginx config for SPA routing and /api/ backend proxy
│   ├── package.json          # Frontend dependencies and npm scripts
│   ├── tsconfig.json         # Strict TypeScript compiler configuration
│   └── vite.config.ts        # Vite bundler, vendor chunking, and Vitest jsdom setup
├── scripts/                  # Hygiene, pre-PR verification, WebGL2 E2E smoke, and training scripts
├── .env.example              # Example environment variables for the optional backend
├── CONTRIBUTING.md           # Contributor guide (this file)
├── docker-compose.yml        # Local container stack for frontend (:8080) and backend (:8000)
├── package.json              # Root workspace scripts (check, check:all, dev, build, test)
├── README.md                 # Project overview, capabilities, and usage guide
└── start.sh                  # Convenience script to install deps and launch backend + frontend
```

---

## Development Conventions

All contributions must follow two core repository conventions:

### Zero-Fabrication

- Never fabricate model outputs, tensor values, tensor shapes, parameter counts, attention masks, benchmark results, API responses, or technical claims.
- Rely strictly on actual parsed configurations, verified SafeTensors header metadata, and real test/command outputs.
- Clearly distinguish verified checkpoint metadata (`SafeTensors Verified`, `Partial Shards`, `Mismatch Warning`) from config-derived estimates (`Config Estimate`) and `partial` or `unknown` topologies.
- Explicitly surface unavailable information, missing tensors, and errors instead of masking gaps or presenting simulated or unavailable results as real results.

### Zero-Emoji

- Maintain a clean, consistent, and professional presentation across all documentation, UI copy, and source files.
- Do not introduce Unicode emojis, pictographs, or dingbats into project documentation, interface text, `frontend/src/**`, or `backend/app/**`.
- Automated checks in both `scripts/check_repo_hygiene.py` and `frontend/src/App.test.tsx` enforce zero Unicode emojis in `frontend/src` and `backend/app`.

---

## Pre-Pull-Request Checks

Root `package.json` defines two primary verification commands powered by `scripts/pre_pr_check.sh`.

### Required Check: `npm run check`

You **must** run `npm run check` and verify that it passes before opening a pull request. It executes `bash scripts/pre_pr_check.sh --quick`, which runs Steps 1 through 5:

1. **Repository Hygiene & Config Integrity** (`python3 scripts/check_repo_hygiene.py`): Scans `frontend/src` and `backend/app` for Unicode emojis, checks tracked directories and docs for hardcoded local home paths or git conflict markers, and validates JSON files and `backend/pyproject.toml`.
2. **Frontend TypeScript Typecheck** (`npm --prefix frontend run typecheck`): Runs `tsc -b` with strict TypeScript checking.
3. **Frontend Unit & Integration Tests** (`npm --prefix frontend test`): Runs the Vitest suite (`vitest run`).
4. **Frontend Production Build & Bundle Budget** (`npm --prefix frontend run build` and `python3 scripts/check_repo_hygiene.py --verify-dist`): Builds `frontend/dist/` and verifies that no JavaScript bundle chunk exceeds the 750 kB budget.
5. **Backend Syntax, Critical Lint & Pytest**: Runs `python3 -m compileall -q backend/app backend/tests`, runs `ruff check --select E9,F63,F7,F82 backend/app backend/tests` (when `ruff` is installed), and executes offline backend tests via `python3 -m pytest backend/tests -q -k "not live"`.

### Comprehensive Check: `npm run check:all`

We recommend running `npm run check:all` for comprehensive verification, especially whenever you modify UI layout, 3D WebGL2 shaders, or camera flow. It executes `bash scripts/pre_pr_check.sh --all`, which runs all five steps above plus:

6. **Headless Chromium WebGL2 E2E Smoke Test** (`python3 scripts/e2e_webgl_smoke.py`): Serves the built `frontend/dist/` preview and uses Playwright Chromium (SwiftShader WebGL2) with offline model fixtures to verify zero runtime page/console/shader errors and key 3D layout invariants.

### Individual Task Scripts

For fast iteration while developing, you can also run individual scripts from the repository root:

- `npm run test:hygiene` — Run `scripts/check_repo_hygiene.py`
- `npm run typecheck` — Run `tsc -b` in `frontend/`
- `npm test` — Run Vitest tests in `frontend/`
- `npm run build` — Build `frontend/dist/`
- `npm run test:backend` — Run offline backend Pytest suite (`-k "not live"`)
- `npm run test:e2e` — Run Playwright WebGL2 E2E smoke test (requires prior `npm run build`)

---

## Pull Request Guidelines

1. **Create a dedicated branch** from `main` (for example, `docs/issue-6-contributing-readme`, `fix/qwen3-norm`, or `feat/new-architecture`). Never commit directly to `main`.
2. **Keep changes focused**: Limit your diff to the scope of the issue you are solving and avoid unrelated edits.
3. **Follow project conventions**: Adhere strictly to the Zero-Fabrication and Zero-Emoji guidelines.
4. **Run pre-PR checks**: Run `npm run check` (and `npm run check:all` when touching UI, 3D WebGL2 shaders, or camera behavior).
5. **Write meaningful commit messages**: Use clear, descriptive commit messages summarizing the change (for example, `docs: improve contributor guidelines and README`).
6. **Open a Pull Request against upstream**: Push your branch to your fork and open a PR targeting `main` on `kaushikharsh99/llm-viz-studio`.
7. **Complete the PR template and link the issue**: Fill out `.github/pull_request_template.md` accurately and link the corresponding issue in the summary (for example, `Closes #6`).
