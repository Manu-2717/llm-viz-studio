#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN_E2E=0
if [[ "${1:-}" == "--all" ]]; then
  RUN_E2E=1
fi

step() {
  echo ""
  echo "==> $1"
}

step "1/6 Repository Hygiene & Config Integrity"
python3 scripts/check_repo_hygiene.py

step "2/6 Frontend TypeScript Typecheck"
npm --prefix frontend run typecheck

step "3/6 Frontend Unit & Integration Tests (Vitest)"
npm --prefix frontend test

step "4/6 Frontend Production Build & Bundle Budget"
npm --prefix frontend run build
python3 scripts/check_repo_hygiene.py --verify-dist

step "5/6 Backend Syntax, Full Lint & Pytest"
python3 -m compileall -q backend/app backend/tests
if command -v ruff >/dev/null 2>&1; then
  ruff check backend/app backend/tests
fi
python3 -m pytest backend/tests -q -k "not live"

if [[ "$RUN_E2E" -eq 1 ]]; then
  step "6/6 Headless Chromium WebGL2 E2E Smoke Test"
  python3 scripts/e2e_webgl_smoke.py
else
  step "6/6 Skipping Playwright E2E Smoke (pass --all or run 'npm run test:e2e')"
fi

echo ""
echo "ALL SELECTED PRE-PR CHECKS PASSED"
