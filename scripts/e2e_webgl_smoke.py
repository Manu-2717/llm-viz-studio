#!/usr/bin/env python3
"""Offline-friendly Playwright WebGL2 E2E smoke test against the built frontend preview."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "backend" / "tests" / "fixtures"

MODEL_FIXTURES = {
    "HuggingFaceTB/SmolLM3-3B": FIXTURES / "smollm3_3b.json",
    "Qwen/Qwen3-0.6B": FIXTURES / "qwen3_06b.json",
    "google/vit-base-patch16-224": FIXTURES / "vit_base.json",
    "Qwen/Qwen2.5-VL-7B-Instruct": FIXTURES / "qwen2_5_vl_7b.json",
}


def wait_for_server(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status < 500:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Preview server did not become ready at {url}")


def diagram_node_ids(page) -> list[str]:
    return page.locator("[data-node-id][role='button']").evaluate_all(
        "(nodes) => nodes.map(node => node.getAttribute('data-node-id'))"
    )


@contextmanager
def preview_server(port: int = 4179):
    base_url = os.getenv("E2E_BASE_URL")
    if base_url:
        yield base_url
        return

    dist_index = ROOT / "frontend" / "dist" / "index.html"
    if not dist_index.exists():
        raise RuntimeError("frontend/dist is missing. Run `npm --prefix frontend run build` first.")

    proc = subprocess.Popen(
        ["npm", "--prefix", str(ROOT / "frontend"), "run", "preview", "--", "--port", str(port), "--strictPort"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    url = f"http://127.0.0.1:{port}/"
    try:
        wait_for_server(url)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    loaded_fixtures = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in MODEL_FIXTURES.items()}
    console_errors: list[str] = []
    page_errors: list[str] = []

    with preview_server() as base_url:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                ],
            )
            page = browser.new_page(viewport={"width": 1440, "height": 900})

            def handle_hf(route):
                url = route.request.url
                if url.startswith("https://huggingface.co/api/models"):
                    route.fulfill(
                        status=200,
                        content_type="application/json",
                        body=json.dumps([{"id": m, "author": m.split("/")[0], "downloads": 1000} for m in loaded_fixtures]),
                    )
                    return
                for model_id, cfg in loaded_fixtures.items():
                    if model_id in url and url.endswith("/config.json"):
                        route.fulfill(status=200, content_type="application/json", body=json.dumps(cfg))
                        return
                if url.endswith("/config.json"):
                    route.fulfill(
                        status=200,
                        content_type="application/json",
                        body=json.dumps(loaded_fixtures["Qwen/Qwen3-0.6B"]),
                    )
                    return
                if "safetensors" in url:
                    # Gracefully fall back to config-only mode without aborting Chromium network
                    route.fulfill(status=404, content_type="text/plain", body="Not present in offline fixture")
                    return
                route.fulfill(status=200, content_type="application/json", body="{}")

            page.route("https://huggingface.co/**", handle_hf)
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))

            def on_console(msg):
                txt = msg.text
                if (
                    "status of 404" in txt
                    and ("huggingface.co" in getattr(msg, "location", {}).get("url", "") or "Failed to load resource" in txt)
                ):
                    return
                if msg.type == "error" or "THREE.WebGLProgram" in txt or "Shader Error" in txt:
                    console_errors.append(txt)

            page.on("console", on_console)

            # 1. Home page & modality filter tabs
            page.goto(base_url, wait_until="domcontentloaded")
            page.locator("h1").wait_for(timeout=10000)
            page.get_by_role("tab", name="Pure Vision").click()
            assert page.locator(".example-chip").count() >= 2, "Expected Pure Vision chips"

            # 2. Load ViT in 3D Deep and check layout invariants
            page.goto(f"{base_url}?model=google/vit-base-patch16-224&view=3d&preset=3", wait_until="domcontentloaded")
            page.locator(".inspector-model-overview").wait_for(timeout=10000)
            canvas = page.locator(".scene3d-host canvas")
            canvas.wait_for(state="visible", timeout=10000)
            page.wait_for_timeout(450)

            metrics = page.evaluate("""() => {
              const scrubber = document.querySelectorAll('.flow-sim-scrubber').length;
              const liveCta = document.querySelector('.stage-live-cta')?.getBoundingClientRect();
              const stage = document.querySelector('.interactive-stage')?.getBoundingClientRect();
              const cvs = document.querySelector('.scene3d-host canvas')?.getBoundingClientRect();
              const bar = document.querySelector('.diagram-workspace-toolbar')?.getBoundingClientRect();
              return {
                scrubber,
                overflowX: document.documentElement.scrollWidth > window.innerWidth,
                liveInTopRightCorner: Boolean(
                  liveCta && stage &&
                  liveCta.top >= stage.top &&
                  liveCta.top <= stage.top + 32 &&
                  liveCta.right <= stage.right &&
                  liveCta.right >= stage.right - 32 &&
                  liveCta.height >= 42
                ),
                toolbarH: bar ? bar.height : 0,
                canvasW: cvs ? cvs.width : 0,
                canvasH: cvs ? cvs.height : 0,
              };
            }""")
            assert metrics["scrubber"] == 0, f"Removed scrubber still rendered: {metrics}"
            assert not metrics["overflowX"], f"Horizontal overflow detected: {metrics}"
            assert metrics["liveInTopRightCorner"], f"Watch Live Explanation should sit in top-right canvas corner: {metrics}"
            assert 0 < metrics["toolbarH"] < 60, f"Workspace toolbar should be a single row: {metrics}"
            assert metrics["canvasW"] > 300 and metrics["canvasH"] > 200, f"Invalid 3D canvas size: {metrics}"

            # Check layer-specific position encoding and the section camera controls.
            page.goto(f"{base_url}?model=HuggingFaceTB/SmolLM3-3B&view=3d&preset=3")
            page.locator("#diagram-layer-select").select_option("3")
            shortcuts = page.get_by_role("navigation", name="3D camera shortcuts")
            attention = shortcuts.get_by_role("button", name="Layer 3 · Attention")
            spacing = page.get_by_role("group", name="Tensor spacing")
            for name in ("Compact", "Spread", "Standard"):
                button = spacing.get_by_role("button", name=name)
                button.click(timeout=10000)
                assert button.get_attribute("aria-pressed") == "true"
                assert page.locator(".scene3d-host canvas").count() == 1
            attention.click(timeout=10000)
            assert "NoPE" in attention.get_attribute("title")
            shortcuts.get_by_role("button", name="Fit model").click()

            # 3. Load Qwen3-0.6B 3D Deep, start Live Explanation from top-right canvas CTA, step walkthrough, open Compare
            page.goto(f"{base_url}?model=Qwen/Qwen3-0.6B&view=3d&preset=3", wait_until="domcontentloaded")
            page.locator(".scene3d-host canvas").wait_for(state="visible", timeout=10000)
            page.wait_for_timeout(450)
            assert page.locator(".flow-sim-bar").count() == 0, "Main 3D view should not show the playback bar"
            assert page.locator(".scene3d-start-tour").count() == 0, "Duplicate internal 3D button should be gone"
            assert page.locator(".stage-live-cta").count() == 1
            page.locator(".stage-live-cta").click()
            tour = page.locator("dialog.inference-dialog")
            tour.wait_for(state="visible", timeout=8000)
            tour.locator(".tour3d-stage canvas").wait_for(state="visible", timeout=10000)
            next_step = tour.get_by_role("button", name="Next step")
            next_step.click()
            next_step.click()
            page.wait_for_timeout(300)
            assert "Step 3 of" in tour.locator(".inference-step-counter").inner_text()
            assert tour.get_by_text("Live Tensor Execution").count() == 0
            tour.get_by_role("tab", name="Step cards").click()
            page.wait_for_timeout(200)
            assert "Step 3 of" in tour.locator(".inference-step-counter").inner_text(), "Views must share one step index"
            tour.locator(".sc-visual svg").wait_for(state="visible", timeout=4000)
            assert tour.get_by_text("Watch in 3D").count() == 0
            tour.get_by_role("button", name="Close").first.click()
            page.wait_for_timeout(150)

            page.locator(".stage-live-cta").click()
            page.locator("dialog.inference-dialog").wait_for(state="visible", timeout=8000)
            page.locator("dialog.inference-dialog").get_by_role("button", name="Close").first.click()
            page.wait_for_timeout(150)

            page.locator(".btn-compare").click()
            page.locator(".compare-modal").wait_for(state="visible", timeout=5000)
            page.keyboard.press("Escape")

            # 4. VLM stage filtering, layer selectors, canvas switching, and preset updates
            page.goto(
                f"{base_url}?model=Qwen/Qwen2.5-VL-7B-Instruct&view=2d&preset=3",
                wait_until="domcontentloaded",
            )
            stage_filter = page.get_by_role("group", name="VLM Stage Filter")
            stage_filter.wait_for(timeout=10000)
            all_node_ids = diagram_node_ids(page)
            assert (
                "vision_layer_0_attention" in all_node_ids
                and "vision_projector" in all_node_ids
                and "layer_0_attention" in all_node_ids
                and "embed_tokens" in all_node_ids
                and "vision_layer_0_qkv_fused" in all_node_ids
                and "proj_fc1" in all_node_ids
                and "layer_0_q_proj" in all_node_ids
            ), f"Unexpected initial VLM components: {all_node_ids}"

            for stage_name in ("Vision", "Projector", "Text"):
                stage_filter.get_by_role("button", name=stage_name, exact=True).click()
                page.wait_for_function(
                    """previous => {
                      const current = Array.from(document.querySelectorAll("[data-node-id][role='button']"))
                        .map(node => node.getAttribute("data-node-id")).sort()
                      return current.length > 0 && JSON.stringify(current) !== JSON.stringify(previous)
                    }""",
                    arg=sorted(all_node_ids),
                    timeout=10000,
                )
                stage_node_ids = diagram_node_ids(page)
                assert stage_node_ids, f"{stage_name} stage rendered no components"
                assert set(stage_node_ids) != set(all_node_ids), (
                    f"{stage_name} stage did not filter components: {stage_node_ids}"
                )
                if stage_name == "Vision":
                    assert "vision_layer_0_qkv_fused" in stage_node_ids
                    assert (
                        "proj_fc1" not in stage_node_ids
                        and "layer_0_q_proj" not in stage_node_ids
                    ), f"Unexpected non-vision nodes in stage: {stage_node_ids}"
                elif stage_name == "Projector":
                    assert "proj_fc1" in stage_node_ids
                    assert (
                        "vision_layer_0_qkv_fused" not in stage_node_ids
                        and "layer_0_q_proj" not in stage_node_ids
                    ), f"Unexpected non-projector nodes in stage: {stage_node_ids}"
                else:
                    assert "layer_0_q_proj" in stage_node_ids and "embed_tokens" in stage_node_ids
                    assert (
                        "vision_layer_0_qkv_fused" not in stage_node_ids and "proj_fc1" not in stage_node_ids
                    ), f"Unexpected non-text nodes in stage: {stage_node_ids}"

            stage_filter.get_by_role("button", name="All", exact=True).click()
            page.wait_for_function(
                """expected => {
                  const current = Array.from(document.querySelectorAll("[data-node-id][role='button']"))
                    .map(node => node.getAttribute("data-node-id")).sort()
                  return JSON.stringify(current) === JSON.stringify(expected)
                }""",
                arg=sorted(all_node_ids),
                timeout=10000,
            )
            assert set(diagram_node_ids(page)) == set(all_node_ids)
            page.get_by_label("Vision Layer:").select_option("1")
            page.get_by_label("Text Layer:").select_option("1")
            assert page.get_by_label("Vision Layer:").input_value() == "1"
            assert page.get_by_label("Text Layer:").input_value() == "1"

            view_switch = page.get_by_role("group", name="Diagram view")
            view_switch.get_by_role("button", name="3D", exact=True).click()
            canvas_region = page.get_by_role("region", name="3D architecture canvas")
            canvas_region.locator("canvas").wait_for(state="visible", timeout=10000)
            detail_presets = page.get_by_role("radiogroup", name="Detail Preset")
            for preset_name in ("1 · Overview", "2 · Modules", "3 · Deep"):
                preset = detail_presets.get_by_role("radio", name=preset_name, exact=True)
                preset.click()
                assert preset.get_attribute("aria-checked") == "true", f"{preset_name} did not activate"
                page.wait_for_timeout(450)

            view_switch.get_by_role("button", name="2D", exact=True).click()
            page.get_by_role("group", name="VLM Stage Filter").wait_for()
            assert page.locator("[data-node-id][role='button']").count() > 0

            # 5. Search expands a collapsed q_proj ancestor and selects it in the Inspector
            page.goto(f"{base_url}?model=Qwen/Qwen3-0.6B&view=2d&preset=1", wait_until="domcontentloaded")
            search = page.get_by_role("textbox", name="Search architecture components")
            search.wait_for(timeout=10000)
            page.locator("[data-node-id][role='button']").first.wait_for(timeout=10000)
            assert page.locator("[data-node-id*='q_proj'][role='button']").count() == 0
            search.fill("q_proj")
            results = page.get_by_role("listbox", name="Component search results")
            results.get_by_role("option").first.click()
            selected_node = page.locator("[data-node-id][aria-pressed='true']")
            selected_node.wait_for(state="visible", timeout=5000)
            selected_id = selected_node.get_attribute("data-node-id") or ""
            assert "q_proj" in selected_id, f"Search selected the wrong component: {selected_id}"
            inspector_heading = page.get_by_role("complementary").get_by_role("heading", level=3)
            inspector_heading.wait_for()
            assert "Query" in inspector_heading.inner_text(), "Inspector did not select the query projection"

            browser.close()

    if page_errors or console_errors:
        print("E2E SMOKE FAILED due to runtime errors:")
        for err in page_errors:
            print(f"  [pageerror] {err}")
        for err in console_errors:
            print(f"  [console] {err}")
        return 1

    print("E2E WEBGL2 SMOKE PASSED (0 page errors, 0 console/shader errors, layout invariants verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
