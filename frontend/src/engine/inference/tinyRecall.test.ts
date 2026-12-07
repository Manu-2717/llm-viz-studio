import { act, createElement } from 'react'
import { createRoot } from 'react-dom/client'
import { describe, expect, it, vi } from 'vitest'
import checkpoint from './tinyRecall.weights.json'
import { EXAMPLE_PROMPT, traceInference } from './tinyRecall'
import { parseConfig } from '../spec'
import { buildSemanticTree } from '../semantic/tree'
import { computeDiagramLayout } from '../semantic/layout'
import {
  buildTensorSceneSpec,
  getWalkthroughSteps,
  renderTensorScene,
  resolveMaskMode,
  visibleTensorNodes,
} from '../semantic/tensorScene'
import type { WorkspaceState } from '../semantic/types'
import TensorVolume from '../../visualization/inference/TensorVolume'
import InferenceWalkthrough from '../../visualization/inference/InferenceWalkthrough'
import { stepTourClock, type TourClockState } from '../../visualization/diagram/Scene3DCanvas'

;(globalThis as any).IS_REACT_ACT_ENVIRONMENT = true

function ensureDialogPolyfill() {
  if (typeof HTMLDialogElement !== 'undefined') {
    if (!HTMLDialogElement.prototype.showModal) {
      HTMLDialogElement.prototype.showModal = function showModal() {
        this.setAttribute('open', '')
      }
    }
    if (!HTMLDialogElement.prototype.close) {
      HTMLDialogElement.prototype.close = function close() {
        this.removeAttribute('open')
        this.dispatchEvent(new Event('close'))
      }
    }
  }
}

const gqaConfig = {
  architectures: ['Qwen2ForCausalLM'],
  model_type: 'qwen2',
  hidden_size: 1024,
  num_hidden_layers: 24,
  num_attention_heads: 16,
  num_key_value_heads: 4,
  intermediate_size: 2816,
  vocab_size: 151936,
  max_position_embeddings: 32768,
  hidden_act: 'silu',
  rope_theta: 1000000.0,
}

const large70BConfig = {
  architectures: ['LlamaForCausalLM'],
  model_type: 'llama',
  hidden_size: 8192,
  num_hidden_layers: 80,
  num_attention_heads: 64,
  num_key_value_heads: 8,
  intermediate_size: 28672,
  vocab_size: 128256,
  max_position_embeddings: 8192,
  hidden_act: 'silu',
}

const visionConfig = {
  architectures: ['ViTModel'],
  model_type: 'vit',
  hidden_size: 768,
  num_hidden_layers: 12,
  num_attention_heads: 12,
  intermediate_size: 3072,
  image_size: 224,
  patch_size: 16,
  num_channels: 3,
}

describe('Tiny Recall inference', () => {
  it('matches the final logits from the independent PyTorch implementation', () => {
    const trace = traceInference(EXAMPLE_PROMPT)
    const last = trace.logits[trace.logits.length - 1]
    last.forEach((value, i) => expect(value).toBeCloseTo(checkpoint.referenceFinalLogits[i], 4))
    expect(trace.prediction).toBe('2')
    expect(traceInference('C 2 A 3 B 1 ? C').prediction).toBe('2')
    expect(traceInference('C 1 A 3 B 2 ? C').prediction).toBe('1')
  })

  it('masks all future tokens, provides step formulas, and normalizes rows', () => {
    const trace = traceInference(EXAMPLE_PROMPT)
    for (const step of trace.steps.filter(step => step.title.includes('Attention head'))) {
      expect(step.formula).toContain('M_causal')
      const attention = step.tensors[0].values
      attention.forEach((row, i) => {
        expect(row.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1)
        expect(row.slice(i + 1).every(value => value === 0)).toBe(true)
      })
    }
    expect(trace.finalProbabilities.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1)
    expect(() => traceInference('A 2 B 1 C 3 A')).toThrow(/three key–value pairs/)
  })
})

describe('3D Tensor Scene & Walkthrough Accuracy', () => {
  it('sizes GQA K/V narrower than Q and distinguishes Tiny vs 70B models', () => {
    const smallSpec = parseConfig(gqaConfig, 'Qwen/Qwen2.5-0.5B')
    const bigSpec = parseConfig(large70BConfig, 'meta-llama/Llama-3-70B')
    const state: WorkspaceState = {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }

    const smallTree = buildSemanticTree(smallSpec, [])
    const smallLayout = computeDiagramLayout(smallTree, smallSpec, state)
    const smallScene = buildTensorSceneSpec(smallLayout, smallSpec, state)

    const qBlock = smallScene.blocks.find(b => b.nodeId.endsWith('_q_proj'))!
    const kBlock = smallScene.blocks.find(b => b.nodeId.endsWith('_k_proj'))!
    expect(qBlock).toBeDefined()
    expect(kBlock).toBeDefined()
    expect(kBlock.width).toBeLessThan(qBlock.width)
    expect(kBlock.depth).toBeLessThan(qBlock.depth)
    expect(kBlock.headFanout?.grouped).toBe(true)

    const bigTree = buildSemanticTree(bigSpec, [])
    const bigLayout = computeDiagramLayout(bigTree, bigSpec, state)
    const bigScene = buildTensorSceneSpec(bigLayout, bigSpec, state)
    const bigQBlock = bigScene.blocks.find(b => b.nodeId.endsWith('_q_proj'))!
    expect(bigQBlock.width).toBeGreaterThan(qBlock.width)
  })

  it('clamps label sizes when zoomed out, renders Preset 3 mask geometry + callipers, and supports spotlighting', () => {
    const spec = parseConfig(gqaConfig, 'Qwen/Qwen2.5-0.5B')
    const tree = buildSemanticTree(spec, [])
    const p3State: WorkspaceState = {
      preset: 3,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedNodeId: 'layer_0_scores',
      focusedNodeId: null,
    }
    const layout = computeDiagramLayout(tree, spec, p3State)
    expect(visibleTensorNodes(layout).length).toBeGreaterThan(0)

    const svg = renderTensorScene(
      layout,
      { yaw: -32, pitch: -23 },
      'layer_0_scores',
      0.05,
      spec,
      p3State,
      { highlightedId: 'layer_0_scores' },
    )
    expect(svg).toContain('mask-cell-active')
    expect(svg).toContain('mask-cell-masked')
    expect(svg).toContain('dim-calliper-line')
    expect(svg).toContain('is-dimmed')
    // Ensure label font-size did not explode past 18px despite viewportScale=0.05
    const fontSizes = [...svg.matchAll(/font-size="([0-9.]+)"/g)].map(m => Number(m[1]))
    expect(Math.max(...fontSizes)).toBeLessThanOrEqual(18)

    const p1State: WorkspaceState = { ...p3State, preset: 1, selectedNodeId: null }
    const p1Layout = computeDiagramLayout(tree, spec, p1State)
    const p1Svg = renderTensorScene(p1Layout, { yaw: -32, pitch: -23 }, null, 1, spec, p1State)
    expect(p1Svg).toContain('layer-ghost-slab')
  })

  it('enforces bidirectional vision attention mask and generates model-aware walkthrough steps', () => {
    const visSpec = parseConfig(visionConfig, 'google/vit-base-patch16-224')
    expect(resolveMaskMode(visSpec)).toBe('bidirectional')

    const llmSpec = parseConfig(gqaConfig, 'Qwen/Qwen2.5-0.5B')
    expect(resolveMaskMode(llmSpec)).toBe('causal')

    const llmTree = buildSemanticTree(llmSpec, [])
    const llmLayout = computeDiagramLayout(llmTree, llmSpec, {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    })
    const llmSteps = getWalkthroughSteps(llmSpec, llmTree, llmLayout, 2, 0)
    expect(llmSteps.some(s => s.title.includes('GQA Attention'))).toBe(true)

    const visSteps = getWalkthroughSteps(visSpec, null, null, 2, 0, 0)
    expect(visSteps.some(s => s.title.includes('Bidirectional Vision Attention'))).toBe(true)
    expect(visSteps.every(s => !s.formula.includes('M_causal'))).toBe(true)
  })

  it('never fabricates V=32000, prioritizes cross_attention over bidirectional, and computes accurate VLM/MLA/MoE tour steps', () => {
    const unknownVocabSpec = parseConfig(
      { model_type: 'llama', hidden_size: 1024, num_hidden_layers: 2, num_attention_heads: 8, intermediate_size: 2048 },
      'unknown-vocab',
    )
    const unknownVocabTree = buildSemanticTree(unknownVocabSpec, [])
    const unknownVocabLayout = computeDiagramLayout(unknownVocabTree, unknownVocabSpec, {
      preset: 1,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    })
    const unknownScene = buildTensorSceneSpec(unknownVocabLayout, unknownVocabSpec)
    const embedBlock = unknownScene.blocks.find(b => b.nodeId === 'embed_tokens')!
    expect(embedBlock.dimLabels.x).toBe('V=?')

    const mllamaSpec = parseConfig(
      {
        architectures: ['MllamaForConditionalGeneration'],
        model_type: 'mllama',
        vision_config: {
          hidden_size: 1280,
          num_hidden_layers: 32,
          num_global_layers: 8,
          num_attention_heads: 16,
          intermediate_size: 5120,
          image_size: [560, 560],
          patch_size: 14,
        },
        text_config: {
          hidden_size: 4096,
          num_hidden_layers: 40,
          num_attention_heads: 32,
          num_key_value_heads: 8,
          intermediate_size: 14336,
          vocab_size: 128256,
          cross_attention_layers: [3, 8],
        },
      },
      'meta-llama/Llama-3.2-11B-Vision-Instruct',
    )
    expect(
      resolveMaskMode(mllamaSpec, { kind: 'cross_attention', is_causal: false, component: 'text' }),
    ).toBe('cross_attention')

    const mllamaSteps = getWalkthroughSteps(mllamaSpec, null, null, 2, 3, 0)
    const patchStep = mllamaSteps.find(s => s.id === 'tour_vision_patch')!
    expect(patchStep.inputShape).toBe('[B, 3, 560, 560]')
    const projStep = mllamaSteps.find(s => s.id === 'tour_projector')!
    expect(projStep.pills.some(p => p.label === '1×1 Merge')).toBe(false)
    const crossAttnStep = mllamaSteps.find(s => s.id === 'tour_attn')!
    expect(crossAttnStep.maskMode).toBe('cross_attention')
    expect(crossAttnStep.formula).toContain('CrossAttn(Q_text, K_vis, V_vis)')

    const mlaMoeSpec = parseConfig(
      {
        model_type: 'deepseek_v3',
        hidden_size: 2048,
        num_hidden_layers: 8,
        num_attention_heads: 16,
        num_key_value_heads: 16,
        intermediate_size: 5632,
        q_lora_rank: 512,
        kv_lora_rank: 256,
        qk_nope_head_dim: 64,
        qk_rope_head_dim: 32,
        v_head_dim: 64,
        n_routed_experts: 16,
        num_experts_per_tok: 2,
        n_shared_experts: 1,
        moe_intermediate_size: 1408,
        shared_expert_intermediate_size: 2816,
        first_k_dense_replace: 1,
        vocab_size: 129280,
      },
      'deepseek-test',
    )
    const mlaSteps = getWalkthroughSteps(mlaMoeSpec, null, null, 2, 2, 0)
    const mlaAttn = mlaSteps.find(s => s.id === 'tour_attn')!
    const expectedMlaFlops =
      2 * 2048 * 512 +
      2 * 512 * 16 * (64 + 32) +
      2 * 2048 * (256 + 32) +
      2 * 256 * 16 * (64 + 64) +
      2 * 16 * 64 * 2048
    expect(mlaAttn.flopsPerToken).toBe(expectedMlaFlops)
    const moeFfn = mlaSteps.find(s => s.id === 'tour_ffn')!
    expect(moeFfn.flopsPerToken).toBe(6 * 2048 * (1408 * 2 + 2816 * 1))
  })

  it('places 3D label chips clear of neighboring prism bounding boxes in Vision Preset 3 and keeps dimmed chips legible', () => {
    const visSpec = parseConfig(visionConfig, 'google/vit-base-patch16-224')
    const visTree = buildSemanticTree(visSpec, [])
    const state: WorkspaceState = {
      preset: 3,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: 'vision_layer_0_attention',
      focusedNodeId: null,
    }
    const visLayout = computeDiagramLayout(visTree, visSpec, state)
    const svg = renderTensorScene(visLayout, { yaw: -32, pitch: -23 }, 'vision_layer_0_attention', 1, visSpec, state)

    // Dimmed chips must keep opaque readable fill/text rules rather than fading to 0.34
    expect(svg).toContain('.orbit-label-chip.is-dimmed rect { fill: #f8fafc;')
    expect(svg).toContain('paint-order: stroke;')

    const parser = new DOMParser()
    const doc = parser.parseFromString(svg, 'image/svg+xml')
    const prismBoxes = Array.from(doc.querySelectorAll('.tensor-volume')).map(g => {
      const pts = Array.from(g.querySelectorAll('.tensor-face'))
        .flatMap(poly => (poly.getAttribute('points') || '').trim().split(/\s+/))
        .map(pair => pair.split(',').map(Number))
      const xs = pts.map(p => p[0])
      const ys = pts.map(p => p[1])
      return {
        id: g.getAttribute('data-node-id'),
        minX: Math.min(...xs),
        maxX: Math.max(...xs),
        minY: Math.min(...ys),
        maxY: Math.max(...ys),
      }
    })
    const chipBoxes = Array.from(doc.querySelectorAll('.orbit-label-chip')).map(g => {
      const r = g.querySelector('rect')!
      const x = Number(r.getAttribute('x'))
      const y = Number(r.getAttribute('y'))
      const w = Number(r.getAttribute('width'))
      const h = Number(r.getAttribute('height'))
      return { id: g.getAttribute('data-node-id'), minX: x, maxX: x + w, minY: y, maxY: y + h }
    })

    for (const chip of chipBoxes) {
      for (const prism of prismBoxes) {
        const ox = Math.max(0, Math.min(chip.maxX, prism.maxX) - Math.max(chip.minX, prism.minX))
        const oy = Math.max(0, Math.min(chip.maxY, prism.maxY) - Math.max(chip.minY, prism.minY))
        expect(ox * oy).toBe(0)
      }
    }
  })
})

describe('TensorVolume & InferenceWalkthrough UI', () => {
  it('guards empty values and renders negative bars beneath a translucent z=0 tile', async () => {
    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    await act(async () => {
      root.render(createElement(TensorVolume, { tensor: { name: 'Empty', values: [] }, position: 0 }))
    })
    expect(container.textContent).toContain('No tensor entries available')

    await act(async () => {
      root.render(
        createElement(TensorVolume, {
          tensor: { name: 'Signed', values: [[-0.5, 0.8]], rowLabels: ['r0'], columnLabels: ['c0', 'c1'] },
          position: 0,
          formula: 'z = x * w',
        }),
      )
    })
    expect(container.textContent).toContain('z = x * w')
    const polygons = Array.from(container.querySelectorAll('g polygon'))
    const translucentBase = polygons.find(p => p.getAttribute('fill-opacity') === '0.52')
    expect(translucentBase).toBeDefined()

    await act(async () => root.unmount())
    container.remove()
  })

  it('shows an empty state without a model, the architecture tour with one, and closes on backdrop click', async () => {
    ensureDialogPolyfill()
    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)
    const onClose = vi.fn()

    await act(async () => {
      root.render(createElement(InferenceWalkthrough, { onClose }))
    })
    expect(container.textContent).toContain('No Hugging Face model loaded')
    expect(container.textContent).not.toContain('Tiny Recall')

    const spec = parseConfig(gqaConfig, 'Qwen/Qwen2.5-0.5B')
    const tree = buildSemanticTree(spec, [])
    await act(async () => {
      root.render(createElement(InferenceWalkthrough, { onClose, spec, tree, preset: 2 }))
    })
    expect(container.textContent).toContain('Architecture Tour · Qwen/Qwen2.5-0.5B')
    expect(container.textContent).toContain('Exact equation:')

    const dialog = container.querySelector('dialog')!
    await act(async () => {
      dialog.dispatchEvent(new MouseEvent('click', { bubbles: true }))
    })
    expect(onClose).toHaveBeenCalled()

    await act(async () => root.unmount())
    container.remove()
  })

  it('sweeps active wave across TensorVolume bars via rAF and supports Pause / Animate props', async () => {
    const rafQueue = new Map<number, FrameRequestCallback>()
    let nextId = 1
    const origRaf = globalThis.requestAnimationFrame
    const origCancelRaf = globalThis.cancelAnimationFrame
    globalThis.requestAnimationFrame = ((cb: FrameRequestCallback) => {
      const id = nextId++
      rafQueue.set(id, cb)
      return id
    }) as typeof requestAnimationFrame
    globalThis.cancelAnimationFrame = ((id: number) => {
      rafQueue.delete(id)
    }) as typeof cancelAnimationFrame

    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)

    try {
      const matrix = {
        name: 'AttnScores',
        values: [
          [0.6, -0.2],
          [0.3, 0.9],
        ],
        rowLabels: ['q0', 'q1'],
        columnLabels: ['k0', 'k1'],
      }

      await act(async () => {
        root.render(createElement(TensorVolume, { tensor: matrix, position: 0 }))
      })

      const badge = () => container.querySelector('.inference-wave-badge')!
      expect(badge().classList.contains('is-live')).toBe(true)
      expect(badge().getAttribute('data-wave-row')).toBe('0')
      expect(badge().getAttribute('data-wave-col')).toBe('0')
      expect(container.querySelectorAll('[data-wave-state="active"]').length).toBe(1)
      expect(container.querySelectorAll('[data-wave-state="axis"]').length).toBe(2)

      // Advance rAF past step interval (~180ms) to sweep to [0, 1]
      const runFrame = async (ts: number) => {
        const entries = Array.from(rafQueue.entries())
        rafQueue.clear()
        await act(async () => {
          for (const [, cb] of entries) cb(ts)
        })
      }
      await runFrame(100)
      await runFrame(750)
      expect(badge().getAttribute('data-wave-row')).toBe('0')
      expect(badge().getAttribute('data-wave-col')).toBe('1')

      // Toggle Pause via standalone button
      const toggleBtn = container.querySelector('.inference-volume-toggle') as HTMLButtonElement
      expect(toggleBtn.textContent).toBe('Pause')
      expect(toggleBtn.getAttribute('aria-pressed')).toBe('true')
      await act(async () => {
        toggleBtn.click()
      })
      expect(toggleBtn.textContent).toBe('Animate')
      expect(toggleBtn.getAttribute('aria-pressed')).toBe('false')
      expect(badge().classList.contains('is-paused')).toBe(true)

      // Controlled animated={false} + onToggleAnimated callback
      const onToggleAnimated = vi.fn()
      await act(async () => {
        root.render(
          createElement(TensorVolume, {
            tensor: matrix,
            position: 0,
            animated: false,
            onToggleAnimated,
          }),
        )
      })
      const controlledBtn = container.querySelector('.inference-volume-toggle') as HTMLButtonElement
      expect(controlledBtn.textContent).toBe('Animate')
      await act(async () => {
        controlledBtn.click()
      })
      expect(onToggleAnimated).toHaveBeenCalledWith(true)
    } finally {
      globalThis.requestAnimationFrame = origRaf
      globalThis.cancelAnimationFrame = origCancelRaf
      await act(async () => root.unmount())
      container.remove()
    }
  })

  it('keeps the transport (Play, Previous, Next, Step X of Y) in a fixed top zone above the scrollable body', async () => {
    ensureDialogPolyfill()
    const container = document.createElement('div')
    document.body.appendChild(container)
    const root = createRoot(container)
    const onClose = vi.fn()
    const spec = parseConfig(gqaConfig, 'Qwen/Qwen2.5-0.5B')
    const tree = buildSemanticTree(spec, [])

    await act(async () => {
      root.render(createElement(InferenceWalkthrough, { onClose, spec, tree, preset: 2 }))
    })

    const dialog = container.querySelector('dialog.inference-dialog')!
    const topZone = dialog.querySelector(':scope > .inference-top-zone')!
    const body = dialog.querySelector(':scope > .inference-body')!
    const footer = dialog.querySelector(':scope > .inference-footer')!
    expect(topZone).not.toBeNull()
    expect(body).not.toBeNull()
    expect(footer).not.toBeNull()

    // Header, view switch, and transport bar live inside topZone (never inside scrollable body)
    expect(topZone.querySelector('.inference-header')).not.toBeNull()
    expect(topZone.querySelector('.inference-tabs')).not.toBeNull()
    expect(topZone.textContent).not.toContain('Live Tensor Execution')
    const navBar = topZone.querySelector('.inference-nav-bar')!
    expect(navBar).not.toBeNull()
    expect(body.querySelector('.inference-nav-bar')).toBeNull()

    const counter = () => navBar.querySelector('.inference-step-counter')!.textContent!.trim()
    expect(counter()).toMatch(/^Step 1 of \d+$/)

    const prevBtn = navBar.querySelector('button[aria-label="Previous step"]') as HTMLButtonElement
    const nextBtn = navBar.querySelector('button[aria-label="Next step"]') as HTMLButtonElement
    const playBtn = navBar.querySelector('button.tour-play-btn') as HTMLButtonElement
    expect(prevBtn.disabled).toBe(true)
    expect(nextBtn.disabled).toBe(false)
    expect(playBtn.getAttribute('aria-label')).toBe('Play tour')
    // No misleading per-card "Watch in 3D" or slice toggles: one transport drives both views
    expect(dialog.querySelector('.tour-watch-btn')).toBeNull()
    expect(dialog.querySelector('.inference-animate-toggle')).toBeNull()

    await act(async () => {
      nextBtn.click()
    })
    expect(counter()).toMatch(/^Step 2 of \d+$/)
    expect(prevBtn.disabled).toBe(false)

    // The step card and its animated visual follow the shared step index
    expect(body.querySelector('.sc-card')).not.toBeNull()
    expect(body.querySelector('.sc-visual svg')).not.toBeNull()
    expect(body.querySelector('.sc-eyebrow')!.textContent).toMatch(/step 2 of/i)

    await act(async () => {
      playBtn.click()
    })
    expect(playBtn.getAttribute('aria-label')).toBe('Pause tour')

    await act(async () => root.unmount())
    container.remove()
  })

  it('freezes 3D tour animation phase immediately when paused and resumes seamlessly from the paused frame', () => {
    const clock: TourClockState = {
      lastStageKey: '',
      stageT0Ms: 0,
      pausedFrac: 0.35,
      wasPlaying: false,
    }

    // Initial paused load on a stage shows a static frame that does not drift over time
    expect(stepTourClock(clock, 'embed:0', false, 1000, 2.0)).toEqual({ s: 0.35, stepChanged: true })
    expect(stepTourClock(clock, 'embed:0', false, 5000, 2.0)).toEqual({ s: 0.35, stepChanged: false })

    // Press Play at t=6000ms -> advances smoothly from 0.35 over playDur=2.0s
    expect(stepTourClock(clock, 'embed:0', true, 6000, 2.0).s).toBeCloseTo(0.35, 4)
    expect(stepTourClock(clock, 'embed:0', true, 6500, 2.0).s).toBeCloseTo(0.60, 4)

    // Press Pause at t=6500ms -> remains frozen at 0.60 regardless of how much wall-clock time elapses
    expect(stepTourClock(clock, 'embed:0', false, 6500, 2.0).s).toBeCloseTo(0.60, 4)
    expect(stepTourClock(clock, 'embed:0', false, 15000, 2.0).s).toBeCloseTo(0.60, 4)

    // Resume Play at t=20000ms -> resumes seamlessly from 0.60
    expect(stepTourClock(clock, 'embed:0', true, 20000, 2.0).s).toBeCloseTo(0.60, 4)
    expect(stepTourClock(clock, 'embed:0', true, 20400, 2.0).s).toBeCloseTo(0.80, 4)
  })
})
