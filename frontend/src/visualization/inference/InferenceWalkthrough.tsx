import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { getWalkthroughSteps, type WalkthroughStep } from '../../engine/semantic/tensorScene'
import type { DetailPreset, DiagramLayout, SemanticNode } from '../../engine/semantic/types'
import type { ArchSpec } from '../../engine/spec'
import {
  DEFAULT_FLOW_PROMPT,
  buildFlowTimeline,
  buildVisionPatches,
  findFlowStageIndexForNode,
  tokenizeEffectivePrompt,
  type FlowStage,
  type ImagePreset,
} from '../../engine/semantic/flowSimulation'
import { fmtNum, fmtParams } from '../../shared/model-metadata/types'
import { PauseIcon, PlayIcon, ResetIcon, StepBackIcon, StepForwardIcon } from '../../shared/ui/Icons'
import { narrateStage } from '../diagram/scene3dNarration'
import TensorVolume from './TensorVolume'
import './inference.css'

const Scene3DCanvas = lazy(() => import('../diagram/Scene3DCanvas'))

export interface InferenceWalkthroughProps {
  onClose: () => void
  spec?: ArchSpec | null
  tree?: SemanticNode | null
  layout?: DiagramLayout | null
  preset?: DetailPreset
  selectedLayer?: number
  selectedVisionLayer?: number
  /** Kept for backward compatibility; the tour is the only mode now. */
  initialTab?: 'tour' | 'live'
  prompt?: string
  onPromptChange?: (prompt: string) => void
  imagePreset?: ImagePreset
  onImagePresetChange?: (preset: ImagePreset) => void
}

interface TourChapter {
  title: string
  items: Array<{ index: number; stage: FlowStage; headline: string }>
}

const SPEEDS = [0.5, 1, 2] as const

/* ------------------------------------------------------------------------------------------------
 * 3D walkthrough
 * ---------------------------------------------------------------------------------------------- */

function Tour3D({
  spec,
  layout,
  timeline,
  chapters,
  index,
  playing,
  speed,
  focusTick,
  selectedLayer,
  selectedVisionLayer,
  prompt,
  imagePreset,
  onSelect,
}: {
  spec: ArchSpec
  layout: DiagramLayout
  timeline: FlowStage[]
  chapters: TourChapter[]
  index: number
  playing: boolean
  speed: number
  focusTick: number
  selectedLayer: number
  selectedVisionLayer: number
  prompt: string
  imagePreset: ImagePreset
  onSelect: (index: number) => void
}) {
  const tokens = useMemo(() => (spec.modality === 'vision' ? [] : tokenizeEffectivePrompt(prompt, spec)), [spec, prompt])
  const grid = useMemo(() => (spec.vision ? buildVisionPatches(spec, imagePreset) : null), [spec, imagePreset])
  const activeRef = useRef<HTMLButtonElement | null>(null)
  useEffect(() => {
    const el = activeRef.current
    if (el && typeof el.scrollIntoView === 'function') el.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [index])
  return (
    <div className="tour3d">
      <nav className="tour3d-chapters" aria-label="Forward pass steps">
        {chapters.map(ch => (
          <div key={`${ch.title}-${ch.items[0]?.index}`} className="tour3d-chapter">
            <div className="tour3d-chapter-title">{ch.title}</div>
            {ch.items.map(item => (
              <button
                type="button"
                key={item.index}
                ref={item.index === index ? activeRef : undefined}
                aria-current={item.index === index ? 'step' : undefined}
                className={item.index < index ? 'is-done' : undefined}
                onClick={() => onSelect(item.index)}
              >
                <span>{item.index + 1}</span>
                <div>
                  <strong>{item.headline}</strong>
                  <small>{item.stage.title}</small>
                </div>
              </button>
            ))}
          </div>
        ))}
      </nav>
      <div className="tour3d-stage">
        <Suspense
          fallback={
            <div className="loading" role="status">
              <div className="spinner" />
              <p>Loading 3D tensor scene...</p>
            </div>
          }
        >
          <Scene3DCanvas
            layout={layout}
            spec={spec}
            preset={3}
            selectedLayer={selectedLayer}
            selectedVisionLayer={selectedVisionLayer}
            selectedNodeId={null}
            onSelectNode={id => {
              const i = findFlowStageIndexForNode(timeline, id)
              if (i >= 0) onSelect(i)
            }}
            flowTimeline={timeline}
            flowTokens={tokens}
            visionGrid={grid}
            activeStageIndex={index}
            isPlaying={playing}
            followCamera
            playbackSpeed={speed}
            focusTrigger={focusTick}
            mode="tour"
          />
        </Suspense>
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------------------------------------
 * Summary cards
 * ---------------------------------------------------------------------------------------------- */

function ShapeFlow({ from, to }: { from: string; to: string }) {
  return (
    <div className="tour-shapeflow" aria-label={`Input ${from} becomes output ${to}`}>
      <div className="tour-shapebox is-in">
        <small>Input</small>
        <code>{from}</code>
      </div>
      <div className="tour-shapearrow" aria-hidden="true">
        <i />
        <i />
        <i />
      </div>
      <div className="tour-shapebox is-out">
        <small>Output</small>
        <code>{to}</code>
      </div>
    </div>
  )
}

function SummaryCards({
  spec,
  steps,
  index,
  onSelectStep,
  animateSlice,
  onToggleAnimateSlice,
  onWatch3d,
}: {
  spec: ArchSpec | null | undefined
  steps: WalkthroughStep[]
  index: number
  onSelectStep: (index: number) => void
  animateSlice: boolean
  onToggleAnimateSlice: (next: boolean) => void
  onWatch3d: ((step: WalkthroughStep) => void) | null
}) {
  if (!spec || steps.length === 0) {
    return (
      <div className="tour-empty-state">
        <h3>No Hugging Face model loaded</h3>
        <p>
          Open any LLM, Vision encoder, or VLM in the main Diagram Workspace to walk through its exact layer-by-layer
          tensor shapes, formulas, attention masks, and verified SafeTensors weights.
        </p>
      </div>
    )
  }
  const safeIndex = Math.min(index, steps.length - 1)
  const step = steps[safeIndex]

  return (
    <div className="inference-workbench tour-cards">
      <nav aria-label="Architecture tour steps" className="inference-steps tour-card-steps">
        {steps.map((item, i) => (
          <button
            type="button"
            key={item.id}
            aria-current={i === safeIndex ? 'step' : undefined}
            className={i < safeIndex ? 'is-done' : undefined}
            onClick={() => onSelectStep(i)}
          >
            <span>{i + 1}</span>
            <div>
              <strong>{item.title}</strong>
              <small className="tour-step-phase">{item.phase}</small>
            </div>
          </button>
        ))}
      </nav>

      <section key={step.id} className="inference-stage tour-card" aria-labelledby="tour-step-title">
        <div className="tour-card-head">
          <div>
            <span className="tour-phase-eyebrow">
              {step.phase} · card {safeIndex + 1} of {steps.length}
            </span>
            <h3 id="tour-step-title">{step.title}</h3>
            <p>{step.summary}</p>
          </div>
          {onWatch3d && (
            <button type="button" className="tour-watch-btn" onClick={() => onWatch3d(step)}>
              <PlayIcon size={11} /> Watch in 3D
            </button>
          )}
        </div>

        <div className="tour-pill-row" aria-label="Tensor and dimension tokens">
          {step.pills.map((pill, idx) => (
            <span key={`${pill.label}-${idx}`} className={`tour-pill role-${pill.role}`} style={{ animationDelay: `${idx * 60}ms` }}>
              {pill.label}
            </span>
          ))}
        </div>

        <ShapeFlow from={step.inputShape} to={step.outputShape} />

        <div className="tour-formula-card">
          <div className="tour-formula-line">
            <strong>Exact equation:</strong> <code>{step.formula}</code>
          </div>
        </div>

        <div className="tour-metrics-grid">
          <div className="tour-metric-chip">
            <small>Compute / token</small>
            <strong>{step.flopsPerToken != null ? `${fmtParams(step.flopsPerToken)} FLOPs` : '-'}</strong>
          </div>
          <div className="tour-metric-chip">
            <small>KV cache / token</small>
            <strong>
              {step.kvCacheBytesPerToken != null && step.kvCacheBytesPerToken > 0 ? `${fmtNum(step.kvCacheBytesPerToken)} B` : '0 B'}
            </strong>
          </div>
          <div className="tour-metric-chip">
            <small>Metadata provenance</small>
            <strong>
              {spec.param_source === 'safetensors' ? 'SafeTensors Verified' : spec.param_source === 'partial' ? 'Partial Shards' : 'Config Derived'}
            </strong>
          </div>
        </div>

        {step.previewMatrix && (
          <div className="tour-preview-wrap">
            <div className="tour-preview-caption">
              <strong>Animated tensor slice · {step.previewMatrix.name}</strong>
              <span>Illustrative values shaped with {spec.name.split('/').pop()}'s exact mask and dims</span>
            </div>
            <TensorVolume
              tensor={step.previewMatrix}
              position={0}
              formula={step.previewMatrix.formula}
              animated={animateSlice}
              onToggleAnimated={onToggleAnimateSlice}
            />
          </div>
        )}

        {step.tensors.length > 0 && (
          <div className="tour-evidence-block">
            <h4>Checkpoint tensor shapes [out, in]</h4>
            <div className="tour-evidence-table-wrap">
              <table className="tour-evidence-table">
                <thead>
                  <tr>
                    <th scope="col">Tensor Key</th>
                    <th scope="col">Stored Shape</th>
                    <th scope="col">Dtype</th>
                    <th scope="col">Params</th>
                    <th scope="col">Source</th>
                  </tr>
                </thead>
                <tbody>
                  {step.tensors.map(t => (
                    <tr key={t.name}>
                      <td>
                        <code>{t.name}</code>
                      </td>
                      <td>
                        <code>{t.shape ? `[${t.shape.join(', ')}]` : '-'}</code>
                      </td>
                      <td>{t.dtype ?? '-'}</td>
                      <td>{t.numel != null ? fmtParams(t.numel) : '-'}</td>
                      <td>
                        <span className={`tour-source-badge ${t.verified ? 'is-verified' : 'is-derived'}`}>{t.verified ? 'Verified' : 'Derived'}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>
    </div>
  )
}

/* ------------------------------------------------------------------------------------------------
 * Dialog
 * ---------------------------------------------------------------------------------------------- */

export default function InferenceWalkthrough({
  onClose,
  spec = null,
  tree = null,
  layout = null,
  preset = 2,
  selectedLayer = 0,
  selectedVisionLayer = 0,
  prompt,
  onPromptChange,
  imagePreset,
  onImagePresetChange,
}: InferenceWalkthroughProps) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [tourView, setTourView] = useState<'3d' | 'cards'>('3d')
  const [cardIndex, setCardIndex] = useState(0)
  const [animateSlice, setAnimateSlice] = useState(true)
  const [flowIdx, setFlowIdx] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState<number>(1)
  const [focusTick, setFocusTick] = useState(0)
  const [localPrompt, setLocalPrompt] = useState(prompt ?? DEFAULT_FLOW_PROMPT)
  const [localImage, setLocalImage] = useState<ImagePreset>(imagePreset ?? 'native')

  useEffect(() => {
    if (prompt != null) setLocalPrompt(prompt)
  }, [prompt])

  const tourSteps = useMemo(() => {
    if (!spec) return []
    return getWalkthroughSteps(spec, tree, layout, preset, selectedLayer, selectedVisionLayer)
  }, [spec, tree, layout, preset, selectedLayer, selectedVisionLayer])

  const flowTimeline = useMemo(() => {
    if (!spec || !layout) return []
    try {
      return buildFlowTimeline(spec, tree, layout, {
        prompt: localPrompt,
        preset: 3,
        selectedLayer,
        selectedVisionLayer,
        imagePreset: localImage,
      })
    } catch {
      return []
    }
  }, [spec, tree, layout, localPrompt, selectedLayer, selectedVisionLayer, localImage])

  const chapters = useMemo<TourChapter[]>(() => {
    if (!spec) return []
    const tokens = spec.modality === 'vision' ? [] : tokenizeEffectivePrompt(localPrompt, spec).map(tk => tk.text)
    const out: TourChapter[] = []
    flowTimeline.forEach((stage, index) => {
      const n = narrateStage(stage, { spec, tokens, grid: null, layer: selectedLayer, visionLayer: selectedVisionLayer })
      const last = out[out.length - 1]
      if (last && last.title === n.chapter) last.items.push({ index, stage, headline: n.headline })
      else out.push({ title: n.chapter, items: [{ index, stage, headline: n.headline }] })
    })
    return out
  }, [flowTimeline, spec, localPrompt, selectedLayer, selectedVisionLayer])

  const has3d = Boolean(spec && layout && flowTimeline.length > 0)
  const show3d = has3d && tourView === '3d'
  const total = show3d ? flowTimeline.length : tourSteps.length
  const current = show3d ? Math.min(flowIdx, Math.max(0, total - 1)) : Math.min(cardIndex, Math.max(0, total - 1))
  const currentTitle = show3d ? flowTimeline[current]?.title : tourSteps[current]?.title

  useEffect(() => {
    setCardIndex(0)
  }, [spec?.name, tourSteps.length])

  useEffect(() => {
    setFlowIdx(i => Math.min(i, Math.max(0, flowTimeline.length - 1)))
  }, [flowTimeline.length])

  useEffect(() => {
    setFlowIdx(0)
    setPlaying(false)
  }, [spec?.name])

  useEffect(() => {
    const modal = dialog.current
    if (modal && !modal.open) modal.showModal()
  }, [])

  const goTo = useCallback(
    (i: number) => {
      const clamped = Math.max(0, Math.min(total - 1, i))
      if (show3d) {
        setFlowIdx(clamped)
        setFocusTick(n => n + 1)
      } else {
        setCardIndex(clamped)
      }
    },
    [show3d, total],
  )

  // Auto-advance while playing (3D steps wait for their compute sweep; cards get time to read).
  useEffect(() => {
    if (!playing || total <= 1) return
    const ms = show3d ? Math.max(700, Math.round(2600 / speed)) : Math.max(1500, Math.round(5200 / speed))
    const id = window.setInterval(() => {
      const setter = show3d ? setFlowIdx : setCardIndex
      setter(prev => {
        if (prev >= total - 1) {
          setPlaying(false)
          return prev
        }
        if (show3d) setFocusTick(n => n + 1)
        return prev + 1
      })
    }, ms)
    return () => window.clearInterval(id)
  }, [playing, speed, total, show3d])

  const togglePlay = () => {
    if (!playing && current >= total - 1) goTo(0)
    setPlaying(p => !p)
  }

  const updatePrompt = (value: string) => {
    setLocalPrompt(value)
    onPromptChange?.(value)
  }
  const updateImage = (value: ImagePreset) => {
    setLocalImage(value)
    onImagePresetChange?.(value)
  }

  const watchIn3d = has3d
    ? (step: WalkthroughStep) => {
        const byNode = step.nodeId ? findFlowStageIndexForNode(flowTimeline, step.nodeId) : -1
        setPlaying(false)
        setTourView('3d')
        setFlowIdx(Math.max(0, byNode))
        setFocusTick(n => n + 1)
      }
    : null

  const progressPct = total > 1 ? (current / (total - 1)) * 100 : 100

  return (
    <dialog
      className={`inference-dialog${show3d ? ' is-3d-tour' : ''}`}
      ref={dialog}
      onClose={onClose}
      onClick={event => {
        if (event.target === dialog.current) dialog.current?.close()
      }}
      onKeyDown={event => {
        const target = event.target as HTMLElement
        if (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA') return
        if (event.key === 'ArrowRight') {
          event.preventDefault()
          setPlaying(false)
          goTo(current + 1)
        } else if (event.key === 'ArrowLeft') {
          event.preventDefault()
          setPlaying(false)
          goTo(current - 1)
        } else if (event.key === ' ') {
          event.preventDefault()
          togglePlay()
        }
      }}
      aria-labelledby="inference-title"
    >
      <div className="inference-top-zone">
        <header className="inference-header">
          <div>
            <h2 id="inference-title">{spec ? `Architecture Tour · ${spec.name}` : 'Architecture Tour'}</h2>
            <p>
              {spec
                ? `${spec.modality.toUpperCase()} · ${fmtParams(spec.total_params)} params · ${spec.num_layers} layers · H=${spec.hidden_size}`
                : 'Load a model to start the tour'}
            </p>
          </div>
          <div className="inference-header-actions">
            <div className="inference-tabs" role="tablist" aria-label="Tour view">
              <button
                type="button"
                role="tab"
                aria-selected={show3d}
                className={show3d ? 'is-active' : ''}
                disabled={!has3d}
                onClick={() => {
                  setPlaying(false)
                  setTourView('3d')
                }}
              >
                3D walkthrough
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={!show3d}
                className={!show3d ? 'is-active' : ''}
                onClick={() => {
                  setPlaying(false)
                  setTourView('cards')
                }}
              >
                Summary cards
              </button>
            </div>
            <button type="button" className="toolbar-btn tour-close" onClick={() => dialog.current?.close()} aria-label="Close tour">
              Close
            </button>
          </div>
        </header>

        {total > 0 && (
          <div className="inference-nav-bar tour-transport" role="region" aria-label="Tour playback">
            <div className="tour-transport-buttons">
              <button type="button" className="tour-icon-btn" aria-label="Restart tour" onClick={() => { setPlaying(false); goTo(0) }}>
                <ResetIcon size={13} />
              </button>
              <button type="button" className="tour-icon-btn" aria-label="Previous step" disabled={current === 0} onClick={() => { setPlaying(false); goTo(current - 1) }}>
                <StepBackIcon size={13} />
              </button>
              <button
                type="button"
                className={`tour-play-btn ${playing ? 'is-playing' : ''}`}
                aria-pressed={playing}
                aria-label={playing ? 'Pause tour' : 'Play tour'}
                onClick={togglePlay}
              >
                {playing ? <PauseIcon size={14} /> : <PlayIcon size={14} />}
                <span>{playing ? 'Pause' : current >= total - 1 && total > 1 ? 'Replay' : 'Play'}</span>
              </button>
              <button
                type="button"
                className="tour-icon-btn"
                aria-label="Next step"
                disabled={current >= total - 1}
                onClick={() => { setPlaying(false); goTo(current + 1) }}
              >
                <StepForwardIcon size={13} />
              </button>
            </div>

            <div className="tour-scrub">
              <div className="inference-nav-meta">
                <span className="inference-step-counter">
                  Step {current + 1} of {total}
                </span>
                {currentTitle && <strong className="inference-nav-title">{currentTitle}</strong>}
              </div>
              <input
                type="range"
                className="tour-scrubber"
                aria-label="Tour position"
                min={0}
                max={Math.max(0, total - 1)}
                value={current}
                style={{ ['--tour-pct' as string]: `${progressPct}%` }}
                onChange={e => {
                  setPlaying(false)
                  goTo(Number(e.target.value))
                }}
              />
            </div>

            <div className="tour-transport-right">
              {show3d && spec && spec.modality !== 'vision' && (
                <label className="tour-prompt">
                  <span>Prompt</span>
                  <input type="text" aria-label="Tour prompt" value={localPrompt} onChange={e => updatePrompt(e.target.value)} />
                </label>
              )}
              {show3d && spec && spec.modality !== 'llm' && (
                <label className="tour-prompt">
                  <span>Image</span>
                  <select aria-label="Tour image preset" value={localImage} onChange={e => updateImage(e.target.value as ImagePreset)}>
                    <option value="native">Native</option>
                    <option value="224">224 x 224</option>
                    <option value="384">384 x 384</option>
                    <option value="dynamic">Dynamic</option>
                  </select>
                </label>
              )}
              <div className="inference-tabs tour-speed" role="group" aria-label="Tour speed">
                {SPEEDS.map(s => (
                  <button key={s} type="button" className={speed === s ? 'is-active' : ''} aria-pressed={speed === s} onClick={() => setSpeed(s)}>
                    {s}x
                  </button>
                ))}
              </div>
              {!show3d && (
                <button
                  type="button"
                  className={`toolbar-btn inference-animate-toggle ${animateSlice ? 'is-active' : ''}`}
                  aria-pressed={animateSlice}
                  onClick={() => setAnimateSlice(prev => !prev)}
                >
                  {animateSlice ? 'Pause Slice' : 'Animate Slice'}
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      <div className="inference-body">
        {show3d && spec && layout ? (
          <Tour3D
            spec={spec}
            layout={layout}
            timeline={flowTimeline}
            chapters={chapters}
            index={current}
            playing={playing}
            speed={speed}
            focusTick={focusTick}
            selectedLayer={selectedLayer}
            selectedVisionLayer={selectedVisionLayer}
            prompt={localPrompt}
            imagePreset={localImage}
            onSelect={i => {
              setPlaying(false)
              goTo(i)
            }}
          />
        ) : (
          <SummaryCards
            spec={spec}
            steps={tourSteps}
            index={current}
            onSelectStep={i => {
              setPlaying(false)
              setCardIndex(i)
            }}
            animateSlice={animateSlice}
            onToggleAnimateSlice={setAnimateSlice}
            onWatch3d={watchIn3d}
          />
        )}
      </div>
      <footer className="inference-footer">
        {spec
          ? [
              spec.name,
              spec.modality === 'vision' ? `Bidirectional (${spec.vision?.attention?.kind ?? 'MHA'})` : (spec.attention?.kind ?? 'mixer'),
              `${spec.norm_type} (${spec.norm_mode})`,
              spec.kv_cache_note,
              'Arrow keys step, Space plays',
            ]
              .filter(Boolean)
              .join(' · ')
          : 'Open a model from the workspace to take its tour.'}
      </footer>
    </dialog>
  )
}
