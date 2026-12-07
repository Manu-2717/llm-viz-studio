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
import { CloseIcon, PauseIcon, PlayIcon, ResetIcon, StepBackIcon, StepForwardIcon } from '../../shared/ui/Icons'
import { narrateStage, type StageNarration } from '../diagram/scene3dNarration'
import TourStepVisual from './TourStepVisual'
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
 * Shared chapter navigation (same backbone for both views)
 * ---------------------------------------------------------------------------------------------- */

function ChapterNav({ chapters, index, onSelect }: { chapters: TourChapter[]; index: number; onSelect: (i: number) => void }) {
  const activeRef = useRef<HTMLButtonElement | null>(null)
  useEffect(() => {
    const el = activeRef.current
    if (el && typeof el.scrollIntoView === 'function') el.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [index])
  return (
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
  )
}

/* ------------------------------------------------------------------------------------------------
 * 3D view
 * ---------------------------------------------------------------------------------------------- */

function Stage3D({
  spec,
  layout,
  timeline,
  tokens,
  grid,
  index,
  playing,
  speed,
  focusTick,
  selectedLayer,
  selectedVisionLayer,
  onSelect,
}: {
  spec: ArchSpec
  layout: DiagramLayout
  timeline: FlowStage[]
  tokens: ReturnType<typeof tokenizeEffectivePrompt>
  grid: ReturnType<typeof buildVisionPatches> | null
  index: number
  playing: boolean
  speed: number
  focusTick: number
  selectedLayer: number
  selectedVisionLayer: number
  onSelect: (index: number) => void
}) {
  return (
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
  )
}

/* ------------------------------------------------------------------------------------------------
 * Step cards view: the same steps, explained as an animated 2D diagram + text
 * ---------------------------------------------------------------------------------------------- */

function StepCard({
  spec,
  stage,
  narration,
  evidence,
  tokens,
  index,
  total,
  playing,
  speed,
}: {
  spec: ArchSpec
  stage: FlowStage
  narration: StageNarration
  evidence: WalkthroughStep | null
  tokens: Array<{ text: string; tokenId: number }>
  index: number
  total: number
  playing: boolean
  speed: number
}) {
  const attn = spec.attention ?? null
  const dims = {
    H: stage.id.startsWith('vision') || stage.id === 'patch_embed' ? (spec.vision?.hidden_size ?? spec.hidden_size) : spec.hidden_size,
    I: stage.id.startsWith('vision') ? (spec.vision?.intermediate_size ?? spec.intermediate_size) : spec.intermediate_size,
    V: spec.vocab_size,
    dh: stage.id.startsWith('vision') ? (spec.vision?.attention?.head_dim ?? 64) : (attn?.head_dim ?? 64),
    heads: stage.id.startsWith('vision') ? (spec.vision?.attention?.num_heads ?? 0) : (attn?.num_heads ?? 0),
    kvHeads: stage.id.startsWith('vision') ? (spec.vision?.attention?.num_kv_heads ?? 0) : (attn?.num_kv_heads ?? 0),
  }
  return (
    <section key={`${stage.id}-${index}`} className="sc-card" aria-labelledby="tour-step-title">
      <div className="sc-hero">
        <div className="sc-visual">
          <TourStepVisual stage={stage} tokens={tokens} dims={dims} playing={playing} speed={speed} />
        </div>
        <div className="sc-text">
          <span className="sc-eyebrow">
            {narration.chapter} · step {index + 1} of {total}
          </span>
          <h3 id="tour-step-title">{narration.headline}</h3>
          <div className="sc-kicker">{stage.title}</div>
          {narration.body.map((para, i) => (
            <p key={i}>{para}</p>
          ))}
          {narration.analogy && <div className="sc-analogy">{narration.analogy}</div>}
        </div>
      </div>
      <div className="sc-facts">
        <div className="sc-fact sc-fact-wide">
          <small>Exact equation:</small>
          <code>{stage.formula}</code>
        </div>
        <div className="sc-fact">
          <small>Output shape</small>
          <code>{stage.tensorShape}</code>
        </div>
        {evidence?.flopsPerToken != null && (
          <div className="sc-fact">
            <small>Compute / token</small>
            <strong>{fmtParams(evidence.flopsPerToken)} FLOPs</strong>
          </div>
        )}
        {evidence?.kvCacheBytesPerToken != null && evidence.kvCacheBytesPerToken > 0 && (
          <div className="sc-fact">
            <small>KV cache / token</small>
            <strong>{fmtNum(evidence.kvCacheBytesPerToken)} B</strong>
          </div>
        )}
      </div>
      {evidence && evidence.tensors.length > 0 && (
        <div className="tour-evidence-block">
          <h4>Checkpoint tensors used here</h4>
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
                {evidence.tensors.map(tn => (
                  <tr key={tn.name}>
                    <td>
                      <code>{tn.name}</code>
                    </td>
                    <td>
                      <code>{tn.shape ? `[${tn.shape.join(', ')}]` : '-'}</code>
                    </td>
                    <td>{tn.dtype ?? '-'}</td>
                    <td>{tn.numel != null ? fmtParams(tn.numel) : '-'}</td>
                    <td>
                      <span className={`tour-source-badge ${tn.verified ? 'is-verified' : 'is-derived'}`}>{tn.verified ? 'Verified' : 'Derived'}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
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
  const [view, setView] = useState<'3d' | 'cards'>('3d')
  const [idx, setIdx] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState<number>(1)
  const [focusTick, setFocusTick] = useState(0)
  const [localPrompt, setLocalPrompt] = useState(prompt ?? DEFAULT_FLOW_PROMPT)
  const [localImage, setLocalImage] = useState<ImagePreset>(imagePreset ?? 'native')

  useEffect(() => {
    if (prompt != null) setLocalPrompt(prompt)
  }, [prompt])

  const tokens = useMemo(() => (spec && spec.modality !== 'vision' ? tokenizeEffectivePrompt(localPrompt, spec) : []), [spec, localPrompt])
  const grid = useMemo(() => (spec?.vision ? buildVisionPatches(spec, localImage) : null), [spec, localImage])

  const timeline = useMemo(() => {
    if (!spec) return []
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

  const narrations = useMemo(() => {
    if (!spec) return []
    const texts = tokens.map(tk => tk.text)
    return timeline.map(stage => narrateStage(stage, { spec, tokens: texts, grid, layer: selectedLayer, visionLayer: selectedVisionLayer }))
  }, [timeline, spec, tokens, grid, selectedLayer, selectedVisionLayer])

  const chapters = useMemo<TourChapter[]>(() => {
    const out: TourChapter[] = []
    timeline.forEach((stage, index) => {
      const n = narrations[index]
      if (!n) return
      const last = out[out.length - 1]
      if (last && last.title === n.chapter) last.items.push({ index, stage, headline: n.headline })
      else out.push({ title: n.chapter, items: [{ index, stage, headline: n.headline }] })
    })
    return out
  }, [timeline, narrations])

  // Checkpoint evidence (tensor shapes, FLOPs, KV) attached to the timeline step it belongs to.
  const evidence = useMemo(() => {
    const map = new Map<number, WalkthroughStep>()
    if (!spec) return map
    const steps = getWalkthroughSteps(spec, tree, layout, preset, selectedLayer, selectedVisionLayer)
    for (const st of steps) {
      const i = st.nodeId ? findFlowStageIndexForNode(timeline, st.nodeId) : -1
      if (i >= 0 && !map.has(i)) map.set(i, st)
    }
    return map
  }, [spec, tree, layout, preset, selectedLayer, selectedVisionLayer, timeline])

  const has3d = Boolean(spec && layout && timeline.length > 0)
  const show3d = has3d && view === '3d'
  const total = timeline.length
  const current = Math.min(idx, Math.max(0, total - 1))
  const stage = timeline[current]

  useEffect(() => {
    setIdx(i => Math.min(i, Math.max(0, total - 1)))
  }, [total])

  useEffect(() => {
    setIdx(0)
    setPlaying(false)
  }, [spec?.name])

  useEffect(() => {
    const modal = dialog.current
    if (modal && !modal.open) modal.showModal()
  }, [])

  const goTo = useCallback(
    (i: number) => {
      setIdx(Math.max(0, Math.min(total - 1, i)))
      setFocusTick(n => n + 1)
    },
    [total],
  )

  // Auto-advance while playing. One timer per step (restarted on every jump), so a manual jump
  // never gets cut short and each 3D sweep (2.0 s x dwell / speed) finishes before the next step.
  const dwell = Math.max(0.5, stage?.dwell ?? 1)
  useEffect(() => {
    if (!playing || total <= 1) return
    if (current >= total - 1) {
      setPlaying(false)
      return
    }
    const ms = show3d ? Math.max(700, Math.round((2600 * dwell) / speed)) : Math.max(1600, Math.round(5600 / speed))
    const id = window.setTimeout(() => {
      setIdx(current + 1)
      setFocusTick(n => n + 1)
    }, ms)
    return () => window.clearTimeout(id)
  }, [playing, speed, total, show3d, current, dwell, focusTick])

  const togglePlay = () => {
    if (!playing && current >= total - 1) goTo(0)
    setPlaying(p => !p)
  }
  const step = (delta: number) => {
    setPlaying(false)
    goTo(current + delta)
  }
  const updatePrompt = (value: string) => {
    setLocalPrompt(value)
    onPromptChange?.(value)
  }
  const updateImage = (value: ImagePreset) => {
    setLocalImage(value)
    onImagePresetChange?.(value)
  }
  const progressPct = total > 1 ? (current / (total - 1)) * 100 : 100

  return (
    <dialog
      className="inference-dialog is-tour"
      ref={dialog}
      onClose={onClose}
      onClick={event => {
        if (event.target === dialog.current) dialog.current?.close()
      }}
      onKeyDown={event => {
        const target = event.target as HTMLElement
        if (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA') return
        // A focused button already activates on Space; handling it here too would toggle twice.
        if (event.key === ' ' && (target.tagName === 'BUTTON' || target.getAttribute('role') === 'tab')) return
        if (event.key === 'ArrowRight') {
          event.preventDefault()
          step(1)
        } else if (event.key === 'ArrowLeft') {
          event.preventDefault()
          step(-1)
        } else if (event.key === ' ') {
          event.preventDefault()
          togglePlay()
        }
      }}
      aria-labelledby="inference-title"
    >
      <div className="inference-top-zone">
        <header className="inference-header">
          <div className="tour-title">
            <h2 id="inference-title">{spec ? `Architecture Tour · ${spec.name}` : 'Architecture Tour'}</h2>
            <p>
              {spec
                ? `${spec.modality.toUpperCase()} · ${fmtParams(spec.total_params)} params · ${spec.num_layers} layers · H=${spec.hidden_size} · ${total} steps`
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
                title={has3d ? 'Watch every step computed on real-shaped tensors in 3D' : '3D needs a loaded diagram'}
                onClick={() => setView('3d')}
              >
                3D walkthrough
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={!show3d}
                className={!show3d ? 'is-active' : ''}
                title="The same steps as animated diagrams with explanations"
                onClick={() => setView('cards')}
              >
                Step cards
              </button>
            </div>
            <button type="button" className="tour-close" onClick={() => dialog.current?.close()} aria-label="Close tour" title="Close (Esc)">
              <CloseIcon size={14} />
            </button>
          </div>
        </header>

        {total > 0 && (
          <div className="inference-nav-bar tour-transport" role="region" aria-label="Tour playback">
            <div className="tour-transport-buttons">
              <button type="button" className="tour-icon-btn" aria-label="Restart tour" title="Restart" onClick={() => { setPlaying(false); goTo(0) }}>
                <ResetIcon size={13} />
              </button>
              <button type="button" className="tour-icon-btn" aria-label="Previous step" title="Previous (Left arrow)" disabled={current === 0} onClick={() => step(-1)}>
                <StepBackIcon size={13} />
              </button>
              <button
                type="button"
                className={`tour-play-btn ${playing ? 'is-playing' : ''}`}
                aria-pressed={playing}
                aria-label={playing ? 'Pause tour' : 'Play tour'}
                title="Play / pause (Space)"
                onClick={togglePlay}
              >
                {playing ? <PauseIcon size={14} /> : <PlayIcon size={14} />}
                <span>{playing ? 'Pause' : current >= total - 1 && total > 1 ? 'Replay' : 'Play'}</span>
              </button>
              <button type="button" className="tour-icon-btn" aria-label="Next step" title="Next (Right arrow)" disabled={current >= total - 1} onClick={() => step(1)}>
                <StepForwardIcon size={13} />
              </button>
            </div>

            <div className="tour-scrub">
              <div className="inference-nav-meta">
                <span className="inference-step-counter">
                  Step {current + 1} of {total}
                </span>
                {stage && <strong className="inference-nav-title">{stage.title}</strong>}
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
              {spec && spec.modality !== 'vision' && (
                <label className="tour-prompt">
                  <span>Prompt</span>
                  <input type="text" aria-label="Tour prompt" value={localPrompt} onChange={e => updatePrompt(e.target.value)} />
                </label>
              )}
              {spec && spec.modality !== 'llm' && (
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
            </div>
          </div>
        )}
      </div>

      <div className="inference-body">
        {spec && stage && narrations[current] ? (
          <div className="tour3d">
            <ChapterNav
              chapters={chapters}
              index={current}
              onSelect={i => {
                setPlaying(false)
                goTo(i)
              }}
            />
            {show3d && layout ? (
              <Stage3D
                spec={spec}
                layout={layout}
                timeline={timeline}
                tokens={tokens}
                grid={grid}
                index={current}
                playing={playing}
                speed={speed}
                focusTick={focusTick}
                selectedLayer={selectedLayer}
                selectedVisionLayer={selectedVisionLayer}
                onSelect={i => {
                  setPlaying(false)
                  goTo(i)
                }}
              />
            ) : (
              <div className="sc-stage">
                <StepCard
                  spec={spec}
                  stage={stage}
                  narration={narrations[current]}
                  evidence={evidence.get(current) ?? null}
                  tokens={tokens.map(tk => ({ text: tk.text, tokenId: tk.tokenId }))}
                  index={current}
                  total={total}
                  playing={playing}
                  speed={speed}
                />
              </div>
            )}
          </div>
        ) : (
          <div className="tour-empty-state">
            <h3>No Hugging Face model loaded</h3>
            <p>Open any LLM, Vision encoder, or VLM in the workspace, then start its tour to walk through every step of the forward pass.</p>
          </div>
        )}
      </div>
      <footer className="inference-footer">
        {spec
          ? [
              spec.name,
              spec.modality === 'vision' ? `Bidirectional (${spec.vision?.attention?.kind ?? 'MHA'})` : (spec.attention?.kind ?? 'mixer'),
              `${spec.norm_type} (${spec.norm_mode})`,
              spec.kv_cache_note,
            ]
              .filter(Boolean)
              .join(' · ')
          : 'Open a model from the workspace to take its tour.'}
        <span className="tour-keys">Left / Right to step · Space to play · Esc to close</span>
      </footer>
    </dialog>
  )
}
