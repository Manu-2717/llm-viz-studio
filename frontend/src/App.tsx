import { useEffect, useState, useRef } from 'react'
import { useTheme } from './theme'
import DiagramView from './visualization/diagram/DiagramView'
import { searchModels } from './shared/api/api'
import {
  ArrowLeftIcon,
  BrandLogoIcon,
  CheckIcon,
  CloseIcon,
  ExternalLinkIcon,
} from './shared/ui/Icons'

export interface CuratedExample {
  label: string
  id: string
  category: 'llm' | 'vision' | 'vlm'
  tag: string
}

export const EXAMPLES: CuratedExample[] = [
  // LLMs
  { label: 'OLMo 3 (Local / Full)', id: 'allenai/Olmo-3-7B-Instruct', category: 'llm', tag: 'LLM' },
  { label: 'SmolLM3 (RoPE / NoPE)', id: 'HuggingFaceTB/SmolLM3-3B', category: 'llm', tag: 'LLM' },
  { label: 'Qwen 3 (QK-Norm)', id: 'Qwen/Qwen3-0.6B', category: 'llm', tag: 'LLM' },
  { label: 'Qwen 2.5 (Dense GQA)', id: 'Qwen/Qwen2.5-1.5B-Instruct', category: 'llm', tag: 'LLM' },
  { label: 'MiniCPM5 (15B-A2.5B MoE)', id: 'openbmb/MiniCPM5-15B-A2.5B', category: 'llm', tag: 'MoE' },
  { label: 'DeepSeek-V3 (MLA + MoE)', id: 'deepseek-ai/DeepSeek-V3', category: 'llm', tag: 'MoE' },
  { label: 'Qwen 3 MoE', id: 'Qwen/Qwen3-30B-A3B', category: 'llm', tag: 'MoE' },
  // Pure Vision Encoders
  { label: 'ViT-Base (Bidirectional)', id: 'google/vit-base-patch16-224', category: 'vision', tag: 'Vision' },
  { label: 'SigLIP-400M (No CLS + MAP)', id: 'google/siglip-so400m-patch14-384', category: 'vision', tag: 'Vision' },
  { label: 'DINOv2 + Registers', id: 'facebook/dinov2-with-registers-base', category: 'vision', tag: 'Vision' },
  // Vision-Language Models (VLMs)
  { label: 'Qwen 4 (35B-A3B)', id: 'Qwen/Qwen4-35B-A3B', category: 'vlm', tag: 'VLM' },
  { label: 'Qwen 4 (35B-A3B FP8)', id: 'Qwen/Qwen4-35B-A3B-FP8', category: 'vlm', tag: 'VLM' },
  { label: 'Qwen 3.5 (0.8B)', id: 'Qwen/Qwen3.5-0.8B', category: 'vlm', tag: 'VLM' },
  { label: 'Qwen2.5-VL (Merger + M-RoPE)', id: 'Qwen/Qwen2.5-VL-7B-Instruct', category: 'vlm', tag: 'VLM' },
  { label: 'Qwen3-VL-MoE (Merger + M-RoPE)', id: 'Qwen/Qwen3-VL-30B-A3B-Instruct', category: 'vlm', tag: 'VLM' },
  { label: 'Mistral Small 3.1 (Pixtral VLM)', id: 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', category: 'vlm', tag: 'VLM' },
  { label: 'LLaVA-1.5 (MLP Projector)', id: 'llava-hf/llava-1.5-7b-hf', category: 'vlm', tag: 'VLM' },
]

export function cleanModelId(raw: string): string | null {
  let s = raw.trim()
  if (!s) return null
  s = s.replace(/^https?:\/\/huggingface\.co\//i, '')
  s = s.replace(/^huggingface\.co\//i, '')
  s = s.replace(/\/(?:tree|blob)\/[^/]+(?:\/.*)?$/i, '')
  s = s.replace(/\/+$/, '')
  const parts = s.split('/')
  if (parts.length === 2 && parts[0] && parts[1]) {
    return `${parts[0]}/${parts[1]}`
  }
  if (parts.length === 1 && parts[0] && !parts[0].includes(' ')) {
    return parts[0]
  }
  return null
}

function isFullHfUrl(raw: string): boolean {
  const s = raw.trim()
  return /^https?:\/\//i.test(s) || /^huggingface\.co\//i.test(s)
}

export default function App() {
  const { theme, toggleTheme } = useTheme()
  const [model, setModel] = useState<string | null>(() => {
    const params = new URLSearchParams(window.location.search)
    const m = params.get('model')
    if (m) return m
    const path = window.location.pathname.replace(/^\/+/, '').replace(/\/+$/, '')
    if (path && path.includes('/') && !path.includes('.')) {
      return path
    }
    return null
  })

  useEffect(() => {
    const onPop = () => {
      const params = new URLSearchParams(window.location.search)
      const m = params.get('model')
      if (m) {
        setModel(m)
        return
      }
      const path = window.location.pathname.replace(/^\/+/, '').replace(/\/+$/, '')
      if (path && path.includes('/') && !path.includes('.')) {
        setModel(path)
        return
      }
      setModel(null)
    }
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  const selectModel = (id: string | null) => {
    setModel(id)
    const url = new URL(window.location.href)
    if (id) {
      url.searchParams.set('model', id)
    } else {
      url.searchParams.delete('model')
      url.searchParams.delete('view')
      url.searchParams.delete('preset')
      url.searchParams.delete('layer')
      url.searchParams.delete('vlayer')
      url.searchParams.delete('stage')
      url.searchParams.delete('node')
      url.searchParams.delete('focus')
      url.searchParams.delete('expanded')
      url.searchParams.delete('collapsed')
    }
    window.history.pushState(null, '', `${url.pathname}${url.search}${url.hash}`)
  }

  return (
    <div className={`app-shell${model ? ' is-viewer' : ''}`}>
      <header className="nav">
        <div className="nav-left">
          <a
            href="#"
            className="brand"
            onClick={e => {
              e.preventDefault()
              selectModel(null)
            }}
          >
            <span className="brand-mark" aria-hidden="true">
              <BrandLogoIcon size={19} />
            </span>
            <span className="brand-name">LLMViz Studio</span>
          </a>
        </div>

        <nav className="nav-links">
          <button type="button" className="theme-toggle" onClick={toggleTheme}
            aria-label="Dark mode" aria-pressed={theme === 'dark'}>
            {theme === 'dark' ? 'Light mode' : 'Dark mode'}
          </button>
          <a
            href="#"
            onClick={e => {
              e.preventDefault()
              selectModel(null)
            }}
          >
            Explore
          </a>
          <a
            href="https://github.com/kaushikharsh99/llm-viz-studio"
            target="_blank"
            rel="noreferrer"
            className="github-nav-link"
          >
            GitHub <ExternalLinkIcon size={12} />
          </a>
        </nav>
      </header>

      {model ? (
        <Viewer model={model} onSelectModel={selectModel} onHome={() => selectModel(null)} />
      ) : (
        <Home onSelect={selectModel} />
      )}

      <footer className="app-footer">
        <span>LLMViz Studio — Interactive LLM, Vision &amp; VLM Architecture Explorer.</span>
        <span>100% Client-side serverless execution · SafeTensors-verified shapes.</span>
      </footer>
    </div>
  )
}

function Home({ onSelect }: { onSelect: (id: string) => void }) {
  const [q, setQ] = useState('')
  const [sug, setSug] = useState<any[]>([])
  const [idx, setIdx] = useState(-1)
  const [err, setErr] = useState('')
  const [loading, setLoading] = useState(false)
  const [showSug, setShowSug] = useState(false)
  const [categoryFilter, setCategoryFilter] = useState<'all' | 'llm' | 'vision' | 'vlm'>('all')
  const searchFormRef = useRef<HTMLFormElement>(null)

  useEffect(() => {
    const trimmed = q.trim()
    if (!trimmed || isFullHfUrl(trimmed)) {
      setSug([])
      setShowSug(false)
      return
    }
    const c = new AbortController()
    setLoading(true)
    const t = setTimeout(() => {
      searchModels(trimmed, c.signal)
        .then(res => {
          setSug(res)
          setShowSug(res.length > 0)
        })
        .catch(() => {})
        .finally(() => setLoading(false))
    }, 280)
    return () => {
      clearTimeout(t)
      c.abort()
      setLoading(false)
    }
  }, [q])

  useEffect(() => {
    const onDocDown = (e: MouseEvent) => {
      if (searchFormRef.current && !searchFormRef.current.contains(e.target as Node)) {
        setShowSug(false)
      }
    }
    document.addEventListener('mousedown', onDocDown)
    return () => document.removeEventListener('mousedown', onDocDown)
  }, [])

  const submit = (e: React.FormEvent) => {
    e.preventDefault()
    const chosen = idx >= 0 && sug[idx] ? sug[idx].id : q.trim()
    const cleaned = cleanModelId(chosen)
    if (!cleaned) {
      setErr('Enter a valid Hugging Face model ID (e.g. Qwen/Qwen3-0.6B or google/vit-base-patch16-224) or full HF URL.')
      return
    }
    setShowSug(false)
    onSelect(cleaned)
  }

  const visibleExamples =
    categoryFilter === 'all' ? EXAMPLES : EXAMPLES.filter(x => x.category === categoryFilter)

  return (
    <main className="home-page">
      <section className="hero">
        <div className="eyebrow-badge">LLM · VISION · VLM ARCHITECTURE EXPLORER</div>
        <h1>Interactive Neural Network Architecture Diagrams</h1>
        <p className="hero-copy">
          Explore LLM, Vision Encoder, and Multimodal VLM architectures with progressive disclosure. Seamlessly navigate from macro publication overviews down to Q/K/V projections, bidirectional vision blocks, spatial mergers, and SafeTensors-verified shapes.
        </p>

        <form className="search" ref={searchFormRef} onSubmit={submit} role="search">
          <div className="search-input-wrap">
            <input
              aria-label="Model search"
              placeholder="Paste Hugging Face URL or enter model ID (e.g. Qwen/Qwen2.5-VL-7B-Instruct, google/vit-base-patch16-224)…"
              value={q}
              onChange={e => {
                setQ(e.target.value)
                setIdx(-1)
                setErr('')
              }}
              onFocus={() => {
                if (sug.length > 0) setShowSug(true)
              }}
              onKeyDown={e => {
                if (e.key === 'ArrowDown') {
                  e.preventDefault()
                  if (sug.length > 0) {
                    setShowSug(true)
                    setIdx(Math.min(idx + 1, sug.length - 1))
                  }
                }
                if (e.key === 'ArrowUp') {
                  e.preventDefault()
                  setIdx(Math.max(idx - 1, -1))
                }
                if (e.key === 'Escape') {
                  setShowSug(false)
                  setIdx(-1)
                }
              }}
            />
            {q && (
              <button
                type="button"
                className="clear-input-btn"
                onClick={() => {
                  setQ('')
                  setSug([])
                  setShowSug(false)
                }}
                aria-label="Clear search input"
              >
                <CloseIcon size={14} />
              </button>
            )}
          </div>
          <button type="submit" className="search-submit-btn">
            {loading ? 'Searching…' : 'Explore'}
          </button>

          {showSug && sug.length > 0 && (
            <ul className="sug" role="listbox" aria-label="Model suggestions">
              {sug.map((s, i) => (
                <li
                  key={s.id}
                  role="option"
                  aria-selected={i === idx}
                  className={i === idx ? 'sel' : ''}
                  onMouseDown={() => onSelect(s.id)}
                >
                  <div className="sug-title">
                    <b>{s.id}</b>
                    {s.downloads && <span className="sug-downloads">↓ {s.downloads.toLocaleString()}</span>}
                  </div>
                  <div className="sug-meta">
                    <small>{s.author || ''} · {s.pipeline_tag || 'model'}</small>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </form>

        {err && <p className="err" role="alert">{err}</p>}

        <div className="chips-container">
          <div className="chips-header-row">
            <span className="chips-label">Curated architectures:</span>
            <div className="preset-filter-tabs" role="tablist" aria-label="Filter curated models by modality">
              {([
                ['all', 'All'],
                ['llm', 'LLMs'],
                ['vision', 'Pure Vision'],
                ['vlm', 'Vision-Language (VLMs)'],
              ] as const).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  role="tab"
                  aria-selected={categoryFilter === key}
                  className={`preset-filter-tab ${categoryFilter === key ? 'is-active' : ''}`}
                  onClick={() => setCategoryFilter(key)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="chips">
            {visibleExamples.map(x => (
              <button
                key={x.id}
                type="button"
                className={`example-chip chip-cat-${x.category}`}
                onClick={() => onSelect(x.id)}
              >
                <span className={`chip-modality-pill is-${x.category}`}>{x.tag}</span>
                <span className="chip-tag">{x.label}</span>
                <code>{x.id}</code>
              </button>
            ))}
          </div>
        </div>
      </section>

      <section className="engine-showcase-cards">
        <article className="feature-card card-diagram">
          <div className="card-badge">3 DETAIL MODES</div>
          <h3>Overview · Modules · Deep</h3>
          <p>
            Switch seamlessly across 2D diagrams, 3D tensor volumes, and Guided Tours—from clean publication spines to module projections and atomic math operations.
          </p>
          <ul className="feature-list">
            <li><CheckIcon className="feature-check-icon" /> Synchronized across 2D, 3D &amp; Model Tour</li>
            <li><CheckIcon className="feature-check-icon" /> SafeTensors-verified [out, in] shapes &amp; dtypes</li>
            <li><CheckIcon className="feature-check-icon" /> Exact causal, sliding, bidirectional &amp; cross-attn masks</li>
          </ul>
        </article>

        <article className="feature-card card-graph">
          <div className="card-badge">MULTIMODAL &amp; MOE</div>
          <h3>LLMs, Vision &amp; VLMs</h3>
          <p>
            Inspect pure Vision encoders (ViT, SigLIP, DINOv2), token-fusion VLMs (Qwen2.5-VL, LLaVA, Gemma 3), cross-attention VLMs (Llama-3.2-Vision), MLA, and MoE routers.
          </p>
          <ul className="feature-list">
            <li><CheckIcon className="feature-check-icon" /> Dual Vision + Text layer selectors for VLMs</li>
            <li><CheckIcon className="feature-check-icon" /> Focus Mode isolation for any subsystem</li>
            <li><CheckIcon className="feature-check-icon" /> Full-tree search including collapsed &amp; MoE nodes</li>
          </ul>
        </article>

        <article className="feature-card card-serverless">
          <div className="card-badge">PUBLICATION EXPORT</div>
          <h3>2D/3D Vector Export &amp; Compare</h3>
          <p>
            Export crisp SVG or high-DPI PNG directly from your active workspace or publication presets, and compare LLM + Vision specs side-by-side.
          </p>
          <ul className="feature-list">
            <li><CheckIcon className="feature-check-icon" /> Preset 1–3 + Current 2D/3D Workspace exports</li>
            <li><CheckIcon className="feature-check-icon" /> SafeTensors confidence &amp; mismatch checks</li>
            <li><CheckIcon className="feature-check-icon" /> 100% Client-side serverless execution</li>
          </ul>
        </article>
      </section>
    </main>
  )
}

function Viewer({
  model,
  onSelectModel,
  onHome,
}: {
  model: string
  onSelectModel: (id: string) => void
  onHome: () => void
}) {
  const [quickSearch, setQuickSearch] = useState('')
  const [quickSug, setQuickSug] = useState<any[]>([])
  const [quickIdx, setQuickIdx] = useState(-1)
  const [showSearchDropdown, setShowSearchDropdown] = useState(false)
  const quickSearchRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const trimmed = quickSearch.trim()
    if (!trimmed || isFullHfUrl(trimmed)) {
      setQuickSug([])
      return
    }
    const c = new AbortController()
    const t = setTimeout(() => {
      searchModels(trimmed, c.signal)
        .then(res => {
          setQuickSug(res)
          setQuickIdx(-1)
        })
        .catch(() => {})
    }, 250)
    return () => {
      clearTimeout(t)
      c.abort()
    }
  }, [quickSearch])

  useEffect(() => {
    const onDocDown = (e: MouseEvent) => {
      if (quickSearchRef.current && !quickSearchRef.current.contains(e.target as Node)) {
        setShowSearchDropdown(false)
      }
    }
    document.addEventListener('mousedown', onDocDown)
    return () => document.removeEventListener('mousedown', onDocDown)
  }, [])

  const commitQuickSwitch = (targetId: string | null) => {
    if (!targetId) return
    onSelectModel(targetId)
    setQuickSearch('')
    setQuickIdx(-1)
    setShowSearchDropdown(false)
  }

  return (
    <main className="viewer-layout">
      {/* Viewer Sub-Header */}
      <div className="viewer-top-bar">
        <div className="viewer-model-meta">
          <button type="button" className="btn-back-home" onClick={onHome} title="Return to home">
            <ArrowLeftIcon size={13} /> Models
          </button>
          <div className="viewer-model-title-wrap">
            <span className="viewer-model-id" title={model}>{model}</span>
          </div>

          {/* Quick Model Switcher */}
          <div className="quick-switcher-wrap" ref={quickSearchRef}>
            <input
              type="search"
              aria-label="Switch model"
              placeholder="Switch model (e.g. google/vit-base-patch16-224)…"
              value={quickSearch}
              onChange={e => {
                setQuickSearch(e.target.value)
                setShowSearchDropdown(true)
              }}
              onFocus={() => setShowSearchDropdown(true)}
              onKeyDown={e => {
                if (e.key === 'Escape') {
                  setShowSearchDropdown(false)
                  setQuickIdx(-1)
                  return
                }
                if (e.key === 'ArrowDown' && quickSug.length > 0) {
                  e.preventDefault()
                  setShowSearchDropdown(true)
                  setQuickIdx(prev => Math.min(prev + 1, quickSug.length - 1))
                  return
                }
                if (e.key === 'ArrowUp' && quickSug.length > 0) {
                  e.preventDefault()
                  setQuickIdx(prev => Math.max(prev - 1, -1))
                  return
                }
                if (e.key === 'Enter') {
                  e.preventDefault()
                  if (quickIdx >= 0 && quickSug[quickIdx]) {
                    commitQuickSwitch(quickSug[quickIdx].id)
                  } else {
                    const cleaned = cleanModelId(quickSearch)
                    if (cleaned) commitQuickSwitch(cleaned)
                  }
                }
              }}
              className="quick-switcher-input"
            />
            {showSearchDropdown && quickSug.length > 0 && (
              <ul className="quick-switcher-dropdown" role="listbox" aria-label="Quick model suggestions">
                {quickSug.map((s, i) => (
                  <li
                    key={s.id}
                    role="option"
                    aria-selected={i === quickIdx}
                    className={i === quickIdx ? 'is-highlighted' : ''}
                    onMouseDown={() => commitQuickSwitch(s.id)}
                  >
                    <b>{s.id}</b>
                    <small>{s.author || ''}{s.pipeline_tag ? ` · ${s.pipeline_tag}` : ''}</small>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>

      {/* Unified Interactive Diagram Viewport */}
      <div className="viewer-content">
        <DiagramView key={model} model={model} />
      </div>
    </main>
  )
}
