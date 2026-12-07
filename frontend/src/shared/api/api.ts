import { parseConfig, verifySpecAgainstTensors, type ArchSpec } from '../../engine/spec'
import { annotate } from '../../graph/mapping'
import { fetchInventory, clearTensorCache, type InventoryResult } from '../../graph/tensors'
import { buildSemanticTree } from '../../engine/semantic/tree'
import { computeDiagramLayout } from '../../engine/semantic/layout'
import { renderSemanticDiagram } from '../../engine/semantic/render'
import type { WorkspaceState, DetailPreset } from '../../engine/semantic/types'

// In-memory cache for fast tab-switching and duplicate requests
const cache = {
  specs: new Map<string, Promise<ArchSpec>>(),
  inventories: new Map<string, Promise<InventoryResult>>(),
}

export function clearApiCache(): void {
  cache.specs.clear()
  cache.inventories.clear()
  clearTensorCache()
}

export class HuggingFaceApiError extends Error {
  status?: number
  category: 'auth' | 'forbidden' | 'not_found' | 'network' | 'aborted' | 'unknown'

  constructor(
    message: string,
    category: 'auth' | 'forbidden' | 'not_found' | 'network' | 'aborted' | 'unknown',
    status?: number
  ) {
    super(message)
    this.name = 'HuggingFaceApiError'
    this.category = category
    this.status = status
  }
}

export function classifyHttpError(status: number, modelId: string): HuggingFaceApiError {
  if (status === 401) {
    return new HuggingFaceApiError(
      `Authentication required for '${modelId}' (HTTP 401). Gated or private Hugging Face models cannot be fetched anonymously.`,
      'auth',
      401
    )
  }
  if (status === 403) {
    return new HuggingFaceApiError(
      `Access denied for '${modelId}' (HTTP 403). This repository may be gated — accept its license on Hugging Face first.`,
      'forbidden',
      403
    )
  }
  if (status === 404) {
    return new HuggingFaceApiError(
      `Model '${modelId}' or its config.json was not found on Hugging Face (HTTP 404). Check the repository ID.`,
      'not_found',
      404
    )
  }
  return new HuggingFaceApiError(
    `Failed to fetch config for '${modelId}' (HTTP ${status}).`,
    'unknown',
    status
  )
}

function classifyCaughtError(err: unknown, modelId: string): Error {
  if (err instanceof HuggingFaceApiError) return err
  if (err && typeof err === 'object' && 'name' in err && (err as any).name === 'AbortError') {
    return err as Error
  }
  if (err instanceof TypeError) {
    return new HuggingFaceApiError(
      `Network or CORS error while fetching '${modelId}'. Check your connection or whether Hugging Face is reachable.`,
      'network'
    )
  }
  return err instanceof Error ? err : new Error(String(err))
}

export async function searchModels(query: string, signal?: AbortSignal): Promise<any[]> {
  if (!query.trim()) return []
  const url = `https://huggingface.co/api/models?search=${encodeURIComponent(query)}&limit=8&full=false`
  const res = await fetch(url, { signal })
  if (!res.ok) return []
  const list = await res.json()
  return list.map((m: any) => ({
    id: m.id,
    author: m.author || (m.id.includes('/') ? m.id.split('/')[0] : ''),
    pipeline_tag: m.pipeline_tag,
    downloads: m.downloads,
    likes: m.likes,
  }))
}

function raceWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise
  if (signal.aborted) {
    return Promise.reject(new DOMException('Aborted', 'AbortError'))
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(new DOMException('Aborted', 'AbortError'))
    signal.addEventListener('abort', onAbort, { once: true })
    promise.then(
      val => {
        signal.removeEventListener('abort', onAbort)
        resolve(val)
      },
      err => {
        signal.removeEventListener('abort', onAbort)
        reject(err)
      }
    )
  })
}

async function resolveSubConfigBase(json: Record<string, any>, modelId: string): Promise<Record<string, any>> {
  const keys = ['text_config', 'llm_config', 'vision_config'] as const
  let updated = json
  for (const key of keys) {
    const sub = updated[key]
    if (!sub || typeof sub !== 'object') continue
    const hasHidden =
      sub.hidden_size != null || sub.n_embd != null || sub.d_model != null || sub.embed_dim != null || sub.dim != null
    const hasLayers =
      sub.num_hidden_layers != null || sub.n_layer != null || sub.num_layers != null || sub.depth != null
    if (hasHidden && hasLayers) continue

    const baseRepo = typeof sub._name_or_path === 'string' ? sub._name_or_path.trim() : ''
    if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(baseRepo) || baseRepo === modelId) continue

    try {
      const baseRes = await fetch(`https://huggingface.co/${baseRepo}/raw/main/config.json`)
      if (baseRes.ok && typeof baseRes.json === 'function') {
        const baseJson = await baseRes.json()
        if (baseJson && typeof baseJson === 'object') {
          updated = { ...updated, [key]: { ...baseJson, ...sub } }
        }
      }
    } catch {
      // Fall back to parseConfig defaults if base repo config is unreachable
    }
  }
  return updated
}

export function fetchArchSpec(modelId: string, signal?: AbortSignal): Promise<ArchSpec> {
  if (signal?.aborted) {
    return Promise.reject(new DOMException('Aborted', 'AbortError'))
  }
  let p = cache.specs.get(modelId)
  if (!p) {
    p = (async () => {
      try {
        const url = `https://huggingface.co/${modelId}/raw/main/config.json`
        // Never bind a shared cached fetch to an individual caller's AbortSignal
        const res = await fetch(url)
        if (!res.ok) {
          throw classifyHttpError(res.status, modelId)
        }
        const rawJson = await res.json()
        const resolved = await resolveSubConfigBase(rawJson, modelId)
        return parseConfig(resolved, modelId)
      } catch (err) {
        throw classifyCaughtError(err, modelId)
      }
    })()

    cache.specs.set(modelId, p)
    // Evict rejected promises so transient failures never poison the cache
    p.catch(() => {
      if (cache.specs.get(modelId) === p) {
        cache.specs.delete(modelId)
      }
    })
  }

  return raceWithAbort(p, signal)
}

export function fetchModelInventory(
  modelId: string,
  signal?: AbortSignal,
  activeLayer?: number | null,
  revision = 'main'
): Promise<InventoryResult> {
  if (signal?.aborted) {
    return Promise.reject(new DOMException('Aborted', 'AbortError'))
  }
  const cacheKey = `${modelId}@${revision}`
  let p = cache.inventories.get(cacheKey)
  if (!p) {
    // Never bind a shared cached fetch to an individual caller's AbortSignal
    p = fetchInventory(modelId, undefined, revision, activeLayer)
    cache.inventories.set(cacheKey, p)
    p.catch(() => {
      if (cache.inventories.get(cacheKey) === p) {
        cache.inventories.delete(cacheKey)
      }
    })
  } else if (activeLayer !== undefined && activeLayer !== null) {
    const chained = p.then(inv => {
      if (inv.available && inv.coverage.shardsNotInspected > 0) {
        return fetchInventory(modelId, undefined, revision, activeLayer)
      }
      return inv
    })
    return raceWithAbort(chained, signal)
  }

  return raceWithAbort(p, signal)
}

/**
 * Generate standalone vector SVG for any preset (1, 2, 3) or custom workspace arrangement
 */
export async function generateDiagramSvg(
  modelId: string,
  mode: 'preset1' | 'preset2' | 'preset3' | 'workspace',
  workspaceState?: Partial<WorkspaceState>,
  signal?: AbortSignal
): Promise<string> {
  const [spec, inv] = await Promise.all([
    fetchArchSpec(modelId, signal),
    fetchModelInventory(modelId, signal, workspaceState?.selectedLayer ?? null).catch(() => ({
      tensors: [],
      available: false,
      coverage: undefined as any,
    })),
  ])

  const annotated = inv.tensors.length > 0 ? annotate(inv.tensors) : []
  if (annotated.length > 0) {
    verifySpecAgainstTensors(spec, annotated, inv.coverage)
  }

  const selectedLayer = workspaceState?.selectedLayer || 0
  const selectedVisionLayer = workspaceState?.selectedVisionLayer || 0
  const activeStage = workspaceState?.activeStage ?? 'all'
  const tree = buildSemanticTree(spec, annotated, selectedLayer, selectedVisionLayer)

  let state: WorkspaceState
  if (mode === 'workspace' && workspaceState) {
    state = {
      preset: workspaceState.preset || 1,
      expandedIds: workspaceState.expandedIds || new Set(),
      collapsedIds: workspaceState.collapsedIds || new Set(),
      selectedLayer,
      selectedVisionLayer,
      activeStage,
      selectedNodeId: null,
      focusedNodeId: workspaceState.focusedNodeId || null,
    }
  } else {
    const p: DetailPreset = mode === 'preset3' ? 3 : mode === 'preset2' ? 2 : 1
    state = {
      preset: p,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer,
      selectedVisionLayer,
      activeStage,
      selectedNodeId: null,
      focusedNodeId: null,
    }
  }

  const layout = computeDiagramLayout(tree, spec, state)
  return renderSemanticDiagram(layout, spec, state, { interactive: false })
}

function parseSvgDimensions(svgString: string): { width: number; height: number } {
  const vbMatch = /viewBox=["'][\d.\-]+\s+[\d.\-]+\s+([\d.]+)\s+([\d.]+)["']/.exec(svgString)
  if (vbMatch) {
    const w = Number(vbMatch[1])
    const h = Number(vbMatch[2])
    if (Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0) {
      return { width: w, height: h }
    }
  }
  const wMatch = /\bwidth=["']([\d.]+)["']/.exec(svgString)
  const hMatch = /\bheight=["']([\d.]+)["']/.exec(svgString)
  return {
    width: wMatch ? Number(wMatch[1]) || 1400 : 1400,
    height: hMatch ? Number(hMatch[1]) || 900 : 900,
  }
}

// Client-side SVG -> PNG conversion using HTML5 Canvas with safe dimension clamping
export function svgToPngBlob(svgString: string, scale = 2): Promise<Blob> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    const blob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    img.onload = () => {
      URL.revokeObjectURL(url)
      const fallback = parseSvgDimensions(svgString)
      const w = img.naturalWidth || fallback.width
      const h = img.naturalHeight || fallback.height

      // Clamp canvas size so Safari / mobile browsers do not exceed max canvas area (~16.7M px) or 4096px edge
      const MAX_DIM = 4096
      const MAX_AREA = 16_777_216
      const dimScale = Math.min(scale, MAX_DIM / w, MAX_DIM / h)
      const areaScale = Math.sqrt(MAX_AREA / (w * h))
      const safeScale = Math.max(0.25, Math.min(dimScale, areaScale))

      const canvas = document.createElement('canvas')
      canvas.width = Math.max(1, Math.round(w * safeScale))
      canvas.height = Math.max(1, Math.round(h * safeScale))
      const ctx = canvas.getContext('2d')
      if (!ctx) {
        reject(new Error('Canvas context not available'))
        return
      }
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
      canvas.toBlob(b => {
        if (b) resolve(b)
        else reject(new Error('PNG export failed'))
      }, 'image/png')
    }
    img.onerror = () => {
      URL.revokeObjectURL(url)
      reject(new Error('Failed to load SVG into image for PNG rendering'))
    }
    img.src = url
  })
}

export function triggerDownload(content: Blob | string, filename: string): void {
  const blob =
    typeof content === 'string'
      ? new Blob([content], { type: 'image/svg+xml;charset=utf-8' })
      : content
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

/** Sanitize a model identifier for safe use in exported filenames. */
export function sanitizeExportFilename(modelId: string): string {
  return modelId.replace(/[/:\s]+/g, '_')
}

/**
 * Advanced export with 4 export modes:
 * - preset1 (Overview)
 * - preset2 (Module Detail)
 * - preset3 (Deep Detail)
 * - workspace (Current Arrangement)
 */
export async function downloadArchitectureDiagram(
  modelId: string,
  mode: 'preset1' | 'preset2' | 'preset3' | 'workspace',
  format: 'svg' | 'png',
  workspaceState?: Partial<WorkspaceState>,
  scale = 2
): Promise<void> {
  const svg = await generateDiagramSvg(modelId, mode, workspaceState)
  const safeName = sanitizeExportFilename(modelId)
  const filename = `${safeName}-${mode}.${format}`

  if (format === 'svg') {
    triggerDownload(svg, filename)
  } else {
    const blob = await svgToPngBlob(svg, scale)
    triggerDownload(blob, filename)
  }
}

// Backward-compatible wrapper for existing downloads
export async function downloadDiagram(modelId: string, format: 'svg' | 'png', scale = 2): Promise<void> {
  return downloadArchitectureDiagram(modelId, 'preset1', format, undefined, scale)
}

export function fetchDiagramSvg(modelId: string, signal?: AbortSignal): Promise<string> {
  return generateDiagramSvg(modelId, 'preset1', undefined, signal)
}

// Backward-compatibility wrappers
export async function fetchGraph(
  modelId: string,
  layer?: number | null,
  level = 0,
  signal?: AbortSignal
): Promise<any> {
  const spec = await fetchArchSpec(modelId, signal)
  return {
    model_id: modelId,
    architecture: spec.architecture,
    level,
    active_layer: layer,
    nodes: [],
    edges: [],
  }
}

export async function downloadGraphExport(
  modelId: string,
  format: 'svg' | 'png',
  _level = 0,
  _layer?: number | null
): Promise<void> {
  return downloadArchitectureDiagram(modelId, 'preset1', format)
}
