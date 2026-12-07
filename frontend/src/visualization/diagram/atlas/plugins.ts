/**
 * Plugin registry for the 3D tensor atlas.
 *
 * A transformer layer is assembled from four kinds of parts, each chosen by the first registered
 * plugin whose `matches` returns true (plugins registered later win, so a new architecture can
 * override a built-in without editing it):
 *
 *   - ArchPlugin      adjusts the per-layer config derived from the HF config (masks, widths, flags)
 *   - MixerPlugin     the token mixer: softmax attention, or anything else that mixes tokens
 *   - FfnPlugin       the per-token MLP: dense, gated, mixture of experts, ...
 *   - TopologyPlugin  how norm / mixer / MLP / residual adds are wired (sequential, parallel, ...)
 *
 * See README.md in this folder for a worked example.
 */
import type { ArchSpec } from '../../../engine/spec'
import type { FlowPrediction, VisionPatchGrid } from '../../../engine/semantic/flowSimulation'
import type { AtlasBlock, ColumnState } from './core'
import type { LayerCfg } from './layerConfig'
import type { FfnResult, LayerCtx, MixerResult } from './parts/context'
import type { NormResult } from './parts/norm'
import { listRegisteredFlowAnimatorIds } from './animators'

export interface ArchPlugin {
  id: string
  matches(spec: ArchSpec): boolean
  /** Adjust a decoder (text) layer config. Must return a config (may be the same object). */
  textLayer?(cfg: LayerCfg, spec: ArchSpec, layer: number): LayerCfg
  /** Adjust the vision-encoder layer config. */
  visionLayer?(cfg: LayerCfg, spec: ArchSpec, layer: number): LayerCfg
}

export interface MixerPlugin {
  id: string
  matches(cfg: LayerCfg): boolean
  /** Short label for the layer header, e.g. "self-attention, 16 heads". */
  label(cfg: LayerCfg): string
  build(ctx: LayerCtx, normed: AtlasBlock, top: number): MixerResult
}

export interface FfnPlugin {
  id: string
  matches(cfg: LayerCfg): boolean
  label(cfg: LayerCfg): string
  /** Section header (title + subtitle) drawn above the MLP band. */
  describe(cfg: LayerCfg): { title: string; subtitle: string }
  build(ctx: LayerCtx, normed: AtlasBlock, top: number): FfnResult
}

/** Inputs a topology receives after the first norm and the token mixer are built. */
export interface TopologyArgs {
  ctx: LayerCtx
  residIn: AtlasBlock
  norm1: NormResult
  /** Mixer output in residual coordinates (after W_O). */
  mixOut: AtlasBlock
  /** y of the mixer output row. */
  mixY: number
  ffn: FfnPlugin
}

export interface TopologyPlugin {
  id: string
  matches(cfg: LayerCfg): boolean
  build(args: TopologyArgs): { bottom: number; residOut: AtlasBlock }
}

/**
 * Vision stem & output plugin: builds patch embedding / image input at the bottom of the vision
 * tower and post-norm / pooling / classification head at the top.
 */
export interface VisionPlugin {
  id: string
  matches(spec: ArchSpec): boolean
  buildInput(
    st: ColumnState,
    spec: ArchSpec,
    grid: VisionPatchGrid,
    Tv: number,
    top: number,
  ): { res0: AtlasBlock; bottom: number }
  buildOutput(
    st: ColumnState,
    spec: ArchSpec,
    Tv: number,
    top: number,
    residIn: AtlasBlock,
    predictions: FlowPrediction[],
  ): { post: AtlasBlock; bottom: number }
}

/**
 * Multimodal projector plugin: maps vision tower outputs into the text embedding space
 * (e.g. Qwen spatial merger, Gemma 3 AvgPool2d + RMSNorm + linear, Pixtral patch merger, MLP, linear).
 */
export interface ProjectorPlugin {
  id: string
  matches(spec: ArchSpec): boolean
  build(
    st: ColumnState,
    spec: ArchSpec,
    grid: VisionPatchGrid,
    Tv: number,
    top: number,
    visOut: AtlasBlock,
  ): { out: AtlasBlock; bottom: number }
}

const archPlugins: ArchPlugin[] = []
const mixerPlugins: MixerPlugin[] = []
const ffnPlugins: FfnPlugin[] = []
const topologyPlugins: TopologyPlugin[] = []
const visionPlugins: VisionPlugin[] = []
const projectorPlugins: ProjectorPlugin[] = []

function register<T extends { id: string }>(list: T[], plugin: T): void {
  const at = list.findIndex(p => p.id === plugin.id)
  if (at >= 0) list.splice(at, 1)
  list.unshift(plugin)
}

export const registerArchPlugin = (p: ArchPlugin) => register(archPlugins, p)
export const registerMixer = (p: MixerPlugin) => register(mixerPlugins, p)
export const registerFfn = (p: FfnPlugin) => register(ffnPlugins, p)
export const registerTopology = (p: TopologyPlugin) => register(topologyPlugins, p)
export const registerVision = (p: VisionPlugin) => register(visionPlugins, p)
export const registerProjector = (p: ProjectorPlugin) => register(projectorPlugins, p)

function pick<T extends { id: string }>(list: T[], ok: (p: T) => boolean, kind: string): T {
  const hit = list.find(ok)
  if (!hit) throw new Error(`No ${kind} plugin matches this layer`)
  return hit
}

export const resolveMixer = (cfg: LayerCfg) => pick(mixerPlugins, p => p.matches(cfg), 'mixer')
export const resolveFfn = (cfg: LayerCfg) => pick(ffnPlugins, p => p.matches(cfg), 'FFN')
export const resolveTopology = (cfg: LayerCfg) => pick(topologyPlugins, p => p.matches(cfg), 'topology')
export const resolveVision = (spec: ArchSpec) => pick(visionPlugins, p => p.matches(spec), 'vision')
export const resolveProjector = (spec: ArchSpec) => pick(projectorPlugins, p => p.matches(spec), 'projector')

/** Apply every matching arch plugin, oldest registration first, so later plugins refine earlier ones. */
export function applyArchPlugins(kind: 'text' | 'vision', cfg: LayerCfg, spec: ArchSpec, layer: number): LayerCfg {
  let out = cfg
  for (let i = archPlugins.length - 1; i >= 0; i--) {
    const p = archPlugins[i]
    if (!p.matches(spec)) continue
    const fn = kind === 'text' ? p.textLayer : p.visionLayer
    if (fn) out = fn(out, spec, layer)
  }
  return out
}

/** Registered plugin ids, newest first (for tests and debugging). */
export function listPlugins(): Record<'arch' | 'mixer' | 'ffn' | 'topology' | 'vision' | 'projector' | 'animator', string[]> {
  return {
    arch: archPlugins.map(p => p.id),
    mixer: mixerPlugins.map(p => p.id),
    ffn: ffnPlugins.map(p => p.id),
    topology: topologyPlugins.map(p => p.id),
    vision: visionPlugins.map(p => p.id),
    projector: projectorPlugins.map(p => p.id),
    animator: listRegisteredFlowAnimatorIds(),
  }
}
